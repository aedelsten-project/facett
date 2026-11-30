// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Natural transition orbitals (R. L. Martin, J. Chem. Phys. 118, 4775 (2003); for multiconfigurational states as in
// B. Helmich-Paris, J. Chem. Phys. 150, 174121 (2019), eqs. 54-56), from spin-free one-particle transition densities
// in the AO basis, whatever made them (a state interaction, a response).
//
// With `gamma_pq = <f| E_pq |i>` (p created: the particle index; q annihilated: the hole index) as the AO matrix D, its
// image in the Löwdin basis is `T = S^1/2 D S^1/2`; the eigenvectors of the hole density `T^T T` and of the particle
// density `T T^T` are the hole and particle NTOs (`S^-1/2` times them in the AO basis). For one state the two share
// their non-zero eigenvalues, the squares of T's singular values, and the orbitals pair up as T's singular vectors;
// for a degenerate level the densities summed over its components are totally symmetric when the level is whole, so
// their eigenvectors are symmetry-adapted and do not depend on how the solver mixed the components (a per-component SVD
// does), but the sums' eigenvalues differ (three t2 -> a1 components: three holes of weight 1/3, one particle of
// weight 1), so holes and particles are reported apart. The weights are the eigenvalues over their sum.
//
// Starting orbitals for a CASSCF of the excited states (`starting_orbitals`): the hole and particle orbitals of the
// states' averaged densities (each state's normalized to unit trace) up to a cumulative weight, and the initial
// state's natural orbitals of fractional occupation, span the active space; the rest are the initial state's natural
// orbitals in the complement, doubly occupied (inactive) or empty (secondary). Orbitals of equal occupation (every
// secondary one, and the holes and particles of a closed-shell initial state) are any mixture of themselves as natural
// orbitals, irreps included: within each such set they are the eigenvectors of the one-electron Hamiltonian, totally
// symmetric like the density, so that with a point group the orbitals are symmetry-adapted (degenerate only within an
// irrep's partners).

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut};
use aedelsten::BasisFunctionId;
use aedelsten::AedelstenContext;

/// Registers the references of the NTOs, with `starting` those of the starting orbitals too (`starting_orbitals`).
pub fn cite(starting: bool) {
    crate::citations::nto(starting);
}

/// The Löwdin basis of an AO overlap: `S^1/2` and `S^-1/2`. One-shot.
pub struct Lowdin {
    /// `S^1/2`.
    pub half: Matrix<f64>,
    /// `S^-1/2`.
    pub inverse_half: Matrix<f64>,
}

impl Lowdin {
    /// The Löwdin basis of `overlap`.
    pub fn of(overlap: &Matrix<f64>) -> Lowdin {
        let (half, inverse_half) = overlap.symmetric_sqrt_and_inverse_sqrt();
        Lowdin { half, inverse_half }
    }

    /// `S^1/2 D S^1/2` of an AO matrix (a density's image in the Löwdin basis).
    fn of_density(&self, d: &Matrix<f64>) -> Matrix<f64> {
        self.half.matmul(&d.matmul(&self.half))
    }
}

/// The NTOs of a transition or a degenerate level: the hole and the particle orbitals (AO coefficients, in this
/// program's normalization), each with its weights (descending, each list summing to 1; for one transition the two
/// equal, pair by pair), and the total `sum sigma^2` (the transitions' squared norm, before the weights were
/// normalized).
pub struct Ntos {
    /// The hole weights, descending.
    pub hole_weights: Vec<f64>,
    /// The hole orbitals, AO, one per column.
    pub holes: Matrix<f64>,
    /// The particle weights, descending.
    pub particle_weights: Vec<f64>,
    /// The particle orbitals, AO, one per column.
    pub particles: Matrix<f64>,
    /// `sum sigma^2`, the transitions' squared norm.
    pub norm: f64,
}

/// The NTOs of the transition densities `densities` (AO, `<f| E_pq |i>` each: one for a transition, a degenerate
/// level's components together), over the AO `lowdin` basis: the eigenvectors of the summed hole and particle
/// densities, the `count` largest (fewer when the basis is smaller). One-shot.
pub fn natural_transition_orbitals(densities: &[&Matrix<f64>], lowdin: &Lowdin, count: usize) -> Ntos {
    let n = lowdin.half.rows();
    let (mut holes, mut particles) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    for d in densities {
        let t = lowdin.of_density(d);
        t.view_transposed().matmul_scaled_prealloc(&t, &mut holes, 1.0, 1.0);
        t.matmul_scaled_prealloc(&t.view_transposed(), &mut particles, 1.0, 1.0);
    }
    let (hole_values, hole_vectors) = holes.eigenvectors();
    let (particle_values, particle_vectors) = particles.eigenvectors();
    let norm: f64 = hole_values.iter().map(|v| v.max(0.0)).sum();
    let count = count.min(n);
    // Descending: the last columns of the ascending decompositions.
    let leading = |vectors: &Matrix<f64>| {
        let mut out = Matrix::<f64>::new(n, count);
        for (k, column) in out.iter_mut().enumerate() {
            column.copy_from_slice(vectors.get_col(n - 1 - k));
        }
        lowdin.inverse_half.matmul(&out)
    };
    let weights = |values: &[f64]| -> Vec<f64> { (0..count).map(|k| if norm > 0.0 { values[n - 1 - k].max(0.0) / norm } else { 0.0 }).collect() };
    Ntos { hole_weights: weights(&hole_values), holes: leading(&hole_vectors), particle_weights: weights(&particle_values), particles: leading(&particle_vectors), norm }
}

/// The Mulliken shares of orbitals by atom and angular momentum, `c_mu (S c)_mu` summed per (centre, l) and averaged
/// over `orbitals` (a degenerate set's, so that the shares do not depend on how the set is mixed): the `count` largest
/// as "label l share" (e.g. "Ni1 d 0.91"), the labels of `ctx`'s centres. One-shot.
pub fn shares(ctx: &AedelstenContext, overlap: &Matrix<f64>, orbitals: &[&[f64]], count: usize) -> Result<Vec<String>, String> {
    let n = orbitals.first().map_or(0, |o| o.len());
    let mut ids = vec![BasisFunctionId::default(); n];
    ctx.get_basis_function_ids(&mut ids).map_err(|e| e.to_string())?;
    let scale = 1.0 / orbitals.len().max(1) as f64;
    let mut parts: Vec<((usize, i32), f64)> = Vec::new();
    for orbital in orbitals {
        let s_c = overlap.matvec(orbital);
        for ((id, c), sc) in ids.iter().zip(orbital.iter()).zip(s_c.iter()) {
            let key = (id.get_centre(), id.get_l().abs());
            match parts.iter_mut().find(|(k, _)| *k == key) {
                Some((_, share)) => *share += scale * c * sc,
                None => parts.push((key, scale * c * sc)),
            }
        }
    }
    parts.sort_by(|a, b| b.1.total_cmp(&a.1));
    const L: [&str; 7] = ["s", "p", "d", "f", "g", "h", "i"];
    Ok(parts
        .iter()
        .take(count)
        .map(|&((centre, l), share)| {
            let label = ctx.get_centre_label(centre - 1).map_or_else(|| format!("#{centre}"), |l| l.to_string());
            format!("{label} {} {share:.2}", L.get(l as usize).copied().unwrap_or("?"))
        })
        .collect())
}

/// Starting orbitals for a CASSCF of excited states: the orbitals (AO, columns), their occupations in the initial
/// state's density, their type indices (I inactive, 2 active, S secondary), and the active electrons.
pub struct StartingOrbitals {
    /// The orbitals, AO, one per column.
    pub orbitals: Matrix<f64>,
    /// Their occupations in the initial state's density.
    pub occupations: Vec<f64>,
    /// Their type indices (I inactive, 2 active, S secondary).
    pub types: Vec<char>,
    /// The active electrons.
    pub active_electrons: usize,
    /// How many hole orbitals went into the active space before their overlaps were removed.
    pub holes: usize,
    /// How many particle orbitals went into the active space before their overlaps were removed.
    pub particles: usize,
    /// How many fractionally occupied natural orbitals did.
    pub fractional: usize,
}

/// A set of orthonormal vectors (Löwdin basis) spanning those of `v`'s columns not below `RANK_TOLERANCE` in their Gram
/// matrix's eigenvalues: `v U L^-1/2`.
fn span(v: &Matrix<f64>) -> Matrix<f64> {
    let (values, vectors) = v.view_transposed().matmul(v).eigenvectors();
    let kept: Vec<usize> = (0..values.len()).filter(|&k| values[k] > RANK_TOLERANCE).collect();
    let mut u = Matrix::<f64>::new(v.cols(), kept.len());
    for (column, &k) in u.iter_mut().zip(&kept) {
        for (target, source) in column.iter_mut().zip(vectors.get_col(k)) {
            *target = source / values[k].sqrt();
        }
    }
    v.matmul(&u)
}

/// Eigenvalues of a Gram matrix below this are directions the set does not add (a hole orbital that is also a
/// fractionally occupied natural orbital).
const RANK_TOLERANCE: f64 = 0.1;

/// Occupations within this of each other are one set (`starting_orbitals`), ordered by the one-electron Hamiltonian.
const EQUAL_OCCUPATION: f64 = 1e-6;

/// Starting orbitals (`StartingOrbitals`, this module's comment) from the averaged hole and particle densities in the
/// Löwdin basis (`holes`, `particles`, each state's normalized to unit trace before averaging), the initial state's AO
/// density `reference`, the AO one-electron Hamiltonian `h1` (ordering orbitals of equal occupation), the cumulative
/// weight up to which hole and particle orbitals are taken (`weight`), and the occupations counted fractional (`window`
/// from 0 and from 2). One-shot.
pub fn starting_orbitals(lowdin: &Lowdin, holes: &Matrix<f64>, particles: &Matrix<f64>, reference: &Matrix<f64>, h1: &Matrix<f64>, weight: f64, window: f64) -> StartingOrbitals {
    let n = holes.rows();
    let leading = |density: &Matrix<f64>| -> Matrix<f64> {
        let (values, vectors) = density.eigenvectors();
        let total: f64 = values.iter().map(|v| v.max(0.0)).sum();
        let (mut sum, mut taken) = (0.0, 0);
        while taken < n && (taken == 0 || sum < weight * total) {
            sum += values[n - 1 - taken].max(0.0);
            taken += 1;
        }
        let mut out = Matrix::<f64>::new(n, taken);
        for (k, column) in out.iter_mut().enumerate() {
            column.copy_from_slice(vectors.get_col(n - 1 - k));
        }
        out
    };
    let (hole_set, particle_set) = (leading(holes), leading(particles));
    // The initial state's natural orbitals (Löwdin basis): its density there is S^1/2 D S^1/2.
    let (occupations, natural) = lowdin.of_density(reference).eigenvectors();
    let fractional: Vec<usize> = (0..n).filter(|&k| occupations[k] > window && occupations[k] < 2.0 - window).collect();
    let mut candidates = Matrix::<f64>::new(n, hole_set.cols() + particle_set.cols() + fractional.len());
    {
        let mut columns = candidates.iter_mut();
        for source in hole_set.iter().chain(particle_set.iter()) {
            columns.next().expect("room for every candidate").copy_from_slice(source);
        }
        for &k in &fractional {
            columns.next().expect("room for every candidate").copy_from_slice(natural.get_col(k));
        }
    }
    let active = span(&candidates);
    let n_active = active.cols();
    // The complement: the eigenvectors of 1 - A A^T with eigenvalue 1.
    let mut projector = active.matmul(&active.view_transposed());
    projector.scale_in_place(-1.0);
    for k in 0..n {
        projector[(k, k)] += 1.0;
    }
    let (values, vectors) = projector.eigenvectors();
    let complement_columns: Vec<usize> = (0..n).filter(|&k| values[k] > 0.5).collect();
    let mut complement = Matrix::<f64>::new(n, complement_columns.len());
    for (column, &k) in complement.iter_mut().zip(&complement_columns) {
        column.copy_from_slice(vectors.get_col(k));
    }
    // Each space in the initial state's natural orbitals within it, by descending occupation; a set of equal
    // occupation in the eigenvectors of h1 within it, by ascending energy.
    let density = lowdin.of_density(reference);
    let h = lowdin.inverse_half.matmul(&h1.matmul(&lowdin.inverse_half));
    let natural_within = |basis: &Matrix<f64>| -> (Vec<f64>, Matrix<f64>) {
        let (values, vectors) = basis.view_transposed().matmul(&density.matmul(basis)).eigenvectors();
        let k = values.len();
        let mut natural = Matrix::<f64>::new(basis.rows(), k);
        let mut occupations = Vec::with_capacity(k);
        let descending: Vec<usize> = (0..k).rev().collect();
        let mut start = 0;
        while start < k {
            let mut end = start + 1;
            while end < k && (values[descending[start]] - values[descending[end]]).abs() < EQUAL_OCCUPATION {
                end += 1;
            }
            let mut set = Matrix::<f64>::new(basis.rows(), end - start);
            for (column, &j) in set.iter_mut().zip(&descending[start..end]) {
                basis.matvec_prealloc(vectors.get_col(j), column);
            }
            let (_, rotation) = set.view_transposed().matmul(&h.matmul(&set)).eigenvectors();
            let ordered = set.matmul(&rotation);
            for (target, source) in natural.iter_mut().skip(start).zip(ordered.iter()) {
                target.copy_from_slice(source);
            }
            occupations.extend(descending[start..end].iter().map(|&j| values[j]));
            start = end;
        }
        (occupations, natural)
    };
    let (active_occupations, active) = natural_within(&active);
    let (rest_occupations, rest) = natural_within(&complement);
    let n_inactive = rest_occupations.iter().filter(|&&o| o > 1.0).count();
    let active_electrons = active_occupations.iter().sum::<f64>().round().max(0.0) as usize;
    // Inactive | active | secondary, back in the AO basis.
    let mut lowdin_orbitals = Matrix::<f64>::new(n, n);
    let mut occupations_out = Vec::with_capacity(n);
    let mut types = Vec::with_capacity(n);
    {
        let mut columns = lowdin_orbitals.iter_mut();
        let blocks = [(&rest, 0..n_inactive, 'I', &rest_occupations), (&active, 0..n_active, '2', &active_occupations), (&rest, n_inactive..rest.cols(), 'S', &rest_occupations)];
        for (source, range, kind, occupations) in blocks {
            for k in range {
                columns.next().expect("n orbitals").copy_from_slice(source.get_col(k));
                occupations_out.push(occupations[k]);
                types.push(kind);
            }
        }
    }
    StartingOrbitals {
        orbitals: lowdin.inverse_half.matmul(&lowdin_orbitals),
        occupations: occupations_out,
        types,
        active_electrons,
        holes: hole_set.cols(),
        particles: particle_set.cols(),
        fractional: fractional.len(),
    }
}

/// The hole and particle densities of transition densities `densities` in the Löwdin basis, each transition's
/// normalized to unit trace, averaged (what `starting_orbitals` takes). One-shot.
pub fn averaged_densities(densities: &[&Matrix<f64>], lowdin: &Lowdin) -> (Matrix<f64>, Matrix<f64>) {
    let n = lowdin.half.rows();
    let (mut holes, mut particles) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    let scale = 1.0 / densities.len().max(1) as f64;
    for d in densities {
        let t = lowdin.of_density(d);
        let norm: f64 = t.get_data().iter().map(|x| x * x).sum();
        if norm > 0.0 {
            t.view_transposed().matmul_scaled_prealloc(&t, &mut holes, scale / norm, 1.0);
            t.matmul_scaled_prealloc(&t.view_transposed(), &mut particles, scale / norm, 1.0);
        }
    }
    (holes, particles)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One excitation from orbital 1 to orbital 3 of an orthonormal basis (S = 1): one NTO pair of weight 1, the hole
    /// orbital 1 and the particle orbital 3 (up to sign); two transitions of a degenerate pair (1 to 3, 2 to 4) give
    /// two pairs of weight 1/2.
    #[test]
    fn a_single_excitation_has_one_pair() {
        let n = 5;
        let mut identity = Matrix::<f64>::new(n, n);
        for k in 0..n {
            identity[(k, k)] = 1.0;
        }
        let lowdin = Lowdin::of(&identity);
        let excitation = |from: usize, to: usize| {
            let mut d = Matrix::<f64>::new(n, n);
            d[(to, from)] = std::f64::consts::SQRT_2;
            d
        };
        let one = excitation(0, 2);
        let ntos = natural_transition_orbitals(&[&one], &lowdin, 2);
        assert!((ntos.hole_weights[0] - 1.0).abs() < 1e-12 && ntos.hole_weights[1].abs() < 1e-12, "{:?}", ntos.hole_weights);
        assert_eq!(ntos.hole_weights, ntos.particle_weights);
        assert!((ntos.holes[(0, 0)].abs() - 1.0).abs() < 1e-12 && (ntos.particles[(2, 0)].abs() - 1.0).abs() < 1e-12);
        assert!((ntos.norm - 2.0).abs() < 1e-12);
        let other = excitation(1, 3);
        let pair = natural_transition_orbitals(&[&one, &other], &lowdin, 3);
        assert!((pair.hole_weights[0] - 0.5).abs() < 1e-12 && (pair.hole_weights[1] - 0.5).abs() < 1e-12 && pair.hole_weights[2].abs() < 1e-12, "{:?}", pair.hole_weights);
        // Two holes into one particle (1 -> 3 and 2 -> 3): the particle takes the whole weight.
        let into_one = excitation(1, 2);
        let level = natural_transition_orbitals(&[&one, &into_one], &lowdin, 2);
        assert!((level.hole_weights[0] - 0.5).abs() < 1e-12 && (level.particle_weights[0] - 1.0).abs() < 1e-12, "{:?} {:?}", level.hole_weights, level.particle_weights);
    }

    /// The starting orbitals of the excitation 2 -> 4 from a closed shell of three doubly occupied orbitals (S = 1, n =
    /// 6): orbitals 1 and 3 inactive, 2 and 4 active with 2 electrons, 5 and 6 secondary; orthonormal.
    #[test]
    fn the_starting_orbitals_make_the_excitation_active() {
        let n = 6;
        let mut identity = Matrix::<f64>::new(n, n);
        let mut reference = Matrix::<f64>::new(n, n);
        for k in 0..n {
            identity[(k, k)] = 1.0;
        }
        for k in 0..3 {
            reference[(k, k)] = 2.0;
        }
        let lowdin = Lowdin::of(&identity);
        let mut d = Matrix::<f64>::new(n, n);
        d[(3, 1)] = std::f64::consts::SQRT_2;
        let (holes, particles) = averaged_densities(&[&d], &lowdin);
        let start = starting_orbitals(&lowdin, &holes, &particles, &reference, &identity, 0.95, 0.02);
        assert_eq!(start.types, vec!['I', 'I', '2', '2', 'S', 'S']);
        assert_eq!(start.active_electrons, 2);
        let active = start.orbitals.view_columns(2..4);
        let weight = |orbital: usize| (0..2).map(|k| active.get_col(k)[orbital].powi(2)).sum::<f64>();
        assert!((weight(1) - 1.0).abs() < 1e-12 && (weight(3) - 1.0).abs() < 1e-12, "the active orbitals are 2 and 4");
        let gram = start.orbitals.view_transposed().matmul(&start.orbitals);
        for i in 0..n {
            for j in 0..n {
                assert!((gram[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }
}
