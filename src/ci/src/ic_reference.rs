// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The brute-force internally contracted MRPT2: exact second-order energies of IC-CASPT2 and of PC- and SC-NEVPT2 for
// tiny systems, from explicit perturber vectors E_pq E_rs|0> in the determinant basis of the whole orbital space, with
// no RDM formula anywhere. The oracle the RDM-based code (`rspt2`) is checked against. Test support only (feature
// `test-support`), so it allocates freely and favours plainness over speed.
//
// Orbitals: inactive, active, secondary, in that order. The reference |0> is a CASCI root in these orbitals, embedded
// in the full space. The first-order interacting space is spanned by every E_pq E_rs|0> that leaves an inactive hole
// or a secondary particle. The inactive orbitals are full in |0> and the secondary ones empty, so every such vector has
// one spatial occupation of the inactive and secondary orbitals, its external labels (checked), and vectors with
// different labels are orthogonal. The classes are the (holes, particles) counts: OpenMolcas's A (1,0), B (2,0),
// C (0,1), D (1,1), E (2,1), F (0,2), G (1,2), H (2,2), each with its singlet and triplet couplings together.
//
// - CASPT2 (K. Andersson, P.-Å. Malmqvist, B. O. Roos, A. J. Sadlej, K. Wolinski, J. Phys. Chem. 94, 5483 (1990);
//   K. Andersson, P.-Å. Malmqvist, B. O. Roos, J. Chem. Phys. 96, 1218 (1992)): H0 is F = sum_pq f_pq E_pq projected
//   on that space, f the spin-averaged Fock matrix of |0>'s 1-RDM, E0 = <0|F|0>; (H0 - E0) Psi1 = -P H|0> and
//   E2 = <0|H|Psi1>. Also per class with the couplings between classes dropped (E2[DIAGONAL]), and the reference
//   weight 1 / (1 + <Psi1|Psi1>). No level shift, no IPEA shift. MS-CASPT2 (`ms_caspt2`): each state's Psi1 in its
//   own Fock operator, the couplings <I|H|Psi1_J> and the effective Hamiltonian.
// - NEVPT2 (C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, J.-P. Malrieu, J. Chem. Phys. 114, 10252 (2001);
//   C. Angeli, R. Cimiraglia, J.-P. Malrieu, J. Chem. Phys. 117, 9138 (2002)): Dyall's H_D = sum_i f_ii E_ii +
//   sum_a f_aa E_aa + the active Hamiltonian with the inactive Fock operator as its one-body part, in the orbitals as
//   given (NEVPT2 proper wants pseudocanonical inactive and secondary orbitals; only the diagonal of f is used).
//   PC: per set of external labels, (H_D - E0) solved in the span of that set's vectors. SC: per set the one function
//   P H|0>, with norm N and energy E = <P H 0|H_D|P H 0> / N, contributing N / (E0 - E).

use std::collections::BTreeMap;
use std::ops::Range;

use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DView};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView};
use aedelsten::arrays::vector_math;

use crate::reference::Fci;
use crate::{CiSpace, GasSpace};

/// An excitation class by its external structure: inactive holes and secondary particles (spatial occupations
/// counted, so an inactive orbital emptied twice is two holes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Class {
    /// Inactive holes.
    pub holes: usize,
    /// Secondary particles.
    pub particles: usize,
}

/// How many orbitals each space has; the orbitals are inactive, active, secondary in that order.
#[derive(Debug, Clone, Copy)]
pub struct Orbitals {
    /// Inactive orbitals.
    pub inactive: usize,
    /// Active orbitals.
    pub active: usize,
    /// Secondary orbitals.
    pub secondary: usize,
}

/// What the oracle is asked: the Hamiltonian over all orbitals, the spaces, the CAS over the active orbitals and
/// which root of its spin (0 the lowest).
pub struct Problem<'a> {
    /// The core energy.
    pub core: f64,
    /// The one-electron integrals over all orbitals.
    pub h: &'a Matrix<f64>,
    /// The ERIs over all orbitals.
    pub eri: &'a Array4D<f64>,
    /// The spaces.
    pub orbitals: Orbitals,
    /// The CAS over the active orbitals.
    pub space: &'a CiSpace,
    /// Which root of its spin (0 the lowest).
    pub root: usize,
}

/// The second-order energies, per class in class order (every class that has perturbers, zero or not).
#[derive(Debug, Clone)]
pub struct IcEnergies {
    /// The CASCI energy of the root.
    pub reference_energy: f64,
    /// CASPT2's E2 with every coupling.
    pub caspt2: f64,
    /// CASPT2's reference weight `1 / (1 + <Psi1|Psi1>)`.
    pub reference_weight: f64,
    /// CASPT2 with the couplings between classes dropped; the sum is E2[DIAGONAL].
    pub caspt2_diagonal: Vec<(Class, f64)>,
    /// PC-NEVPT2.
    pub pc_nevpt2: Vec<(Class, f64)>,
    /// SC-NEVPT2.
    pub sc_nevpt2: Vec<(Class, f64)>,
}

impl IcEnergies {
    /// The sum of a by-class list.
    pub fn total(by_class: &[(Class, f64)]) -> f64 {
        by_class.iter().map(|(_, e)| e).sum()
    }
}

fn view(a: &Array4D<f64>) -> Array4DView<'_, f64> {
    Array4DView::new(a.dim0(), a.dim1(), a.dim2(), a.dim3(), a.get_data())
}

/// `f_pq = h_pq + sum_rs d_rs ((pq|rs) - 1/2 (ps|rq))`: the spin-averaged Fock matrix of the 1-RDM `d`.
fn fock(h: &Matrix<f64>, eri: &Array4D<f64>, d: &Matrix<f64>) -> Matrix<f64> {
    let n = h.rows();
    let mut f = h.clone();
    for s in 0..n {
        for r in 0..n {
            for q in 0..n {
                for p in 0..n {
                    f[(p, q)] += d[(r, s)] * (eri[(p, q, r, s)] - 0.5 * eri[(p, s, r, q)]);
                }
            }
        }
    }
    f
}

/// The class and the spatial occupations of the inactive and secondary orbitals that every determinant of `y` shares
/// (asserted); `None` if `y` vanishes.
fn external_labels(full: &Fci, y: &[f64], o: Orbitals) -> Option<(Class, Vec<u8>)> {
    let n = o.inactive + o.active + o.secondary;
    let largest = y.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if largest < 1e-12 {
        return None;
    }
    let mut labels: Option<Vec<u8>> = None;
    for (&det, &x) in full.determinants().iter().zip(y) {
        if x.abs() <= 1e-12 * largest {
            continue;
        }
        let occupation: Vec<u8> = (0..o.inactive).chain(o.inactive + o.active..n).map(|p| (((det >> p) & 1) + ((det >> (n + p)) & 1)) as u8).collect();
        match &labels {
            None => labels = Some(occupation),
            Some(l) => assert_eq!(l, &occupation, "a perturber with mixed external occupations"),
        }
    }
    let occupation = labels?;
    let holes = occupation[..o.inactive].iter().map(|&x| 2 - x as usize).sum();
    let particles = occupation[o.inactive..].iter().map(|&x| x as usize).sum();
    Some((Class { holes, particles }, occupation))
}

/// `(e, x)` with `x = -A^-1 v` and `e = v . x`, for symmetric (nonsingular) A.
fn solve(a: &Matrix<f64>, v: &[f64]) -> (f64, Vec<f64>) {
    let (values, vectors) = a.eigenvectors();
    let w = vectors.view_transposed().matvec(v);
    let y: Vec<f64> = w.iter().zip(values.iter()).map(|(w, l)| -w / l).collect();
    let x = vectors.matvec(&y).to_vec();
    (vector_math::dot(v, &x), x)
}

/// Adds `e` to `class` in a by-class list kept in class order.
fn add(by_class: &mut BTreeMap<Class, f64>, class: Class, e: f64) {
    *by_class.entry(class).or_insert(0.0) += e;
}

/// The CASCI roots `roots` of the problem's spin (0 the lowest of it), embedded in the full space: the full space,
/// and each root's energy and vector.
fn embedded_roots(problem: &Problem<'_>, roots: &[usize]) -> (Fci, Vec<(f64, Vec<f64>)>) {
    let o = problem.orbitals;
    let (ni, na) = (o.inactive, o.active);
    let n = ni + na + o.secondary;
    let space = problem.space;
    assert!(space.spaces.len() == 1 && space.n_orbitals() == na, "a CAS over the {na} active orbitals");
    assert_eq!(problem.h.rows(), n, "a Hamiltonian over all {n} orbitals");
    let (n_alpha, n_beta) = (ni + space.n_alpha, ni + space.n_beta);
    let electrons = n_alpha + n_beta;
    let eri = view(problem.eri);
    let gas = |orbitals: usize, min_electrons: usize, max_electrons: usize| GasSpace { cumulative_orbitals: orbitals, min_electrons, max_electrons };
    let cas = Fci::new(n, n_alpha, n_beta, &[gas(ni, 2 * ni, 2 * ni), gas(ni + na, electrons, electrons), gas(n, electrons, electrons)]);
    let (values, vectors) = cas.hamiltonian(problem.core, problem.h, &eri).eigenvectors();
    let s = space.two_s() as f64 / 2.0;
    let of_spin: Vec<usize> = (0..values.len()).filter(|&k| (cas.s2(vectors.get_col(k)) - s * (s + 1.0)).abs() < 1e-6).collect();
    let full = Fci::new(n, n_alpha, n_beta, &[gas(n, electrons, electrons)]);
    let embedded = roots
        .iter()
        .map(|&root| {
            let k = *of_spin.get(root).expect("no such root of this spin");
            let mut c0 = vec![0.0; full.len()];
            for (&det, &x) in cas.determinants().iter().zip(vectors.get_col(k)) {
                c0[full.position(det).expect("a CAS determinant in the full space")] = x;
            }
            (values[k], c0)
        })
        .collect();
    (full, embedded)
}

/// The first-order space of `c0`: an orthonormal basis `q` (full space x m) of the span of every E_pq E_rs c0 with
/// external labels, one block of columns per external occupation (`sets`), class by class (`classes`).
struct IcBasis {
    q: Matrix<f64>,
    sets: Vec<(Class, Range<usize>)>,
    classes: Vec<(Class, Range<usize>)>,
}

fn ic_basis(full: &Fci, c0: &[f64], o: Orbitals) -> IcBasis {
    let n = o.inactive + o.active + o.secondary;
    let d = full.len();
    // Every E_pq E_rs|0> with external labels, grouped by them (class first, so a class is contiguous).
    let mut groups: BTreeMap<(Class, Vec<u8>), Vec<f64>> = BTreeMap::new();
    let internal = Class { holes: 0, particles: 0 };
    for s in 0..n {
        for r in 0..n {
            let x = full.excite(r, s, c0);
            if x.iter().all(|&v| v == 0.0) {
                continue;
            }
            for q in 0..n {
                for p in 0..n {
                    let y = full.excite(p, q, &x);
                    match external_labels(full, &y, o) {
                        Some(key) if key.0 != internal => groups.entry(key).or_default().extend(y),
                        _ => {}
                    }
                }
            }
        }
    }

    // An orthonormal basis of each group's span (the null space dropped), side by side in q.
    let mut columns: Vec<f64> = Vec::new();
    let mut sets: Vec<(Class, Range<usize>)> = Vec::new();
    for ((class, _), data) in &groups {
        let phi = MatrixView::new(d, data.len() / d, data);
        let (lambda, u) = phi.view_transposed().matmul(&phi).eigenvectors();
        let largest = lambda.last().copied().unwrap_or(0.0);
        let start = columns.len() / d;
        for (k, &l) in lambda.iter().enumerate() {
            if l > 1e-10 * largest {
                columns.extend(phi.matvec(u.get_col(k)).iter().map(|x| x / l.sqrt()));
            }
        }
        sets.push((*class, start..columns.len() / d));
    }
    let m = columns.len() / d;
    let q = Matrix::<f64>::new_from_vec(d, m, columns.into_boxed_slice());
    let mut classes: Vec<(Class, Range<usize>)> = Vec::new();
    for (class, range) in &sets {
        match classes.last_mut() {
            Some((c, r)) if c == class => r.end = range.end,
            _ => classes.push((*class, range.clone())),
        }
    }
    IcBasis { q, sets, classes }
}

/// Dyall's H_D over the full space for the state whose Fock matrix is `f`: f's diagonal on the inactive and secondary
/// orbitals, the active Hamiltonian with the inactive Fock operator as its one-body part (module comment).
fn dyall_operator(full: &Fci, problem: &Problem<'_>, f: &Matrix<f64>) -> Matrix<f64> {
    let o = problem.orbitals;
    let (ni, na) = (o.inactive, o.active);
    let n = ni + na + o.secondary;
    let mut inactive_density = Matrix::<f64>::new(n, n);
    for i in 0..ni {
        inactive_density[(i, i)] = 2.0;
    }
    let inactive_fock = fock(problem.h, problem.eri, &inactive_density);
    let (mut h_dyall, mut eri_dyall) = (Matrix::<f64>::new(n, n), Array4D::<f64>::new(n, n, n, n));
    for p in (0..ni).chain(ni + na..n) {
        h_dyall[(p, p)] = f[(p, p)];
    }
    let active = ni..ni + na;
    for w in active.clone() {
        for v in active.clone() {
            h_dyall[(v, w)] = inactive_fock[(v, w)];
            for u in active.clone() {
                for t in active.clone() {
                    eri_dyall[(t, u, v, w)] = problem.eri[(t, u, v, w)];
                }
            }
        }
    }
    full.hamiltonian(0.0, &h_dyall, &view(&eri_dyall))
}

/// The oracle: see the module comment.
pub fn ic_energies(problem: &Problem<'_>) -> IcEnergies {
    let o = problem.orbitals;
    let (ni, na) = (o.inactive, o.active);
    let n = ni + na + o.secondary;
    let eri = view(problem.eri);
    let (full, mut roots) = embedded_roots(problem, &[problem.root]);
    let (reference_energy, c0) = roots.remove(0);

    // The operators, as dense matrices over the full space.
    let f = fock(problem.h, problem.eri, &full.rdm1(&c0, &c0));
    let hamiltonian = full.hamiltonian(problem.core, problem.h, &eri);
    let fock_operator = full.hamiltonian(0.0, &f, &view(&Array4D::<f64>::new(n, n, n, n)));
    let dyall = dyall_operator(&full, problem, &f);

    let IcBasis { q, sets, classes } = ic_basis(&full, &c0, o);
    let m = q.cols();

    // <q_k| op - e0 |q_l> over the columns `range`.
    let shifted = |op: &Matrix<f64>, range: Range<usize>, e0: f64| {
        let qk = q.view_columns(range);
        let mut a = qk.view_transposed().matmul(&op.matmul(&qk));
        for i in 0..a.rows() {
            a[(i, i)] -= e0;
        }
        a
    };
    let expectation = |op: &Matrix<f64>| vector_math::dot(&c0, &op.matvec(&c0));
    let v = q.view_transposed().matvec(&hamiltonian.matvec(&c0));

    let e0 = expectation(&fock_operator);
    let (caspt2, x) = solve(&shifted(&fock_operator, 0..m, e0), &v);
    let mut diagonal = BTreeMap::new();
    for (class, range) in &classes {
        add(&mut diagonal, *class, solve(&shifted(&fock_operator, range.clone(), e0), &v[range.clone()]).0);
    }

    let e0_dyall = expectation(&dyall);
    let (mut pc, mut sc) = (BTreeMap::new(), BTreeMap::new());
    for (class, range) in &sets {
        let a = shifted(&dyall, range.clone(), e0_dyall);
        let vk = &v[range.clone()];
        add(&mut pc, *class, solve(&a, vk).0);
        // N / (E0 - E) with E - E0 = v.A v / N.
        let norm = vector_math::dot(vk, vk);
        let e = if norm > 1e-14 { -norm * norm / vector_math::dot(vk, &a.matvec(vk)) } else { 0.0 };
        add(&mut sc, *class, e);
    }

    IcEnergies {
        reference_energy,
        caspt2,
        reference_weight: 1.0 / (1.0 + vector_math::dot(&x, &x)),
        caspt2_diagonal: diagonal.into_iter().collect(),
        pc_nevpt2: pc.into_iter().collect(),
        sc_nevpt2: sc.into_iter().collect(),
    }
}

/// MS-CASPT2 (J. Finley, P.-Å. Malmqvist, B. O. Roos, L. Serrano-Andrés, Chem. Phys. Lett. 288, 299 (1998)) over
/// the CASCI roots `roots` of the problem's spin (`problem.root` is not used): each state J's SS-CASPT2 with its own
/// Fock operator (of J's 1-RDM, as `ic_energies`), Psi1_J as an explicit vector; `coupling[(I, J)] = <I|H|Psi1_J>`
/// (its diagonal J's E2), and the effective Hamiltonian `H_IJ = E_I delta_IJ + (<I|H|Psi1_J> + <J|H|Psi1_I>) / 2`.
#[derive(Debug, Clone)]
pub struct MsCaspt2 {
    /// The CASCI energies of the roots.
    pub reference_energies: Vec<f64>,
    /// `<I|H|Psi1_J>`.
    pub coupling: Matrix<f64>,
    /// The effective Hamiltonian.
    pub heff: Matrix<f64>,
}

/// MS-CASPT2 over the CASCI roots `roots` (`MsCaspt2`).
pub fn ms_caspt2(problem: &Problem<'_>, roots: &[usize]) -> MsCaspt2 {
    let o = problem.orbitals;
    let n = o.inactive + o.active + o.secondary;
    let eri = view(problem.eri);
    let (full, states) = embedded_roots(problem, roots);
    let hamiltonian = full.hamiltonian(problem.core, problem.h, &eri);
    let no_eri = Array4D::<f64>::new(n, n, n, n);
    // Psi1_J per state, then <I|H|Psi1_J> for every I.
    let k = states.len();
    let mut coupling = Matrix::<f64>::new(k, k);
    for ((_, cj), column) in states.iter().zip(coupling.iter_mut()) {
        let fock_operator = full.hamiltonian(0.0, &fock(problem.h, problem.eri, &full.rdm1(cj, cj)), &view(&no_eri));
        let IcBasis { q, .. } = ic_basis(&full, cj, o);
        let e0 = vector_math::dot(cj, &fock_operator.matvec(cj));
        let mut a = q.view_transposed().matmul(&fock_operator.matmul(&q));
        for p in 0..a.rows() {
            a[(p, p)] -= e0;
        }
        let v = q.view_transposed().matvec(&hamiltonian.matvec(cj));
        let (_, x) = solve(&a, &v);
        let h_psi1 = hamiltonian.matvec(&q.matvec(&x));
        for (value, (_, ci)) in column.iter_mut().zip(&states) {
            *value = vector_math::dot(ci, &h_psi1);
        }
    }
    let mut heff = coupling.transpose();
    heff.add_in_place(&coupling);
    heff.scale_in_place(0.5);
    for (i, (energy, _)) in states.iter().enumerate() {
        heff[(i, i)] += energy;
    }
    MsCaspt2 { reference_energies: states.iter().map(|(e, _)| *e).collect(), coupling, heff }
}

/// The integrals in the orbitals that make `f` diagonal within the inactive and within the secondary orbitals (the
/// active ones kept): a state's canonical orbitals there. The CI vectors keep their coefficients (the inactive orbitals
/// are full, the secondary ones empty).
fn canonical_integrals(problem: &Problem<'_>, f: &Matrix<f64>) -> (Matrix<f64>, Array4D<f64>) {
    let o = problem.orbitals;
    let n = o.inactive + o.active + o.secondary;
    let mut u = Matrix::<f64>::new(n, n);
    for t in o.inactive..o.inactive + o.active {
        u[(t, t)] = 1.0;
    }
    for block in [0..o.inactive, o.inactive + o.active..n] {
        let m = block.len();
        let mut f_block = Matrix::<f64>::new(m, m);
        for (target, source) in f_block.iter_mut().zip(f.view_columns(block.clone()).iter()) {
            target.copy_from_slice(&source[block.clone()]);
        }
        let (_, vectors) = f_block.eigenvectors();
        for (target, source) in u.view_columns_mut(block.clone()).iter_mut().zip(vectors.iter()) {
            target[block.clone()].copy_from_slice(source);
        }
    }
    let h = u.view_transposed().matmul(&problem.h.matmul(&u));
    let mut data = problem.eri.get_data().to_vec();
    for _ in 0..4 {
        let transformed = u.view_transposed().matmul(&MatrixView::new(n, n * n * n, &data));
        data = transformed.transpose().into_data().to_vec();
    }
    (h, Array4D::new_from_vec(n, n, n, n, data.into_boxed_slice()))
}

/// QD-PC-NEVPT2 (C. Angeli, S. Borini, M. Cestari, R. Cimiraglia, J. Chem. Phys. 121, 4043 (2004)) over the CASCI
/// roots `roots` of the problem's spin (`problem.root` is not used): each state J's PC-NEVPT2 first-order function with
/// its own Dyall H_D in its own canonical inactive and secondary orbitals (`canonical_integrals`; the diagonal of J's
/// Fock matrix there, as NEVPT2 proper), solved per set of external labels, as an explicit vector; the couplings
/// `<I|H|Psi1_J>` (in J's orbitals, the vectors unchanged) and `H_IJ = E_I delta_IJ + (<I|H|Psi1_J> + <J|H|Psi1_I>) /
/// 2`, as `ms_caspt2`.
pub fn qd_pc_nevpt2(problem: &Problem<'_>, roots: &[usize]) -> MsCaspt2 {
    let (full, states) = embedded_roots(problem, roots);
    let mut coupling = Matrix::<f64>::new(states.len(), states.len());
    for ((_, cj), column) in states.iter().zip(coupling.iter_mut()) {
        let (h, eri) = canonical_integrals(problem, &fock(problem.h, problem.eri, &full.rdm1(cj, cj)));
        let problem = Problem { h: &h, eri: &eri, ..*problem };
        let hamiltonian = full.hamiltonian(problem.core, problem.h, &view(problem.eri));
        let dyall = dyall_operator(&full, &problem, &fock(problem.h, problem.eri, &full.rdm1(cj, cj)));
        let e0 = vector_math::dot(cj, &dyall.matvec(cj));
        let IcBasis { q, sets, .. } = ic_basis(&full, cj, problem.orbitals);
        let h_cj = hamiltonian.matvec(cj);
        let mut psi1 = vec![0.0; full.len()];
        for (_, range) in &sets {
            let qk = q.view_columns(range.clone());
            let mut a = qk.view_transposed().matmul(&dyall.matmul(&qk));
            for p in 0..a.rows() {
                a[(p, p)] -= e0;
            }
            let (_, x) = solve(&a, &qk.view_transposed().matvec(&h_cj));
            vector_math::add_in_place(&mut psi1, &qk.matvec(&x));
        }
        let h_psi1 = hamiltonian.matvec(&psi1);
        for (value, (_, ci)) in column.iter_mut().zip(&states) {
            *value = vector_math::dot(ci, &h_psi1);
        }
    }
    let mut heff = coupling.transpose();
    heff.add_in_place(&coupling);
    heff.scale_in_place(0.5);
    for (i, (energy, _)) in states.iter().enumerate() {
        heff[(i, i)] += energy;
    }
    MsCaspt2 { reference_energies: states.iter().map(|(e, _)| *e).collect(), coupling, heff }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{random_hamiltonian, Lcg};

    /// A random orthogonal matrix acting within each of the `blocks` ranges (identity elsewhere): the eigenvectors of
    /// a random symmetric matrix per block.
    fn block_rotation(n: usize, blocks: &[Range<usize>], seed: u64) -> Matrix<f64> {
        let mut rng = Lcg(seed);
        let mut u = Matrix::<f64>::new(n, n);
        for p in 0..n {
            u[(p, p)] = 1.0;
        }
        for block in blocks {
            let m = block.len();
            let mut a = Matrix::<f64>::new(m, m);
            for i in 0..m {
                for j in 0..=i {
                    let x = rng.next();
                    a[(i, j)] = x;
                    a[(j, i)] = x;
                }
            }
            let (_, vectors) = a.eigenvectors();
            for j in 0..m {
                for i in 0..m {
                    u[(block.start + i, block.start + j)] = vectors[(i, j)];
                }
            }
        }
        u
    }

    /// The integrals in the orbitals `C' = C U`: `h' = U^T h U`, and each ERI index transformed in turn (the first
    /// index transformed, then moved last, four times).
    fn rotate(h: &Matrix<f64>, eri: &Array4D<f64>, u: &Matrix<f64>) -> (Matrix<f64>, Array4D<f64>) {
        let n = h.rows();
        let h_rotated = u.view_transposed().matmul(&h.matmul(u));
        let mut data = eri.get_data().to_vec();
        for _ in 0..4 {
            let transformed = u.view_transposed().matmul(&MatrixView::new(n, n * n * n, &data));
            data = transformed.transpose().into_data().to_vec();
        }
        (h_rotated, Array4D::new_from_vec(n, n, n, n, data.into_boxed_slice()))
    }

    /// Random ERIs with h chosen so that the inactive Fock operator is about `energies` on the diagonal (well-separated
    /// spaces, no intruders), plus a little symmetric noise so that f is not diagonal.
    fn separated_hamiltonian(o: Orbitals, energies: &[f64], seed: u64) -> (f64, Matrix<f64>, Array4D<f64>) {
        let n = o.inactive + o.active + o.secondary;
        let (core, _, eri) = random_hamiltonian(n, seed);
        let mut rng = Lcg(seed + 7);
        let mut h = Matrix::<f64>::new(n, n);
        for q in 0..n {
            for p in 0..=q {
                let g: f64 = (0..o.inactive).map(|i| 2.0 * eri[(p, q, i, i)] - eri[(p, i, i, q)]).sum();
                let x = if p == q { energies[p] } else { 0.05 * rng.next() } - g;
                h[(p, q)] = x;
                h[(q, p)] = x;
            }
        }
        (core, h, eri)
    }

    fn assert_close(label: &str, a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() < tol, "{label}: {a} vs {b} (difference {:e})", (a - b).abs());
    }

    /// With no active orbitals and canonical Hartree-Fock orbitals (h chosen so that f is diagonal), CASPT2, its
    /// diagonal form, PC- and SC-NEVPT2 are all MP2: sum_ijab (ai|bj) (2 (ai|bj) - (aj|bi)) / (e_i + e_j - e_a - e_b).
    #[test]
    fn an_empty_active_space_gives_mp2_in_every_method() {
        let (ni, ns) = (2, 3);
        let n = ni + ns;
        let (core, _, eri) = random_hamiltonian(n, 21);
        let energies = [-1.1, -0.8, 0.3, 0.5, 0.9];
        let mut h = Matrix::<f64>::new(n, n);
        for q in 0..n {
            for p in 0..n {
                let g: f64 = (0..ni).map(|i| 2.0 * eri[(p, q, i, i)] - eri[(p, i, i, q)]).sum();
                h[(p, q)] = if p == q { energies[p] } else { 0.0 } - g;
            }
        }
        let mut mp2 = 0.0;
        for j in 0..ni {
            for i in 0..ni {
                for b in ni..n {
                    for a in ni..n {
                        let (k, x) = (eri[(a, i, b, j)], eri[(a, j, b, i)]);
                        mp2 += k * (2.0 * k - x) / (energies[i] + energies[j] - energies[a] - energies[b]);
                    }
                }
            }
        }
        let space = CiSpace::cas(0, 0, 1).unwrap();
        let problem = Problem { core, h: &h, eri: &eri, orbitals: Orbitals { inactive: ni, active: 0, secondary: ns }, space: &space, root: 0 };
        let e = ic_energies(&problem);
        assert!(mp2 < -1e-3, "a test that means something: MP2 {mp2}");
        assert_close("CASPT2", e.caspt2, mp2, 1e-10);
        assert_close("CASPT2 diagonal", IcEnergies::total(&e.caspt2_diagonal), mp2, 1e-10);
        assert_close("PC-NEVPT2", IcEnergies::total(&e.pc_nevpt2), mp2, 1e-10);
        assert_close("SC-NEVPT2", IcEnergies::total(&e.sc_nevpt2), mp2, 1e-10);
    }

    /// CASPT2 and E2[DIAGONAL] do not depend on rotations within the inactive, active and secondary orbitals (H0 is
    /// the whole Fock operator, the classes are unchanged); NEVPT2 does not depend on rotations of the active
    /// orbitals (it uses the diagonal of f outside them). Every class shows up, for a singlet and a doublet.
    #[test]
    fn the_energies_do_not_depend_on_rotations_within_the_spaces() {
        for (o, space, energies, seed) in [
            (Orbitals { inactive: 2, active: 2, secondary: 2 }, CiSpace::cas(2, 2, 1).unwrap(), vec![-2.0, -1.7, -0.2, 0.1, 1.6, 2.1], 31),
            (Orbitals { inactive: 1, active: 3, secondary: 2 }, CiSpace::cas(3, 3, 2).unwrap(), vec![-1.9, -0.3, 0.0, 0.2, 1.7, 2.2], 32),
        ] {
            let n = o.inactive + o.active + o.secondary;
            let (core, h, eri) = separated_hamiltonian(o, &energies, seed);
            let problem = Problem { core, h: &h, eri: &eri, orbitals: o, space: &space, root: 0 };
            let e = ic_energies(&problem);
            let label = format!("{o:?}");
            assert_eq!(e.caspt2_diagonal.len(), 8, "{label}: every class");
            assert!(e.caspt2 < 0.0 && e.reference_weight > 0.5 && e.reference_weight < 1.0, "{label}: {e:?}");
            // Without intruders (H_D - E0 positive definite on each set), PC is the minimum over its span of what SC
            // evaluates for one function in it.
            for ((c, pc), (_, sc)) in e.pc_nevpt2.iter().zip(&e.sc_nevpt2) {
                assert!(*pc <= sc + 1e-12, "{label}: PC above SC in {c:?}: {pc} > {sc}");
            }

            let (inactive, active, secondary) = (0..o.inactive, o.inactive..o.inactive + o.active, o.inactive + o.active..n);
            let all = block_rotation(n, &[inactive, active.clone(), secondary], seed + 1);
            let (h_all, eri_all) = rotate(&h, &eri, &all);
            let e_all = ic_energies(&Problem { h: &h_all, eri: &eri_all, ..problem });
            assert_close(&format!("{label}: CASPT2"), e_all.caspt2, e.caspt2, 1e-9);
            assert_close(&format!("{label}: reference energy"), e_all.reference_energy, e.reference_energy, 1e-9);
            assert_close(&format!("{label}: reference weight"), e_all.reference_weight, e.reference_weight, 1e-9);
            for ((c, a), (_, b)) in e_all.caspt2_diagonal.iter().zip(&e.caspt2_diagonal) {
                assert_close(&format!("{label}: CASPT2 diagonal {c:?}"), *a, *b, 1e-9);
            }

            let only_active = block_rotation(n, &[active], seed + 2);
            let (h_act, eri_act) = rotate(&h, &eri, &only_active);
            let e_act = ic_energies(&Problem { h: &h_act, eri: &eri_act, ..problem });
            for ((c, a), (_, b)) in e_act.pc_nevpt2.iter().zip(&e.pc_nevpt2).chain(e_act.sc_nevpt2.iter().zip(&e.sc_nevpt2)) {
                assert_close(&format!("{label}: NEVPT2 {c:?}"), *a, *b, 1e-9);
            }
        }
    }

    /// MS-CASPT2: the diagonal of H_eff is each state's SS-CASPT2 (`ic_energies`), the couplings <I|H|Psi1_J> are
    /// not zero and not symmetric (so the average matters), and H_eff's eigenvalues do not depend on rotations within
    /// the spaces (each state's H0 is its whole Fock operator). A singlet with two roots, a doublet with three.
    #[test]
    fn ms_caspt2_has_the_single_state_energies_on_its_diagonal_and_is_invariant() {
        for (o, space, roots, energies, seed) in [
            (Orbitals { inactive: 2, active: 2, secondary: 2 }, CiSpace::cas(2, 2, 1).unwrap(), vec![0, 1], vec![-2.0, -1.7, -0.2, 0.1, 1.6, 2.1], 41),
            (Orbitals { inactive: 1, active: 3, secondary: 2 }, CiSpace::cas(3, 3, 2).unwrap(), vec![0, 1, 2], vec![-1.9, -0.3, 0.0, 0.2, 1.7, 2.2], 42),
        ] {
            let n = o.inactive + o.active + o.secondary;
            let label = format!("{o:?}, roots {roots:?}");
            let (core, h, eri) = separated_hamiltonian(o, &energies, seed);
            let problem = Problem { core, h: &h, eri: &eri, orbitals: o, space: &space, root: 0 };
            let ms = ms_caspt2(&problem, &roots);
            for (k, &root) in roots.iter().enumerate() {
                let ss = ic_energies(&Problem { root, ..problem });
                assert_close(&format!("{label}: H_eff diagonal {k}"), ms.heff[(k, k)], ss.reference_energy + ss.caspt2, 1e-10);
            }
            let (mut largest, mut asymmetry): (f64, f64) = (0.0, 0.0);
            for j in 0..roots.len() {
                for i in 0..j {
                    largest = largest.max(ms.coupling[(i, j)].abs());
                    asymmetry = asymmetry.max((ms.coupling[(i, j)] - ms.coupling[(j, i)]).abs());
                }
            }
            assert!(largest > 1e-4 && asymmetry > 1e-6, "{label}: couplings {:?}", ms.coupling);

            let (inactive, active, secondary) = (0..o.inactive, o.inactive..o.inactive + o.active, o.inactive + o.active..n);
            let (h_all, eri_all) = rotate(&h, &eri, &block_rotation(n, &[inactive, active, secondary], seed + 1));
            let rotated = ms_caspt2(&Problem { h: &h_all, eri: &eri_all, ..problem }, &roots);
            let (values, _) = ms.heff.eigenvectors();
            let (values_rotated, _) = rotated.heff.eigenvectors();
            for (k, (a, b)) in values.iter().zip(values_rotated.iter()).enumerate() {
                assert_close(&format!("{label}: MS-CASPT2 energy {k}"), *a, *b, 1e-9);
            }
        }
    }

    /// QD-PC-NEVPT2: the diagonal of H_eff is each state's PC-NEVPT2 (`ic_energies` in that state's canonical inactive
    /// and secondary orbitals), and the couplings are nonzero and not symmetric. A singlet with two roots, a doublet
    /// with three.
    #[test]
    fn qd_pc_nevpt2_has_the_single_state_energies_on_its_diagonal() {
        for (o, space, roots, energies, seed) in [
            (Orbitals { inactive: 2, active: 2, secondary: 2 }, CiSpace::cas(2, 2, 1).unwrap(), vec![0, 1], vec![-2.0, -1.7, -0.2, 0.1, 1.6, 2.1], 51),
            (Orbitals { inactive: 1, active: 3, secondary: 2 }, CiSpace::cas(3, 3, 2).unwrap(), vec![0, 1, 2], vec![-1.9, -0.3, 0.0, 0.2, 1.7, 2.2], 52),
        ] {
            let label = format!("{o:?}, roots {roots:?}");
            let (core, h, eri) = separated_hamiltonian(o, &energies, seed);
            let problem = Problem { core, h: &h, eri: &eri, orbitals: o, space: &space, root: 0 };
            let qd = qd_pc_nevpt2(&problem, &roots);
            // Each root's PC-NEVPT2 in its own canonical inactive and secondary orbitals.
            let (full, embedded) = embedded_roots(&problem, &roots);
            for (k, (&root, (_, c))) in roots.iter().zip(&embedded).enumerate() {
                let (h_c, eri_c) = canonical_integrals(&problem, &fock(&h, &eri, &full.rdm1(c, c)));
                let ss = ic_energies(&Problem { root, h: &h_c, eri: &eri_c, ..problem });
                assert_close(&format!("{label}: H_eff diagonal {k}"), qd.heff[(k, k)], ss.reference_energy + IcEnergies::total(&ss.pc_nevpt2), 1e-10);
            }
            let (mut largest, mut asymmetry): (f64, f64) = (0.0, 0.0);
            for j in 0..roots.len() {
                for i in 0..j {
                    largest = largest.max(qd.coupling[(i, j)].abs());
                    asymmetry = asymmetry.max((qd.coupling[(i, j)] - qd.coupling[(j, i)]).abs());
                }
            }
            assert!(largest > 1e-4 && asymmetry > 1e-6, "{label}: couplings {:?}", qd.coupling);
        }
    }
}

