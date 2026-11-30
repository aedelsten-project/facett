// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Natural orbitals within orbital spaces: each space's orbitals rotated among themselves to diagonalize that space's
// block of a one-particle density, or kept as they are; no space mixes with another. For a density with no blocks
// between the spaces (MP2's unrelaxed one: occupied and secondary) these are its natural orbitals. For one whose
// blocks between spaces are left out (a perturbed multireference density, the active orbitals kept) they are natural
// orbitals within each space only, not of the whole density.
//
// Within a degenerate set of occupations (frozen orbitals at 2, a degenerate irrep's partners) a diagonalization
// mixes the orbitals arbitrarily, across irreps too; there they are made pseudo-canonical in the Fock matrix, which
// also gives every natural orbital an energy (its Fock diagonal). With a point group the result is labelled (`label`).
// Also the natural orbitals of a density in the AO basis (`of_ao_density`), for UMP2's total density, whose spin
// orbitals are in two bases.
//
// One-shot; everything here allocates.

use std::ops::Range;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};
use aedelsten::AedelstenContext;

/// One orbital space of a set: its orbitals and what becomes of them.
pub struct Space<'a> {
    /// The orbitals of the space: columns of the set, in the order of `density`'s rows.
    pub columns: Vec<usize>,
    /// The density block over them, to diagonalize; `None`: the orbitals kept, each with `occupation`.
    pub density: Option<&'a Matrix<f64>>,
    /// The kept orbitals' occupation; for a diagonalized space its nominal one (2 or 0, 1 or 0 per spin), which the
    /// report measures the natural occupations from.
    pub occupation: f64,
    /// The type index its orbitals get.
    pub type_index: char,
    /// For the report: what the space is ("occupied", "secondary").
    pub name: &'static str,
}

/// Natural orbitals over the spaces of a set, the spaces in the order given, each most occupied first (kept ones in
/// the set's order).
#[derive(Debug, Clone)]
pub struct NaturalOrbitals {
    /// AO x MO.
    pub orbitals: Matrix<f64>,
    /// The natural occupations.
    pub occupations: Vec<f64>,
    /// The Fock matrix's diagonal in them.
    pub energies: Vec<f64>,
    /// The type indices.
    pub type_indices: Vec<char>,
    /// Each diagonalized space's columns in the result, its nominal occupation (`None`: none, the natural orbitals of
    /// a whole density) and name.
    pub rotated: Vec<(Range<usize>, Option<f64>, &'static str)>,
    /// With a point group, the irrep of each (`orbitals::PointGroup::label_id`).
    pub labels: Option<Vec<i32>>,
}

/// The block of `m` over `rows` x `cols`.
fn block(m: &Matrix<f64>, rows: &[usize], cols: &[usize]) -> Matrix<f64> {
    let mut b = Matrix::<f64>::new(rows.len(), cols.len());
    for (column, &q) in b.iter_mut().zip(cols) {
        for (value, &p) in column.iter_mut().zip(rows) {
            *value = m[(p, q)];
        }
    }
    b
}

/// The eigenvectors of the symmetric `density`, most occupied first, made pseudo-canonical in `fock` (same basis)
/// within degenerate occupations; with their occupations and Fock diagonals.
fn diagonalize(density: &Matrix<f64>, fock: &Matrix<f64>) -> (Matrix<f64>, Vec<f64>, Vec<f64>) {
    let d = density.rows();
    let (values, vectors) = density.eigenvectors();
    let mut u = Matrix::<f64>::new(d, d);
    let mut occupations = vec![0.0; d];
    for (k, (column, occupation)) in u.iter_mut().zip(occupations.iter_mut()).enumerate() {
        column.copy_from_slice(vectors.get_col(d - 1 - k));
        *occupation = values[d - 1 - k];
    }
    orbitals::pseudo_canonical_within_degenerate(&occupations, &mut u, fock);
    let f = u.view_transposed().matmul(&fock.matmul(&u));
    let energies = (0..d).map(|k| f[(k, k)]).collect();
    (u, occupations, energies)
}

/// The natural orbitals within `spaces` of the set `orbitals` (AO x MO), `fock` the Fock matrix over the set's orbitals
/// (MO x MO), which makes degenerate ones pseudo-canonical and gives the energies. Every column of the set should be in
/// one space; the result has the spaces' orbitals only.
pub fn within_spaces(orbitals: &Matrix<f64>, fock: &Matrix<f64>, spaces: &[Space<'_>]) -> NaturalOrbitals {
    let n = orbitals.rows();
    let total: usize = spaces.iter().map(|s| s.columns.len()).sum();
    let mut result = NaturalOrbitals { orbitals: Matrix::new(n, total), occupations: Vec::with_capacity(total), energies: Vec::with_capacity(total), type_indices: Vec::with_capacity(total), rotated: Vec::new(), labels: None };
    let mut start = 0;
    for space in spaces {
        let d = space.columns.len();
        if d == 0 {
            continue;
        }
        let c = mcscf::spaces::OrbitalSpaces::columns(orbitals, &space.columns);
        let f = block(fock, &space.columns, &space.columns);
        let target = start..start + d;
        match space.density {
            Some(density) => {
                assert_eq!((density.rows(), density.cols()), (d, d), "a density block over the {d} orbitals of the space");
                let (u, occupations, energies) = diagonalize(density, &f);
                c.matmul_prealloc(&u, &mut result.orbitals.view_columns_mut(target.clone()));
                result.occupations.extend(occupations);
                result.energies.extend(energies);
                result.rotated.push((target.clone(), Some(space.occupation), space.name));
            }
            None => {
                result.orbitals.view_columns_mut(target.clone()).get_data_mut().copy_from_slice(c.get_data());
                result.occupations.extend(std::iter::repeat_n(space.occupation, d));
                result.energies.extend((0..d).map(|k| f[(k, k)]));
            }
        }
        result.type_indices.extend(std::iter::repeat_n(space.type_index, d));
        start += d;
    }
    result
}

/// A space's density block `block` (d x d over the orbitals `c`, AO x d, S-orthonormal, spanning a space the group maps
/// onto itself: symmetry-adapted orbitals) projected onto the group's totally symmetric part: taken to the AO basis as
/// C B C^T, averaged over the group, and back as C^T S D S C. The largest AO element removed. Without it a density
/// summed over roots that are some mixture of a degenerate level's components, or over an incomplete level, mixes
/// irreps in its natural orbitals. One-shot.
pub fn symmetrize_block(group: orbitals::PointGroup<'_>, c: &Matrix<f64>, overlap: &Matrix<f64>, block: &mut Matrix<f64>) -> Result<f64, String> {
    if block.rows() == 0 {
        return Ok(0.0);
    }
    let mut ao = c.matmul(&block.matmul(&c.view_transposed()));
    let removed = group.average(&mut ao)?;
    let sc = overlap.matmul(c);
    *block = sc.view_transposed().matmul(&ao.matmul(&sc));
    Ok(removed)
}

/// The natural orbitals of `density` (AO, n x n, spin-summed or one spin's), most occupied first: its eigenvectors in
/// the orthonormal basis of `overlap` (where the eigenproblem is an ordinary one) carried back to the AO basis,
/// pseudo-canonical in `fock` (AO) within degenerate occupations, their type indices `I` above `max_occupation / 2`
/// and `S` below. One diagonalized space ("natural").
pub fn of_ao_density(density: &Matrix<f64>, overlap: &Matrix<f64>, fock: &Matrix<f64>, max_occupation: f64) -> Result<NaturalOrbitals, String> {
    let x = orbitals::form_orthonormal_basis(overlap, orbitals::LINEAR_DEPENDENCY_THRESHOLD)?;
    let sx = overlap.matmul(&x);
    let orthonormal = sx.view_transposed().matmul(&density.matmul(&sx));
    let (u, occupations, energies) = diagonalize(&orthonormal, &x.view_transposed().matmul(&fock.matmul(&x)));
    let d = occupations.len();
    let type_indices = occupations.iter().map(|&o| if o > 0.5 * max_occupation { 'I' } else { 'S' }).collect();
    Ok(NaturalOrbitals { orbitals: x.matmul(&u), occupations, energies, type_indices, rotated: vec![(0..d, None, "Natural")], labels: None })
}

/// With a point group, the natural orbitals symmetry-adapted and labelled; if they cannot be (degenerate orbitals of a
/// more symmetric molecule mixed across a subgroup's irreps) they are kept as they are, unlabelled, with a warning.
pub fn label(natural: &mut NaturalOrbitals, ctx: &AedelstenContext, overlap: &Matrix<f64>, what: &str) {
    if let Some(group) = orbitals::PointGroup::of(ctx) {
        match group.adapt(&mut natural.orbitals, overlap, 0, &[&natural.occupations, &natural.energies]) {
            Ok(labels) => natural.labels = Some(labels.iter().map(|&label| orbitals::PointGroup::label_id(label)).collect()),
            Err(e) => report::warn(format!("the {what} are not labelled: {e}")),
        }
    }
}

/// How many natural orbitals of each diagonalized space the report lists.
const SHOWN: usize = 8;

/// The natural occupations, per diagonalized space the `SHOWN` furthest from its nominal occupation, or for a whole
/// density's from both 0 and `max_occupation` (numbered as in the set, with their irreps when labelled), under
/// `title`; a warning for any occupation outside [0, `max_occupation`].
pub fn report(natural: &NaturalOrbitals, ctx: &AedelstenContext, title: &str, max_occupation: f64) {
    report::section(title);
    let irrep = |j: usize| -> String {
        let (Some(labels), Some(group)) = (&natural.labels, orbitals::PointGroup::of(ctx)) else { return String::new() };
        group.describe(orbitals::PointGroup::label_of(labels[j]))
    };
    for (range, nominal, name) in &natural.rotated {
        let mut order: Vec<usize> = range.clone().collect();
        let distance = |j: usize| {
            let o = natural.occupations[j];
            nominal.map_or(o.min(max_occupation - o), |nominal| (o - nominal).abs())
        };
        order.sort_by(|&a, &b| distance(b).total_cmp(&distance(a)));
        let shown: Vec<String> = order.iter().take(SHOWN).map(|&j| format!("{}{} {:.6}", j + 1, if irrep(j).is_empty() { String::new() } else { format!(" ({})", irrep(j)) }, natural.occupations[j])).collect();
        report::kv(&format!("{name} ({})", range.len()), shown.join(", "));
    }
    let outside: Vec<usize> = (0..natural.occupations.len()).filter(|&j| natural.occupations[j] < -1e-8 || natural.occupations[j] > max_occupation + 1e-8).collect();
    if !outside.is_empty() {
        let list = outside.iter().map(|&j| format!("{} ({:.6})", j + 1, natural.occupations[j])).collect::<Vec<_>>().join(", ");
        report::warn(format!("{title}: occupations outside [0, {max_occupation}]: {list}; a small gap or an intruder (an imaginary shift damps it)"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::Lcg;

    fn symmetric(n: usize, seed: u64, diagonal: impl Fn(usize) -> f64) -> Matrix<f64> {
        let mut rng = Lcg(seed);
        let mut m = Matrix::<f64>::new(n, n);
        for q in 0..n {
            for p in 0..=q {
                let x = 0.05 * rng.next() + if p == q { diagonal(p) } else { 0.0 };
                m[(p, q)] = x;
                m[(q, p)] = x;
            }
        }
        m
    }

    /// Orthonormal orbitals in an orthonormal AO basis: the eigenvectors of a random symmetric matrix.
    fn orthonormal(n: usize, seed: u64) -> Matrix<f64> {
        symmetric(n, seed, |p| p as f64).eigenvectors().1
    }

    /// Each diagonalized space's natural orbitals diagonalize its block, most occupied first, and span the same space;
    /// kept spaces are as they were; the whole set stays orthonormal; a degenerate pair of occupations is made
    /// pseudo-canonical in the Fock matrix.
    #[test]
    fn natural_orbitals_diagonalize_each_space_and_keep_the_others() {
        let n = 7;
        let c = orthonormal(n, 81);
        let fock = symmetric(n, 82, |p| -1.0 + 0.4 * p as f64);
        let occupied = symmetric(3, 83, |p| 1.97 - 0.01 * p as f64);
        // Two equal occupations in the secondary block: a degenerate pair.
        let mut secondary = Matrix::<f64>::new(3, 3);
        for (k, value) in [0.02, 0.01, 0.01].into_iter().enumerate() {
            secondary[(k, k)] = value;
        }
        let spaces = [
            Space { columns: vec![0], density: None, occupation: 2.0, type_index: 'I', name: "frozen" },
            Space { columns: vec![], density: None, occupation: 0.0, type_index: 'S', name: "empty" },
            Space { columns: vec![1, 2, 3], density: Some(&occupied), occupation: 2.0, type_index: 'I', name: "occupied" },
            Space { columns: vec![4, 5, 6], density: Some(&secondary), occupation: 0.0, type_index: 'S', name: "secondary" },
        ];
        let natural = within_spaces(&c, &fock, &spaces);
        let overlap = natural.orbitals.view_transposed().matmul(&natural.orbitals);
        for (p, q) in (0..n).flat_map(|p| (0..n).map(move |q| (p, q))) {
            assert!((overlap[(p, q)] - if p == q { 1.0 } else { 0.0 }).abs() < 1e-12, "orthonormal at ({p}, {q})");
        }
        assert_eq!(natural.orbitals.get_col(0), c.get_col(0), "the kept orbital");
        assert_eq!(natural.type_indices, vec!['I', 'I', 'I', 'I', 'S', 'S', 'S']);
        for (range, columns, density) in [(1..4, [1, 2, 3], &occupied), (4..7, [4, 5, 6], &secondary)] {
            // The density in the natural orbitals: C_space^T C_no gives the rotation u, and u^T D u is diagonal.
            let u = mcscf::spaces::OrbitalSpaces::columns(&c, &columns).view_transposed().matmul(&natural.orbitals.view_columns(range.clone()));
            let in_natural = u.view_transposed().matmul(&density.matmul(&u));
            for (a, p) in range.clone().enumerate() {
                for b in 0..3 {
                    let expected = if a == b { natural.occupations[p] } else { 0.0 };
                    assert!((in_natural[(a, b)] - expected).abs() < 1e-12, "the density in the natural orbitals at ({a}, {b})");
                }
            }
            assert!(range.clone().zip(range.clone().skip(1)).all(|(p, q)| natural.occupations[p] >= natural.occupations[q] - 1e-14), "most occupied first");
        }
        // The degenerate pair (columns 5, 6) diagonalizes the Fock matrix between them.
        let f = natural.orbitals.view_transposed().matmul(&c.matmul(&fock.matmul(&c.view_transposed().matmul(&natural.orbitals))));
        assert!(f[(5, 6)].abs() < 1e-12, "pseudo-canonical within the degenerate pair: {}", f[(5, 6)]);
        assert!((natural.energies[5] - f[(5, 5)]).abs() < 1e-12);
    }

    /// The natural orbitals of an AO density made from known orbitals and occupations (non-orthonormal AO basis) are
    /// those orbitals, with those occupations, `I` above half the largest occupation and `S` below.
    #[test]
    fn natural_orbitals_of_an_ao_density_recover_its_orbitals() {
        let n = 5;
        // An AO overlap, and orbitals orthonormal in it: S^-1/2 times an orthogonal matrix.
        let overlap = symmetric(n, 84, |_| 1.0);
        let x = orbitals::form_orthonormal_basis(&overlap, 1e-10).unwrap();
        let c = x.matmul(&orthonormal(n, 85));
        let occupations = [1.99, 1.95, 1.2, 0.04, 0.0];
        let mut weighted = c.clone();
        for (column, &o) in weighted.iter_mut().zip(&occupations) {
            column.iter_mut().for_each(|v| *v *= o);
        }
        let density = weighted.matmul(&c.view_transposed());
        let natural = of_ao_density(&density, &overlap, &overlap, 2.0).unwrap();
        for (k, &o) in occupations.iter().enumerate() {
            assert!((natural.occupations[k] - o).abs() < 1e-12, "occupation {k}: {} vs {o}", natural.occupations[k]);
            // The same orbital up to sign: |c_k^T S c_no_k| = 1.
            let projection = c.view_columns(k..k + 1).view_transposed().matmul(&overlap.matmul(&natural.orbitals.view_columns(k..k + 1)))[(0, 0)];
            assert!((projection.abs() - 1.0).abs() < 1e-10, "orbital {k}: projection {projection}");
        }
        assert_eq!(natural.type_indices, vec!['I', 'I', 'I', 'S', 'S']);
    }
}
