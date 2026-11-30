// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The point group of a run, as the methods use it: implicit symmetry only. The AO basis and the integrals stay C1; what
// a method builds is averaged over the group (`average`), checked against it (`asymmetry`), and its orbitals projected
// onto irreps and labelled (`symmetrise_orbitals`). The group itself is the context's (`set_symmetry`); without one
// there is no `PointGroup`. Scratch comes from the context's buffer, which must be resident; nothing here allocates per
// call except the error paths.

use aedelsten::arrays::matrix::{Factor, Matrix, MatrixTrait, MatrixTraitMut};
use aedelsten::{AedelstenContext, Cleaning, Irrep, OperatorSymmetry, OrbitalLabel};

/// A density's non-totally-symmetric part, largest element relative to the density's largest, that is still taken as
/// noise during an iteration: a start is symmetric only to the convergence of the run that made it. A partly filled
/// degenerate shell, or orbitals that are not symmetry-adapted, give 1e-2 and more.
pub const ITERATION_ASYMMETRY_TOLERANCE: f64 = 1e-3;

/// The same, for a converged density.
pub const CONVERGED_ASYMMETRY_TOLERANCE: f64 = 1e-6;

/// The largest coefficient norm `symmetrise_orbitals` may project away from orbitals that should already be
/// symmetry-adapted (from a symmetric run, or drifting by rounding); more means they are not: a degenerate pair of a
/// more symmetric molecule mixed across this group's irreps.
pub const ORBITAL_PROJECTION_TOLERANCE: f64 = 1e-3;

/// The sets (more than one orbital) of the `n` orbitals from `fixed` on that are degenerate: equal, to
/// `DEGENERATE_EIGENVALUES`, in every one of `values` (each one value per orbital), linked pair by pair.
fn degenerate_sets(n: usize, fixed: usize, values: &[&[f64]]) -> Vec<Vec<usize>> {
    if values.is_empty() {
        return Vec::new();
    }
    assert!(values.iter().all(|v| v.len() == n), "one value per orbital");
    let mut root: Vec<usize> = (0..n).collect();
    fn find(root: &mut [usize], mut j: usize) -> usize {
        while root[j] != j {
            root[j] = root[root[j]];
            j = root[j];
        }
        j
    }
    for a in fixed..n {
        for b in a + 1..n {
            if values.iter().all(|v| (v[a] - v[b]).abs() < crate::DEGENERATE_EIGENVALUES) {
                let (ra, rb) = (find(&mut root, a), find(&mut root, b));
                root[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut sets: Vec<Vec<usize>> = Vec::new();
    let mut index_of: Vec<Option<usize>> = vec![None; n];
    for j in fixed..n {
        let r = find(&mut root, j);
        match index_of[r] {
            Some(k) => sets[k].push(j),
            None => {
                index_of[r] = Some(sets.len());
                sets.push(vec![j]);
            }
        }
    }
    sets.retain(|set| set.len() > 1);
    sets
}

/// How far an irrep's multiplicity in a representation may be from an integer (`PointGroup::irrep_name`).
const MULTIPLICITY_TOLERANCE: f64 = 0.05;

/// An element of an operation's matrix over states above this connects the two states (`PointGroup::state_irreps`).
const CONNECTION_TOLERANCE: f64 = 1e-6;

/// The point group of a context, as the methods use it.
#[derive(Clone, Copy)]
pub struct PointGroup<'a> {
    ctx: &'a AedelstenContext,
}

impl<'a> PointGroup<'a> {
    /// The context's group, `None` if it has none.
    pub fn of(ctx: &'a AedelstenContext) -> Option<PointGroup<'a>> {
        ctx.get_point_group_name().ok()?;
        Some(PointGroup { ctx })
    }

    /// The group's name (`C2v`, `D2h`, ...).
    pub fn name(&self) -> &'a str {
        self.ctx.get_point_group_name().unwrap_or("?")
    }

    /// The group's irreducible representations.
    pub fn irreps(&self) -> &'a [Irrep] {
        self.ctx.get_irreps().unwrap_or(&[])
    }

    /// Every irrep one-dimensional and real: every state's density is then totally symmetric.
    pub fn is_abelian(&self) -> bool {
        self.irreps().iter().all(|irrep| irrep.dimension == 1 && irrep.reality == 1)
    }

    /// The number of the group's operations, numbered 0.. in the library's fixed order.
    pub fn operation_count(&self) -> Result<usize, String> {
        self.ctx.get_symmetry_operation_count().map_err(|e| e.to_string())
    }

    /// Operation `op` applied to MO coefficients (`orbitals`, AO x m): `out` (AO x m) the coefficients of each R phi.
    pub fn apply_operation(&self, op: usize, orbitals: &Matrix<f64>, out: &mut Matrix<f64>) -> Result<(), String> {
        self.ctx.apply_symmetry_operation(op, orbitals.get_data(), orbitals.cols(), out.get_data_mut()).map_err(|e| e.to_string())
    }

    /// The character of irrep `irrep` at operation `op`.
    pub fn character(&self, irrep: usize, op: usize) -> Result<f64, String> {
        self.ctx.get_irrep_character(irrep, op).map_err(|e| e.to_string())
    }

    /// Gamma(R)_jk of irrep `irrep` at operation `op` into `out` (d x d, column-major) for the partner components the
    /// library aligns; `false` when it aligns none for that irrep.
    pub fn irrep_matrix(&self, irrep: usize, op: usize, out: &mut [f64]) -> Result<bool, String> {
        self.ctx.get_irrep_matrix(irrep, op, out).map_err(|e| e.to_string())
    }

    /// The irreps a representation of `dimension` with the characters `characters` (one per operation, in the library's
    /// order) contains, by the characters' orthogonality: one name, several joined by "+" (with multiplicities), or
    /// `None` when they are no representation's (a multiplicity far from an integer, or dimensions not adding up: a
    /// set of states the group does not map onto itself).
    pub fn irrep_name(&self, characters: &[f64], dimension: usize) -> Result<Option<String>, String> {
        let h = characters.len() as f64;
        let (mut found, mut dimensions, mut whole) = (Vec::new(), 0, true);
        for (k, irrep) in self.irreps().iter().enumerate() {
            let mut count = 0.0;
            for (op, &chi) in characters.iter().enumerate() {
                count += self.character(k, op)? * chi;
            }
            let count = count / h / irrep.reality as f64;
            let rounded = count.round();
            whole &= (count - rounded).abs() < MULTIPLICITY_TOLERANCE;
            if rounded > 0.0 {
                let rounded = rounded as usize;
                dimensions += rounded * irrep.dimension;
                found.push(if rounded == 1 { irrep.name.clone() } else { format!("{rounded}{}", irrep.name) });
            }
        }
        Ok((whole && dimensions == dimension && !found.is_empty()).then(|| found.join("+")))
    }

    /// The irrep of each of a set of orthonormal states, from every operation's matrix over them (`operations[op]`,
    /// `<I| R |J>`, in the library's order): the states fall into the sets the operations connect (an element above
    /// `CONNECTION_TOLERANCE`), whatever their energies, and each set is named from its characters (`irrep_name`); "?"
    /// for a set that is not a representation (a degenerate level cut by the states given).
    pub fn state_irreps(&self, operations: &[Matrix<f64>]) -> Result<Vec<String>, String> {
        let n = operations.first().map_or(0, |m| m.rows());
        let mut set: Vec<usize> = (0..n).collect();
        fn root(set: &mut [usize], mut i: usize) -> usize {
            while set[i] != i {
                set[i] = set[set[i]];
                i = set[i];
            }
            i
        }
        for m in operations {
            for (j, column) in m.iter().enumerate() {
                for (i, value) in column.iter().enumerate() {
                    if i != j && value.abs() > CONNECTION_TOLERANCE {
                        let (a, b) = (root(&mut set, i), root(&mut set, j));
                        set[a.max(b)] = a.min(b);
                    }
                }
            }
        }
        let owner: Vec<usize> = (0..n).map(|i| root(&mut set, i)).collect();
        let mut names: Vec<Option<String>> = vec![None; n];
        for first in 0..n {
            if owner[first] != first {
                continue;
            }
            let members: Vec<usize> = (0..n).filter(|&i| owner[i] == first).collect();
            let characters: Vec<f64> = operations.iter().map(|m| members.iter().map(|&i| m[(i, i)]).sum()).collect();
            let name = self.irrep_name(&characters, members.len())?.unwrap_or_else(|| "?".to_string());
            for &i in &members {
                names[i] = Some(name.clone());
            }
        }
        Ok(names.into_iter().map(|name| name.unwrap_or_default()).collect())
    }

    /// Averages a totally symmetric AO operator (a Fock matrix) over the group in place; the largest element change.
    pub fn average(&self, matrix: &mut Matrix<f64>) -> Result<f64, String> {
        self.average_data(matrix.get_data_mut())
    }

    /// `average` on an n x n column-major slice (a slab of a stack of matrices).
    pub fn average_data(&self, data: &mut [f64]) -> Result<f64, String> {
        let report = self.ctx.symmetrise_matrix(data, Cleaning::Average).map_err(|e| e.to_string())?;
        Ok(report.max_abs_removed)
    }

    /// The largest element of a density's non-totally-symmetric part, relative to its largest element. Nothing changed.
    pub fn asymmetry(&self, density: &Matrix<f64>) -> Result<f64, String> {
        self.asymmetry_data(density.get_data())
    }

    /// `asymmetry` of an n x n column-major slice.
    pub fn asymmetry_data(&self, data: &[f64]) -> Result<f64, String> {
        let report = self.ctx.analyse_matrix(data, OperatorSymmetry::TotallySymmetric).map_err(|e| e.to_string())?;
        let scale = data.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        Ok(if scale > 0.0 { report.max_abs_removed / scale } else { 0.0 })
    }

    /// Projects every orbital (AO x MO, any number of MOs) onto its dominant irrep, partners of a degenerate irrep
    /// aligned onto its components, and writes the labels; the largest coefficient norm projected away. Not
    /// re-orthonormalized: the caller does that within each label (`Orthonormalizer` with `label_ids`).
    pub fn symmetrise_orbitals(&self, orbitals: &mut Matrix<f64>, labels: &mut [OrbitalLabel]) -> Result<f64, String> {
        self.ctx.symmetrise_orbitals(orbitals.get_data_mut(), labels).map_err(|e| e.to_string())
    }

    /// Makes `orbitals` symmetry-adapted and returns their labels: first each set of degenerate orbitals (equal, to
    /// `DEGENERATE_EIGENVALUES`, in every one of `degenerate`, one value per orbital each: energies of canonical
    /// orbitals, occupations and energies of natural ones) turned within itself into orbitals of one irrep each
    /// (`adapt_degenerate_set`): a diagonalization mixes a degenerate set arbitrarily, also across irreps that are
    /// different here (a pi pair under D2h: B2g and B3g) and that no projection orbital by orbital can then separate;
    /// then each orbital projected onto its irrep, and Löwdin within the labels (the first `fixed` held as they are).
    /// Refused, with `orbitals` left untouched, when a projection removes more than `ORBITAL_PROJECTION_TOLERANCE` of
    /// an orbital's norm: the orbitals are not adapted to this group (broken symmetry, or a degenerate set the values
    /// do not show). Allocates (copies, the Löwdin blocks): for setup and results, not for iterations.
    pub fn adapt(&self, orbitals: &mut Matrix<f64>, overlap: &Matrix<f64>, fixed: usize, degenerate: &[&[f64]]) -> Result<Vec<OrbitalLabel>, String> {
        let mut projected = orbitals.clone();
        for set in degenerate_sets(orbitals.cols(), fixed, degenerate) {
            self.adapt_degenerate_set(&mut projected, overlap, &set)?;
        }
        let mut labels = vec![OrbitalLabel::default(); orbitals.cols()];
        let dropped = self.symmetrise_orbitals(&mut projected, &mut labels)?;
        if dropped > ORBITAL_PROJECTION_TOLERANCE {
            return Err(format!(
                "the orbitals are not symmetry-adapted under {} (one lost {dropped:.1e} of its norm to other irreps)",
                self.name()
            ));
        }
        let ids: Vec<i32> = labels.iter().map(|&label| PointGroup::label_id(label)).collect();
        crate::Orthonormalizer::new(projected.rows(), projected.cols(), fixed, Some(&ids)).apply(overlap, &mut projected)?;
        orbitals.get_data_mut().copy_from_slice(projected.get_data());
        Ok(labels)
    }

    /// The orbitals `set` (columns of `orbitals`, S-orthonormal, spanning a space the group maps onto itself, as a
    /// degenerate set of a symmetric operator does) replaced by an S-orthonormal basis of the same space whose orbitals
    /// each lie in one irrep (one component of a degenerate one). The projection at hand takes an orbital onto its
    /// dominant irrep only, so: project, keep the part (orthogonalized against the kept ones of its irrep), project the
    /// remainder again, until the set is complete. A set whose projections leave its space (not invariant: the values
    /// called orbitals degenerate that are not) is left as it was, for `adapt` to refuse.
    fn adapt_degenerate_set(&self, orbitals: &mut Matrix<f64>, overlap: &Matrix<f64>, set: &[usize]) -> Result<(), String> {
        let (n, k) = (orbitals.rows(), set.len());
        let mut original = Matrix::<f64>::new(n, k);
        for (column, &j) in original.iter_mut().zip(set) {
            column.copy_from_slice(orbitals.get_col(j));
        }
        // Nothing to do when every orbital of the set is in one irrep already (the usual case).
        let mut projected = original.clone();
        let mut labels = vec![OrbitalLabel::default(); k];
        self.symmetrise_orbitals(&mut projected, &mut labels)?;
        let mixed = original.iter().zip(projected.iter()).any(|(c, p)| c.iter().zip(p).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt() > 1e-6);
        if !mixed {
            return Ok(());
        }
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let tolerance = 1e-8;
        let mut queue: std::collections::VecDeque<Vec<f64>> = original.iter().map(<[f64]>::to_vec).collect();
        // The kept orbitals with S times each and their irrep.
        let mut kept: Vec<(Vec<f64>, Vec<f64>, i32)> = Vec::with_capacity(k);
        let mut steps = 0;
        while kept.len() < k && steps < 16 * k * self.irreps().len().max(1) {
            steps += 1;
            let Some(v) = queue.pop_front() else { break };
            let mut part = Matrix::<f64>::new_from_vec(n, 1, v.clone().into_boxed_slice());
            let mut label = [OrbitalLabel::default()];
            self.symmetrise_orbitals(&mut part, &mut label)?;
            let id = PointGroup::label_id(label[0]);
            let mut w = part.get_data().to_vec();
            let remainder: Vec<f64> = v.iter().zip(&w).map(|(a, b)| a - b).collect();
            let s_remainder = overlap.matmul(&Matrix::<f64>::new_from_vec(n, 1, remainder.clone().into_boxed_slice()));
            if dot(&remainder, s_remainder.get_data()) > tolerance * tolerance {
                queue.push_back(remainder);
            }
            // Gram-Schmidt against the kept orbitals of the same irrep, twice; those of other irreps are orthogonal.
            for _ in 0..2 {
                for (u, s_u, _) in kept.iter().filter(|(_, _, other)| *other == id) {
                    let projection = dot(s_u, &w);
                    w.iter_mut().zip(u).for_each(|(w_p, u_p)| *w_p -= projection * u_p);
                }
            }
            let s_w = overlap.matmul(&Matrix::<f64>::new_from_vec(n, 1, w.clone().into_boxed_slice()));
            let norm = dot(&w, s_w.get_data()).sqrt();
            if norm > 1e-6 {
                w.iter_mut().for_each(|w_p| *w_p /= norm);
                let s_w: Vec<f64> = s_w.get_data().iter().map(|x| x / norm).collect();
                kept.push((w, s_w, id));
            }
        }
        // Only a complete basis inside the set's space replaces it.
        let inside = kept.iter().all(|(_, s_w, _)| {
            let in_span: f64 = original.iter().map(|c| dot(c, s_w).powi(2)).sum();
            (1.0 - in_span).abs() < 1e-8
        });
        if kept.len() != k || !inside {
            return Ok(());
        }
        kept.sort_by_key(|(_, _, id)| *id);
        for (&j, (w, _, _)) in set.iter().zip(&kept) {
            orbitals.get_col_mut(j).copy_from_slice(w);
        }
        Ok(())
    }

    /// The orbital label of an integer label made by `label_id`.
    pub fn label_of(id: i32) -> OrbitalLabel {
        OrbitalLabel { irrep: (id / 16) as usize, component: (id % 16) as usize }
    }

    /// The integer supersymmetry label of an orbital label: orbitals of different (irrep, component) never mix, so the
    /// x-like orbital of one E pair does not rotate into the y-like one of another.
    pub fn label_id(label: OrbitalLabel) -> i32 {
        (label.irrep * 16 + label.component) as i32
    }

    /// "A1", or "E(2)" for the second component of a degenerate irrep.
    pub fn describe(&self, label: OrbitalLabel) -> String {
        let irreps = self.irreps();
        match irreps.get(label.irrep) {
            Some(irrep) if irrep.dimension > 1 => format!("{}({})", irrep.name, label.component + 1),
            Some(irrep) => irrep.name.clone(),
            None => format!("irrep {}", label.irrep),
        }
    }

    /// "A1 3, B1 1, E 2+2": how many orbitals of `labels` are in each irrep (per component for a degenerate one), in
    /// the group's order; irreps with none left out.
    pub fn count(&self, labels: &[OrbitalLabel]) -> String {
        let mut parts = Vec::new();
        for (index, irrep) in self.irreps().iter().enumerate() {
            let per_component: Vec<usize> =
                (0..irrep.dimension).map(|component| labels.iter().filter(|l| l.irrep == index && l.component == component).count()).collect();
            if per_component.iter().all(|&k| k == 0) {
                continue;
            }
            let counts: Vec<String> = per_component.iter().map(usize::to_string).collect();
            parts.push(format!("{} {}", irrep.name, counts.join("+")));
        }
        if parts.is_empty() { "none".to_string() } else { parts.join(", ") }
    }

    /// The degenerate irreps of which `labels` holds an incomplete set (unequal numbers of the components): a space cut
    /// through a degenerate set. Empty in an Abelian group.
    pub fn incomplete_sets(&self, labels: &[OrbitalLabel]) -> Vec<String> {
        let mut incomplete = Vec::new();
        for (index, irrep) in self.irreps().iter().enumerate().filter(|(_, irrep)| irrep.dimension > 1) {
            let per_component: Vec<usize> =
                (0..irrep.dimension).map(|component| labels.iter().filter(|l| l.irrep == index && l.component == component).count()).collect();
            if per_component.iter().any(|&k| k != per_component[0]) {
                let counts: Vec<String> = per_component.iter().map(usize::to_string).collect();
                incomplete.push(format!("{} ({} per component)", irrep.name, counts.join("+")));
            }
        }
        incomplete
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::matrix::{ColumnFactor, MatrixMath};

    use super::*;

    /// O2 (STO-3G) under D2h, its orbitals the eigenvectors of the overlap scaled to orthonormality: symmetry-adapted
    /// except within degenerate eigenvalues, where pi pairs of different irreps (B2u and B3u, B2g and B3g) mix as any
    /// diagonalization leaves them. With those eigenvalues as the degeneracy, `adapt` turns every set back into
    /// orbitals of one irrep each, within the same space; a pair mixed on purpose (45 degrees) too. Called degenerate
    /// by nothing, the mixed pair is refused as before, the orbitals untouched.
    #[test]
    fn a_degenerate_set_mixed_across_irreps_is_adapted_within_itself() {
        let path = std::env::temp_dir().join(format!("orbitals_symmetry_test_{}.inp", std::process::id()));
        std::fs::write(&path, "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.0\n    O2 0.0 0.0 2.2819\nEnd of Basis\n").unwrap();
        let mut ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &aedelsten_mpi::Communicator::single()).unwrap();
        std::fs::remove_file(&path).ok();
        ctx.set_symmetry(aedelsten::PointGroupRequest::Named { name: "D2h", principal_axis: None }, aedelsten::SymmetryOptions::default()).unwrap();
        ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
        let n = ctx.get_n_cont();
        let mut overlap = Matrix::<f64>::new(n, n);
        ctx.compute_overlap_with(&ctx, overlap.get_data_mut()).unwrap();
        let (values, vectors) = overlap.eigenvectors();
        let mut orbitals = vectors.clone();
        for (column, &value) in orbitals.iter_mut().zip(values.iter()) {
            column.iter_mut().for_each(|c| *c /= value.sqrt());
        }
        let values: Vec<f64> = values.to_vec();
        let group = PointGroup::of(&ctx).unwrap();
        let mut reference = orbitals.clone();
        let labels = group.adapt(&mut reference, &overlap, 0, &[&values]).unwrap();
        // A pi pair: two orbitals of equal eigenvalue in different irreps.
        let pair = (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).find(|&(a, b)| (values[a] - values[b]).abs() < 1e-8 && labels[a].irrep != labels[b].irrep).expect("a pi pair");
        let mut mixed = reference.clone();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        for mu in 0..n {
            let (x, y) = (reference[(mu, pair.0)], reference[(mu, pair.1)]);
            mixed[(mu, pair.0)] = half * (x + y);
            mixed[(mu, pair.1)] = half * (y - x);
        }
        // Not called degenerate: refused, untouched.
        let distinct: Vec<f64> = (0..n).map(|j| j as f64).collect();
        let mut refused = mixed.clone();
        assert!(group.adapt(&mut refused, &overlap, 0, &[&distinct]).is_err());
        assert_eq!(refused.get_data(), mixed.get_data());
        // Called degenerate: adapted, the pair in two irreps again, the same space, orthonormal.
        let mut adapted = mixed.clone();
        let labels = group.adapt(&mut adapted, &overlap, 0, &[&values]).unwrap();
        assert_ne!(labels[pair.0].irrep, labels[pair.1].irrep, "the pair in two irreps");
        let metric = adapted.view_transposed().matmul(&overlap.matmul(&adapted));
        for (a, b) in (0..n).flat_map(|a| (0..n).map(move |b| (a, b))) {
            assert!((metric[(a, b)] - if a == b { 1.0 } else { 0.0 }).abs() < 1e-10, "orthonormal at ({a}, {b})");
        }
        let in_reference = reference.view_transposed().matmul(&overlap.matmul(&adapted));
        for j in [pair.0, pair.1] {
            let within = in_reference[(pair.0, j)].powi(2) + in_reference[(pair.1, j)].powi(2);
            assert!((within - 1.0).abs() < 1e-10, "orbital {j} within the pair's space: {within}");
        }
    }
}
