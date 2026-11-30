// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The roots of a degenerate level made pure, aligned components of their irrep. A CASSCF level of a symmetric
// molecule (an E or T level) comes as roots that are some mixture of the level's components (the CI has no symmetry);
// what a state-specific method builds on such a root (PT2's contracted functions E|J> and Fock operator) depends on
// the mixture. On aligned components, where an operation maps one component onto another (T in cubic groups: C3
// permutes them), each partner's result is the image of another's, so the level stays degenerate and couplings
// between irreps vanish. Where none does (E in D3h, Eg in Oh: the group turns the pair by 120 degrees) the
// components are aligned all the same, as a code working in a subgroup has them. With equal weights within a level
// the rotation leaves the state-averaged densities, so the CASSCF, as they are.
//
// Through the group's operations on the active orbitals (the library's implicit symmetry; the CI itself has none):
//
//   1. U(R) = C_act^T S (R C_act), the operation over the active orbitals (they must span a space the group maps onto
//      itself: symmetry-adapted, whole degenerate sets);
//   2. R on a determinant |alpha beta>: each string's orbitals transform, R a+_p1 ... a+_pk = sum over the strings q
//      of det U[q, p] a+_q1 ... a+_qk, so on the coefficients as a matrix over (alpha string, beta string),
//      C' = A_alpha C A_beta^T with A(q, p) = det U[q, p] (the minors). U(R) of symmetry-adapted orbitals mixes only
//      within blocks (degenerate sets), so A is zero between strings of different occupations per block: one dense
//      block per class of strings, the cost about the number of determinants;
//   2b. only a generating set of operations is applied: D(R1 R2) = D(R1) D(R2), and R acts on the CI through U(R)
//      alone, so every other D(R) is a product (`resolve`, in U's group);
//   3. per level (roots equal in energy), D(R)_IJ = <I| R |J> over its roots; the level's irrep from the characters
//      tr D(R), and with the irrep's matrices Gamma(R) the transfer operators P_jk = (d / h) sum_R Gamma_jk(R) D(R):
//      v_0 = P_00 e (e the root it keeps most of), v_j = P_j0 v_0, the new roots sum_I v_j(I) |I>.
//
// The stored vectors (CSFs or determinants) are combined in their own basis; only D(R) goes through determinants (a
// one-rank engine, CSFs expanded). One-shot setup; it allocates.

use std::collections::HashMap;

use aedelsten::arrays::array4d::Array4D;
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math;
use ci::csf::CsfEngine;
use ci::determinant::DeterminantEngine;
use ci::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace};
use orbitals::PointGroup;
use runtime::communicator::Communicator;

use crate::{fit_stored, CiVectorsOnFile, StoredFit};

/// Roots within this of each other (Eh) are one level.
const LEVEL_TOLERANCE: f64 = 1e-6;

/// The roots grouped into degenerate levels by `energies` (ascending; roots within `LEVEL_TOLERANCE` of the level's
/// first are one level), each a range of roots. A level's roots must have equal `weights`: an unequal average over
/// the components of a degenerate state is not invariant under their rotation.
pub(crate) fn degenerate_levels(energies: &[f64], weights: &[f64]) -> Result<Vec<std::ops::Range<usize>>, String> {
    let mut levels = Vec::new();
    let mut start = 0;
    while start < energies.len() {
        let mut end = start + 1;
        while end < energies.len() && (energies[end] - energies[start]).abs() < LEVEL_TOLERANCE {
            end += 1;
        }
        if weights[start..end].iter().any(|w| (w - weights[start]).abs() > 1e-12) {
            return Err(format!("roots {}-{} are one degenerate level with unequal weights: give its components equal weights", start + 1, end));
        }
        levels.push(start..end);
        start = end;
    }
    Ok(levels)
}

/// How far D(R) over a level may be from orthogonal, and an aligned set from orthonormal.
const CLOSURE_TOLERANCE: f64 = 1e-6;

/// Elements of U(R) at or below this do not join two orbitals into one block (`orbital_blocks`).
const BLOCK_TOLERANCE: f64 = 1e-10;

/// One level of more than one root: its roots (from 0), what became of them, and the rotation that made them its
/// components (column j the new root `roots[j]` over the old `roots`), when it was made.
pub struct Level {
    /// The level's roots, from 0.
    pub roots: Vec<usize>,
    /// What became of them, for the report.
    pub what: String,
    /// The rotation onto aligned components, if one was made.
    pub rotation: Option<Matrix<f64>>,
}

/// What `align` found: per level of more than one root, its rotation onto aligned components if any. Applied to the
/// roots wherever they are (`rotate`): the stored vectors, a solver's own distributed ones.
pub struct Alignment {
    /// The levels of more than one root.
    pub levels: Vec<Level>,
}

impl Alignment {
    /// Whether any level was rotated.
    pub fn rotates(&self) -> bool {
        self.levels.iter().any(|level| level.rotation.is_some())
    }

    /// The roots that changed, from 0.
    pub fn rotated_roots(&self) -> Vec<usize> {
        self.levels.iter().filter(|level| level.rotation.is_some()).flat_map(|level| level.roots.iter().copied()).collect()
    }

    /// The levels' rotations applied to roots stored one after the other in `data`, `length` coefficients each (the
    /// whole vectors or a rank's part of them: the combinations are coefficient by coefficient).
    pub fn rotate(&self, data: &mut [f64], length: usize) {
        for level in &self.levels {
            let Some(v) = &level.rotation else { continue };
            let old: Vec<Vec<f64>> = level.roots.iter().map(|&i| data[i * length..(i + 1) * length].to_vec()).collect();
            for (column, &target) in v.iter().zip(&level.roots) {
                let out = &mut data[target * length..(target + 1) * length];
                out.fill(0.0);
                for (&weight, old) in column.iter().zip(&old) {
                    vector_math::add_scaled_in_place(out, old, weight);
                }
            }
        }
    }

    /// The rotated roots' energies (`energies` one per root, in place): a rotated level's mean for each of its
    /// components, which are one level (the roots' own differ by less than `LEVEL_TOLERANCE`; sum_I v_j(I)^2 E_I could
    /// put them out of order). With the level's equal weights the state average is unchanged.
    pub fn rotate_energies(&self, energies: &mut [f64]) {
        for level in &self.levels {
            if level.rotation.is_none() {
                continue;
            }
            let mean = level.roots.iter().map(|&i| energies[i]).sum::<f64>() / level.roots.len() as f64;
            level.roots.iter().for_each(|&i| energies[i] = mean);
        }
    }

    /// One report line per level.
    pub fn report(&self) {
        for level in &self.levels {
            let roots: Vec<String> = level.roots.iter().map(|r| (r + 1).to_string()).collect();
            report::kv("Pure components", format!("roots {}: {}", roots.join(", "), level.what));
        }
    }
}

/// For the roots of `ci`, each degenerate level (by `energies`, its roots of equal `weights`) as a rotation onto its
/// aligned components under `group`; `active` the active orbitals (AO x active), `overlap` the AO overlap. A level
/// that is not one irrep, whose irrep has no aligned partners in the library, that the group does not map onto itself
/// or whose roots are weighted differently is left as it is, and said so.
pub fn align(group: PointGroup<'_>, overlap: &Matrix<f64>, active: &Matrix<f64>, energies: &[f64], weights: &[f64], ci: &CiVectorsOnFile) -> Result<Alignment, String> {
    let error = |e: String| format!("root components: {e}");
    let h = group.operation_count().map_err(error)?;
    let na = active.cols();
    let u = active_operations(&group, overlap, active).map_err(error)?;

    // Only levels of more than one root need anything below.
    let roots_count = ci.roots.min(energies.len());
    if (1..roots_count).all(|k| (energies[k] - energies[k - 1]).abs() >= LEVEL_TOLERANCE) {
        return Ok(Alignment { levels: Vec::new() });
    }
    // Which operations are applied to the roots: a generating set; every other one's D(R) is a product of two
    // earlier ones' (D is a representation over a level the group maps onto itself, and R acts on the CI through
    // U(R) alone, U(R1 R2) = U(R1) U(R2)).
    let how = resolve(&u);
    let blocks = orbital_blocks(&u);

    // The stored roots as determinant matrices over (alpha string, beta string), one rank, and the generators applied
    // to them: A_alpha C A_beta^T with A block-sparse (`StringMinors`).
    let dets = determinant_vectors(ci)?;
    let alpha_classes = StringClasses::of(&dets.alpha, &blocks);
    let beta_classes = StringClasses::of(&dets.beta, &blocks);
    let mut direct: Vec<Option<(StringMinors, StringMinors)>> = (0..h).map(|_| None).collect();
    for &(op, ref way) in &how {
        if matches!(way, How::Direct) {
            direct[op] = Some((StringMinors::of(&alpha_classes, &dets.alpha, &u[op], na), StringMinors::of(&beta_classes, &dets.beta, &u[op], na)));
        }
    }

    let mut levels = Vec::new();
    let mut start = 0;
    while start < roots_count {
        let mut end = start + 1;
        while end < roots_count && (energies[end] - energies[start]).abs() < LEVEL_TOLERANCE {
            end += 1;
        }
        let level: Vec<usize> = (start..end).collect();
        start = end;
        let d = level.len();
        if d == 1 {
            continue;
        }
        let left = |what: String| Level { roots: level.clone(), what, rotation: None };
        if level.iter().any(|&k| (weights[k] - weights[level[0]]).abs() > 1e-12) {
            levels.push(left("left as they are: weighted differently in the state average".to_string()));
            continue;
        }
        // D(R) over the level in the order `resolve` found the operations: the generators applied, the rest products.
        let mut d_ops: Vec<Matrix<f64>> = (0..h).map(|_| Matrix::<f64>::new(d, d)).collect();
        let mut worst = 0.0f64;
        for &(op, ref way) in &how {
            let m = match way {
                How::Identity => {
                    let mut m = Matrix::<f64>::new(d, d);
                    (0..d).for_each(|k| m[(k, k)] = 1.0);
                    m
                }
                How::Direct => {
                    let (a_alpha, a_beta) = direct[op].as_ref().expect("a generator's minors");
                    let mut m = Matrix::<f64>::new(d, d);
                    for (column, &j) in m.iter_mut().zip(&level) {
                        let image = a_beta.apply_right(&a_alpha.apply_left(&dets.roots[j]));
                        for (value, &i) in column.iter_mut().zip(&level) {
                            *value = vector_math::dot(dets.roots[i].get_data(), image.get_data());
                        }
                    }
                    m
                }
                How::Product(a, b) => d_ops[*a].matmul(&d_ops[*b]),
            };
            worst = worst.max(orthogonality_error(&m));
            d_ops[op] = m;
        }
        if worst > CLOSURE_TOLERANCE {
            levels.push(left(format!("left as they are: the group does not map the level onto itself ({worst:.1e}; an incomplete level?)")));
            continue;
        }
        let character: Vec<f64> = d_ops.iter().map(|m| (0..d).map(|k| m[(k, k)]).sum()).collect();
        let irreps = group.irreps();
        let mut found = Vec::new();
        for (k, irrep) in irreps.iter().enumerate() {
            let mut count = 0.0;
            for (op, &chi) in character.iter().enumerate() {
                count += group.character(k, op).map_err(error)? * chi;
            }
            let count = count / h as f64 / irrep.reality as f64;
            if count.round() > 0.0 {
                found.push((k, count.round() as usize, irrep.dimension, irrep.name.clone()));
            }
        }
        let [(irrep, 1, dimension, name)] = found.as_slice() else {
            let list: Vec<String> = found.iter().map(|(_, c, _, name)| format!("{c} {name}")).collect();
            levels.push(left(format!("left as they are: not one irrep ({})", list.join(" + "))));
            continue;
        };
        if *dimension != d {
            levels.push(left(format!("left as they are: {name} has dimension {dimension}, the level {d} roots")));
            continue;
        }
        // The transfer operators P_jk over the level.
        let mut gamma = vec![0.0; d * d];
        let mut transfer: Vec<Matrix<f64>> = (0..d * d).map(|_| Matrix::<f64>::new(d, d)).collect();
        let mut aligned_partners = true;
        for (op, m) in d_ops.iter().enumerate() {
            if !group.irrep_matrix(*irrep, op, &mut gamma).map_err(error)? {
                aligned_partners = false;
                break;
            }
            for (jk, p) in transfer.iter_mut().enumerate() {
                vector_math::add_scaled_in_place(p.get_data_mut(), m.get_data(), d as f64 / h as f64 * gamma[jk]);
            }
        }
        if !aligned_partners {
            levels.push(left(format!("left as they are: {name}'s partners are not aligned in the library")));
            continue;
        }
        // v_0 = P_00 e for the root e it keeps most of, then v_j = P_j0 v_0.
        let p00 = &transfer[0];
        let best = (0..d).max_by(|&a, &b| vector_math::norm(p00.get_col(a)).total_cmp(&vector_math::norm(p00.get_col(b)))).unwrap_or(0);
        let mut v0 = p00.get_col(best).to_vec();
        let norm = vector_math::norm(&v0);
        vector_math::scale_in_place(&mut v0, 1.0 / norm);
        let mut v = Matrix::<f64>::new(d, d);
        for (j, column) in v.iter_mut().enumerate() {
            transfer[j].matvec_prealloc(&v0, column);
        }
        let off = orthogonality_error(&v);
        if off > CLOSURE_TOLERANCE {
            levels.push(left(format!("left as they are: the aligned set is not orthonormal ({off:.1e})")));
            continue;
        }
        // The new roots sum_I v_j(I) |I>, applied by `Alignment::rotate`.
        levels.push(Level { roots: level, what: format!("{name}, its components aligned"), rotation: Some(v) });
    }
    Ok(Alignment { levels })
}

/// U(R) = C_act^T S (R C_act) for every operation R of `group`: its action on the active orbitals `active` (AO x
/// active), which must span a space the group maps onto itself.
fn active_operations(group: &PointGroup<'_>, overlap: &Matrix<f64>, active: &Matrix<f64>) -> Result<Vec<Matrix<f64>>, String> {
    let h = group.operation_count()?;
    let s_c = overlap.matmul(active);
    let mut u = Vec::with_capacity(h);
    let mut image = Matrix::<f64>::new(active.rows(), active.cols());
    for op in 0..h {
        group.apply_operation(op, active, &mut image)?;
        let u_op = s_c.view_transposed().matmul(&image);
        let off = orthogonality_error(&u_op);
        if off > CLOSURE_TOLERANCE {
            return Err(format!("operation {op} of {} takes the active orbitals out of their space ({off:.1e}): they are not symmetry-adapted", group.name()));
        }
        u.push(u_op);
    }
    Ok(u)
}

/// Per operation R of `group`, `<I| R |J>` between the vectors of `ci` (its roots: any vectors of its space, not
/// necessarily normalized or orthogonal), through R's action on the active orbitals `active` (AO x active,
/// symmetry-adapted; `overlap` the AO overlap): step 2 of this module's comment for every operation, the vectors in
/// determinants (CSFs expanded, which keeps their inner products). One rank. One-shot; it allocates.
pub fn operation_matrices(group: &PointGroup<'_>, overlap: &Matrix<f64>, active: &Matrix<f64>, ci: &CiVectorsOnFile) -> Result<Vec<Matrix<f64>>, String> {
    let na = active.cols();
    let u = active_operations(group, overlap, active)?;
    let blocks = orbital_blocks(&u);
    let dets = determinant_vectors(ci)?;
    let alpha_classes = StringClasses::of(&dets.alpha, &blocks);
    let beta_classes = StringClasses::of(&dets.beta, &blocks);
    let k = dets.roots.len();
    let mut out = Vec::with_capacity(u.len());
    for u_op in &u {
        let (a_alpha, a_beta) = (StringMinors::of(&alpha_classes, &dets.alpha, u_op, na), StringMinors::of(&beta_classes, &dets.beta, u_op, na));
        let mut m = Matrix::<f64>::new(k, k);
        for (column, root) in m.iter_mut().zip(&dets.roots) {
            let image = a_beta.apply_right(&a_alpha.apply_left(root));
            for (value, other) in column.iter_mut().zip(&dets.roots) {
                *value = vector_math::dot(other.get_data(), image.get_data());
            }
        }
        out.push(m);
    }
    Ok(out)
}

/// `operations` (each D(R) over the roots) with the elements between roots of different `environments` (ranges of
/// roots) set to zero: such roots are eigenstates of different Hamiltonians, not orthogonal, and their overlap must not
/// join their levels when the irreps are assigned (`PointGroup::state_irreps`).
pub fn within_environments(operations: &mut [Matrix<f64>], environments: &[std::ops::Range<usize>]) {
    let environment_of = |k: usize| environments.iter().position(|r| r.contains(&k));
    for m in operations.iter_mut() {
        for (j, column) in m.iter_mut().enumerate() {
            for (i, value) in column.iter_mut().enumerate() {
                if environment_of(i) != environment_of(j) {
                    *value = 0.0;
                }
            }
        }
    }
}

/// How an operation's D(R) is had: the identity, applied to the roots (a generator), or the product D(a) D(b) of two
/// operations resolved before it.
enum How {
    Identity,
    Direct,
    Product(usize, usize),
}

/// Every operation with how its D(R) is had, in an order where a product's factors come first: the operations whose
/// U(R) is not yet a product of earlier ones' are generators, and each new one is multiplied with every one known
/// (both orders) until the group, as U sees it, is closed. Operations of equal U(R) (one acting alike on the active
/// orbitals) come out as products with the identity.
fn resolve(u: &[Matrix<f64>]) -> Vec<(usize, How)> {
    let h = u.len();
    let mut order: Vec<(usize, How)> = Vec::with_capacity(h);
    let mut known = vec![false; h];
    let distance = |a: &Matrix<f64>, b: &Matrix<f64>| a.get_data().iter().zip(b.get_data()).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    let unresolved = |known: &[bool], target: &Matrix<f64>| (0..h).find(|&c| !known[c] && distance(&u[c], target) < CLOSURE_TOLERANCE);
    for op in 0..h {
        if known[op] {
            continue;
        }
        let identity = (0..u[op].rows()).all(|p| (0..u[op].cols()).all(|q| (u[op][(p, q)] - if p == q { 1.0 } else { 0.0 }).abs() < CLOSURE_TOLERANCE));
        known[op] = true;
        order.push((op, if identity { How::Identity } else { How::Direct }));
        // The closure of what is known: each new operation times every known one.
        let mut next = order.len() - 1;
        while next < order.len() {
            let new = order[next].0;
            next += 1;
            let mut k = 0;
            while k < order.len() {
                let old = order[k].0;
                k += 1;
                for (a, b) in [(new, old), (old, new)] {
                    let product = u[a].matmul(&u[b]);
                    if let Some(c) = unresolved(&known, &product) {
                        known[c] = true;
                        order.push((c, How::Product(a, b)));
                    }
                }
            }
        }
    }
    order
}

/// The active orbitals in blocks no operation mixes (the connected sets of U(R)'s non-zero elements over every R): a
/// block per orbital, from 0. Symmetry-adapted orbitals give a block per degenerate set (or per set of them an
/// operation permutes).
fn orbital_blocks(u: &[Matrix<f64>]) -> Vec<usize> {
    let na = u.first().map_or(0, |m| m.rows());
    let mut block: Vec<usize> = (0..na).collect();
    fn root(block: &mut [usize], mut p: usize) -> usize {
        while block[p] != p {
            block[p] = block[block[p]];
            p = block[p];
        }
        p
    }
    for m in u {
        for q in 0..na {
            for p in 0..na {
                if m[(p, q)].abs() > BLOCK_TOLERANCE {
                    let (a, b) = (root(&mut block, p), root(&mut block, q));
                    block[a.max(b)] = a.min(b);
                }
            }
        }
    }
    let roots: Vec<usize> = (0..na).map(|p| root(&mut block, p)).collect();
    let mut numbering: Vec<usize> = Vec::new();
    roots.iter().map(|r| numbering.iter().position(|x| x == r).unwrap_or_else(|| {
        numbering.push(*r);
        numbering.len() - 1
    })).collect()
}

/// Strings in classes of one occupation per orbital block: the minor det U[q, p] of strings in different classes is
/// zero (U is block-diagonal), so A is block-diagonal over the classes.
struct StringClasses {
    /// The strings (indices into the string list) of each class.
    members: Vec<Vec<usize>>,
}

impl StringClasses {
    fn of(strings: &[u64], blocks: &[usize]) -> StringClasses {
        let n_blocks = blocks.iter().max().map_or(0, |b| b + 1);
        let mut index: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut members: Vec<Vec<usize>> = Vec::new();
        for (i, &s) in strings.iter().enumerate() {
            let mut counts = vec![0u8; n_blocks];
            for (p, &b) in blocks.iter().enumerate() {
                counts[b] += (s >> p & 1) as u8;
            }
            let class = *index.entry(counts).or_insert_with(|| {
                members.push(Vec::new());
                members.len() - 1
            });
            members[class].push(i);
        }
        StringClasses { members }
    }
}

/// A(q, p) = det U[q, p] over strings, one dense block per class.
struct StringMinors<'a> {
    classes: &'a StringClasses,
    blocks: Vec<Matrix<f64>>,
}

impl<'a> StringMinors<'a> {
    fn of(classes: &'a StringClasses, strings: &[u64], u: &Matrix<f64>, na: usize) -> StringMinors<'a> {
        let orbitals_of = |s: u64| (0..na).filter(|&p| s >> p & 1 == 1).collect::<Vec<_>>();
        let k = strings.first().map_or(0, |&s| s.count_ones() as usize);
        let mut scratch = vec![0.0; k * k];
        let blocks = classes
            .members
            .iter()
            .map(|members| {
                let sets: Vec<Vec<usize>> = members.iter().map(|&i| orbitals_of(strings[i])).collect();
                let mut a = Matrix::<f64>::new(members.len(), members.len());
                for (column, p) in a.iter_mut().zip(&sets) {
                    for (value, q) in column.iter_mut().zip(&sets) {
                        for (b, &pc) in p.iter().enumerate() {
                            for (r, &qr) in q.iter().enumerate() {
                                scratch[r + k * b] = u[(qr, pc)];
                            }
                        }
                        *value = small_determinant(&mut scratch, k);
                    }
                }
                a
            })
            .collect();
        StringMinors { classes, blocks }
    }

    /// A C (the strings `C`'s rows).
    fn apply_left(&self, c: &Matrix<f64>) -> Matrix<f64> {
        let mut out = Matrix::<f64>::new(c.rows(), c.cols());
        for (members, a) in self.classes.members.iter().zip(&self.blocks) {
            let mut rows = Matrix::<f64>::new(members.len(), c.cols());
            for (target, source) in rows.iter_mut().zip(c.iter()) {
                for (t, &i) in target.iter_mut().zip(members) {
                    *t = source[i];
                }
            }
            let image = a.matmul(&rows);
            for (source, target) in image.iter().zip(out.iter_mut()) {
                for (&value, &i) in source.iter().zip(members) {
                    target[i] = value;
                }
            }
        }
        out
    }

    /// C A^T (the strings `C`'s columns).
    fn apply_right(&self, c: &Matrix<f64>) -> Matrix<f64> {
        let mut out = Matrix::<f64>::new(c.rows(), c.cols());
        for (members, a) in self.classes.members.iter().zip(&self.blocks) {
            let mut columns = Matrix::<f64>::new(c.rows(), members.len());
            for (target, &j) in columns.iter_mut().zip(members) {
                target.copy_from_slice(c.get_col(j));
            }
            let image = columns.matmul(&a.view_transposed());
            for (source, &j) in image.iter().zip(members) {
                out.get_col_mut(j).copy_from_slice(source);
            }
        }
        out
    }
}

/// The stored roots as determinant matrices (alpha strings x beta strings, in `alpha` and `beta` order).
struct Determinants {
    alpha: Vec<u64>,
    beta: Vec<u64>,
    roots: Vec<Matrix<f64>>,
}

/// `ci`'s roots in determinants, through a one-rank engine of its space (CSFs expanded in their M_s = S sector).
fn determinant_vectors(ci: &CiVectorsOnFile) -> Result<Determinants, String> {
    let two_ms = if ci.csfs { ci.two_s as i64 } else { ci.two_ms };
    let space = CiSpace::cas(ci.n_electrons, ci.n_orbitals, ci.two_s + 1)?.with_ms(two_ms)?;
    let single = Communicator::single();
    let n = ci.n_orbitals;
    let (h, eri) = (Matrix::<f64>::new(n, n), Array4D::<f64>::new(n, n, n, n));
    let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);
    let (keys, vectors) = if ci.csfs {
        let mut engine = CsfEngine::new(&space, &single)?;
        let bound = engine.bind(&hamiltonian)?;
        let csf = read_roots(&bound, ci)?;
        let det = bound.determinants();
        let mut keys = vec![0u64; 3 * det.local_dimension()];
        det.basis_keys(&mut keys)?;
        let mut vectors = Vec::with_capacity(csf.len());
        for c in &csf {
            let mut out = vec![0.0; det.local_dimension()];
            bound.expand(c, &mut out)?;
            vectors.push(out);
        }
        (keys, vectors)
    } else {
        let mut engine = DeterminantEngine::new(&space, CiBasis::Determinants, &single)?;
        let bound = engine.bind(&hamiltonian)?;
        let vectors = read_roots(&bound, ci)?;
        let mut keys = vec![0u64; 3 * bound.local_dimension()];
        bound.basis_keys(&mut keys)?;
        (keys, vectors)
    };
    let index = |strings: &mut Vec<u64>, map: &mut HashMap<u64, usize>, s: u64| -> usize {
        *map.entry(s).or_insert_with(|| {
            strings.push(s);
            strings.len() - 1
        })
    };
    let (mut alpha, mut beta, mut alpha_at, mut beta_at) = (Vec::new(), Vec::new(), HashMap::new(), HashMap::new());
    let places: Vec<(usize, usize)> = keys.chunks_exact(3).map(|key| (index(&mut alpha, &mut alpha_at, key[0]), index(&mut beta, &mut beta_at, key[1]))).collect();
    let roots = vectors
        .iter()
        .map(|v| {
            let mut m = Matrix::<f64>::new(alpha.len(), beta.len());
            for (&value, &(a, b)) in v.iter().zip(&places) {
                m[(a, b)] = value;
            }
            m
        })
        .collect();
    Ok(Determinants { alpha, beta, roots })
}

/// `ci`'s roots in the order of `bound`'s basis (one rank).
fn read_roots<H: CiHamiltonian>(bound: &H, ci: &CiVectorsOnFile) -> Result<Vec<Vec<f64>>, String> {
    let StoredFit::Positions(positions) = fit_stored(bound, ci)? else {
        return Err("root components: the stored vectors do not fit their own space".to_string());
    };
    Ok((0..ci.roots).map(|k| positions.iter().map(|&i| ci.root(k)[i]).collect()).collect())
}

/// The largest element of M^T M - 1.
fn orthogonality_error(m: &Matrix<f64>) -> f64 {
    let g = m.view_transposed().matmul(m);
    let mut worst = 0.0f64;
    for (k, column) in g.iter().enumerate() {
        for (i, &value) in column.iter().enumerate() {
            worst = worst.max((value - if i == k { 1.0 } else { 0.0 }).abs());
        }
    }
    worst
}

/// The determinant of the k x k column-major `a` (overwritten), by elimination with partial pivoting.
/// The minors of an orbital transformation are determinants of small matrices.
fn small_determinant(a: &mut [f64], k: usize) -> f64 {
    let mut det = 1.0;
    for c in 0..k {
        let pivot = (c..k).max_by(|&x, &y| a[x + k * c].abs().total_cmp(&a[y + k * c].abs())).unwrap_or(c);
        if a[pivot + k * c] == 0.0 {
            return 0.0;
        }
        if pivot != c {
            for col in 0..k {
                a.swap(pivot + k * col, c + k * col);
            }
            det = -det;
        }
        let p = a[c + k * c];
        det *= p;
        for r in c + 1..k {
            let factor = a[r + k * c] / p;
            for col in c..k {
                a[r + k * col] -= factor * a[c + k * col];
            }
        }
    }
    det
}
