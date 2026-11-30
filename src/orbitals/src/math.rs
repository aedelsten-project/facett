// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The orbital-space linear algebra several crates share (the SCF, the correlated stages, the gradients, the orbital
// files): none of it is specific to one method or one spin case.

use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut};

use aedelsten::arrays::matrix::{ColumnFactor, Factor};

use aedelsten::arrays::vector_math;

use crate::SpinOrbitals;

/// Builds the AO -> orthonormal-basis transform X from the AO overlap matrix, dropping any eigendirection whose
/// eigenvalue falls at or below `linear_dependency_threshold`.
///
/// X = U diag(s^-1/2) over the overlap's eigendirections whose eigenvalue s is above the threshold; each eigenvalue is
/// tested, so X does not depend on the order the eigensolver returns them in.
pub fn form_orthonormal_basis(overlap: &Matrix<f64>, linear_dependency_threshold: f64) -> Result<Matrix<f64>, String> {
    let n = overlap.rows();
    let (eigenvalues, eigenvectors) = overlap.eigenvectors();

    let ndim = eigenvalues.iter().filter(|&&ev| ev > linear_dependency_threshold).count();

    if ndim != n {
        // Every rank computes this from an identical overlap matrix; report::warn only speaks on rank 0.
        report::warn(format!("linear dependency in the basis set: reducing the number of basis functions from {n} to {ndim}"));
        if ndim == 0 {
            return Err("No valid basis functions remaining after linear-dependency reduction.".to_string());
        }
    } else {
        report::kv("Linear dependencies", "none");
    }

    let mut x = Matrix::<f64>::new(n, ndim);
    let mut col = 0;
    for (j, &eigenvalue) in eigenvalues.iter().enumerate() {
        if eigenvalue > linear_dependency_threshold {
            let scale = 1.0 / eigenvalue.sqrt();
            let src = eigenvectors.get_col(j);
            let dst = x.get_col_mut(col);
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = s * scale;
            }
            col += 1;
        }
    }
    Ok(x)
}

/// P = C * diag(occ) * C^T, written into `p_out`, using `c_scaled`/`c_t` as
/// scratch (both must already be sized to match `c`'s shape and its
/// transpose respectively -- see RestrictedScratch/UnrestrictedScratch).
/// Every element of `c_scaled`/`c_t`/`p_out` is overwritten before it's
/// read, so it's safe to pass in scratch left over from a previous call
/// (this iteration's, or -- for the unrestricted alpha/beta pair -- the
/// other spin channel's).
pub fn density_from_coefficients_into(
    c: &Matrix<f64>,
    occ: &[f64],
    c_scaled: &mut Matrix<f64>,
    c_t: &mut Matrix<f64>,
    p_out: &mut Matrix<f64>,
) {
    c_scaled.get_data_mut().copy_from_slice(c.get_data());
    for (col, &o) in c_scaled.iter_col_mut().zip(occ.iter()) {
        for v in col.iter_mut() {
            *v *= o;
        }
    }
    c.transpose_prealloc(c_t);
    c_scaled.matmul_prealloc(c_t, p_out);
}

/// Column-wise dot products of two equally-shaped column-major matrices: entry `i` is
/// `sum_r a[r, i] * b[r, i]`. With `b = F * a` this is the diagonal of `a^T F a`, i.e. the
/// orbital energy `c_i^T F c_i` of each column `c_i` of `a`.
pub fn column_dot_products(a: &Matrix<f64>, b: &Matrix<f64>) -> Box<[f64]> {
    debug_assert_eq!(a.rows(), b.rows());
    debug_assert_eq!(a.cols(), b.cols());
    let n = a.rows();
    a.get_data()
        .chunks_exact(n)
        .zip(b.get_data().chunks_exact(n))
        .map(|(col_a, col_b)| col_a.iter().zip(col_b).map(|(x, y)| x * y).sum())
        .collect()
}

/// The orbitals of a guess Fock matrix (the model Fockian, or the core Hamiltonian) for a stage that starts without an
/// SCF: `fock` diagonalized in the orthonormal basis `x` (AO x ndim, from `form_orthonormal_basis`), so `C = X U` with
/// the eigenvalues ascending as the energies, and aufbau occupations for `n_electrons` (2 per orbital from the lowest,
/// a single electron in the last for an odd count).
pub fn guess_orbitals(fock: &Matrix<f64>, x: &Matrix<f64>, n_electrons: usize) -> Result<SpinOrbitals, String> {
    let ndim = x.cols();
    if n_electrons > 2 * ndim {
        return Err(format!("{n_electrons} electrons do not fit in {ndim} orbitals"));
    }
    let (energies, vectors) = fock.congruence_transform(x).eigenvectors();
    let occupations: Box<[f64]> = (0..ndim).map(|j| (n_electrons.saturating_sub(2 * j)).min(2) as f64).collect();
    Ok(SpinOrbitals { orbitals: x.matmul(&vectors), occupations, energies, labels: None })
}

/// Orbitals of another basis projected onto this one (`project_orbital_spaces`): `orbitals` AO x ndim, orthonormal in
/// this basis; column `k` came from column `origin[k]` of the old set, or (`None`) completes the space, with its
/// energy `complement_energies[k - kept]` (the operator's eigenvalue in the complement, ascending).
pub struct ProjectedOrbitals {
    /// The orbitals, AO x ndim, orthonormal in this basis.
    pub orbitals: Matrix<f64>,
    /// Per column, the column of the other set it came from; `None` for the complement.
    pub origin: Vec<Option<usize>>,
    /// The complement's energies, ascending.
    pub complement_energies: Vec<f64>,
    /// The last space was too nearly linearly dependent in this basis (or larger than what is left of it) and was
    /// replaced by the complement.
    pub last_space_replaced: bool,
}

/// A space's projected orbitals count as linearly dependent when the smallest eigenvalue of their overlap, after the
/// earlier spaces are projected out, is below this.
const PROJECTED_SPACE_DEPENDENCY: f64 = 1e-6;

/// The orbitals `c_a` of another basis (AO_A x m) projected onto this basis space by space, so that each space spans
/// as nearly as it can what it spanned before and the spaces stay orthogonal: in the orthonormal basis `x` (AO x ndim,
/// `form_orthonormal_basis`), `M = X^T S_BA C_A` (`s_ba`: AO x AO_A, `<this|other>`); then for each space of
/// `spaces` in turn (column indices of `c_a`, in the order wanted, e.g. doubly occupied, active, secondary) its
/// columns with the earlier spaces projected out, Loewdin-orthonormalized among themselves (each orbital stays as
/// near its old self as orthonormality allows); then the complement of everything, to ndim columns, as the
/// eigenvectors of `complement_operator` (AO, symmetric) within it, ascending. Any orthonormal basis of the complement
/// would do for the spaces, but an arbitrary one mixes irreps; an operator's eigenvectors are symmetry-adapted when the
/// operator is totally symmetric (the one-electron Hamiltonian) and the projected spaces are (both bases symmetric,
/// the old orbitals adapted), and come with energies.
/// Projecting space by space rather than all at once is what keeps an active orbital from taking inactive character.
/// The last space may fail to fit (more orbitals than the basis has left, or nearly dependent): it is then replaced by
/// the complement and `last_space_replaced` says so; any other space failing is an error. Columns out: the spaces in
/// order, then the complement. One-shot.
pub fn project_orbital_spaces(x: &Matrix<f64>, s_ba: &Matrix<f64>, c_a: &Matrix<f64>, spaces: &[&[usize]], complement_operator: &Matrix<f64>) -> Result<ProjectedOrbitals, String> {
    let ndim = x.cols();
    let m = x.view_transposed().matmul(&s_ba.matmul(c_a)); // ndim x m
    let mut q = Matrix::<f64>::new(ndim, ndim);
    let mut origin = Vec::with_capacity(ndim);
    let mut last_space_replaced = false;
    for (s, space) in spaces.iter().enumerate() {
        let (done, k) = (origin.len(), space.len());
        if k == 0 {
            continue;
        }
        let is_last = s + 1 == spaces.len();
        if done + k > ndim {
            if is_last {
                last_space_replaced = true;
                break;
            }
            return Err(format!("{} orbitals do not fit in the {ndim} of this basis", done + k));
        }
        let mut block = Matrix::<f64>::new(ndim, k);
        for (column, &j) in block.iter_mut().zip(space.iter()) {
            column.copy_from_slice(m.get_col(j));
        }
        if done > 0 {
            let earlier = q.view_columns(0..done);
            let along = earlier.view_transposed().matmul(&block);
            earlier.matmul_scaled_prealloc(&along, &mut block, -1.0, 1.0);
        }
        let (values, vectors) = block.view_transposed().matmul(&block).eigenvectors();
        if values[0] < PROJECTED_SPACE_DEPENDENCY {
            if is_last {
                last_space_replaced = true;
                break;
            }
            return Err(format!("space {} of the projected orbitals is (nearly) linearly dependent in this basis (smallest overlap eigenvalue {:.2e})", s + 1, values[0]));
        }
        // G^(-1/2) = V diag(g^(-1/2)) V^T.
        let mut scaled = vectors.clone();
        for (column, &g) in scaled.iter_mut().zip(values.iter()) {
            column.iter_mut().for_each(|v| *v /= g.sqrt());
        }
        let inverse_root = scaled.matmul(&vectors.view_transposed());
        block.matmul_prealloc(&inverse_root, &mut q.view_columns_mut(done..done + k));
        origin.extend(space.iter().map(|&j| Some(j)));
    }
    let done = origin.len();
    let mut complement_energies = Vec::new();
    if done < ndim {
        // A basis B of the complement: eigenvectors of 1 - Q Q^T with eigenvalue 1, the last ndim - done (ascending
        // order); any rotation of it, so then the operator's eigenvectors within it, B U.
        let mut complement_projector = Matrix::<f64>::new(ndim, ndim);
        let placed = q.view_columns(0..done);
        placed.matmul_scaled_prealloc(&placed.view_transposed(), &mut complement_projector, -1.0, 0.0);
        for (j, column) in complement_projector.iter_mut().enumerate() {
            column[j] += 1.0;
        }
        let (_, vectors) = complement_projector.eigenvectors();
        let b = vectors.view_columns(done..ndim);
        let operator = complement_operator.congruence_transform(x); // X^T h X
        let in_complement = b.view_transposed().matmul(&operator.matmul(&b));
        let (energies, rotation) = in_complement.eigenvectors();
        b.matmul_prealloc(&rotation, &mut q.view_columns_mut(done..ndim));
        complement_energies = energies.to_vec();
        origin.resize(ndim, None);
    }
    Ok(ProjectedOrbitals { orbitals: x.matmul(&q), origin, complement_energies, last_space_replaced })
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixView;

    /// A random overlap of `n` functions (symmetric positive definite, unit diagonal-ish) and a sub-block picker.
    fn overlap(n: usize, seed: &mut u64) -> Matrix<f64> {
        let mut next = || {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut a = Matrix::<f64>::new(n, n);
        a.get_data_mut().iter_mut().for_each(|v| *v = 0.3 * next());
        let mut s = a.view_transposed().matmul(&a);
        for (j, column) in s.iter_mut().enumerate() {
            column[j] += 1.0;
        }
        s
    }

    fn block(s: &Matrix<f64>, rows: &[usize], cols: &[usize]) -> Matrix<f64> {
        let mut out = Matrix::<f64>::new(rows.len(), cols.len());
        for (column, &j) in out.iter_mut().zip(cols) {
            for (v, &i) in column.iter_mut().zip(rows) {
                *v = s[(i, j)];
            }
        }
        out
    }

    fn max_abs_diff(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        a.get_data().iter().zip(b.get_data()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    fn assert_orthonormal(c: &Matrix<f64>, s: &Matrix<f64>) {
        let metric = c.view_transposed().matmul(&s.matmul(c));
        for (j, column) in metric.iter().enumerate() {
            for (i, &v) in column.iter().enumerate() {
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-10, "C^T S C ({i}, {j}) = {v}");
            }
        }
    }

    /// Orbitals of a basis contained in this one come back exactly, in the spaces' order, completed to this basis.
    #[test]
    fn orbitals_of_a_contained_basis_are_reproduced_exactly() {
        let mut seed = 7;
        let s = overlap(9, &mut seed);
        let old: Vec<usize> = (0..6).collect();
        let new: Vec<usize> = (0..9).collect();
        let (s_bb, s_ba, s_aa) = (s.clone(), block(&s, &new, &old), block(&s, &old, &old));
        let c_a = form_orthonormal_basis(&s_aa, 1e-10).unwrap();
        let x = form_orthonormal_basis(&s_bb, 1e-10).unwrap();
        let projected = project_orbital_spaces(&x, &s_ba, &c_a, &[&[0, 1], &[3, 2], &[4, 5]], &s_bb).unwrap();
        assert!(!projected.last_space_replaced);
        assert_eq!(projected.origin, vec![Some(0), Some(1), Some(3), Some(2), Some(4), Some(5), None, None, None]);
        let e = &projected.complement_energies;
        assert!(e.len() == 3 && e.windows(2).all(|w| w[0] <= w[1]), "the complement's energies, ascending: {e:?}");
        let c = &projected.orbitals;
        assert_orthonormal(c, &s_bb);
        for (k, origin) in projected.origin.iter().enumerate().take(6) {
            let j = origin.unwrap();
            let embedded: Vec<f64> = (0..9).map(|mu| if mu < 6 { c_a[(mu, j)] } else { 0.0 }).collect();
            let difference = c.get_col(k).iter().zip(&embedded).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(difference < 1e-10, "orbital {j} moved by {difference}");
        }
    }

    /// From a basis that only partly overlaps this one: the result is orthonormal, each space spans what its old
    /// orbitals project onto (after the earlier spaces), each space is the Loewdin choice (`Q^T M` symmetric), and a
    /// last space that does not fit is replaced by the complement.
    #[test]
    fn spaces_are_projected_in_order_and_a_last_space_that_does_not_fit_is_replaced() {
        let mut seed = 11;
        let s = overlap(13, &mut seed);
        let new: Vec<usize> = (0..9).collect();
        let old: Vec<usize> = (0..6).chain(9..13).collect();
        let (s_bb, s_ba, s_aa) = (block(&s, &new, &new), block(&s, &new, &old), block(&s, &old, &old));
        let c_a = form_orthonormal_basis(&s_aa, 1e-10).unwrap();
        let x = form_orthonormal_basis(&s_bb, 1e-10).unwrap();
        let (doubly, active, secondary): (&[usize], &[usize], Vec<usize>) = (&[0, 1, 2], &[3, 4], (5..10).collect());
        let projected = project_orbital_spaces(&x, &s_ba, &c_a, &[doubly, active, &secondary], &s_bb).unwrap();
        assert!(projected.last_space_replaced, "10 old orbitals do not fit 9 functions");
        assert_eq!(projected.origin[..5], [Some(0), Some(1), Some(2), Some(3), Some(4)]);
        assert!(projected.origin[5..].iter().all(Option::is_none));
        let c = &projected.orbitals;
        assert_orthonormal(c, &s_bb);
        // In the orthonormal basis: Q = X^-1 C = X^T S C, M = X^T S_BA C_A.
        let q = x.view_transposed().matmul(&s_bb.matmul(c));
        let m = x.view_transposed().matmul(&s_ba.matmul(&c_a));
        let (q_d, q_a) = (q.view_columns(0..3), q.view_columns(3..5));
        let (m_d, m_a) = (m.view_columns(0..3), m.view_columns(3..5));
        // The doubly occupied space spans the projected doubly occupied orbitals; Q_d^T M_d symmetric (Loewdin).
        let residual = |q_s: &MatrixView<'_, f64>, m_s: &MatrixView<'_, f64>| {
            let mut r = Matrix::<f64>::new(m_s.rows(), m_s.cols());
            r.get_data_mut().copy_from_slice(m_s.get_data());
            q_s.matmul_scaled_prealloc(&q_s.view_transposed().matmul(m_s), &mut r, -1.0, 1.0);
            r.get_data().iter().fold(0.0f64, |a, v| a.max(v.abs()))
        };
        assert!(residual(&q_d, &m_d) < 1e-10);
        let overlap_d = q_d.view_transposed().matmul(&m_d);
        assert!(max_abs_diff(&overlap_d, &overlap_d.transpose()) < 1e-10);
        // The active space spans the projected active orbitals with the doubly occupied space taken out.
        let q_da = q.view_columns(0..5);
        assert!(residual(&q_da, &m_a) < 1e-10);
        let mut m_a_out = Matrix::<f64>::new(9, 2);
        m_a_out.get_data_mut().copy_from_slice(m_a.get_data());
        q_d.matmul_scaled_prealloc(&q_d.view_transposed().matmul(&m_a), &mut m_a_out, -1.0, 1.0);
        let overlap_a = q_a.view_transposed().matmul(&m_a_out);
        assert!(max_abs_diff(&overlap_a, &overlap_a.transpose()) < 1e-10);
    }
}

/// Occupations closer than this are one group: orbitals of equal occupation can be rotated among
/// themselves without changing the density.
const SAME_OCCUPATION: f64 = 1e-10;

/// The canonical form of converged orbitals: `fock_ao` (the Fock matrix built from exactly these
/// orbitals and occupations) diagonalized within each group of equal occupation, so the density,
/// and with it the energy, is unchanged. Returned most occupied group first, each group in
/// ascending orbital energy, with the eigenvalues as the energies: occupied orbitals come first
/// and the energies are those of a Fock operator, as MP2 and CASSCF's starting orbitals assume.
pub fn canonical_orbitals(orbitals: &Matrix<f64>, occupations: &[f64], fock_ao: &Matrix<f64>) -> (Matrix<f64>, Box<[f64]>, Box<[f64]>) {
    let (n, ndim) = (orbitals.rows(), orbitals.cols());
    let fock_mo = orbitals.transpose().matmul(&fock_ao.matmul(orbitals));
    // Columns by descending occupation (stable, so equal occupations keep the solver's order).
    let mut order: Vec<usize> = (0..ndim).collect();
    order.sort_by(|&a, &b| occupations[b].total_cmp(&occupations[a]));
    let mut canonical = Matrix::<f64>::new(n, ndim);
    let mut energies = vec![0.0; ndim];
    let mut sorted_occupations = vec![0.0; ndim];
    let mut start = 0;
    while start < ndim {
        let occupation = occupations[order[start]];
        let end = start + order[start..].iter().take_while(|&&j| (occupations[j] - occupation).abs() < SAME_OCCUPATION).count();
        let group = &order[start..end];
        let k = group.len();
        let mut block = Matrix::<f64>::new(k, k);
        for (b, &j) in group.iter().enumerate() {
            for (a, &i) in group.iter().enumerate() {
                block[(a, b)] = 0.5 * (fock_mo[(i, j)] + fock_mo[(j, i)]);
            }
        }
        // dsyev: ascending eigenvalues, eigenvectors as columns.
        let (values, vectors) = block.eigenvectors();
        for c in 0..k {
            let out = canonical.get_col_mut(start + c);
            for (a, &i) in group.iter().enumerate() {
                let weight = vectors[(a, c)];
                for (o, x) in out.iter_mut().zip(orbitals.get_col(i)) {
                    *o += weight * x;
                }
            }
            energies[start + c] = values[c];
            sorted_occupations[start + c] = occupation;
        }
        start = end;
    }
    (canonical, energies.into_boxed_slice(), sorted_occupations.into_boxed_slice())
}

#[cfg(test)]
mod canonical_tests {
    use super::*;

    /// A random symmetric Fock matrix, an orthonormal (in the plain metric) set of orbitals mixed
    /// within each occupation and shuffled: the canonical set must diagonalize the Fock matrix
    /// within each occupation group, keep the density, and come out ordered.
    #[test]
    fn canonical_orbitals_diagonalize_within_occupations_and_keep_the_density() {
        let n = 7;
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut fock = Matrix::<f64>::new(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = next() + if i == j { i as f64 } else { 0.0 };
                fock[(i, j)] = v;
                fock[(j, i)] = v;
            }
        }
        // Orthonormal orbitals: eigenvectors of another random symmetric matrix.
        let mut other = Matrix::<f64>::new(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = next();
                other[(i, j)] = v;
                other[(j, i)] = v;
            }
        }
        let (_, orbitals) = other.eigenvectors();
        let occupations = [0.0, 2.0, 1.0, 2.0, 0.0, 2.0, 0.0];
        let (canonical, energies, sorted) = canonical_orbitals(&orbitals, &occupations, &fock);
        assert_eq!(&*sorted, &[2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0]);
        // Diagonal within each group, the diagonal being the energies, ascending within a group.
        let fock_mo = canonical.transpose().matmul(&fock.matmul(&canonical));
        for i in 0..n {
            assert!((fock_mo[(i, i)] - energies[i]).abs() < 1e-12);
            for j in 0..n {
                if i != j && sorted[i] == sorted[j] {
                    assert!(fock_mo[(i, j)].abs() < 1e-12, "F[{i},{j}] = {}", fock_mo[(i, j)]);
                }
            }
            if i > 0 && sorted[i] == sorted[i - 1] {
                assert!(energies[i] >= energies[i - 1]);
            }
        }
        // The density is unchanged.
        let density = |c: &Matrix<f64>, occ: &[f64]| {
            let mut d = Matrix::<f64>::new(n, n);
            for (k, &o) in occ.iter().enumerate() {
                for i in 0..n {
                    for j in 0..n {
                        d[(i, j)] += o * c[(i, k)] * c[(j, k)];
                    }
                }
            }
            d
        };
        let (before, after) = (density(&orbitals, &occupations), density(&canonical, &sorted));
        for (a, b) in before.get_data().iter().zip(after.get_data()) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}

#[cfg(test)]
mod guess_tests {
    use super::*;

    /// A random symmetric positive definite overlap and a random symmetric Fock matrix: the guess orbitals are
    /// orthonormal in the overlap, diagonalize the Fock matrix with the energies ascending on the diagonal, and are
    /// filled from the bottom.
    #[test]
    fn guess_orbitals_diagonalize_the_fock_matrix_in_the_orthonormal_basis_and_fill_from_the_bottom() {
        let n = 6;
        let mut seed = 2024u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut a = Matrix::<f64>::new(n, n);
        let mut fock = Matrix::<f64>::new(n, n);
        for column in a.iter_mut() {
            column.iter_mut().for_each(|v| *v = 0.3 * next());
        }
        for j in 0..n {
            a[(j, j)] += 1.0;
            for i in 0..=j {
                let v = next();
                fock[(i, j)] = v;
                fock[(j, i)] = v;
            }
        }
        let overlap = a.transpose().matmul(&a);
        let x = form_orthonormal_basis(&overlap, 1e-8).unwrap();
        let guess = guess_orbitals(&fock, &x, 7).unwrap();
        assert_eq!(&*guess.occupations, &[2.0, 2.0, 2.0, 1.0, 0.0, 0.0]);
        assert!(guess.energies.windows(2).all(|w| w[0] <= w[1]), "ascending: {:?}", guess.energies);
        let metric = overlap.congruence_transform(&guess.orbitals);
        let f_mo = fock.congruence_transform(&guess.orbitals);
        for j in 0..n {
            for i in 0..n {
                let unit = if i == j { 1.0 } else { 0.0 };
                assert!((metric[(i, j)] - unit).abs() < 1e-10, "C^T S C [{i},{j}] = {}", metric[(i, j)]);
                assert!((f_mo[(i, j)] - unit * guess.energies[i]).abs() < 1e-10, "C^T F C [{i},{j}] = {}", f_mo[(i, j)]);
            }
        }
        assert!(guess_orbitals(&fock, &x, 13).is_err(), "13 electrons in 6 orbitals");
    }
}

/// `U = exp(kappa)` for antisymmetric `kappa` (an orbital rotation, `C <- C U`), exactly: with `kappa^T kappa =
/// W diag(theta^2) W^T` (symmetric, positive semidefinite, commuting with kappa), the even part of the series is
/// `W cos(theta) W^T` and the odd part `W (sin(theta)/theta) W^T kappa`, so U is orthogonal to rounding for any size of
/// rotation. Every buffer is allocated once in `new` (a CASSCF rotates once per macro-iteration).
pub struct OrbitalRotation {
    a: Matrix<f64>,
    values: Vec<f64>,
    w: Matrix<f64>,
    work: Vec<f64>,
    scaled: Matrix<f64>,
    even: Matrix<f64>,
    odd: Matrix<f64>,
}

impl OrbitalRotation {
    /// The bytes `new` allocates, for memory plans.
    pub fn bytes(n: usize) -> usize {
        8 * (5 * n * n + n + aedelsten::arrays::matrix::eigenvectors_work_len(n))
    }

    /// The rotation of `n` orbitals, its buffers allocated.
    pub fn new(n: usize) -> OrbitalRotation {
        let square = || Matrix::<f64>::new(n, n);
        OrbitalRotation {
            a: square(),
            values: vec![0.0; n],
            w: square(),
            work: vec![0.0; aedelsten::arrays::matrix::eigenvectors_work_len(n)],
            scaled: square(),
            even: square(),
            odd: square(),
        }
    }

    /// `exp(kappa)` into `u` (both n x n; `kappa` antisymmetric).
    pub fn exp_into(&mut self, kappa: &Matrix<f64>, u: &mut Matrix<f64>) -> Result<(), String> {
        kappa.view_transposed().matmul_prealloc(kappa, &mut self.a);
        if !self.a.eigenvectors_prealloc(&mut self.values, &mut self.w, &mut self.work) {
            return Err("orbital rotation: the eigendecomposition of kappa^T kappa failed".to_string());
        }
        // Even part: W cos(theta) W^T.
        let theta = |value: f64| value.max(0.0).sqrt();
        for ((scaled, w), &value) in self.scaled.iter_mut().zip(self.w.iter()).zip(&self.values) {
            let c = theta(value).cos();
            scaled.iter_mut().zip(w).for_each(|(s, x)| *s = c * x);
        }
        self.scaled.matmul_prealloc(&self.w.view_transposed(), u);
        // Odd part: W (sin(theta)/theta) W^T kappa.
        for ((scaled, w), &value) in self.scaled.iter_mut().zip(self.w.iter()).zip(&self.values) {
            let t = theta(value);
            let sinc = if t < 1e-6 { 1.0 - t * t / 6.0 } else { t.sin() / t };
            scaled.iter_mut().zip(w).for_each(|(s, x)| *s = sinc * x);
        }
        self.scaled.matmul_prealloc(&self.w.view_transposed(), &mut self.even);
        self.even.matmul_prealloc(kappa, &mut self.odd);
        u.add_in_place(&self.odd);
        Ok(())
    }
}

/// Löwdin re-orthonormalization of orbitals in the AO metric against the drift that accumulates over many rotations,
/// with the first `fixed` orbitals held exactly (frozen orbitals, which are never rotated): the others first lose their
/// components along the fixed ones, `C_r <- C_r - C_f (C_f^T S C_r)`, then become the nearest orthonormal set in their
/// own span, `C_b <- C_b (C_b^T S C_b)^(-1/2)`, one block `b` per supersymmetry label (all of them one block without
/// labels), never across labels: orbitals of different labels are orthogonal by symmetry, so only rounding couples
/// them, and mixing them to remove it would break the labels. Löwdin keeps each block's span, so orbitals outside the
/// set (deleted ones) stay orthogonal to it. Every buffer is allocated once in `new` (n basis functions, m orbitals,
/// `fixed` of them held).
pub struct Orthonormalizer {
    fixed: usize,
    /// `S C_f` and `C_f^T S C_r`, for the projection.
    s_fixed: Matrix<f64>,
    projection: Matrix<f64>,
    correction: Matrix<f64>,
    blocks: Vec<LowdinBlock>,
}

/// One label's orbitals (columns of the set, past the fixed ones), gathered for their Löwdin step.
struct LowdinBlock {
    columns: Vec<usize>,
    gathered: Matrix<f64>,
    metric: Matrix<f64>,
    half: Matrix<f64>,
    values: Vec<f64>,
    w: Matrix<f64>,
    work: Vec<f64>,
    scaled: Matrix<f64>,
    inverse_root: Matrix<f64>,
    orthonormal: Matrix<f64>,
}

impl LowdinBlock {
    fn new(n: usize, columns: Vec<usize>) -> LowdinBlock {
        let k = columns.len();
        LowdinBlock {
            columns,
            gathered: Matrix::new(n, k),
            metric: Matrix::new(k, k),
            half: Matrix::new(n, k),
            values: vec![0.0; k],
            w: Matrix::new(k, k),
            work: vec![0.0; aedelsten::arrays::matrix::eigenvectors_work_len(k)],
            scaled: Matrix::new(k, k),
            inverse_root: Matrix::new(k, k),
            orthonormal: Matrix::new(n, k),
        }
    }

    fn apply(&mut self, overlap: &Matrix<f64>, orbitals: &mut Matrix<f64>) -> Result<(), String> {
        for (gathered, &j) in self.gathered.iter_mut().zip(&self.columns) {
            gathered.copy_from_slice(orbitals.get_col(j));
        }
        overlap.congruence_transform_prealloc(&self.gathered, &mut self.half, &mut self.metric);
        if !self.metric.eigenvectors_prealloc(&mut self.values, &mut self.w, &mut self.work) {
            return Err("orthonormalization: the eigendecomposition of C^T S C failed".to_string());
        }
        for ((scaled, w), &value) in self.scaled.iter_mut().zip(self.w.iter()).zip(&self.values) {
            if !(value > 0.0) {
                return Err(format!("orthonormalization: the orbitals are linearly dependent (C^T S C has eigenvalue {value:e})"));
            }
            let factor = 1.0 / value.sqrt();
            scaled.iter_mut().zip(w).for_each(|(s, x)| *s = factor * x);
        }
        self.scaled.matmul_prealloc(&self.w.view_transposed(), &mut self.inverse_root);
        self.gathered.matmul_prealloc(&self.inverse_root, &mut self.orthonormal);
        for (orthonormal, &j) in self.orthonormal.iter().zip(&self.columns) {
            orbitals.get_col_mut(j).copy_from_slice(orthonormal);
        }
        Ok(())
    }
}

impl Orthonormalizer {
    /// The bytes `new` allocates with the others in one block (`labels` `None`), for memory plans; labels split it
    /// into smaller blocks, which take less.
    pub fn bytes(n: usize, m: usize, fixed: usize) -> usize {
        let k = m - fixed;
        let block = 3 * n * k + 4 * k * k + k + aedelsten::arrays::matrix::eigenvectors_work_len(k);
        8 * (n * fixed + fixed * k + n * k + block) + 8 * k + size_of::<LowdinBlock>()
    }

    /// For n basis functions and m orbitals, the first `fixed` held; `labels` (one per orbital) split the others into
    /// blocks by label, `None` keeps them one block.
    pub fn new(n: usize, m: usize, fixed: usize, labels: Option<&[i32]>) -> Orthonormalizer {
        assert!(fixed <= m, "{fixed} fixed of {m} orbitals");
        let mut groups: Vec<(i32, Vec<usize>)> = Vec::new();
        for j in fixed..m {
            let label = labels.map_or(0, |l| l[j]);
            match groups.iter_mut().find(|(l, _)| *l == label) {
                Some((_, columns)) => columns.push(j),
                None => groups.push((label, vec![j])),
            }
        }
        Orthonormalizer {
            fixed,
            s_fixed: Matrix::new(n, fixed),
            projection: Matrix::new(fixed, m - fixed),
            correction: Matrix::new(n, m - fixed),
            blocks: groups.into_iter().map(|(_, columns)| LowdinBlock::new(n, columns)).collect(),
        }
    }

    /// `orbitals` (n x m) made orthonormal in `overlap` (n x n), in place, the first `fixed` untouched (they must be
    /// orthonormal already).
    pub fn apply(&mut self, overlap: &Matrix<f64>, orbitals: &mut Matrix<f64>) -> Result<(), String> {
        let (fixed, m) = (self.fixed, orbitals.cols());
        if fixed == m {
            return Ok(());
        }
        if fixed > 0 {
            let c_fixed = orbitals.view_columns(0..fixed);
            overlap.matmul_prealloc(&c_fixed, &mut self.s_fixed);
            self.s_fixed.view_transposed().matmul_prealloc(&orbitals.view_columns(fixed..m), &mut self.projection);
            c_fixed.matmul_prealloc(&self.projection, &mut self.correction);
            let mut rest = orbitals.view_columns_mut(fixed..m);
            vector_math::subtract_in_place(rest.get_data_mut(), self.correction.get_data());
        }
        for block in &mut self.blocks {
            block.apply(overlap, orbitals)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod rotation_tests {
    use super::*;

    /// exp(kappa) is orthogonal, the identity for kappa = 0, a plane rotation by the angle for a single pair, and the
    /// series (summed to convergence) for a general antisymmetric kappa; allocation-free after `new`.
    #[test]
    fn the_orbital_rotation_is_the_exponential_and_orthogonal() {
        let n = 5;
        let mut rotation = OrbitalRotation::new(n);
        let mut u = Matrix::<f64>::new(n, n);
        let mut kappa = Matrix::<f64>::new(n, n);
        rotation.exp_into(&kappa, &mut u).unwrap();
        for j in 0..n {
            for i in 0..n {
                assert!((u[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-15);
            }
        }
        // One pair (1, 3), angle 0.7: [[cos, -sin], [sin, cos]] in that plane for kappa[(3, 1)] = 0.7.
        kappa[(3, 1)] = 0.7;
        kappa[(1, 3)] = -0.7;
        rotation.exp_into(&kappa, &mut u).unwrap();
        assert!((u[(1, 1)] - 0.7f64.cos()).abs() < 1e-14 && (u[(3, 3)] - 0.7f64.cos()).abs() < 1e-14);
        assert!((u[(3, 1)] - 0.7f64.sin()).abs() < 1e-14 && (u[(1, 3)] + 0.7f64.sin()).abs() < 1e-14);
        assert!((u[(0, 0)] - 1.0).abs() < 1e-15);
        // General kappa, against the series.
        let mut seed = 99u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for j in 0..n {
            for i in 0..j {
                let v = next();
                kappa[(i, j)] = v;
                kappa[(j, i)] = -v;
            }
        }
        rotation.exp_into(&kappa, &mut u).unwrap();
        // Löwdin: a slightly non-orthogonal set comes out orthonormal, and an orthonormal one unchanged.
        let mut drifted = u.clone();
        drifted.get_data_mut().iter_mut().enumerate().for_each(|(i, x)| *x += 1e-3 * ((i % 7) as f64 - 3.0));
        let identity = {
            let mut s = Matrix::<f64>::new(n, n);
            (0..n).for_each(|k| s[(k, k)] = 1.0);
            s
        };
        let mut orthonormalizer = Orthonormalizer::new(n, n, 0, None);
        orthonormalizer.apply(&identity, &mut drifted).unwrap();
        let mut unchanged = u.clone();
        orthonormalizer.apply(&identity, &mut unchanged).unwrap();
        // Two fixed orbitals (orthonormal, from u), the rest drifted: the fixed ones stay bit for bit.
        let mut partly = u.clone();
        partly.view_columns_mut(2..n).get_data_mut().iter_mut().enumerate().for_each(|(i, x)| *x += 1e-3 * ((i % 5) as f64 - 2.0));
        Orthonormalizer::new(n, n, 2, None).apply(&identity, &mut partly).unwrap();
        assert_eq!(partly.view_columns(0..2).get_data(), u.view_columns(0..2).get_data());
        for (label, set) in [("all", &drifted), ("with two fixed", &partly)] {
            let metric = set.view_transposed().matmul(set);
            for j in 0..n {
                for i in 0..n {
                    assert!((metric[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13, "{label}: [{i},{j}]");
                }
            }
        }
        for j in 0..n {
            for i in 0..n {
                assert!((unchanged[(i, j)] - u[(i, j)]).abs() < 1e-13);
            }
        }
        let mut series = Matrix::<f64>::new(n, n);
        let mut term = Matrix::<f64>::new(n, n);
        for k in 0..n {
            series[(k, k)] = 1.0;
            term[(k, k)] = 1.0;
        }
        for order in 1..40 {
            term = term.matmul(&kappa);
            term.get_data_mut().iter_mut().for_each(|x| *x /= order as f64);
            series.add_in_place(&term);
        }
        let orthogonality = u.view_transposed().matmul(&u);
        for j in 0..n {
            for i in 0..n {
                assert!((u[(i, j)] - series[(i, j)]).abs() < 1e-13, "U[{i},{j}] {} vs series {}", u[(i, j)], series[(i, j)]);
                assert!((orthogonality[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13);
            }
        }
    }
}

/// Eigenvalues closer than this are one degenerate set for `pseudo_canonical_within_degenerate`.
pub const DEGENERATE_EIGENVALUES: f64 = 1e-6;

/// Within every set of (nearly, `DEGENERATE_EIGENVALUES`) equal `values`, consecutive in the order of `vectors`'
/// columns, the eigenvectors are any rotation of each other; this fixes them as the eigenvectors of `operator` (in the
/// basis of `vectors`' rows) in that set, ascending, so the set is pseudo-canonical. Natural orbitals of exactly 2 or
/// 0, or of an average over a whole multiplet, are such sets: a diagonalization mixes them arbitrarily, also across the
/// irreps of the point group, and a totally symmetric Fock matrix sorts them out. One-shot; it allocates.
pub fn pseudo_canonical_within_degenerate(values: &[f64], vectors: &mut Matrix<f64>, operator: &Matrix<f64>) {
    let m = values.len();
    let mut start = 0;
    while start < m {
        let mut end = start + 1;
        while end < m && (values[end] - values[start]).abs() < DEGENERATE_EIGENVALUES {
            end += 1;
        }
        if end - start > 1 {
            let set = vectors.view_columns(start..end).to_owned();
            let in_set = set.view_transposed().matmul(&operator.matmul(&set));
            let (_, w) = in_set.eigenvectors();
            let rotated = set.matmul(&w);
            for (k, column) in (start..end).enumerate() {
                vectors.get_col_mut(column).copy_from_slice(rotated.get_col(k));
            }
        }
        start = end;
    }
}
