// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The orthonormal basis of each case's span, with OpenMolcas's linear-dependence cut (so that numbers compare with it):
// the metric scaled by its diagonal, `S'_ij = S_ij / sqrt(S_ii S_jj)` (a function whose diagonal is at or below `norm`
// is dropped, its scale set to 0), and the eigenvectors of S' with eigenvalues at or above `eigenvalue` kept,
//
//   X = D U_kept diag(lambda_kept)^(-1/2),   D = diag(1 / sqrt(S_ii)),   so that X^T S X = 1.
//
// The cut does not depend on how the functions are normalized. OpenMolcas also perturbs its scale factors by
// (1 + 3e-6 I), to break exact degeneracies; that is not done here. Once per state and case; it allocates its result.

use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};

/// The thresholds of the cut (OpenMolcas's THRSHN and THRSHS, and their defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearDependence {
    /// A function whose metric diagonal is at or below this is dropped.
    pub norm: f64,
    /// Eigenvalues of the diagonally scaled metric below this are dropped.
    pub eigenvalue: f64,
}

impl Default for LinearDependence {
    fn default() -> LinearDependence {
        LinearDependence { norm: 1e-10, eigenvalue: 1e-8 }
    }
}

/// `X` (m x k, k the directions kept) for the metric `s`; the kept eigenvalues of the scaled metric come with it.
pub fn orthonormal_basis(s: &Matrix<f64>, cut: &LinearDependence) -> (Matrix<f64>, Vec<f64>) {
    let m = s.rows();
    let scale: Vec<f64> = (0..m).map(|i| if s[(i, i)] > cut.norm { 1.0 / s[(i, i)].sqrt() } else { 0.0 }).collect();
    let mut scaled = s.clone();
    for (column, &sj) in scaled.iter_mut().zip(&scale) {
        for (x, &si) in column.iter_mut().zip(&scale) {
            *x *= si * sj;
        }
    }
    let (values, vectors) = scaled.eigenvectors();
    let kept: Vec<usize> = (0..values.len()).filter(|&k| values[k] >= cut.eigenvalue).collect();
    let mut x = Matrix::<f64>::new(m, kept.len());
    for (x_col, &k) in x.iter_mut().zip(&kept) {
        let norm = 1.0 / values[k].sqrt();
        for ((x, &u), &si) in x_col.iter_mut().zip(vectors.get_col(k)).zip(&scale) {
            *x = si * u * norm;
        }
    }
    (x, kept.iter().map(|&k| values[k]).collect())
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::matrix::{ColumnFactor, Factor};

    use super::*;
    use crate::cases::Case;
    use crate::overlap::overlap;
    use crate::test_support::reference;

    /// For every case of a reference with dependencies (two electrons in three orbitals leave some A and C directions
    /// null), X^T S X = 1 over the directions kept, and they span S's range: S X X^T S = S.
    #[test]
    fn the_basis_is_orthonormal_and_spans_the_metric() {
        let (d, _, _) = reference(2, 3, 2, 1, 1, 4);
        let mut dropped = Vec::new();
        for case in Case::ALL {
            let m = case.labels(3).len();
            let mut s = Matrix::<f64>::new(m, m);
            overlap(case, &d, &mut s.view_mut());
            let (x, _) = orthonormal_basis(&s, &LinearDependence::default());
            if x.cols() < m {
                dropped.push(case.name());
            }
            let identity = x.view_transposed().matmul(&s.matmul(&x));
            for j in 0..x.cols() {
                for i in 0..x.cols() {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((identity[(i, j)] - expected).abs() < 1e-10, "{}: X^T S X ({i}, {j}) = {}", case.name(), identity[(i, j)]);
                }
            }
            let sx = s.matmul(&x);
            let back = sx.matmul(&sx.view_transposed());
            for (k, (a, b)) in back.get_data().iter().zip(s.get_data()).enumerate() {
                assert!((a - b).abs() < 1e-9, "{}: S X X^T S [{k}] = {a}, S = {b}", case.name());
            }
        }
        assert!(dropped.contains(&"A") && dropped.contains(&"C"), "linear dependencies expected in A and C, dropped in {dropped:?}");
    }

    /// The cut does not depend on how the functions are normalized: scaling a function (a row and column of S) keeps
    /// the same number of directions and the same projector X X^T S.
    #[test]
    fn the_cut_does_not_depend_on_the_normalization() {
        let (d, _, _) = reference(2, 3, 2, 1, 1, 4);
        let m = Case::A.labels(3).len();
        let mut s = Matrix::<f64>::new(m, m);
        overlap(Case::A, &d, &mut s.view_mut());
        let factors: Vec<f64> = (0..m).map(|i| 0.01 + 3.0 * ((i * 7) % 11) as f64).collect();
        let mut rescaled = s.clone();
        for (j, column) in rescaled.iter_mut().enumerate() {
            for (i, x) in column.iter_mut().enumerate() {
                *x *= factors[i] * factors[j];
            }
        }
        let cut = LinearDependence::default();
        let ((x, _), (y, _)) = (orthonormal_basis(&s, &cut), orthonormal_basis(&rescaled, &cut));
        assert_eq!(x.cols(), y.cols(), "directions kept");
        // The same functions spanned: Y = diag(1/factors) X W for an orthogonal W, so the projectors on the
        // unscaled functions agree.
        let mut y_back = y.clone();
        for column in y_back.iter_mut() {
            for (v, f) in column.iter_mut().zip(&factors) {
                *v *= f;
            }
        }
        let (px, py) = (x.matmul(&x.view_transposed()).matmul(&s), y_back.matmul(&y_back.view_transposed()).matmul(&s));
        for (k, (a, b)) in px.get_data().iter().zip(py.get_data()).enumerate() {
            assert!((a - b).abs() < 1e-9, "projector [{k}]: {a} vs {b}");
        }
    }
}
