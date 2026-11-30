// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// For fixed exponents, the coefficients are the weighted least squares fit of sum_k c_k exp(-z_k r^2)
// to the target, with sum_k c_k = -N. The objective is the squared rmsd, which by variable
// projection has a gradient with respect to ln z_k that only needs the explicit derivative:
//     d rmsd^2 / d ln z_k = 2/n sum_i w_i res_i c_k z_k r_i^2 exp(-z_k r_i^2).
//
// The constraint eliminates c_0 = -N - sum_{k>0} c_k, and the remaining least squares problem
// B y = b (B_ik = sqrt(w_i) (g_ik - g_i0), b_i = sqrt(w_i) (f_i + N g_i0)) is solved by its normal
// equations, Jacobi scaled, with a pseudo-inverse for near-dependent exponents.
//
// All storage is in FitScratch, made once per number of terms: an evaluation allocates nothing.
// It scales as n_points x n_terms.

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, eigenvectors_work_len};
use aedelsten::arrays::vector::Vector;

use super::target::FitTarget;

// Eigenvalues of the scaled normal matrix below this, relative to the largest, are dropped: a singular value ratio of
// about 1e-5 in B. Directions that weak are combinations of nearly dependent (diffuse) terms that the grid barely sees;
// kept, they swing with tiny changes of the target and move the potential where the neighbours are.
const RELATIVE_THRESHOLD: f64 = 1.0e-10;

/// The storage of the coefficient fits of one number of terms: an evaluation allocates nothing.
pub struct FitScratch {
    gaussians: Matrix<f64>,
    design: Matrix<f64>,
    rhs: Vec<f64>,
    normal: Matrix<f64>,
    normal_rhs: Vec<f64>,
    scaling: Vec<f64>,
    pseudo_inverse: Matrix<f64>,
    eigenvalues: Vec<f64>,
    eigenvectors: Matrix<f64>,
    eigen_work: Vec<f64>,
    residual: Vec<f64>,
    projected: Vec<f64>,
    /// The fitted coefficients.
    pub coefficients: Vec<f64>,
    /// The objective's gradient with respect to ln z.
    pub gradient: Vec<f64>,
}

impl FitScratch {
    /// The storage for `n_terms` terms on `target`'s grid.
    pub fn new(target: &FitTarget, n_terms: usize) -> Self {
        let n_points = target.grid.len();
        let n_free = n_terms - 1;
        FitScratch {
            gaussians: Matrix::<f64>::new(n_points, n_terms),
            design: Matrix::<f64>::new(n_points, n_free),
            rhs: vec![0.0; n_points],
            normal: Matrix::<f64>::new(n_free, n_free),
            normal_rhs: vec![0.0; n_free],
            scaling: vec![0.0; n_free],
            pseudo_inverse: Matrix::<f64>::new(n_free, n_free),
            eigenvalues: vec![0.0; n_free],
            eigenvectors: Matrix::<f64>::new(n_free, n_free),
            eigen_work: vec![0.0; eigenvectors_work_len(n_free)],
            residual: vec![0.0; n_points],
            projected: vec![0.0; n_terms],
            coefficients: vec![0.0; n_terms],
            gradient: vec![0.0; n_terms],
        }
    }

    /// The number of terms.
    pub fn n_terms(&self) -> usize {
        self.coefficients.len()
    }
}

/// Fits the coefficients for these exponents into scratch.coefficients, the gradient into
/// scratch.gradient, and returns the objective (rmsd^2).
pub fn fit_coefficients(target: &FitTarget, exponents: &[f64], scratch: &mut FitScratch) -> f64 {
    debug_assert_eq!(exponents.len(), scratch.n_terms());
    let n_points = target.grid.len() as f64;
    let n_electrons = target.n_electrons as f64;

    for (col, z) in scratch.gaussians.iter_mut().zip(exponents.iter()) {
        for (g, r2) in col.iter_mut().zip(target.r_squared.iter()) {
            *g = (-z * r2).exp();
        }
    }
    let g0 = scratch.gaussians.get_col(0);
    for (d_col, g_col) in scratch.design.iter_mut().zip(scratch.gaussians.iter().skip(1)) {
        for (d, (g, (g0, sqrt_w))) in d_col.iter_mut().zip(g_col.iter().zip(g0.iter().zip(target.sqrt_weights.iter()))) {
            *d = sqrt_w * (g - g0);
        }
    }
    for (b, (f, (g0, sqrt_w))) in scratch.rhs.iter_mut().zip(target.potential.iter().zip(g0.iter().zip(target.sqrt_weights.iter()))) {
        *b = sqrt_w * (f + n_electrons * g0);
    }

    // Normal equations, Jacobi scaled: D B^T B D (D^-1 y) = D B^T b.
    scratch.design.rank_k_update_prealloc(&mut scratch.normal, 1.0);
    scratch.design.view_transposed().matvec_prealloc(&scratch.rhs[..], &mut scratch.normal_rhs[..]);
    // The diagonal of the (n_terms - 1)^2 normal matrix, strided but small.
    for (scale, a_kk) in scratch.scaling.iter_mut().zip(scratch.normal.view_diagonal().iter_entries()) {
        *scale = if *a_kk > 0.0 { 1.0 / a_kk.sqrt() } else { 0.0 };
    }
    for (col, scale_k) in scratch.normal.iter_mut().zip(scratch.scaling.iter()) {
        for (a, scale_j) in col.iter_mut().zip(scratch.scaling.iter()) {
            *a *= scale_j * scale_k;
        }
    }
    for (b, scale) in scratch.normal_rhs.iter_mut().zip(scratch.scaling.iter()) {
        *b *= scale;
    }
    scratch.normal.symmetric_pseudo_inverse_prealloc(
        RELATIVE_THRESHOLD,
        &mut scratch.pseudo_inverse,
        &mut scratch.eigenvalues,
        &mut scratch.eigenvectors,
        &mut scratch.eigen_work,
    );
    let (c0, free) = scratch.coefficients.split_at_mut(1);
    scratch.pseudo_inverse.matvec_prealloc(&scratch.normal_rhs[..], &mut free[..]);
    for (c, scale) in free.iter_mut().zip(scratch.scaling.iter()) {
        *c *= scale;
    }
    c0[0] = -n_electrons - free.iter().sum::<f64>();

    // Residual, objective and gradient.
    scratch.gaussians.matvec_prealloc(&scratch.coefficients[..], &mut scratch.residual[..]);
    for (res, f) in scratch.residual.iter_mut().zip(target.potential.iter()) {
        *res = f - *res;
    }
    let mut objective = 0.0;
    for (res, (w, r2)) in scratch.residual.iter_mut().zip(target.weights.iter().zip(target.r_squared.iter())) {
        objective += w * *res * *res;
        *res *= w * r2;
    }
    scratch.gaussians.view_transposed().matvec_prealloc(&scratch.residual[..], &mut scratch.projected[..]);
    for (grad, (projected, (c, z))) in scratch.gradient.iter_mut().zip(scratch.projected.iter().zip(scratch.coefficients.iter().zip(exponents.iter()))) {
        *grad = 2.0 / n_points * c * z * projected;
    }
    objective / n_points
}

/// The rmsd of given coefficients (no refit) against the target.
pub fn evaluate_rmsd(target: &FitTarget, exponents: &[f64], coefficients: &[f64]) -> f64 {
    let objective: f64 = target.potential.iter().zip(target.weights.iter().zip(target.r_squared.iter()))
        .map(|(f, (w, r2))| {
            let fitted: f64 = exponents.iter().zip(coefficients.iter()).map(|(z, c)| c * (-z * r2).exp()).sum();
            w * (f - fitted).powi(2)
        })
        .sum();
    (objective / target.grid.len() as f64).sqrt()
}
