// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The number type of CI coefficients. Only `f64` is implemented; the kernels are written against this
// trait so that complex coefficients (relativistic CI) need an implementation here, not a rewrite of
// every kernel.
//
// Matrix products go through the arrays library, whose math is real. The Hamiltonian blocks they
// multiply stay real even for complex coefficients, so the hooks are "real times coefficients" and
// "coefficients times real"; for complex values each becomes two real products (real and imaginary
// parts), which needs no complex BLAS.

use std::ops::{AddAssign, Mul};

use aedelsten::arrays::matrix::{Factor, MatrixView, MatrixViewMut, StridedMatrixView};

/// The number type of CI coefficients (module comment).
pub trait Scalar: Copy + Default + PartialEq + AddAssign + Mul<Output = Self> + Mul<f64, Output = Self> + Send + Sync + 'static {
    /// The complex conjugate (the value itself for reals): bras are conjugated.
    fn conj(self) -> Self;
    /// Doubles per value (1 real, 2 complex), and the values seen as doubles and back, without a
    /// copy (for MPI buffers).
    const F64S: usize;
    fn as_f64s(values: &[Self]) -> &[f64];
    fn as_f64s_mut(values: &mut [Self]) -> &mut [f64];
    fn from_f64s(values: &[f64]) -> &[Self];

    /// `c (m x n) += a (m x k, real; a block of a matrix, `view_columns` then `view_rows`) * b (k x n)`;
    /// `b` and `c` contiguous column-major.
    fn add_real_times(a: &StridedMatrixView<'_>, b: &[Self], n: usize, c: &mut [Self]);
    /// `c (m x n) += a (m x k, columns lda apart) * b (k x n, real)`; `b` and `c` contiguous.
    fn add_times_real(a: &[Self], m: usize, k: usize, lda: usize, b: &[f64], n: usize, c: &mut [Self]);
}

impl Scalar for f64 {
    #[inline]
    fn conj(self) -> f64 {
        self
    }

    const F64S: usize = 1;

    fn as_f64s(values: &[f64]) -> &[f64] {
        values
    }

    fn as_f64s_mut(values: &mut [f64]) -> &mut [f64] {
        values
    }

    fn from_f64s(values: &[f64]) -> &[f64] {
        values
    }

    fn add_real_times(a: &StridedMatrixView<'_>, b: &[f64], n: usize, c: &mut [f64]) {
        let (m, k) = a.shape();
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let b = MatrixView::new(k, n, &b[..k * n]);
        let mut c = MatrixViewMut::new(m, n, &mut c[..m * n]);
        a.matmul_scaled_prealloc(&b, &mut c, 1.0, 1.0);
    }

    fn add_times_real(a: &[f64], m: usize, k: usize, lda: usize, b: &[f64], n: usize, c: &mut [f64]) {
        add_product(a, m, k, lda, b, n, c);
    }
}

fn add_product(a: &[f64], m: usize, k: usize, lda: usize, b: &[f64], n: usize, c: &mut [f64]) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    // The first m of lda rows, k columns: a row block of the lda x k matrix. `a` must hold all lda x k
    // values (a block that ends inside a larger buffer's last column does not; pass a view instead, as
    // `add_real_times` does).
    let a = MatrixView::new(lda, k, &a[..lda * k]);
    let a = a.view_rows(0..m);
    let b = MatrixView::new(k, n, &b[..k * n]);
    let mut c = MatrixViewMut::new(m, n, &mut c[..m * n]);
    a.matmul_scaled_prealloc(&b, &mut c, 1.0, 1.0);
}
