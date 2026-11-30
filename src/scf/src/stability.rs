// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The stability of a converged SCF solution (R. Seeger, J. A. Pople, J. Chem. Phys. 66, 3045 (1977)): the lowest
// eigenvalue of the energy's Hessian in the occupied-virtual rotations, within the kind of wave function that was
// optimized (the rotations of a restricted SCF, or those of the alpha and beta orbitals independently for an
// unrestricted one). The gradient vanishes at a stationary point, so a negative eigenvalue makes it a saddle point,
// the energy falling along its eigenvector on both sides.
//
// The eigenvalue by Davidson's method (E. R. Davidson, J. Comput. Phys. 17, 87 (1975)) for the lowest root: an
// orthonormal basis V with the products W = H V, the lowest Ritz pair (theta, x) of V^T W, and the residual
// r = W c - theta x preconditioned by the diagonal as the next direction, in Olsen's form (J. Olsen, P. Jørgensen,
// J. Simons, Chem. Phys. Lett. 169, 463 (1990)) t = (theta - D)^-1 r - eps (theta - D)^-1 x,
// eps = <x|(theta - D)^-1|r> / <x|(theta - D)^-1|x>, without the part along x that the plain step has where the
// diagonal is close to the matrix. The caller supplies the products and the starting directions; the iterations find
// the lowest eigenvalue of the space those reach, so the starts are chosen near it (the least diagonal elements). theta
// is a Rayleigh quotient, an upper bound of the lowest eigenvalue: once it is below -`NEGATIVE_CURVATURE` the solution
// is unstable, whatever the residual. It is stable once theta is positive with |r| <= `STABLE_RESIDUAL` theta: by
// Temple's bound the lowest eigenvalue is at least theta - |r|^2 / (lambda_2 - theta), which for a gap to the next
// eigenvalue of the order of theta is still 0.99 theta (a lower eigenvalue that the iterations never approached is the
// method's blind spot, as in any iterative eigensolver). A curvature too close to zero for either is undecided after
// `MAX_PRODUCTS` products.
//
// Memory: `bytes(n)`, `2 MAX_PRODUCTS + 3` vectors of the n parameters and the subspace's small matrices, allocated
// once in `new`; a solve allocates nothing.

use aedelsten::arrays::matrix::{eigenvectors_work_len, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math;

/// Hessian products at most per check.
pub(crate) const MAX_PRODUCTS: usize = 20;

/// Curvatures (Eh/rad^2) below minus this are negative: ten times the error of a finite-difference product over a
/// rotation of 1e-4 rad, whose relative error is of that order.
pub(crate) const NEGATIVE_CURVATURE: f64 = 1e-3;

/// A positive Ritz value is a minimum's once its residual is at most this fraction of it.
const STABLE_RESIDUAL: f64 = 0.1;

/// A preconditioner denominator `D_i - theta` is held at least this far from zero.
const SMALLEST_DENOMINATOR: f64 = 1e-2;

/// A new direction shorter than this after orthogonalization adds nothing to the subspace.
const SMALLEST_DIRECTION: f64 = 1e-8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Verdict {
    /// The lowest Ritz value, positive and converged to `STABLE_RESIDUAL` of itself.
    Stable { lowest: f64, residual: f64 },
    /// A Ritz value below -`NEGATIVE_CURVATURE`; its vector is `LowestEigenvalue::vector`.
    Unstable { curvature: f64, residual: f64 },
    /// Neither within `MAX_PRODUCTS` products (or the subspace stopped growing).
    Undecided { lowest: f64, residual: f64 },
}

pub(crate) struct LowestEigenvalue {
    basis: Matrix<f64>,
    products: Matrix<f64>,
    /// V^T W and its eigenvectors, one pair of matrices per subspace size 1..=MAX_PRODUCTS.
    subspace: Vec<(Matrix<f64>, Matrix<f64>)>,
    values: Vec<f64>,
    work: Vec<f64>,
    /// The lowest Ritz vector (unit norm) after a solve.
    pub vector: Vec<f64>,
    residual: Vec<f64>,
    /// (theta - D)^-1 x, for the correction.
    preconditioned: Vec<f64>,
    /// Directions in `basis`.
    size: usize,
}

impl LowestEigenvalue {
    /// The bytes `new(n)` allocates.
    pub(crate) fn bytes(n: usize) -> usize {
        let small: usize = (1..=MAX_PRODUCTS).map(|k| 2 * k * k).sum();
        8 * ((2 * MAX_PRODUCTS + 3) * n + small + MAX_PRODUCTS + eigenvectors_work_len(MAX_PRODUCTS))
    }

    pub(crate) fn new(n: usize) -> Self {
        LowestEigenvalue {
            basis: Matrix::new(n, MAX_PRODUCTS),
            products: Matrix::new(n, MAX_PRODUCTS),
            subspace: (1..=MAX_PRODUCTS).map(|k| (Matrix::new(k, k), Matrix::new(k, k))).collect(),
            values: vec![0.0; MAX_PRODUCTS],
            work: vec![0.0; eigenvectors_work_len(MAX_PRODUCTS)],
            vector: vec![0.0; n],
            residual: vec![0.0; n],
            preconditioned: vec![0.0; n],
            size: 0,
        }
    }

    /// Forgets the directions: the next `add_start`s begin a new check.
    pub(crate) fn clear(&mut self) {
        self.size = 0;
    }

    /// Adds `direction` (any length) to the starting directions; false when nothing of it is left after those added.
    pub(crate) fn add_start(&mut self, direction: &[f64]) -> bool {
        self.residual.copy_from_slice(direction);
        self.add_direction()
    }

    /// Adds the unit vector of parameter `index` to the starting directions.
    pub(crate) fn add_unit_start(&mut self, index: usize) -> bool {
        self.residual.fill(0.0);
        self.residual[index] = 1.0;
        self.add_direction()
    }

    /// The lowest eigenvalue's verdict for the matrix whose products `product(v, out)` (out = H v) computes, with
    /// diagonal `diagonal`, from the directions added since `clear` (at least one). `report(products, theta, |r|)`
    /// after each iteration. Returns the verdict and the number of products.
    pub(crate) fn solve(&mut self, diagonal: &[f64], mut product: impl FnMut(&[f64], &mut [f64]), mut report: impl FnMut(usize, f64, f64)) -> (Verdict, usize) {
        assert!(self.size > 0, "the stability check needs a nonzero start");
        let (mut theta, mut residual_norm): (f64, f64);
        let mut computed = 0;
        loop {
            // Products of the directions not multiplied yet.
            let size = self.size;
            while computed < size {
                let (v, w) = (self.basis.get_col(computed), self.products.get_col_mut(computed));
                product(v, w);
                computed += 1;
            }
            // The lowest Ritz pair of V^T W (symmetrized: the products carry the finite differences' error).
            let (small, vectors) = &mut self.subspace[size - 1];
            for j in 0..size {
                for i in 0..=j {
                    let element = 0.5
                        * (vector_math::dot(self.basis.get_col(i), self.products.get_col(j))
                            + vector_math::dot(self.basis.get_col(j), self.products.get_col(i)));
                    small[(i, j)] = element;
                    small[(j, i)] = element;
                }
            }
            let ok = small.eigenvectors_prealloc(&mut self.values[..size], vectors, &mut self.work);
            assert!(ok, "the stability check's subspace could not be diagonalized");
            theta = self.values[0];
            self.vector.fill(0.0);
            self.residual.fill(0.0);
            for (j, &c) in vectors.get_col(0).iter().enumerate() {
                vector_math::add_scaled_in_place(&mut self.vector, self.basis.get_col(j), c);
                vector_math::add_scaled_in_place(&mut self.residual, self.products.get_col(j), c);
            }
            vector_math::add_scaled_in_place(&mut self.residual, &self.vector, -theta);
            residual_norm = vector_math::dot(&self.residual, &self.residual).sqrt();
            report(computed, theta, residual_norm);
            if theta < -NEGATIVE_CURVATURE {
                return (Verdict::Unstable { curvature: theta, residual: residual_norm }, computed);
            }
            if theta > 0.0 && residual_norm <= STABLE_RESIDUAL * theta {
                return (Verdict::Stable { lowest: theta, residual: residual_norm }, computed);
            }
            if size == MAX_PRODUCTS {
                break;
            }
            // (theta - D)^-1 applied to r (in place) and to x.
            for ((r, p), (&x, &d)) in self.residual.iter_mut().zip(self.preconditioned.iter_mut()).zip(self.vector.iter().zip(diagonal)) {
                let denominator = theta - d;
                let denominator = if denominator.abs() < SMALLEST_DENOMINATOR { SMALLEST_DENOMINATOR.copysign(denominator) } else { denominator };
                *r /= denominator;
                *p = x / denominator;
            }
            let eps = vector_math::dot(&self.vector, &self.residual) / vector_math::dot(&self.vector, &self.preconditioned);
            vector_math::add_scaled_in_place(&mut self.residual, &self.preconditioned, -eps);
            if !self.add_direction() {
                break;
            }
        }
        (Verdict::Undecided { lowest: theta, residual: residual_norm }, computed)
    }

    /// Orthonormalizes `residual` against the basis (twice, for rounding) and adds it to the basis; false when
    /// nothing is left of it, or the basis is full.
    fn add_direction(&mut self) -> bool {
        let size = self.size;
        if size == MAX_PRODUCTS {
            return false;
        }
        let length = vector_math::dot(&self.residual, &self.residual).sqrt();
        if !(length > 0.0) {
            return false;
        }
        vector_math::scale_in_place(&mut self.residual, 1.0 / length);
        for _ in 0..2 {
            for j in 0..size {
                let overlap = vector_math::dot(self.basis.get_col(j), &self.residual);
                vector_math::add_scaled_in_place(&mut self.residual, self.basis.get_col(j), -overlap);
            }
        }
        let left = vector_math::dot(&self.residual, &self.residual).sqrt();
        if left < SMALLEST_DIRECTION {
            return false;
        }
        for (target, &x) in self.basis.get_col_mut(size).iter_mut().zip(&self.residual) {
            *target = x / left;
        }
        self.size += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A symmetric test matrix: the diagonal `diagonal` with couplings `coupling / (1 + |i - j|)`.
    fn matrix(diagonal: &[f64], coupling: f64) -> Matrix<f64> {
        let n = diagonal.len();
        let mut m = Matrix::<f64>::new(n, n);
        for (j, column) in m.iter_mut().enumerate() {
            for (i, v) in column.iter_mut().enumerate() {
                *v = if i == j { diagonal[i] } else { coupling / (1.0 + (i as f64 - j as f64).abs()) };
            }
        }
        m
    }

    fn lowest(m: &Matrix<f64>) -> f64 {
        let n = m.rows();
        let (mut values, mut vectors, mut work) = (vec![0.0; n], Matrix::<f64>::new(n, n), vec![0.0; eigenvectors_work_len(n)]);
        assert!(m.eigenvectors_prealloc(&mut values, &mut vectors, &mut work));
        values[0]
    }

    fn solve(m: &Matrix<f64>) -> (Verdict, usize, Vec<f64>) {
        let n = m.rows();
        let diagonal: Vec<f64> = (0..n).map(|i| m[(i, i)]).collect();
        let mut solver = LowestEigenvalue::new(n);
        assert!(solver.add_unit_start(0));
        let (verdict, products) = solver.solve(
            &diagonal,
            |v, out| {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = (0..n).map(|j| m[(i, j)] * v[j]).sum();
                }
            },
            |_, _, _| {},
        );
        (verdict, products, solver.vector.clone())
    }

    /// A positive definite matrix is stable; one with a negative eigenvalue (its eigenvector spread over many
    /// parameters) is not, from the least diagonal element's direction, with a Ritz value that bounds it from above.
    #[test]
    fn the_verdicts_follow_the_lowest_eigenvalue() {
        let diagonal: Vec<f64> = (0..60).map(|i| 0.4 + 0.05 * i as f64).collect();
        let stable = matrix(&diagonal, 0.05);
        assert!(lowest(&stable) > 0.1);
        let (verdict, products, _) = solve(&stable);
        assert!(matches!(verdict, Verdict::Stable { .. }), "{verdict:?}");
        assert!(products <= 6, "{products} products");

        let unstable = matrix(&diagonal, 1.0);
        let exact = lowest(&unstable);
        assert!(exact < -0.05, "{exact}");
        let (verdict, products, x) = solve(&unstable);
        let Verdict::Unstable { curvature, .. } = verdict else { panic!("{verdict:?}") };
        assert!(curvature >= exact - 1e-12 && curvature < -NEGATIVE_CURVATURE, "{curvature} against {exact}");
        assert!(products <= MAX_PRODUCTS);
        assert!((vector_math::dot(&x, &x) - 1.0).abs() < 1e-12);
    }

    /// Solves allocate nothing.
    #[test]
    fn a_solve_allocates_nothing() {
        let n = 30;
        let diagonal: Vec<f64> = (0..n).map(|i| 0.4 + 0.05 * i as f64).collect();
        let start = vec![1.0; n];
        let mut solver = LowestEigenvalue::new(n);
        let before = instrumentation::memory::thread_allocations();
        solver.clear();
        assert!(solver.add_start(&start));
        let (verdict, _) = solver.solve(&diagonal, |v, out| out.iter_mut().zip(v).zip(&diagonal).for_each(|((o, x), d)| *o = d * x), |_, _, _| {});
        assert_eq!(instrumentation::memory::thread_allocations(), before);
        assert!(matches!(verdict, Verdict::Stable { .. }), "{verdict:?}");
    }
}
