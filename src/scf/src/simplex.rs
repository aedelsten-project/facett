// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The global minimum of a quadratic over the probability simplex,
//
//     f(c) = 1/2 c^T A c + b^T c,   c_i >= 0,   sum_i c_i = 1,
//
// for the few coefficients of an EDIIS or ADIIS interpolation (A symmetric, not necessarily positive definite). The
// minimum lies in the relative interior of some face of the simplex, a vertex included, and there it is a stationary
// point of f on that face. With at most `capacity` coefficients every face is tried: on the face of a support S the
// stationary point solves the equality-constrained system
//
//     [ A_SS  1 ] [ c_S ]   [ -b_S ]
//     [ 1^T   0 ] [ mu  ] = [   1  ],
//
// and of the solutions with c_S >= 0 the one with the lowest f is the minimum. A singular system (f flat or unbounded
// along the face) has its minimum on the face's boundary, which a smaller support covers.

use aedelsten::arrays::matrix::{Factor, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};

/// Coefficients below this are rounding of a zero: clamped to it, anything more negative is outside the simplex.
const FEASIBILITY_TOLERANCE: f64 = 1e-12;

/// Scratch for minimizations over up to `capacity` coefficients, allocated once: the bordered system, its inverse,
/// LAPACK's work and pivots, the right-hand side and solution, and the best coefficients so far.
pub(crate) struct SimplexMinimizer {
    capacity: usize,
    system: Vec<f64>,
    inverse: Vec<f64>,
    work: Vec<f64>,
    pivot: Vec<i32>,
    rhs: Vec<f64>,
    solution: Vec<f64>,
    support: Vec<usize>,
    candidate: Vec<f64>,
}

impl SimplexMinimizer {
    pub(crate) fn new(capacity: usize) -> Self {
        assert!(capacity < usize::BITS as usize, "the faces of the simplex are enumerated as bit masks");
        let m = capacity + 1;
        SimplexMinimizer {
            capacity,
            system: vec![0.0; m * m],
            inverse: vec![0.0; m * m],
            work: vec![0.0; m * m],
            pivot: vec![0; m],
            rhs: vec![0.0; m],
            solution: vec![0.0; m],
            support: vec![0; capacity],
            candidate: vec![0.0; capacity],
        }
    }

    /// Writes the minimizing coefficients into `c` (length of `b`) and returns the minimum. `a` is `b.len()` square.
    pub(crate) fn minimize(&mut self, a: &MatrixView<'_, f64>, b: &[f64], c: &mut [f64]) -> f64 {
        let n = b.len();
        assert!(n >= 1 && n <= self.capacity, "{n} coefficients for a minimizer of at most {}", self.capacity);
        assert_eq!((a.rows(), a.cols(), c.len()), (n, n, n));
        let mut best = f64::INFINITY;
        for mask in 1usize..(1 << n) {
            let k = mask.count_ones() as usize;
            for (slot, i) in self.support.iter_mut().zip((0..n).filter(|i| mask & (1 << i) != 0)) {
                *slot = i;
            }
            if !self.stationary_point(a, b, k) {
                continue;
            }
            self.candidate[..n].fill(0.0);
            let mut feasible = true;
            for (&i, &value) in self.support[..k].iter().zip(&self.solution[..k]) {
                if value < -FEASIBILITY_TOLERANCE {
                    feasible = false;
                    break;
                }
                self.candidate[i] = value.max(0.0);
            }
            if !feasible {
                continue;
            }
            let value = quadratic(a, b, &self.candidate[..n]);
            if value < best {
                best = value;
                c.copy_from_slice(&self.candidate[..n]);
            }
        }
        best
    }

    /// The stationary point on the face of `support[..k]`, into `solution[..k]` (its multiplier after them). False
    /// when the bordered system is singular.
    fn stationary_point(&mut self, a: &MatrixView<'_, f64>, b: &[f64], k: usize) -> bool {
        let m = k + 1;
        let support = &self.support[..k];
        let mut system = MatrixViewMut::new(m, m, &mut self.system[..m * m]);
        for (column, &j) in system.iter_mut().zip(support.iter().chain(std::iter::once(&usize::MAX))) {
            for (entry, &i) in column.iter_mut().zip(support.iter().chain(std::iter::once(&usize::MAX))) {
                *entry = match (i == usize::MAX, j == usize::MAX) {
                    (false, false) => a[(i, j)],
                    (true, true) => 0.0,
                    _ => 1.0,
                };
            }
        }
        for (r, &i) in self.rhs[..k].iter_mut().zip(support) {
            *r = -b[i];
        }
        self.rhs[k] = 1.0;
        let mut inverse = MatrixViewMut::new(m, m, &mut self.inverse[..m * m]);
        if !system.invert_prealloc(&mut inverse, &mut self.work[..m * m], &mut self.pivot[..m]) {
            return false;
        }
        let rhs = MatrixView::new(m, 1, &self.rhs[..m]);
        inverse.matmul_prealloc(&rhs, &mut MatrixViewMut::new(m, 1, &mut self.solution[..m]));
        self.solution[..m].iter().all(|v| v.is_finite())
    }
}

/// `1/2 c^T A c + b^T c` for the few coefficients of a minimization.
fn quadratic(a: &MatrixView<'_, f64>, b: &[f64], c: &[f64]) -> f64 {
    let mut value = 0.0;
    for ((column, &c_j), &b_j) in a.iter().zip(c).zip(b) {
        let a_c: f64 = column.iter().zip(c).map(|(a_ij, c_i)| a_ij * c_i).sum();
        value += c_j * (0.5 * a_c + b_j);
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::Matrix;

    fn matrix(n: usize, values: &[f64]) -> Matrix<f64> {
        let mut m = Matrix::<f64>::new(n, n);
        m.get_data_mut().copy_from_slice(values);
        m
    }

    /// A convex quadratic whose unconstrained minimum is inside the simplex: found there.
    #[test]
    fn an_interior_minimum_is_found() {
        // f = (c0 - 0.3)^2 + (c1 - 0.7)^2 up to a constant: A = 2 I, b = (-0.6, -1.4).
        let a = matrix(2, &[2.0, 0.0, 0.0, 2.0]);
        let mut c = [0.0; 2];
        SimplexMinimizer::new(4).minimize(&a.view(), &[-0.6, -1.4], &mut c);
        assert!((c[0] - 0.3).abs() < 1e-12 && (c[1] - 0.7).abs() < 1e-12, "{c:?}");
    }

    /// The unconstrained minimum outside the simplex: the minimum is on its boundary.
    #[test]
    fn a_minimum_outside_is_projected_to_the_boundary() {
        // f = |c - (1.5, -0.5, 0)|^2: the closest point of the simplex is the vertex (1, 0, 0).
        let a = matrix(3, &[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0]);
        let mut c = [0.0; 3];
        SimplexMinimizer::new(4).minimize(&a.view(), &[-3.0, 1.0, 0.0], &mut c);
        assert!((c[0] - 1.0).abs() < 1e-12 && c[1].abs() < 1e-12 && c[2].abs() < 1e-12, "{c:?}");
    }

    /// A concave quadratic (as EDIIS's can be): the minimum is at a vertex, the lower of the two.
    #[test]
    fn a_concave_quadratic_has_its_minimum_at_a_vertex() {
        // f = -(c0 - c1)^2 + 0.1 c0: both vertices give -1, plus 0.1 at c0 = 1.
        let a = matrix(2, &[-2.0, 2.0, 2.0, -2.0]);
        let mut c = [0.0; 2];
        let value = SimplexMinimizer::new(2).minimize(&a.view(), &[0.1, 0.0], &mut c);
        assert_eq!(c, [0.0, 1.0]);
        assert!((value + 1.0).abs() < 1e-12, "{value}");
    }

    /// The minimum over every face equals a brute-force scan of the triangle for an indefinite quadratic.
    #[test]
    fn the_global_minimum_agrees_with_a_scan() {
        let a = matrix(3, &[1.0, -2.0, 0.5, -2.0, 0.3, 1.1, 0.5, 1.1, -0.7]);
        let b = [0.2, -0.4, 0.1];
        let mut c = [0.0; 3];
        let value = SimplexMinimizer::new(3).minimize(&a.view(), &b, &mut c);
        let steps = 400;
        let mut scanned = f64::INFINITY;
        for i in 0..=steps {
            for j in 0..=(steps - i) {
                let point = [i as f64 / steps as f64, j as f64 / steps as f64, (steps - i - j) as f64 / steps as f64];
                scanned = scanned.min(quadratic(&a.view(), &b, &point));
            }
        }
        assert!(value <= scanned + 1e-12 && value > scanned - 1e-3, "{value} against the scan's {scanned}");
        assert!((c.iter().sum::<f64>() - 1.0).abs() < 1e-12 && c.iter().all(|&v| v >= 0.0), "{c:?}");
    }

    /// After the first call, minimizing allocates nothing (it runs in every SCF iteration).
    #[test]
    fn minimizing_allocates_nothing() {
        let a = matrix(3, &[1.0, -2.0, 0.5, -2.0, 0.3, 1.1, 0.5, 1.1, -0.7]);
        let mut minimizer = SimplexMinimizer::new(10);
        let mut c = [0.0; 3];
        minimizer.minimize(&a.view(), &[0.2, -0.4, 0.1], &mut c);
        let before = instrumentation::memory::thread_allocations();
        for _ in 0..3 {
            minimizer.minimize(&a.view(), &[0.2, -0.4, 0.1], &mut c);
        }
        assert_eq!(instrumentation::memory::thread_allocations(), before);
    }
}
