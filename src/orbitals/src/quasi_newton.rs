// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Quasi-Newton steps on orbital rotation parameters: limited-memory BFGS (D. C. Liu, J. Nocedal, Math. Program. 45, 503
// (1989); Nocedal and Wright, Numerical Optimization, 2nd ed., ch. 7.2, the two-loop recursion), its initial inverse
// Hessian supplied by the caller (the step it would take without history). Each step adds the pair s = the previous
// step, y = the change of the gradient it caused, when the curvature condition s.y > 0 holds; the step is then -H^-1 g
// from the history.
//
// The parameters are rotations relative to the current orbitals, so every step moves the frame they are expressed in:
// the pairs are approximate, as in every orbital quasi-Newton scheme. The gradient decides convergence, so the
// converged result does not depend on this, only the number of steps. A caller may reset the history (when the energy
// rose, or a step had to be capped) and fall back to the initial inverse Hessian's step.
//
// Persistent buffers only (the pairs, two vectors of the parameter count each, allocated in `new`); a step allocates
// nothing.

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math;

/// Pairs (s, y) kept unless the caller says otherwise.
pub const DEFAULT_PAIRS: usize = 8;

/// The quasi-Newton step's history: the pairs (s, y) and the buffers of the two-loop recursion.
pub struct QuasiNewton {
    /// The pairs, one column each, at most `history`.
    history: usize,
    s: Matrix<f64>,
    y: Matrix<f64>,
    rho: Vec<f64>,
    alpha: Vec<f64>,
    /// How many pairs are stored, and where the next goes (a ring).
    count: usize,
    next: usize,
    /// The previous macro-iteration's gradient and step, to form the next pair.
    previous_gradient: Vec<f64>,
    previous_step: Vec<f64>,
    have_previous: bool,
    /// The newest pair's s.y and s.s, and whether it was kept (the curvature condition held).
    newest: Option<(f64, f64, bool)>,
    /// The initial inverse Hessian's output.
    scratch: Vec<f64>,
}

impl QuasiNewton {
    /// The bytes `new(n_parameters, pairs)` allocates, for memory plans.
    pub fn bytes(n_parameters: usize, pairs: usize) -> usize {
        8 * (2 * pairs * n_parameters + 2 * pairs + 3 * n_parameters)
    }

    /// A history of at most `pairs` pairs (at least 1).
    pub fn new(n_parameters: usize, pairs: usize) -> QuasiNewton {
        assert!(pairs >= 1, "a quasi-Newton history needs room for a pair");
        QuasiNewton {
            history: pairs,
            s: Matrix::new(n_parameters, pairs),
            y: Matrix::new(n_parameters, pairs),
            rho: vec![0.0; pairs],
            alpha: vec![0.0; pairs],
            count: 0,
            next: 0,
            previous_gradient: vec![0.0; n_parameters],
            previous_step: vec![0.0; n_parameters],
            have_previous: false,
            newest: None,
            scratch: vec![0.0; n_parameters],
        }
    }

    /// Forgets the history (the energy rose, or a step was capped): the next step is the diagonal one.
    pub fn reset(&mut self) {
        self.count = 0;
        self.next = 0;
        self.have_previous = false;
        self.newest = None;
    }

    /// The pair the last `step` formed: s.y, s.s and whether it was kept. `None` when it formed none.
    pub fn newest_pair(&self) -> Option<(f64, f64, bool)> {
        self.newest
    }

    /// How many pairs the next step uses.
    pub fn pairs(&self) -> usize {
        self.count
    }

    /// Adds the pair of the previous step (recorded by `taken`, used once) and the gradient `g` it led to (when the
    /// curvature condition holds), then writes the step `-H^-1 g` into `x`; `initial_inverse(q, out)` applies the
    /// initial inverse Hessian (positive definite).
    pub fn step(&mut self, g: &[f64], mut initial_inverse: impl FnMut(&[f64], &mut [f64]), x: &mut [f64]) {
        self.newest = None;
        if self.have_previous {
            let slot = self.next;
            for ((yk, &gk), &pk) in self.y.get_col_mut(slot).iter_mut().zip(g).zip(&self.previous_gradient) {
                *yk = gk - pk;
            }
            self.s.get_col_mut(slot).copy_from_slice(&self.previous_step);
            let (s, y) = (self.s.get_col(slot), self.y.get_col(slot));
            let sy = vector_math::dot(s, y);
            let ss = vector_math::dot(s, s);
            let scale = (ss * vector_math::dot(y, y)).sqrt();
            let kept = sy > 1e-10 * scale && sy > 0.0;
            if kept {
                self.rho[slot] = 1.0 / sy;
                self.next = (slot + 1) % self.history;
                self.count = (self.count + 1).min(self.history);
            }
            self.newest = Some((sy, ss, kept));
            // The next pair needs another step taken.
            self.have_previous = false;
        }

        // Two-loop recursion, newest pair first, then oldest first.
        x.copy_from_slice(g);
        for k in 0..self.count {
            let i = (self.next + self.history - 1 - k) % self.history;
            self.alpha[i] = self.rho[i] * vector_math::dot(self.s.get_col(i), x);
            vector_math::add_scaled_in_place(x, self.y.get_col(i), -self.alpha[i]);
        }
        initial_inverse(x, &mut self.scratch);
        x.copy_from_slice(&self.scratch);
        for k in (0..self.count).rev() {
            let i = (self.next + self.history - 1 - k) % self.history;
            let beta = self.rho[i] * vector_math::dot(self.y.get_col(i), x);
            vector_math::add_scaled_in_place(x, self.s.get_col(i), self.alpha[i] - beta);
        }
        vector_math::scale_in_place(x, -1.0);
    }

    /// Records the step actually taken (after any capping) and the gradient it started from, for the next pair.
    pub fn taken(&mut self, g: &[f64], x: &[f64]) {
        self.previous_gradient.copy_from_slice(g);
        self.previous_step.copy_from_slice(x);
        self.have_previous = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a quadratic E = 1/2 x.A x, steps from a diagonal start converge to the minimum in about the dimension's
    /// number of steps (BFGS is exact on quadratics with an exact line search; here the unit step is taken, so a few
    /// more), far faster than the diagonal step alone.
    #[test]
    fn bfgs_steps_find_a_quadratic_minimum() {
        let n = 6;
        let a: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 2.0 + i as f64 } else { 0.4 / (1.0 + (i + j) as f64) }).collect()).collect();
        let gradient = |x: &[f64]| -> Vec<f64> { (0..n).map(|i| (0..n).map(|j| a[i][j] * x[j]).sum()).collect() };
        let diagonal: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
        let run = |with_history: bool| {
            let mut qn = QuasiNewton::new(n, DEFAULT_PAIRS);
            let mut x = vec![1.0; n];
            let mut step = vec![0.0; n];
            for iteration in 0..100 {
                let g = gradient(&x);
                if g.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-10 {
                    return iteration;
                }
                if !with_history {
                    qn.reset();
                }
                qn.step(&g, |q, out| out.iter_mut().zip(q).zip(&diagonal).for_each(|((o, &qk), &d)| *o = qk / d), &mut step);
                qn.taken(&g, &step);
                x.iter_mut().zip(&step).for_each(|(xi, si)| *xi += si);
            }
            100
        };
        let (bfgs, diagonal_only) = (run(true), run(false));
        assert!(bfgs <= 12, "BFGS took {bfgs} steps");
        assert!(diagonal_only > bfgs + 5, "the diagonal step alone should be much slower: {diagonal_only} against {bfgs}");
    }
}
