// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Plain BFGS on the inverse Hessian with a backtracking (Armijo) line search.
// The function writes the gradient into its second argument and returns the value, or None for an
// infeasible point, which the line search backs away from.
// Storage (n x n plus a few n-vectors) is made once per minimisation; the iterations allocate nothing.

use aedelsten::arrays::matrix::{Factor, Matrix, MatrixTraitMut};
use aedelsten::arrays::vector::VectorMut;
use aedelsten::arrays::vector_math;

/// The settings of a BFGS minimisation.
pub struct BfgsInput {
    /// The iterations allowed.
    pub max_iterations: usize,
    /// Converged when max |gradient| <= gradient_tolerance * value.
    pub gradient_tolerance: f64,
    /// Length of the first step, in the units of x (here ln z).
    pub initial_step: f64,
}

impl Default for BfgsInput {
    fn default() -> Self {
        BfgsInput { max_iterations: 1000, gradient_tolerance: 1.0e-6, initial_step: 0.1 }
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, g| m.max(g.abs()))
}

fn reset(inverse_hessian: &mut Matrix<f64>, scale: f64) {
    inverse_hessian.fill(0.0);
    // The diagonal of an n x n matrix with n the number of parameters (at most a few tens).
    inverse_hessian.view_diagonal_mut().iter_entries_mut().for_each(|h| *h = scale);
}

/// The minimum of `function` from `x0`: BFGS on the inverse Hessian with a backtracking line search, `function`
/// writing the gradient into its second argument and returning the value (`None` for an infeasible point).
pub fn minimise<F>(x0: &[f64], input: &BfgsInput, mut function: F) -> Vec<f64>
where
    F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
{
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut gradient = vec![0.0; n];
    let mut value = function(&x, &mut gradient).expect("BFGS: infeasible starting point");

    let mut inverse_hessian = Matrix::<f64>::new(n, n);
    let mut direction = vec![0.0; n];
    let mut trial = vec![0.0; n];
    let mut trial_gradient = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut hy = vec![0.0; n];
    reset(&mut inverse_hessian, input.initial_step / max_abs(&gradient).max(f64::MIN_POSITIVE));

    for _ in 0..input.max_iterations {
        if max_abs(&gradient) <= input.gradient_tolerance * value {
            break;
        }
        inverse_hessian.matvec_scaled_prealloc(&gradient[..], &mut direction[..], -1.0, 0.0);
        let mut slope = vector_math::dot(&direction, &gradient);
        if slope >= 0.0 {
            // Not a descent direction: restart from steepest descent.
            let scale = input.initial_step / max_abs(&gradient);
            reset(&mut inverse_hessian, scale);
            for (d, g) in direction.iter_mut().zip(gradient.iter()) {
                *d = -scale * g;
            }
            slope = vector_math::dot(&direction, &gradient);
        }

        // Backtracking line search.
        let mut step = 1.0;
        let trial_value = loop {
            for (t, (x, d)) in trial.iter_mut().zip(x.iter().zip(direction.iter())) {
                *t = x + step * d;
            }
            if let Some(trial_value) = function(&trial, &mut trial_gradient) {
                if trial_value <= value + 1.0e-4 * step * slope {
                    break Some(trial_value);
                }
            }
            step *= 0.5;
            if step < 1.0e-12 {
                break None;
            }
        };
        let Some(trial_value) = trial_value else {
            break;
        };

        for (s, (t, x)) in s.iter_mut().zip(trial.iter().zip(x.iter())) {
            *s = t - x;
        }
        for (y, (tg, g)) in y.iter_mut().zip(trial_gradient.iter().zip(gradient.iter())) {
            *y = tg - g;
        }
        let sy = vector_math::dot(&s, &y);
        if sy > 0.0 {
            // H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T
            //    = H - rho (H y s^T + s y^T H) + (rho^2 y^T H y + rho) s s^T
            let rho = 1.0 / sy;
            inverse_hessian.matvec_prealloc(&y[..], &mut hy[..]);
            let ss_scale = rho * rho * vector_math::dot(&y, &hy) + rho;
            for (col, (s_j, hy_j)) in inverse_hessian.iter_mut().zip(s.iter().zip(hy.iter())) {
                for (h, (s_i, hy_i)) in col.iter_mut().zip(s.iter().zip(hy.iter())) {
                    *h += -rho * (hy_i * s_j + s_i * hy_j) + ss_scale * s_i * s_j;
                }
            }
        }

        let converged = (value - trial_value) <= f64::EPSILON * value;
        x.copy_from_slice(&trial);
        gradient.copy_from_slice(&trial_gradient);
        value = trial_value;
        if converged {
            break;
        }
    }
    x
}
