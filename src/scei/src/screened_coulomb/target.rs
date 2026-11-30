// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The function the screened Coulomb terms are fitted to, -N + r V_e(r), on a logarithmic grid spanned by the exponents
// of the AIMP shells, with the potential of the shells' electrons done analytically.

use std::f64::consts::PI;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math;

use crate::types::AimpShell;


/// The logarithmic grid of the fit.
pub struct GridInput {
    /// r_min = inner_scale / sqrt(steepest exponent).
    pub inner_scale: f64,
    /// r_max is where exp(-2 * most diffuse exponent * r^2) = outer_threshold.
    pub outer_threshold: f64,
    /// The grid's points per decade.
    pub points_per_decade: usize,
}

impl Default for GridInput {
    fn default() -> Self {
        // inner_scale: the fit starts where the steepest basis function starts to matter; much smaller values only add
        // steep, wasted terms. 160 points per decade resolve the shells' structure.
        GridInput { inner_scale: 0.3, outer_threshold: 1.0e-12, points_per_decade: 160 }
    }
}

/// The function the screened Coulomb terms are fitted to, on its grid.
pub struct FitTarget {
    /// The grid's points r.
    pub grid: Vec<f64>,
    /// `-N + r V_e(r)` at the points.
    pub potential: Vec<f64>,
    /// The points' weights, a mean of 1.
    pub weights: Vec<f64>,
    /// The shells' electrons N.
    pub n_electrons: usize,
    /// The most diffuse exponent a term may have: twice the shells' most diffuse primitive exponent. The target
    /// `-N + r V(r)` decays like the shells' density, as exp(-2 z_min r^2); a more diffuse term would screen beyond the
    /// ion, where its AIMP must be the bare charge, and such tails of the many sites of an embedding add up.
    pub min_exponent: f64,
    /// The steepest exponent a term may have: ten times 1/r^2 at the grid's first point. A steeper term changes the
    /// target nowhere it is sampled: it is left free by the fit, and only burdens the integrals.
    pub max_exponent: f64,
    // r^2 and sqrt(w) per point, for the fit.
    pub(super) r_squared: Vec<f64>,
    pub(super) sqrt_weights: Vec<f64>,
}

impl FitTarget {
    /// The target of `shells` (`n_electrons` in them) on the grid `input` describes.
    pub fn new(shells: &[AimpShell], n_electrons: usize, input: &GridInput) -> Self {
        let (exp_min, exp_max) = exponent_range(shells);
        let r_min = input.inner_scale / exp_max.sqrt();
        let r_max = ((1.0 / input.outer_threshold).ln() / (2.0 * exp_min)).sqrt();
        let grid = logarithmic_grid(r_min, r_max, input.points_per_decade);
        let mut potential = electronic_potential(&grid, shells);
        potential.iter_mut().for_each(|v| *v -= n_electrons as f64);

        let (kept, weights) = compute_weights(&potential, n_electrons);
        let grid: Vec<f64> = kept.iter().map(|i| grid[*i]).collect();
        FitTarget {
            potential: kept.iter().map(|i| potential[*i]).collect(),
            r_squared: grid.iter().map(|r| r * r).collect(),
            sqrt_weights: weights.iter().map(|w| w.sqrt()).collect(),
            grid,
            weights,
            n_electrons,
            min_exponent: 2.0 * exp_min,
            max_exponent: 10.0 / (r_min * r_min),
        }
    }
}

/// The most diffuse and the steepest primitive exponent of `shells`.
pub fn exponent_range(shells: &[AimpShell]) -> (f64, f64) {
    let exponents = shells.iter().flat_map(|shell| shell.exponents.iter());
    let exp_min = exponents.clone().fold(f64::INFINITY, |a, b| a.min(*b));
    let exp_max = exponents.fold(0.0_f64, |a, b| a.max(*b));
    (exp_min, exp_max)
}

fn logarithmic_grid(r_min: f64, r_max: f64, points_per_decade: usize) -> Vec<f64> {
    let n_points = ((r_max / r_min).log10() * points_per_decade as f64).ceil() as usize + 1;
    let delta = (r_max / r_min).ln() / (n_points - 1) as f64;
    (0..n_points).map(|i| r_min * (i as f64 * delta).exp()).collect()
}

// The weights: the grid is split into bins where -N + r V_e(r) passes -(N-1), ..., -1, -1e-4, each bin gets the same
// total weight (so every electron's part of the screening counts alike, however many points it spans). The tail after
// the last bin, out to the grid's end, keeps the last bin's weight per point: there the fit must vanish, and without
// those points nothing stops diffuse terms with large, nearly cancelling coefficients from leaving a potential where
// the neighbours of the ion are. Normalised to a mean weight of 1.
fn compute_weights(potential: &[f64], n_electrons: usize) -> (Vec<usize>, Vec<f64>) {
    let mut kept: Vec<usize> = vec![];
    let mut weights: Vec<f64> = vec![];
    let mut start = 0;
    let mut last_weight = None;
    for level in (0..n_electrons).rev() {
        let threshold = if level == 0 { 1.0e-4 } else { level as f64 };
        if let Some(end) = ((start + 1)..potential.len()).find(|j| potential[*j].abs() < threshold) {
            let weight = 1.0 / (n_electrons * (end - start)) as f64;
            for point in start..end {
                kept.push(point);
                weights.push(weight);
            }
            start = end;
            last_weight = Some(weight);
        }
    }
    if let Some(weight) = last_weight {
        for point in start..potential.len() {
            kept.push(point);
            weights.push(weight);
        }
    }
    let factor = weights.len() as f64 / weights.iter().sum::<f64>();
    weights.iter_mut().for_each(|w| *w *= factor);
    (kept, weights)
}

// r V_e(r) for the radial density D(r) = sum_shells sum_i n_i (r R_i(r))^2, where
//     r V_e(r) = int_0^r D(r') dr' + r int_r^inf D(r') / r' dr'.
// With R built from normalised r^l exp(-z r^2), D is a sum of P_jk r^(2n) exp(-a r^2), n = l + 1,
// a = z_j + z_k, and
//     int_0^r r'^(2n) exp(-a r'^2) dr'      = r^(2n+1) F_n(a r^2)          (Boys function),
//     int_r^inf r'^(2n-1) exp(-a r'^2) dr'  = Gamma(n, a r^2) / (2 a^n)    (upper incomplete gamma).
fn electronic_potential(grid: &[f64], shells: &[AimpShell]) -> Vec<f64> {
    let mut potential = vec![0.0; grid.len()];
    for shell in shells.iter() {
        let n = shell.l + 1;
        // The density matrix over the primitives, C diag(n) C^T. The copy carries the occupation weighting.
        let mut weighted = shell.coefficients.clone();
        for (col, occupation) in weighted.iter_mut().zip(shell.occupations.iter()) {
            vector_math::scale_in_place(col, *occupation);
        }
        let density = weighted.matmul(&shell.coefficients.view_transposed());
        let normalisation: Vec<f64> = shell.exponents.iter().map(|z| radial_normalisation(shell.l, *z)).collect();

        for (p_col, (exp_k, norm_k)) in density.iter().zip(shell.exponents.iter().zip(normalisation.iter())) {
            for (p_jk, (exp_j, norm_j)) in p_col.iter().zip(shell.exponents.iter().zip(normalisation.iter())) {
                if *p_jk == 0.0 {
                    continue;
                }
                let weight = p_jk * norm_j * norm_k;
                let a = exp_j + exp_k;
                let a_n = a.powi(n as i32);
                for (v, r) in potential.iter_mut().zip(grid.iter()) {
                    let x = a * r * r;
                    let inner = r.powi(2 * n as i32 + 1) * boys(n, x);
                    let outer = r * upper_incomplete_gamma(n, x) / (2.0 * a_n);
                    *v += weight * (inner + outer);
                }
            }
        }
    }
    potential
}

/// Normalisation of r^l exp(-z r^2) under int R^2 r^2 dr.
pub fn radial_normalisation(lqn: usize, exponent: f64) -> f64 {
    let double_factorial: f64 = (1..=(2 * lqn + 1)).step_by(2).map(|k| k as f64).product();
    (2.0_f64.powf(2.0 * lqn as f64 + 3.5) * exponent.powf(lqn as f64 + 1.5) / (PI.sqrt() * double_factorial)).sqrt()
}

// F_m(x) = int_0^1 t^(2m) exp(-x t^2) dt.
fn boys(m: usize, x: f64) -> f64 {
    if x < 40.0 {
        // F_m(x) = exp(-x) sum_k (2x)^k / ((2m+1)(2m+3)...(2m+2k+1)), all terms positive.
        let mut term = 1.0 / (2 * m + 1) as f64;
        let mut sum = term;
        let mut k = 0;
        while term > f64::EPSILON * sum {
            k += 1;
            term *= 2.0 * x / (2 * m + 2 * k + 1) as f64;
            sum += term;
        }
        (-x).exp() * sum
    } else {
        // erf(sqrt(x)) is 1 to double precision, and the upward recursion is stable.
        let exp_x = (-x).exp();
        let mut f = 0.5 * (PI / x).sqrt();
        for i in 0..m {
            f = ((2 * i + 1) as f64 * f - exp_x) / (2.0 * x);
        }
        f
    }
}

// Gamma(n, x) = (n-1)! exp(-x) sum_{k<n} x^k / k!, for integer n >= 1.
fn upper_incomplete_gamma(n: usize, x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..n {
        term *= x / k as f64;
        sum += term;
    }
    let factorial: f64 = (1..n).map(|k| k as f64).product();
    factorial * (-x).exp() * sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::Matrix;

    #[test]
    fn boys_matches_erf() {
        // F_0(1) = sqrt(pi)/2 erf(1).
        assert!((boys(0, 1.0) - 0.746_824_132_812_427_0).abs() < 1.0e-15);
        // Both branches against the downward relation F_m = (2x F_{m+1} + exp(-x)) / (2m+1).
        for x in [1.0e-3, 0.5, 7.0, 39.9, 40.1, 120.0] {
            for m in 0..5 {
                let lhs = boys(m, x);
                let rhs = (2.0 * x * boys(m + 1, x) + (-x).exp()) / (2 * m + 1) as f64;
                assert!(((lhs - rhs) / lhs).abs() < 1.0e-13, "m = {m}, x = {x}");
            }
        }
    }

    #[test]
    fn potential_matches_quadrature() {
        // Two primitives of a p shell, one doubly occupied radial function.
        let mut coefficients = Matrix::<f64>::new(2, 1);
        coefficients[(0, 0)] = 0.6;
        coefficients[(1, 0)] = 0.5;
        let shell = AimpShell { l: 1, orbital_energies: vec![1.0], occupations: vec![2.0], exponents: vec![3.0, 0.4], coefficients };
        let shells = [shell];
        let density = |r: f64| {
            let radial: f64 = (0..2).map(|j| shells[0].coefficients[(j, 0)] * radial_normalisation(1, shells[0].exponents[j]) * r * (-shells[0].exponents[j] * r * r).exp()).sum();
            2.0 * (r * radial).powi(2)
        };
        // Plain midpoint quadrature of int_0^r D + r int_r^inf D / r'.
        let n = 400_000;
        let h = 20.0 / n as f64;
        for r in [0.05, 0.5, 1.3, 4.0] {
            let mut quadrature = 0.0;
            for i in 0..n {
                let rp = (i as f64 + 0.5) * h;
                quadrature += h * if rp < r { density(rp) } else { r * density(rp) / rp };
            }
            assert!((electronic_potential(&[r], &shells)[0] - quadrature).abs() < 1.0e-8, "r = {r}");
        }
        // The full charge far out: 2 c^T S c, with S of normalised primitives.
        let (z, c) = (&shells[0].exponents, &shells[0].coefficients);
        let overlap = |j: usize, k: usize| (2.0 * (z[j] * z[k]).sqrt() / (z[j] + z[k])).powf(2.5);
        let charge: f64 = (0..2).flat_map(|j| (0..2).map(move |k| (j, k))).map(|(j, k)| 2.0 * c[(j, 0)] * c[(k, 0)] * overlap(j, k)).sum();
        assert!((electronic_potential(&[30.0], &shells)[0] - charge).abs() < 1.0e-12);
    }

    #[test]
    #[ignore]
    fn diagnostic_fit_against_the_full_potential() {
        use crate::screened_coulomb::{ScreenedCoulombFit, ScreenedCoulombSettings};
        let shells = crate::screened_coulomb::tests::sodium_shells();
        let fit = ScreenedCoulombFit::new(ScreenedCoulombSettings::default());
        let target = FitTarget::new(&shells, 10, &GridInput::default());
        println!("kept grid: {:.4} .. {:.4} bohr ({} points)", target.grid[0], target.grid[target.grid.len() - 1], target.grid.len());
        let f20 = fit.fit(&shells, 10, None, 20);
        let f25 = fit.fit(&shells, 10, Some(&f20), 25);
        let f30 = fit.fit(&shells, 10, None, 30);
        eprintln!("25 well-tempered exponents: {:?}", f25.exponents.iter().map(|z| format!("{z:.3e}")).collect::<Vec<_>>());
        for (name, f) in [("20", &f20), ("25 from 20", &f25), ("30 scan", &f30)] {
            println!("{name}: rmsd {:.3e}, exponents {:.3e} .. {:.3e}, largest |c| {:.3e}", f.rmsd, f.exponents.last().unwrap(), f.exponents[0], f.coefficients.iter().fold(0.0_f64, |m, c| m.max(c.abs())));
        }
        println!("{:>6} {:>12} {:>12} {:>12} {:>12}", "r", "-N+rV", "err 20", "err 25", "err 30");
        for r in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0] {
            let exact = electronic_potential(&[r], &shells)[0] - 10.0;
            let value = |f: &crate::types::ScreenedCoulomb| f.exponents.iter().zip(f.coefficients.iter()).map(|(z, c)| c * (-z * r * r).exp()).sum::<f64>();
            // The potential error an electron feels there is the error of r V divided by r.
            println!("{r:>6.2} {exact:>12.4e} {:>12.3e} {:>12.3e} {:>12.3e}", (value(&f20) - exact) / r, (value(&f25) - exact) / r, (value(&f30) - exact) / r);
        }
    }
}
