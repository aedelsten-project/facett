// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! The screened Coulomb part of an AIMP, `sum_k c_k exp(-z_k r^2) / r` with `sum_k c_k = -N`, fitted to `-N + r V(r)`
//! of its shells' electrons (`target`). For given exponents the coefficients are a constrained linear least-squares fit
//! (`fit`); the exponents are optimized by BFGS (`bfgs`) on top of it, in one of two forms:
//!
//! - **a well-tempered series** (`z_k = alpha beta^(k-1) (1 + gamma (k/N)^delta)`, S. Huzinaga, M. Klobukowski,
//!   Chem. Phys. Lett. 120, 509 (1985); four parameters, optimized from the even-tempered optimum, gamma = 0): ordered,
//!   every ratio of neighbours at least beta, so it cannot turn linearly dependent, and fast. The fit while an ion's
//!   density still moves, warm-started from its previous fit, and the seed of the free fits
//!   ([`ScreenedCoulombFit::fit`]);
//! - **free** exponents, from such a series, removing terms while the RMSD stays under a threshold
//!   ([`ScreenedCoulombFit::reduce`], [`ScreenedCoulombFit::free`]): the AIMP once its density has settled, after which
//!   its exponents are kept and only the coefficients refitted ([`ScreenedCoulombFit::refit_coefficients`]).
//!
//! At the same number of terms, the well-tempered series fits heavy ions 3 to 13 times better than an even-tempered one
//! (ANO-RCC shells of Ta5+, In3+, Sr2+, 20 and 25 terms), and the free exponents started from it 10 to 100 times better
//! again.

mod bfgs;
mod fit;
mod target;

pub use bfgs::BfgsInput;
pub use target::{FitTarget, GridInput};

use crate::types::{AimpShell, ScreenedCoulomb};
use fit::FitScratch;

/// The scan's best series an even-tempered fit is optimized from.
const SCAN_STARTS: usize = 4;

/// How the free fit removes terms.
pub struct ExponentReduction {
    /// Terms are removed while the fit's RMSD stays below this.
    pub rmsd_threshold: f64,
    /// And while at least this many remain.
    pub min_terms: usize,
}

impl Default for ExponentReduction {
    fn default() -> Self {
        ExponentReduction { rmsd_threshold: 1.0e-4, min_terms: 6 }
    }
}

/// How the screened Coulomb terms are fitted.
pub struct ScreenedCoulombSettings {
    /// The target's grid.
    pub grid: GridInput,
    /// The exponents' minimisation.
    pub bfgs: BfgsInput,
    /// The terms of the well-tempered series, deliberately on the high side: it seeds the free fits, which remove
    /// what they do not need.
    pub series_terms: usize,
    /// Free exponents may not come closer than this ratio (or the closest ratio of their starting set, if that is
    /// smaller), to keep the fit from turning into near-cancelling pairs.
    pub min_exponent_ratio: f64,
    /// How terms are removed.
    pub reduction: ExponentReduction,
}

impl Default for ScreenedCoulombSettings {
    fn default() -> Self {
        ScreenedCoulombSettings {
            grid: GridInput::default(),
            bfgs: BfgsInput::default(),
            series_terms: 25,
            min_exponent_ratio: 1.1,
            reduction: ExponentReduction::default(),
        }
    }
}

/// The fits of one set of settings.
pub struct ScreenedCoulombFit {
    /// The settings.
    pub settings: ScreenedCoulombSettings,
}

impl ScreenedCoulombFit {
    /// The fits with `settings`.
    pub fn new(settings: ScreenedCoulombSettings) -> Self {
        ScreenedCoulombFit { settings }
    }

    /// The well-tempered fit of `n_terms` terms to the potential of `shells` (`n_electrons` in them). Its even-tempered
    /// start (gamma = 0) is optimized first, started from `previous` (the ion's fit of the cycle before) when it has
    /// `n_terms` terms. With another number of terms, the better of two: from `previous` re-spaced to `n_terms` terms
    /// over its exponents' range, and from the scan (neither start is sure to reach the better minimum). Without
    /// `previous`, from the scan: the best of the optimizations started from the scan's `SCAN_STARTS` best series (the
    /// objective has several minima in alpha and beta).
    pub fn fit(&self, shells: &[AimpShell], n_electrons: usize, previous: Option<&ScreenedCoulomb>, n_terms: usize) -> ScreenedCoulomb {
        let target = FitTarget::new(shells, n_electrons, &self.settings.grid);
        let bfgs = &self.settings.bfgs;
        let even_tempered = match previous {
            // A previous series reaching below the floor (another target) is moved up to it first.
            Some(previous) if previous.exponents.len() == n_terms && within_bounds(&previous.exponents, &target) => {
                optimise_even_tempered(&target, previous, bfgs)
            }
            Some(previous) => {
                let respaced = optimise_even_tempered(&target, &respaced(&target, previous, n_terms), bfgs);
                let scanned = best_from_scan(&target, n_terms, bfgs);
                if respaced.rmsd <= scanned.rmsd { respaced } else { scanned }
            }
            None => best_from_scan(&target, n_terms, bfgs),
        };
        let well_tempered = optimise_well_tempered(&target, &even_tempered, bfgs);
        // From a previous fit of as many terms: never worse than its exponents with refitted coefficients (its series
        // is only approximated by the even-tempered start).
        match previous.filter(|p| p.exponents.len() == n_terms && within_bounds(&p.exponents, &target)) {
            Some(previous) => {
                let mut scratch = FitScratch::new(&target, n_terms);
                let kept = screened_coulomb(&target, &previous.exponents, &mut scratch);
                if kept.rmsd < well_tempered.rmsd { kept } else { well_tempered }
            }
            None => well_tempered,
        }
    }

    /// The coefficients alone refitted to the potential of `shells`, with the exponents of `previous`: linear in the
    /// density, so the AIMP follows it continuously (the exponents' optimization moves them slightly from one target to
    /// the next, even when the target hardly changes).
    pub fn refit_coefficients(&self, shells: &[AimpShell], n_electrons: usize, previous: &ScreenedCoulomb) -> ScreenedCoulomb {
        let target = FitTarget::new(shells, n_electrons, &self.settings.grid);
        let mut scratch = FitScratch::new(&target, previous.exponents.len());
        screened_coulomb(&target, &previous.exponents, &mut scratch)
    }

    /// `start` (a well-tempered fit) with all its exponents optimized freely, its number of terms kept.
    pub fn free(&self, shells: &[AimpShell], n_electrons: usize, start: &ScreenedCoulomb) -> ScreenedCoulomb {
        let target = FitTarget::new(shells, n_electrons, &self.settings.grid);
        optimise_free_exponents(&target, &start.exponents, &self.settings)
    }

    /// `start` (a well-tempered fit) with free exponents and as few terms as keep the RMSD below the
    /// threshold. If even the free fit with all terms is above it, that fit is returned.
    pub fn reduce(&self, shells: &[AimpShell], n_electrons: usize, start: &ScreenedCoulomb) -> ScreenedCoulomb {
        let target = FitTarget::new(shells, n_electrons, &self.settings.grid);
        optimise_free(&target, start, &self.settings)
    }
}

/// The RMSD of a fit as it is (no refit) against the potential of `shells`: how far an AIMP's screened Coulomb terms
/// are from a density they were not fitted to.
pub fn rmsd_against(shells: &[AimpShell], n_electrons: usize, screened_coulomb: &ScreenedCoulomb, grid: &GridInput) -> f64 {
    let target = FitTarget::new(shells, n_electrons, grid);
    fit::evaluate_rmsd(&target, &screened_coulomb.exponents, &screened_coulomb.coefficients)
}

// Exponents in descending order, with fitted coefficients.
fn screened_coulomb(target: &FitTarget, exponents: &[f64], scratch: &mut FitScratch) -> ScreenedCoulomb {
    let mut exponents = exponents.to_vec();
    exponents.sort_by(|a, b| b.total_cmp(a));
    let objective = fit::fit_coefficients(target, &exponents, scratch);
    ScreenedCoulomb { exponents, coefficients: scratch.coefficients.clone(), rmsd: objective.sqrt() }
}

// The even-tempered series of n_terms terms over the exponent range of `previous` (its lower end at least the target's
// floor), its coefficients fitted.
fn respaced(target: &FitTarget, previous: &ScreenedCoulomb, n_terms: usize) -> ScreenedCoulomb {
    let exp_min = previous.exponents.iter().fold(f64::INFINITY, |a, b| a.min(*b)).max(target.min_exponent);
    let exp_max = previous.exponents.iter().fold(0.0_f64, |a, b| a.max(*b)).min(target.max_exponent).max(10.0 * exp_min);
    let mut exponents = vec![0.0; n_terms];
    fill_even_tempered(exp_min, (exp_max / exp_min).powf(1.0 / (n_terms - 1) as f64), &mut exponents);
    let mut scratch = FitScratch::new(target, n_terms);
    screened_coulomb(target, &exponents, &mut scratch)
}

// z_{n-1-k} = alpha beta^k, descending.
fn fill_even_tempered(alpha: f64, beta: f64, exponents: &mut [f64]) {
    let n_terms = exponents.len();
    for (z, k) in exponents.iter_mut().zip((0..n_terms).rev()) {
        *z = alpha * beta.powi(k as i32);
    }
}

fn even_tempered_parameters(exponents: &[f64]) -> (f64, f64) {
    let exp_max = exponents.iter().fold(0.0_f64, |a, b| a.max(*b));
    let exp_min = exponents.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    (exp_min, (exp_max / exp_min).powf(1.0 / (exponents.len() - 1) as f64))
}

// The even-tempered series a fit starts from: over the fitted region's natural range, z ~ 1/r^2 at its inner and outer
// edge, a scan of the steepest term from 1e-4 to 1 times 1/r_first^2 and the most diffuse from 0.01 to 10 times
// 1/r_last^2 (quarter decades), never below the target's floor, its coefficients fitted; the `SCAN_STARTS` best, best
// first.
fn scanned_starts(target: &FitTarget, n_terms: usize) -> Vec<ScreenedCoulomb> {
    let r_first = target.grid[0];
    let r_last = target.grid[target.grid.len() - 1];
    let (steep, diffuse) = (1.0 / (r_first * r_first), 1.0 / (r_last * r_last));
    let mut scratch = FitScratch::new(target, n_terms);
    let mut exponents = vec![0.0; n_terms];
    let mut candidates: Vec<(f64, f64, f64)> = Vec::new();
    for a in 0..=16 {
        let exp_max = steep * 10.0_f64.powf(-0.25 * a as f64);
        for b in 0..=12 {
            let exp_min = (diffuse * 10.0_f64.powf(-2.0 + 0.25 * b as f64)).max(target.min_exponent);
            let beta = (exp_max / exp_min).powf(1.0 / (n_terms - 1) as f64);
            if beta < 1.05 {
                continue;
            }
            fill_even_tempered(exp_min, beta, &mut exponents);
            let objective = fit::fit_coefficients(target, &exponents, &mut scratch);
            candidates.push((objective, exp_min, beta));
        }
    }
    candidates.sort_by(|x, y| x.0.total_cmp(&y.0));
    candidates
        .iter()
        .take(SCAN_STARTS)
        .map(|&(_, alpha, beta)| {
            fill_even_tempered(alpha, beta, &mut exponents);
            screened_coulomb(target, &exponents, &mut scratch)
        })
        .collect()
}

// The best of the even-tempered optimizations from the scan's best starts.
fn best_from_scan(target: &FitTarget, n_terms: usize, bfgs: &BfgsInput) -> ScreenedCoulomb {
    scanned_starts(target, n_terms)
        .iter()
        .map(|start| optimise_even_tempered(target, start, bfgs))
        .min_by(|x, y| x.rmsd.total_cmp(&y.rmsd))
        .expect("the scan has starts")
}

// An exponent above `floor` as an unconstrained variable, y = ln(z - floor), and back: the bound is built into the
// variable, so an optimum on it is approached rather than a step across it refused. A start on or below the floor
// begins just above it.
fn above_floor(z: f64, floor: f64) -> f64 {
    (z - floor).max(1e-12 * floor).ln()
}

fn from_above_floor(y: f64, floor: f64) -> f64 {
    floor + y.exp()
}

// Optimises alpha and beta of an even-tempered series with the number of terms of start, as
// x = (ln(alpha - floor), ln ln beta): alpha above the target's floor and beta > 1 for any x.
fn optimise_even_tempered(target: &FitTarget, start: &ScreenedCoulomb, input: &BfgsInput) -> ScreenedCoulomb {
    let n_terms = start.exponents.len();
    let (alpha, beta) = even_tempered_parameters(&start.exponents);
    let mut scratch = FitScratch::new(target, n_terms);
    let mut exponents = vec![0.0; n_terms];
    let floor = target.min_exponent;

    // The start's steepest term within the ceiling (alpha may have moved up onto the floor's margin).
    let alpha_start = from_above_floor(above_floor(alpha, floor), floor);
    let beta = beta.min((target.max_exponent / alpha_start).powf(1.0 / (n_terms - 1) as f64)).max(1.0 + 1e-9);
    let x = bfgs::minimise(&[above_floor(alpha, floor), beta.ln().ln()], input, |x, gradient| {
        let ln_beta = x[1].exp();
        let alpha = from_above_floor(x[0], floor);
        fill_even_tempered(alpha, ln_beta.exp(), &mut exponents);
        if !within_ceiling(&exponents, target) {
            return None;
        }
        let objective = fit::fit_coefficients(target, &exponents, &mut scratch);
        if !objective.is_finite() {
            return None;
        }
        // ln z_{n-1-k} = ln alpha + k ln beta; d ln alpha / d x0 = (alpha - floor) / alpha.
        gradient[0] = scratch.gradient.iter().sum::<f64>() * (alpha - floor) / alpha;
        gradient[1] = ln_beta * scratch.gradient.iter().rev().enumerate().map(|(k, g)| k as f64 * g).sum::<f64>();
        Some(objective)
    });
    fill_even_tempered(from_above_floor(x[0], floor), x[1].exp().exp(), &mut exponents);
    screened_coulomb(target, &exponents, &mut scratch)
}

// z_k = alpha beta^(k-1) (1 + gamma (k/N)^delta), k = 1..N, stored descending (the most diffuse, k = 1, last).
fn fill_well_tempered(alpha: f64, beta: f64, gamma: f64, delta: f64, exponents: &mut [f64]) {
    let n_terms = exponents.len();
    for (z, k) in exponents.iter_mut().zip((1..=n_terms).rev()) {
        let t = k as f64 / n_terms as f64;
        *z = alpha * beta.powi(k as i32 - 1) * (1.0 + gamma * t.powf(delta));
    }
}

// Optimises a well-tempered series from the even-tempered `start` (gamma small, so it starts from start's quality), as
// x = (ln(alpha - floor), ln ln beta, ln gamma, ln delta): alpha above the target's floor, beta > 1, gamma and
// delta > 0 for any x. Each ratio of neighbouring exponents is at least beta, so the series stays ordered and spread.
fn optimise_well_tempered(target: &FitTarget, start: &ScreenedCoulomb, input: &BfgsInput) -> ScreenedCoulomb {
    let n_terms = start.exponents.len();
    let (alpha, beta) = even_tempered_parameters(&start.exponents);
    let mut scratch = FitScratch::new(target, n_terms);
    let mut exponents = vec![0.0; n_terms];
    let floor = target.min_exponent;
    let parameters = |x: &[f64]| (from_above_floor(x[0], floor), x[1].exp().exp(), x[2].exp(), x[3].exp());

    let mut best = start.clone();
    // The start: gamma small, beta lowered so that the steepest exponent stays the even-tempered one's (which may lie
    // on the ceiling).
    let gamma = 1e-3_f64;
    let beta = (beta / (1.0 + gamma).powf(1.0 / (n_terms - 1) as f64)).max(1.0 + 1e-9);
    for delta in [1.0_f64, 3.0, 6.0] {
        let x = bfgs::minimise(&[above_floor(alpha, floor), beta.ln().ln(), gamma.ln(), delta.ln()], input, |x, gradient| {
            let (alpha, beta, gamma, delta) = parameters(x);
            fill_well_tempered(alpha, beta, gamma, delta, &mut exponents);
            if !within_ceiling(&exponents, target) {
                return None;
            }
            let objective = fit::fit_coefficients(target, &exponents, &mut scratch);
            if !objective.is_finite() {
                return None;
            }
            // ln z_k = ln alpha + (k-1) ln beta + ln(1 + gamma t_k^delta), t_k = k/N; scratch.gradient is d/d ln z.
            let (mut g_alpha, mut g_beta, mut g_gamma, mut g_delta) = (0.0, 0.0, 0.0, 0.0);
            for (g, k) in scratch.gradient.iter().zip((1..=n_terms).rev()) {
                let t = k as f64 / n_terms as f64;
                let t_delta = t.powf(delta);
                let factor = 1.0 + gamma * t_delta;
                g_alpha += g;
                g_beta += g * (k - 1) as f64;
                g_gamma += g * t_delta / factor;
                g_delta += g * gamma * t_delta * t.ln() / factor;
            }
            gradient[0] = g_alpha * (alpha - floor) / alpha;
            gradient[1] = g_beta * beta.ln();
            gradient[2] = g_gamma * gamma;
            gradient[3] = g_delta * delta;
            Some(objective)
        });
        let (alpha, beta, gamma, delta) = parameters(&x);
        fill_well_tempered(alpha, beta, gamma, delta, &mut exponents);
        let fitted = screened_coulomb(target, &exponents, &mut scratch);
        if fitted.rmsd < best.rmsd {
            best = fitted;
        }
    }
    best
}

// Exponents within the target's ceiling (`FitTarget::max_exponent`; also what keeps a step that overflows exp
// infeasible). The floor is built into the variables.
fn within_ceiling(exponents: &[f64], target: &FitTarget) -> bool {
    // A rounding margin: an optimum on the ceiling passes through the variables and back.
    exponents.iter().all(|z| z.is_finite() && *z <= target.max_exponent * (1.0 + 1e-9))
}

// A start this target allows: between its floor and its ceiling.
fn within_bounds(exponents: &[f64], target: &FitTarget) -> bool {
    within_ceiling(exponents, target) && exponents.iter().all(|z| *z >= target.min_exponent)
}

// The smallest distance between any two of ln z.
fn min_log_gap(ln_exponents: &[f64]) -> f64 {
    let mut gap = f64::INFINITY;
    for (i, a) in ln_exponents.iter().enumerate() {
        for b in ln_exponents[i + 1..].iter() {
            gap = gap.min((a - b).abs());
        }
    }
    gap
}

// All exponents optimized as y_k = ln(z_k - floor) (above the target's floor for any y); two exponents closer than the
// smallest ratio allowed are infeasible.
fn optimise_free_exponents(target: &FitTarget, exponents: &[f64], settings: &ScreenedCoulombSettings) -> ScreenedCoulomb {
    let floor = target.min_exponent;
    let ln_exponents: Vec<f64> = exponents.iter().map(|z| z.ln()).collect();
    // Its starting set's own closest pair is allowed, less a rounding margin (the start passes through the variables).
    let min_gap = settings.min_exponent_ratio.ln().min(min_log_gap(&ln_exponents)) * (1.0 - 1e-9);
    let y0: Vec<f64> = exponents.iter().map(|z| above_floor(*z, floor)).collect();
    let mut scratch = FitScratch::new(target, exponents.len());
    let mut trial = vec![0.0; exponents.len()];
    let mut ln_trial = vec![0.0; exponents.len()];

    let y = bfgs::minimise(&y0, &settings.bfgs, |y, gradient| {
        for ((z, ln_z), y) in trial.iter_mut().zip(ln_trial.iter_mut()).zip(y.iter()) {
            *z = from_above_floor(*y, floor);
            *ln_z = z.ln();
        }
        if !within_ceiling(&trial, target) || min_log_gap(&ln_trial) < min_gap {
            return None;
        }
        let objective = fit::fit_coefficients(target, &trial, &mut scratch);
        if !objective.is_finite() {
            return None;
        }
        // d ln z / d y = (z - floor) / z.
        for (g, (g_ln, z)) in gradient.iter_mut().zip(scratch.gradient.iter().zip(trial.iter())) {
            *g = g_ln * (z - floor) / z;
        }
        Some(objective)
    });
    for (z, y) in trial.iter_mut().zip(y.iter()) {
        *z = from_above_floor(*y, floor);
    }
    screened_coulomb(target, &trial, &mut scratch)
}

// Optimises all exponents of start freely, then repeatedly removes the term whose removal (with refitted coefficients)
// raises the RMSD the least, reoptimises, and stops before the RMSD goes above the threshold or the number of terms
// below the minimum.
fn optimise_free(target: &FitTarget, start: &ScreenedCoulomb, settings: &ScreenedCoulombSettings) -> ScreenedCoulomb {
    let reduction = &settings.reduction;
    let mut current = optimise_free_exponents(target, &start.exponents, settings);
    if current.rmsd > reduction.rmsd_threshold {
        return current;
    }
    while current.exponents.len() > reduction.min_terms {
        let n_terms = current.exponents.len() - 1;
        let mut scratch = FitScratch::new(target, n_terms);
        let mut without = vec![0.0; n_terms];
        let mut best = (f64::INFINITY, 0);
        for k in 0..current.exponents.len() {
            for (z, (_, exp)) in without.iter_mut().zip(current.exponents.iter().enumerate().filter(|(i, _)| *i != k)) {
                *z = *exp;
            }
            let objective = fit::fit_coefficients(target, &without, &mut scratch);
            if objective < best.0 {
                best = (objective, k);
            }
        }
        for (z, (_, exp)) in without.iter_mut().zip(current.exponents.iter().enumerate().filter(|(i, _)| *i != best.1)) {
            *z = *exp;
        }
        let candidate = optimise_free_exponents(target, &without, settings);
        if candidate.rmsd > reduction.rmsd_threshold {
            break;
        }
        current = candidate;
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::{Matrix, MatrixTraitMut};
    use runtime as _;

    // Na+ (1s2 2s2 2p6) from a primitive basis: the shells of an uncontracted SCF, rounded to a few digits (the fit
    // needs a realistic density, not these exact numbers).
    pub(crate) fn sodium_shells() -> Vec<AimpShell> {
        let s_exponents = vec![4193.91825, 625.828868, 141.767558, 39.5163047, 20.7925149, 12.0431432, 2.00415044, 0.662472387, 0.054471349, 0.0292995201];
        let s = [
            [0.00661562, 0.04396176, 0.19310850, 0.46767765, 0.03248237, 0.38904646, 0.02912563, -0.00793187, 0.00272272, -0.00181521],
            [-0.00163580, -0.01081108, -0.05247568, -0.13501627, -0.07205902, -0.12510258, 0.57720829, 0.53299061, 0.02771253, -0.01638399],
        ];
        let p_exponents = vec![76.1127322, 17.3613106, 5.20163192, 1.66304756, 0.512868961, 0.052];
        let p = [0.01549465, 0.09984890, 0.31193834, 0.49550564, 0.31994638, 0.00861014];
        let mut s_coefficients = Matrix::<f64>::new(10, 2);
        for (col, values) in s_coefficients.iter_mut().zip(s.iter()) {
            col.copy_from_slice(values);
        }
        let mut p_coefficients = Matrix::<f64>::new(6, 1);
        p_coefficients.get_col_mut(0).copy_from_slice(&p);
        vec![
            AimpShell { l: 0, exponents: s_exponents, coefficients: s_coefficients, orbital_energies: vec![-40.8, -3.08], occupations: vec![2.0, 2.0] },
            AimpShell { l: 1, exponents: p_exponents, coefficients: p_coefficients, orbital_energies: vec![-1.79], occupations: vec![6.0] },
        ]
    }

    #[test]
    fn the_series_fit_holds_the_charge_and_is_close() {
        let fit = ScreenedCoulombFit::new(ScreenedCoulombSettings::default());
        let shells = sodium_shells();
        let first = fit.fit(&shells, 10, None, 20);
        assert_eq!(first.exponents.len(), 20);
        assert!((first.coefficients.iter().sum::<f64>() + 10.0).abs() < 1e-10);
        assert!(first.rmsd < 1e-3, "rmsd {}", first.rmsd);
        assert!(first.exponents.windows(2).all(|w| w[0] > w[1]));
        // Warm-started from itself, the same fit.
        let again = fit.fit(&shells, 10, Some(&first), 20);
        assert!(again.rmsd <= first.rmsd * (1.0 + 1e-6));
        // The coefficients alone, on the same shells: the same fit, to the last digits.
        let refitted = fit.refit_coefficients(&shells, 10, &first);
        assert_eq!(refitted.exponents, first.exponents);
        assert!((refitted.rmsd - first.rmsd).abs() < 1e-12);
        assert!(refitted.coefficients.iter().zip(first.coefficients.iter()).all(|(a, b)| (a - b).abs() < 1e-8));
        assert!((rmsd_against(&shells, 10, &first, &fit.settings.grid) - first.rmsd).abs() < 1e-12);
        // More terms, from the fit: the better of the re-spaced fit and a fresh scan, so at least as good as the scan.
        let more = fit.fit(&shells, 10, Some(&first), 26);
        let scanned = fit.fit(&shells, 10, None, 26);
        assert_eq!(more.exponents.len(), 26);
        assert!(more.rmsd <= scanned.rmsd * (1.0 + 1e-12), "{} against {}", more.rmsd, scanned.rmsd);
    }

    #[test]
    fn the_reduction_keeps_the_rmsd_below_its_threshold() {
        let fit = ScreenedCoulombFit::new(ScreenedCoulombSettings::default());
        let shells = sodium_shells();
        let even_tempered = fit.fit(&shells, 10, None, 20);
        let reduced = fit.reduce(&shells, 10, &even_tempered);
        assert!(reduced.exponents.len() < even_tempered.exponents.len());
        assert!(reduced.exponents.len() >= fit.settings.reduction.min_terms);
        assert!(reduced.rmsd <= fit.settings.reduction.rmsd_threshold);
        assert!((reduced.coefficients.iter().sum::<f64>() + 10.0).abs() < 1e-10);
    }

    #[test]
    fn a_coefficient_fit_allocates_nothing() {
        let shells = sodium_shells();
        let target = FitTarget::new(&shells, 10, &GridInput::default());
        let mut scratch = FitScratch::new(&target, 12);
        let mut exponents = vec![0.0; 12];
        fill_even_tempered(0.05, 3.0, &mut exponents);
        fit::fit_coefficients(&target, &exponents, &mut scratch);
        let before = instrumentation::memory::thread_allocations();
        for alpha in [0.04, 0.06, 0.08] {
            fill_even_tempered(alpha, 3.1, &mut exponents);
            fit::fit_coefficients(&target, &exponents, &mut scratch);
        }
        let allocations = instrumentation::memory::thread_allocations() - before;
        assert_eq!(allocations, 0, "three coefficient fits allocated {allocations} times");
    }
}
