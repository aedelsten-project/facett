// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Levels of states and the oscillator strengths between them, whatever made the states (a state interaction's
// eigenstates, a response's excitations). With implicit symmetry the components of a degenerate level are separate
// roots, in whatever mixture the solver found them, and only sums over whole levels are invariant to that mixture.

use std::ops::Range;

/// Hartree in electronvolt (CODATA 2018).
pub const HARTREE_IN_EV: f64 = 27.211386245988;
/// Hartree in cm-1 (CODATA 2018).
pub const HARTREE_IN_CM: f64 = 219474.6313632;

/// Roots grouped by energy: `states` the roots (consecutive, the energies being sorted), `energy` their mean.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    /// The roots' mean energy.
    pub energy: f64,
    /// The roots, consecutive.
    pub states: Range<usize>,
}

/// An absorption from level `from` to the higher level `to`: the oscillator strength summed over the final components
/// and averaged over the initial ones, in total and by polarization.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelTransition {
    /// The lower level's index.
    pub from: usize,
    /// The upper level's index.
    pub to: usize,
    /// The energy difference.
    pub energy: f64,
    /// The oscillator strength.
    pub f: f64,
    /// By polarization, x, y, z.
    pub f_xyz: [f64; 3],
}

/// Every pair of `levels` (lower first, in the order (0, 1), (0, 2), ..., (1, 2), ...), the oscillator strength
/// `f = 2/3 dE |mu|^2` summed over the final level's states and averaged over the initial level's, by polarization:
/// `squared(i, j)` gives `|mu_x|^2, |mu_y|^2, |mu_z|^2` between states `i < j` of `energies`. Spin-free and SO alike.
pub fn level_transitions(energies: &[f64], levels: &[Level], squared: impl Fn(usize, usize) -> [f64; 3]) -> Vec<LevelTransition> {
    let mut transitions = Vec::new();
    for (a, lower) in levels.iter().enumerate() {
        for (b, upper) in levels.iter().enumerate().skip(a + 1) {
            let mut f_xyz = [0.0; 3];
            for i in lower.states.clone() {
                for j in upper.states.clone() {
                    let delta = energies[j] - energies[i];
                    for (f, m2) in f_xyz.iter_mut().zip(squared(i, j)) {
                        *f += 2.0 / 3.0 * delta * m2;
                    }
                }
            }
            let g = lower.states.len() as f64;
            f_xyz.iter_mut().for_each(|f| *f /= g);
            transitions.push(LevelTransition { from: a, to: b, energy: upper.energy - lower.energy, f: f_xyz.iter().sum(), f_xyz });
        }
    }
    transitions
}

/// The oscillator-strength table of `transitions` from `f_threshold` up (`what` the levels are made of: "roots",
/// "SO states").
pub fn print_transitions(transitions: &[LevelTransition], f_threshold: f64, what: &str) {
    let shown: Vec<&LevelTransition> = transitions.iter().filter(|t| t.f >= f_threshold).collect();
    report::say!("\n  Oscillator strengths, summed over the final level's {what} and averaged over the initial level's");
    if shown.is_empty() {
        report::say!("  (none from {} up)", report::short_e(f_threshold));
    } else {
        report::say!("  {:>4}  {:>4}  {:>10}  {:>11}  {:>9}  {:>11}  {:>11}  {:>11}  {:>11}", "From", "To", "dE (eV)", "dE (cm-1)", "nm", "f", "f_x", "f_y", "f_z");
        for t in &shown {
            let cm = t.energy * HARTREE_IN_CM;
            report::say!(
                "  {:>4}  {:>4}  {:>10.4}  {:>11.1}  {:>9.1}  {:>11.4e}  {:>11.4e}  {:>11.4e}  {:>11.4e}",
                t.from + 1, t.to + 1, t.energy * HARTREE_IN_EV, cm, 1e7 / cm, t.f, t.f_xyz[0], t.f_xyz[1], t.f_xyz[2]
            );
        }
    }
    let hidden = transitions.len() - shown.len();
    if hidden > 0 {
        report::say!("  {hidden} transition(s) below {} not printed", report::short_e(f_threshold));
    }
}

/// Consecutive roots of the sorted `energies` within `window` of the first of their level.
pub fn group_levels(energies: &[f64], window: f64) -> Vec<Level> {
    let mut levels = Vec::new();
    let mut first = 0;
    for k in 1..=energies.len() {
        if k == energies.len() || energies[k] - energies[first] > window {
            let members = &energies[first..k];
            levels.push(Level { energy: members.iter().sum::<f64>() / members.len() as f64, states: first..k });
            first = k;
        }
    }
    levels
}
