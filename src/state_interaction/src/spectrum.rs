// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Transition dipoles and oscillator strengths between the states of one run, reported per level: with implicit
// symmetry the components of a degenerate level are separate roots, in whatever mixture the CI found them, and only
// sums over whole levels are invariant to that mixture.

use aedelsten::arrays::array3d::Array3DTrait;
use aedelsten::arrays::matrix::Matrix;

use crate::transition::TransitionDensities;
use properties::levels::{group_levels, level_transitions, print_transitions, Level, LevelTransition, HARTREE_IN_EV};
use properties::{Hermiticity, OneElectronOperator};
use crate::StateInteractionParameters;

/// The spectrum of one run's states: its levels and the transitions between them.
#[derive(Debug, Clone)]
pub struct Spectrum {
    /// The roots grouped into levels.
    pub levels: Vec<Level>,
    /// The electronic transition dipoles `<I| -r |J>` (a.u., active part) of every pair `I <= J`, one row per pair
    /// (`TransitionDensities::pair`), x, y, z in the columns. Off the diagonal this is the whole transition dipole:
    /// the inactive electrons and the nuclei do not contribute between orthogonal states.
    pub dipoles: Matrix<f64>,
    /// Every pair of levels, lower first, in the order (0, 1), (0, 2), ..., (1, 2), ...
    pub transitions: Vec<LevelTransition>,
    /// Whether the highest level is complete: the next root lies outside its window (`Some(true)`), inside
    /// (`Some(false)`: the run averaged only some of its components, and every sum over it is wrong), or is unknown
    /// (`None`). Only the highest level can be cut, the states being the lowest roots.
    pub highest_complete: Option<bool>,
    /// The upper bound on the next root's energy the check used.
    pub next_energy: Option<f64>,
}

impl Spectrum {
    /// From the transition densities of states with `energies` (ascending) over the active orbitals `c_active`
    /// (n x n_act) and the electric dipole `dipole` (x, y, z, about the origin); roots within `degeneracy` Eh
    /// of a level's lowest are one level. `next_energy`, an upper bound on the energy of the next root, checks the
    /// highest level: a bound inside its window means the true root is too (it lies between the level and the bound).
    /// One-shot.
    pub fn new(densities: &TransitionDensities, energies: &[f64], next_energy: Option<f64>, c_active: &Matrix<f64>, dipole: &OneElectronOperator, degeneracy: f64) -> Result<Spectrum, String> {
        if dipole.len() != 3 || dipole.hermiticity != Hermiticity::Real {
            return Err(format!("{}: {} components of a {:?} operator given, the three of the electric dipole needed", dipole.name, dipole.len(), dipole.hermiticity));
        }
        // Every pair's dipole in one product with the densities viewed as an n_act^2 x n_pairs matrix.
        let dipoles = dipole.in_basis(c_active, c_active).moments(&densities.gamma.view_as_matrix((2, 1)));
        let levels = group_levels(energies, degeneracy);
        let transitions = level_transitions(energies, &levels, |i, j| {
            let row = TransitionDensities::pair(i, j);
            std::array::from_fn(|x| dipoles[(row, x)] * dipoles[(row, x)])
        });
        let highest_complete = match (next_energy, levels.last()) {
            (Some(next), Some(level)) => Some(next - energies[level.states.start] > degeneracy),
            _ => None,
        };
        Ok(Spectrum { levels, dipoles, transitions, highest_complete, next_energy })
    }

    /// The report: the levels, then the transitions from `params.f_threshold` up. `picture_change`: what to say about
    /// the dipoles' picture change, if anything (a relativistic run).
    pub fn print(&self, params: &StateInteractionParameters, two_s: usize, picture_change: Option<&str>) {
        report::section("State interaction");
        let n_states = self.levels.last().map_or(0, |l| l.states.end);
        report::kv("States", format!("{n_states} of one CASSCF (2S+1 = {}), {} level(s)", two_s + 1, self.levels.len()));
        report::kv("Route", "one run: shared orbitals, orthonormal eigenstates (no biorthonormalization)");
        if params.energies.perturbative() {
            let (name, multistate) = (params.energies.name(), params.energies.multistate_name());
            report::kv("Energies", format!("{name} (EJOB: SS per state, sorted; HEFF: the {multistate} states); moments from the CASSCF wave functions"));
        }
        report::kv("Dipoles", "length gauge, about the origin (independent of it between orthogonal states)");
        if let Some(picture_change) = picture_change {
            report::kv("Picture change", picture_change);
        }
        report::kv("Levels", format!("roots within {} Eh of a level's lowest", report::short_e(params.degeneracy)));
        let n_levels = self.levels.len();
        match (self.highest_complete, self.next_energy) {
            (Some(true), Some(next)) => report::kv("Highest level", format!("complete (next root at or below {next:.10} Eh)")),
            (Some(false), Some(next)) => {
                let level = &self.levels[n_levels - 1];
                report::kv("Highest level", "INCOMPLETE (see the warning)");
                report::warn(format!(
                    "state interaction: level {n_levels} (roots {}-{}) looks incomplete: the next root of the CI, at or below {next:.10} Eh, lies within {} Eh of it, so the run averaged only some of its components. The oscillator strengths to and from it are wrong (summed and averaged over a part); add roots until the level is whole.",
                    level.states.start + 1,
                    level.states.end,
                    report::short_e(params.degeneracy)
                ));
            }
            _ => report::kv("Highest level", "not checked (the CI solved no extra roots)"),
        }

        report::say!("\n  {:>5}  {:>20}  {:>14}  {:>6}  {:>10}", "Level", "Energy (Eh)", "E - E(1) (eV)", "Roots", "States");
        let lowest = self.levels.first().map_or(0.0, |l| l.energy);
        for (k, level) in self.levels.iter().enumerate() {
            let states = if level.states.len() == 1 { format!("{}", level.states.start + 1) } else { format!("{}-{}", level.states.start + 1, level.states.end) };
            report::say!("  {:>5}  {:>20.10}  {:>14.6}  {:>6}  {:>10}", k + 1, level.energy, (level.energy - lowest) * HARTREE_IN_EV, level.states.len(), states);
        }

        print_transitions(&self.transitions, params.f_threshold, "roots");
    }
}
