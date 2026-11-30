// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// State interaction: matrix elements between CASSCF states and the properties of the states, after Malmqvist (RASSI:
// P.-Å. Malmqvist, B. O. Roos, Chem. Phys. Lett. 155, 189 (1989)). One code serves the automatic run after an SA-CASSCF
// and the standalone `si` stage; which route a set of states takes depends on the states, not on an entry point. States
// of one run share their orbitals and are eigenstates of one Hamiltonian (the CASSCF's CI is solved again in its final
// orbitals), so the overlap is 1 and the Hamiltonian diagonal: no biorthonormalization, no Hamiltonian between states
// (`OneRun`, the fast path). States of several runs are biorthonormalized pair by pair (`runs`).
//
// transition.rs  the CI engine rebuilt from stored vectors; spin-free transition densities between every pair
// spectrum.rs    transition dipoles, oscillator strengths, the roots grouped into levels, the report
// soc.rs         spin-orbit coupling between spin-free states, the SO states, the g-tensor
// biorth.rs      two runs' orbitals made biorthonormal, their CI vectors counter-transformed
// between.rs     overlap, Hamiltonian and transition densities between two runs of one spin
// runs.rs        the SI of several runs
// citations.rs   the references, cited where each part has run

/// Spin-orbit coupling between spin-free states: the SO states, their spectrum, the g-tensor.
pub mod soc;
/// The polarizable environment's response to the transitions.
pub mod environment;
/// Overlap, Hamiltonian and transition densities between two runs of one spin.
pub mod between;
/// Two runs' orbitals made biorthonormal, their CI vectors counter-transformed.
pub mod biorth;
mod citations;
mod runs;
mod spectrum;
mod transition;

pub use runs::{several_runs, SameSpinIntegrals, SeveralRunsResult, SpinFreeOfSpin};
pub use properties::levels::{Level, LevelTransition};
pub use spectrum::Spectrum;
pub use transition::{transition_densities, TransitionDensities};

use aedelsten::arrays::matrix::{Matrix, MatrixMath};
use mcscf::{CiVectorsOnFile, Key, KeyKind};
use properties::OneElectronOperator;
use runtime::communicator::Communicator;

/// The timed phases of this crate: the labels of their spans.
pub mod phases {
    pub const TRANSITION_DENSITIES: &str = "State-interaction transition densities";
    pub const ENVIRONMENT_RESPONSE: &str = "The environment's response to the transitions";
}

/// How an SI is run. Filled through `set` from the key table `StateInteractionParameters::KEYS` (the standalone stage's
/// keys); the automatic run after a CASSCF takes the defaults.
#[derive(Debug, Clone)]
pub struct StateInteractionParameters {
    /// Transitions between levels with an oscillator strength below this are counted, not printed.
    pub f_threshold: f64,
    /// Roots within this energy (Eh) of a level's lowest root are components of that level (implicit symmetry: the
    /// components of a degenerate level are separate roots).
    pub degeneracy: f64,
    /// States of several runs need not be orthogonal: overlap eigenvalues below this are near-linear dependencies,
    /// dropped.
    pub linear_dependence: f64,
    /// The level of the spin-free energies.
    pub energies: Energies,
    /// Runs read from files, besides (after) a job's CASSCF stages: a CASSCF's orbital file, or a CASPT2 or NEVPT2
    /// stage's file (its reference's, with its energies).
    pub runs: Vec<String>,
}

/// The spin-free energies an SI puts on the diagonal: each run's block computed (CASSCF) or a perturbation theory's, a
/// diagonal or a full effective Hamiltonian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Energies {
    /// The CASSCF energies; between runs of one spin the Hamiltonian computed.
    Casscf,
    /// CASPT2 energies: the caller hands each run over with its states' SS-CASPT2 energies, sorted by them
    /// (OpenMolcas's EJOB), or rotated to its MS-CASPT2 states with their energies (HEFF: the run's block its effective
    /// Hamiltonian); between runs of one spin the overlap approximation `H_ij = 1/2 S_ij (H_ii + H_jj)` over those
    /// states (for HEFF the same as `1/2 (H_A S + S H_B)` over the CASSCF states). Spin-orbit couplings and transition
    /// moments are those of the (rotated) CASSCF wave functions.
    Caspt2,
    /// As `Caspt2`, with PC-NEVPT2: SS-PC-NEVPT2 energies, or the QD-PC-NEVPT2 states.
    PcNevpt2,
    /// As `Caspt2`, with SC-NEVPT2: SS-SC-NEVPT2 energies, or the QD-SC-NEVPT2 states.
    ScNevpt2,
}

impl Energies {
    /// The value of the `energies` key.
    pub fn key(self) -> &'static str {
        match self {
            Energies::Casscf => "casscf",
            Energies::Caspt2 => "caspt2",
            Energies::PcNevpt2 => "pc-nevpt2",
            Energies::ScNevpt2 => "sc-nevpt2",
        }
    }

    /// The method's name in reports.
    pub fn name(self) -> &'static str {
        match self {
            Energies::Casscf => "CASSCF",
            Energies::Caspt2 => "CASPT2",
            Energies::PcNevpt2 => "PC-NEVPT2",
            Energies::ScNevpt2 => "SC-NEVPT2",
        }
    }

    /// The multistate method whose effective Hamiltonian a run enters with (HEFF), in reports.
    pub fn multistate_name(self) -> &'static str {
        match self {
            Energies::Casscf => "CASSCF",
            Energies::Caspt2 => "MS-CASPT2",
            Energies::PcNevpt2 => "QD-PC-NEVPT2",
            Energies::ScNevpt2 => "QD-SC-NEVPT2",
        }
    }

    /// A perturbation theory's energies, coupled between runs of one spin by the overlap.
    pub fn perturbative(self) -> bool {
        self != Energies::Casscf
    }
}

impl Default for StateInteractionParameters {
    fn default() -> Self {
        StateInteractionParameters { f_threshold: 1e-5, degeneracy: 1e-5, linear_dependence: 1e-6, energies: Energies::Casscf, runs: Vec::new() }
    }
}

impl StateInteractionParameters {
    /// The keys of the standalone stage.
    pub const KEYS: &'static [Key] = &[
        Key { name: "min-oscillator-strength", kind: KeyKind::Number, default: "1e-5", help: "oscillator strengths from this size up are printed" },
        Key { name: "degeneracy", kind: KeyKind::Number, default: "1e-5", help: "roots within this energy (Eh) of a level's lowest are one level" },
        Key { name: "linear-dependence", kind: KeyKind::Number, default: "1e-6", help: "states of several runs: overlap eigenvalues below this are dropped" },
        Key { name: "energies", kind: KeyKind::Text, default: "casscf", help: "the spin-free energies: casscf, caspt2, pc-nevpt2 or sc-nevpt2 (each run's caspt2 or nevpt2 stage; overlap coupling between runs, as OpenMolcas's EJOB)" },
        Key { name: "runs", kind: KeyKind::Text, default: "", help: "runs from files, after the job's casscf stages: .casscf.h5, or a caspt2 or nevpt2 stage's .pt2.h5 (comma-separated)" },
    ];

    /// Sets one key from its text value. Unknown keys and bad values are errors, never ignored.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let number = || match value.trim().parse::<f64>() {
            Ok(x) if x.is_finite() && x >= 0.0 => Ok(x),
            _ => Err(format!("{key}: '{value}' is not a number >= 0")),
        };
        match key {
            "min-oscillator-strength" => self.f_threshold = number()?,
            "degeneracy" => self.degeneracy = number()?,
            "linear-dependence" => self.linear_dependence = number()?,
            "runs" => {
                let runs: Vec<String> = value.split(',').map(|path| path.trim().to_string()).collect();
                if runs.iter().any(String::is_empty) {
                    return Err(format!("runs: '{value}' has an empty file name"));
                }
                self.runs = runs;
            }
            "energies" => {
                self.energies = match value.trim().to_lowercase().as_str() {
                    "casscf" => Energies::Casscf,
                    "caspt2" => Energies::Caspt2,
                    "pc-nevpt2" => Energies::PcNevpt2,
                    "sc-nevpt2" => Energies::ScNevpt2,
                    "nevpt2" => return Err("energies: 'nevpt2' names no variant: pc-nevpt2 or sc-nevpt2".to_string()),
                    _ => return Err(format!("energies: '{value}' is not casscf, caspt2, pc-nevpt2 or sc-nevpt2")),
                }
            }
            _ => {
                let known: Vec<&str> = StateInteractionParameters::KEYS.iter().map(|k| k.name).collect();
                return Err(format!("no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

/// The dipole integrals an SI uses (AO basis, about the origin): the electronic electric dipole `-r`, of the plain
/// position operator or of the scalar part of the X2C picture-changed one, and with the picture change the position's
/// spin part (`spin[x][k]`, the convention of `integrals::PictureChangedPosition`).
pub struct DipoleIntegrals<'a> {
    /// The electric dipole `-r`, x, y, z.
    pub electric: &'a OneElectronOperator,
    /// The spin part of the picture-changed position, if any.
    pub spin: Option<&'a [[Matrix<f64>; 3]; 3]>,
}

/// The states of one run (the fast path): CI vectors solved in `orbitals`, their energies the CI's eigenvalues, in
/// ascending order.
pub struct OneRun<'a> {
    /// n x n_mo, with `type_indices` (F, I, 2, S) saying which columns are active.
    pub orbitals: &'a Matrix<f64>,
    /// The orbitals' types, one per column of `orbitals`.
    pub type_indices: &'a [char],
    /// The states' energies, ascending.
    pub energies: &'a [f64],
    /// The states' CI vectors, as stored.
    pub ci: &'a CiVectorsOnFile,
    /// An upper bound on the energy of the run's next root (`McscfResult::next_root_energy`), `None` if unknown:
    /// whether the highest level is complete.
    pub next_energy: Option<f64>,
}

/// What an SI found: the transition densities (for the file), the spectrum, with SOC the SO states, and with a
/// polarizable environment its response to the transitions.
pub struct StateInteractionResult {
    /// The spin-free transition densities.
    pub densities: TransitionDensities,
    /// The levels and the transitions between them.
    pub spectrum: Spectrum,
    /// With SOC, the SO states.
    pub spin_orbit: Option<soc::SpinOrbitStates>,
    /// With a polarizable environment, its response.
    pub environment: Option<environment::EnvironmentResponse>,
}

/// The SI of one run's states: transition densities between every pair, transition dipoles from `dipole_ao` (the x, y,
/// z moment integrals about the origin, AO basis), oscillator strengths per level; reported. With `spin_orbit` (the
/// system's AO planes, `IntegralInput::spin_orbit`) also the SO states among the run's states and their M_s components
/// (`soc::one_run`), when the states have spin. Collective under MPI (the densities are summed over
/// the ranks the CI vectors are spread over); every rank returns the same result.
/// `x2c`: the system is relativistic: the reports say whether the dipoles are picture-changed (`dipoles.spin`).
/// With SOC and `angular_momentum` (the orbital angular momentum about its origin, the plain operator), also the
/// g-tensor of the lowest `2S + 1` SO states (pseudospin S, the run's). With `environment` (a polarizable embedding's
/// couplings), also its response to the transitions from the ground level (`environment::response`).
#[allow(clippy::too_many_arguments)]
pub fn run_one(
    params: &StateInteractionParameters,
    states: &OneRun<'_>,
    dipoles: &DipoleIntegrals<'_>,
    spin_orbit: Option<&[Matrix<f64>; 3]>,
    angular_momentum: Option<&OneElectronOperator>,
    environment: Option<&dyn environment::InductionCouplings>,
    x2c: bool,
    comm: &Communicator,
    budget: &runtime::budget::Budget,
) -> Result<StateInteractionResult, String> {
    let active: Vec<usize> = (0..states.type_indices.len()).filter(|&j| states.type_indices[j] == '2').collect();
    if active.len() != states.ci.n_orbitals {
        return Err(format!("the CI vectors are over {} active orbitals; the orbitals have {}", states.ci.n_orbitals, active.len()));
    }
    if states.energies.len() != states.ci.roots {
        return Err(format!("{} energies for {} CI vectors", states.energies.len(), states.ci.roots));
    }
    if states.energies.windows(2).any(|w| w[1] < w[0]) {
        return Err("the states' energies are not in ascending order".to_string());
    }
    let densities = report::timed(phases::TRANSITION_DENSITIES, || transition_densities(states.ci, comm, budget))?;
    let c_active = mcscf::spaces::OrbitalSpaces::columns(states.orbitals, &active);
    let spectrum = Spectrum::new(&densities, states.energies, states.next_energy, &c_active, dipoles.electric, params.degeneracy)?;
    let picture_change = match (x2c, dipoles.spin.is_some()) {
        (false, _) => None,
        (true, true) => Some("X2C-transformed dipoles: the scalar part here, its spin-dependent part in the SO dipoles"),
        (true, false) => Some("none: the dipole integrals are the plain operator's, not X2C-transformed"),
    };
    spectrum.print(params, states.ci.two_s, picture_change);
    let environment_response = match environment {
        Some(couplings) => {
            let response = report::timed(phases::ENVIRONMENT_RESPONSE, || {
                environment::response(couplings, &densities, states.energies, &spectrum.levels, &c_active, &spectrum.dipoles, params.degeneracy, budget)
            })?;
            if let Some(response) = &response {
                response.print(&spectrum.levels);
                citations::environment_response();
            }
            response
        }
        None => None,
    };
    let spin_orbit = match (spin_orbit, densities.spin.as_ref()) {
        (None, _) => None,
        // Spin densities exist for every S > 0.
        (Some(_), None) => {
            report::warn("spin-orbit coupling: the states are singlets, which couple only to states of other spins (an SI of several runs)");
            None
        }
        (Some(planes), Some(spin)) => {
            let a_active = planes.each_ref().map(|plane| plane.congruence_transform(&c_active));
            let position_spin = dipoles.spin.map(|planes| planes.each_ref().map(|component| component.each_ref().map(|plane| plane.congruence_transform(&c_active))));
            let mut so = soc::one_run(states.energies, states.ci.two_s, spin, &a_active, position_spin.as_ref())?;
            so.spectrum(|i, j| std::array::from_fn(|x| spectrum.dipoles[(TransitionDensities::pair(i, j), x)]), params.degeneracy);
            so.print(params.f_threshold, picture_change);
            if let Some(couplings) = environment {
                let mu = |i: usize, j: usize| -> [f64; 3] { std::array::from_fn(|x| spectrum.dipoles[(TransitionDensities::pair(i, j), x)]) };
                let so_mu = soc::so_dipoles(&so.states, &so.vectors, mu, so.dipole_spin.as_ref());
                let response = report::timed(phases::ENVIRONMENT_RESPONSE, || {
                    environment::spin_orbit_response(couplings, &densities, &so, &c_active, &so_mu, params.degeneracy, budget)
                })?;
                if let Some(response) = &response {
                    response.print(&so.levels);
                }
                so.environment = response;
            }
            if let Some(l) = angular_momentum {
                use aedelsten::arrays::array3d::Array3DTrait;
                let l_active = l.in_basis(&c_active, &c_active);
                let angular = |i: usize, j: usize| -> [f64; 3] {
                    let gamma = densities.gamma.view_sub_matrix(TransitionDensities::pair(i, j));
                    std::array::from_fn(|k| l_active.component(k).frobenius_inner(&gamma))
                };
                let g = so.g_tensor(angular, |i, j| if i == j { 1.0 } else { 0.0 }, states.ci.two_s, 0, l.origin)?;
                g.print(&so.energies, x2c.then_some("none: L and S are the plain operators (no picture-changed Zeeman integrals yet)"));
                so.g_tensor = Some(g);
            }
            Some(so)
        }
    };
    citations::state_interaction();
    Ok(StateInteractionResult { densities, spectrum, spin_orbit, environment: environment_response })
}

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
