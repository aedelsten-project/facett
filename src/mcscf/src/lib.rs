// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Multiconfigurational methods over the CI engines: CASCI and CASSCF (B. O. Roos, P. R. Taylor, P. E. M. Siegbahn,
// Chem. Phys. 48, 157 (1980)). Independent of where orbitals come from (the driver reads the files) and of the SCF: it
// takes a starting set of orbitals with type indices, the integrals and an ERI backend.
//
// spaces.rs            orbital spaces from type indices or an explicit CAS, and the re-sorting
// active_integrals.rs  core energy, effective one-electron and active two-electron integrals
// density_terms.rs     one-electron terms that depend on the density (polarizable embedding)
// orbital_gradient.rs  the generalized Fock matrix and the orbital gradient (CASSCF)
// casci.rs             the CASCI stage: parameters (key table), run (polarizable: self-consistent), report
// active_space_solver.rs  what an MCSCF needs from its active-space solver (trait); the CI as one (CASSCF)
// citations.rs         the references of the CASSCF
// super_ci_pt.rs       the orbital step's model: the perturbative super-CI, the quasi-Newton's initial inverse Hessian
// orbital_optimization.rs the MCSCF macro-iterations, for any active-space solver

mod active_integrals;
mod active_space_solver;
mod citations;
/// The CASCI stage.
pub mod casci;
/// The roots of a degenerate level made pure, aligned components of their irrep.
pub mod components;
/// The MCSCF orbital optimization (CASSCF).
pub mod orbital_optimization;
/// One-electron terms that depend on the density.
pub mod density_terms;
/// The generalized Fock matrix and the orbital gradient.
pub mod orbital_gradient;
mod super_ci_pt;
/// Orbital spaces from type indices or an explicit CAS.
pub mod spaces;

pub use active_integrals::{active_integrals, ActiveIntegralBuilder, ActiveIntegrals};
pub use casci::{run_casci, CasciParameters, CasciResult, Polarization, StartingOrbitals};
pub use active_space_solver::{fit_stored, gather_vectors, Accuracy, ActiveSpaceSolver, CiSolver, CiVectorsOnFile, SolverStep, StateAnalysis, StoredFit};
pub use orbital_optimization::{optimize_orbitals, run_mcscf, Labelling, McscfParameters, McscfResult, McscfSymmetry, OrbitalCheckpoint, OrbitalOptimization};
pub use density_terms::{DensityTerm, Induction};
pub use orbital_gradient::{OrbitalGradient, Space};

pub use runtime::keys::{Key, KeyKind};

/// The timed phases of this crate: the labels of their spans.
pub mod phases {
    pub const ACTIVE_INTEGRALS: &str = "Active-space integrals";
    pub const CI: &str = "CI (Davidson)";
    pub const ACTIVE_FOCK: &str = "Active Fock matrix (J/K of D_A)";
    /// The active Fock matrix's part the walk did not build: J/K of the change of D_A since the walk's.
    pub const ACTIVE_FOCK_CHANGE: &str = "Active Fock matrix (J/K of D_A's change)";
    pub const ORBITAL_GRADIENT: &str = "Orbital gradient";
    pub const ORBITAL_STEP: &str = "Orbital step";
    pub const PERTURBATIVE_MODEL: &str = "Perturbative super-CI model";
    pub const QUASI_NEWTON: &str = "Quasi-Newton (L-BFGS)";
    pub const ORBITAL_ROTATION: &str = "Orbital rotation and orthonormalization";
}

#[cfg(test)]
mod tests;
