// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The SCF: restricted and unrestricted Hartree-Fock/Kohn-Sham, solved by scf/solver.rs (DIIS, EDIIS or ADIIS, and
// optimal damping). Everything outside this crate goes through `call_scf` and the result types below; the solver and
// the Fock builders are internal.

mod citations;
mod incremental;
mod induction;
mod optimizer;
mod restricted;
mod simplex;
mod solver;
mod stability;
mod state;
mod symmetry;
mod unrestricted;

pub use optimizer::{call_scf, minimum_bytes, SCFParameters, SCFResult, SpinOrbitals, StartGuess};
pub use symmetry::FockSymmetrisation;

/// The solver's spans, beside the Fock builds: a build entering the history, and the choice of the next trial; and
/// the direct Fock builds by kind, when they are incremental (scf/incremental.rs).
pub(crate) mod phases {
    pub const HISTORY: &str = "SCF history update";
    pub const STEP: &str = "SCF step";
    pub const FOCK_FULL: &str = "Fock build, full";
    pub const FOCK_INCREMENTAL: &str = "Fock build, incremental";
}
