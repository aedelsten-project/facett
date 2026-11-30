// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Orbital files: the raw restart file the SCF checkpoints into, the final Molcas-style `.scf.h5`, and reading either
// back as a starting guess (projected between bases when they differ); states files (a state interaction's or a
// response's) and reading their densities back. The C HDF5 library is behind ffi.rs; nothing outside this module talks
// to it.

mod export;
mod ffi;
mod restart;
mod states;

pub use export::{basis_fingerprint, orbital_fingerprint, orbital_set, write_final, write_guess, write_mcscf, write_mcscf_checkpoint, write_natural, write_pt2, write_response_states, write_si, Checkpointer, CiBlock, FinalOrbitals, McscfFile, Pt2Energies, Pt2Multistate, RestartBlock, SiFile, CI_FORMAT_VERSION, PT2_FORMAT_VERSION, ResponseStates, STATES_SOURCE};
pub use states::StatesOnFile;
pub use restart::{
    read_pt2, read_root_energies,
    initial_orbitals, read_ci, read_orbital_set, read_restart, InitialBlock,
    OrbitalSet, RestartBlockData, RestartData,
};
