// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The CSF basis, an optional layer over the determinant engine: CSFs are the storage and solver
// basis, all operator algebra stays in determinants, and vectors are converted per configuration.
// The determinant engine never depends on this layer.
//
// tables.rs          the determinant-to-CSF matrix per (open shells, S, M_s), by genealogical coupling
// configurations.rs  configurations of a space, and each determinant's fermion sign
// engine.rs          `CsfEngine` behind `CiEngine`: distributed conversions, exact diagonal

mod configurations;
mod engine;
/// Determinant-to-CSF tables: the spin couplings of a configuration's open shells.
pub mod tables;

#[allow(unused_imports)] // for the drivers (CASSCF)
pub use engine::{CsfEngine, CsfHamiltonian};
