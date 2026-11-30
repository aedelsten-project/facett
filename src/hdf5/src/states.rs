// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Reading a states file back: a state interaction's (`write_si`) or a response's (`write_response_states`), both in
// Molcas's RASSI layout, so a RASSI file of the same basis is read alike. The AO transition densities are read one
// state pair at a time (a file of many states holds n_states^2 n^2 values) and returned in this program's
// normalization.

use std::path::Path;

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};
use aedelsten::{AedelstenContext, SharedCartesianReference};

use crate::export::{basis_fingerprint, STATES_SOURCE};
use crate::ffi::H5File;

/// A states file, open for reading its densities.
pub struct StatesOnFile {
    file: H5File,
    n_ao: usize,
    /// What made the states (`FACETT_STATES_SOURCE`; "RASSI" for a file without it).
    pub source: String,
    /// Per state its energy (Eh), in the file's order.
    pub energies: Vec<f64>,
    /// Per state its 2S + 1.
    pub multiplicities: Vec<i64>,
    /// A response's: per excitation (state k + 1) its irrep, when it was made with a point group.
    pub transition_irreps: Option<Vec<String>>,
    /// A state interaction's: per state its irrep, when it was made with a point group.
    pub state_irreps: Option<Vec<String>>,
}

impl StatesOnFile {
    /// The states file at `path`, whose basis must be `basis`'s (its size, and its fingerprint when the file has one).
    pub fn open(path: &Path, basis: &AedelstenContext) -> Result<StatesOnFile, String> {
        let file = H5File::open(path)?;
        let n_ao = basis.get_n_cont();
        let nbas = file.read_attr_i64("NBAS")?;
        if nbas.len() != 1 || nbas[0] as usize != n_ao {
            let held = nbas.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" + ");
            return Err(format!("holds states in {held} basis functions, but the current basis has {n_ao}"));
        }
        if file.has_attr("BASIS_FINGERPRINT") && file.read_attr_i64("BASIS_FINGERPRINT")?.first().copied() != Some(basis_fingerprint(basis)?) {
            return Err("was written in a different basis (same number of functions, different shells)".to_string());
        }
        if !file.has_dataset("SFS_TRANSITION_DENSITIES") {
            return Err("holds no transition densities (SFS_TRANSITION_DENSITIES)".to_string());
        }
        let source = if file.has_attr(STATES_SOURCE) { file.read_attr_ascii(STATES_SOURCE)? } else { "RASSI".to_string() };
        let (_, energies) = file.read_dataset_f64("SFS_ENERGIES")?;
        let multiplicities = if file.has_attr("STATE_SPINMULT") { file.read_attr_i64("STATE_SPINMULT")? } else { vec![1; energies.len()] };
        let transition_irreps = if file.has_dataset("FACETT_TRANSITION_IRREPS") { Some(file.read_dataset_ascii("FACETT_TRANSITION_IRREPS")?) } else { None };
        let state_irreps = if file.has_dataset("FACETT_STATE_IRREPS") { Some(file.read_dataset_ascii("FACETT_STATE_IRREPS")?) } else { None };
        Ok(StatesOnFile { file, n_ao, source, energies, multiplicities, transition_irreps, state_irreps })
    }

    /// The number of states.
    pub fn n_states(&self) -> usize {
        self.energies.len()
    }

    /// The AO matrix stored for the states `i <= j` (from 0): of `<j| E_pq |i>` (for `i == j` the state's density), in
    /// this program's normalization (`basis`'s Cartesian shells); zero for a pair the file does not hold. One-shot.
    pub fn density(&self, basis: &AedelstenContext, i: usize, j: usize) -> Result<Matrix<f64>, String> {
        let (n, n_states) = (self.n_ao, self.n_states());
        if i > j || j >= n_states {
            return Err(format!("states file: no pair ({}, {}) of {n_states} states (the lower first)", i + 1, j + 1));
        }
        let n_square = (n * n) as u64;
        let data = self.file.read_block_f64("SFS_TRANSITION_DENSITIES", &[i as u64, j as u64, 0], &[1, 1, n_square])?;
        let mut m = Matrix::new_from_vec(n, n, data.into_boxed_slice());
        // Molcas's normalization undone on the rows, then on the columns.
        basis.unrescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, n, m.get_data_mut()).map_err(|e| e.to_string())?;
        let mut m = m.transpose();
        basis.unrescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, n, m.get_data_mut()).map_err(|e| e.to_string())?;
        Ok(m.transpose())
    }
}
