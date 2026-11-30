// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Reading orbitals back in to start a calculation from them: `--start <file>`.
//
// Two kinds of file are understood (both written by hdf5/export.rs): the raw restart file
// (native normalization, sizes plus a basis fingerprint) and the final `.scf.h5` (Molcas layout
// and Molcas's Cartesian normalization, which is undone here). Either way what comes out is
// `RestartData`: AO-basis coefficients in this program's own normalization, and occupations.
//
// The guess handed to the SCF solver is built by `initial_orbitals`. In the solver's
// orthonormal basis (`X`, with `X^T S X = 1`) the occupied restart orbitals become
//
//     C_orth = X^T S_BA C_A,
//
// followed by a Loewdin re-orthonormalization of just those columns. `S_BA` is the overlap between
// the current basis (B) and the basis the restart was written in (A). Restarting in the same basis
// is the special case `S_BA = S_BB`, which also covers a moved geometry (the old orbitals are then no
// longer orthonormal in the new metric); a different basis just needs a different `S_BA`.
//
// Only the OCCUPIED orbitals are projected and orthonormalized; the remaining columns are filled with
// an orthonormal complement of them. That is deliberate and matters: the density depends on the
// occupied space alone, the first Fock build only uses occupied orbitals, and the solver
// diagonalizes the Fock matrix straight afterwards, replacing the virtuals. Orthonormalizing the
// whole set symmetrically instead spreads the non-orthogonality of the (tight, correlating) virtual
// orbitals over the occupied ones, and is ruinous once the geometry or basis changes: for a small
// displacement of one atom it puts the carried-over orbitals 1.5 Eh above converged in cc-pVTZ, against
// 7e-4 Eh with the occupied set alone orthonormalized, in every basis.
//
// Occupations are deliberately not taken from the file blindly: orbitals of a neutral molecule may
// seed a cation or anion. They are kept only if they hold exactly the current electron count;
// otherwise the orbitals are re-occupied aufbau, in the order the file lists them.
//
// A final file's type indices say which orbitals the user wants occupied: they are what pegamoid
// edits (an inspected guess, `facett guess`, with an occupied and a virtual orbital
// swapped), and such an edit changes neither the order of the orbitals nor their occupations. So
// the orbitals of a final file are first sorted by type index (F, I, 1, 2, 3, S; stable), and when
// that moves any, the file's occupations, largest first, are given to them in the new order.

use std::path::Path;

use aedelsten::arrays::matrix::Factor;

use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};
use aedelsten::{AedelstenContext, SharedCartesianReference};

use crate::export::{basis_fingerprint, basis_function_ids, RESTART_FORMAT_VERSION};
use crate::ffi::H5File;

/// One spin block of a restart: AO x MO coefficients (this program's normalization) and the
/// occupation of each orbital, in the order the file lists them.
pub struct RestartBlockData {
    /// AO x MO, this program's normalization.
    pub orbitals: Matrix<f64>,
    /// One per orbital.
    pub occupations: Vec<f64>,
}

/// One block for a restricted restart, two (alpha, beta) for an unrestricted one.
pub struct RestartData {
    /// One block restricted, alpha and beta unrestricted.
    pub blocks: Vec<RestartBlockData>,
    /// The energy stored in the file (of the last Fock build, or the final energy), for information.
    pub energy: Option<f64>,
    /// The orbitals of a final file were re-sorted by its type indices (an edited file): `blocks` hold them, and the
    /// occupations, in the new order.
    pub reordered: bool,
}

/// Reads a raw restart file or a final `.scf.h5`. `basis` is the context describing the basis the
/// file was written in (the current one); the file is checked against it.
pub fn read_restart(path: &Path, basis: &AedelstenContext) -> Result<RestartData, String> {
    let file = H5File::open(path).map_err(|e| format!("cannot read restart file {}: {e}", path.display()))?;
    let n_ao = basis.get_n_cont();
    let described = |e: String| format!("restart file {}: {e}", path.display());

    if file.has_attr("RESTART_FORMAT") {
        read_raw(&file, basis, n_ao).map_err(described)
    } else if is_orbital_file(&file) {
        read_final(&file, basis, n_ao).map_err(described)
    } else {
        Err(described("neither a raw restart file nor a final orbital file written by facett".to_string()))
    }
}

/// One orbital set as a correlated method starts from it: the `MO_*` set of a final `.scf.h5` in
/// file order, with each orbital's occupation, energy and Molcas type index (`F`, `I`, `1`, `2`,
/// `3`, `S`, `D`: frozen, inactive, RAS1, RAS2/CAS active, RAS3, secondary, deleted). The type
/// indices are what a user edits (in pegamoid, say) to choose the orbital spaces, so the order in
/// the file need not follow them; sorting the orbitals into spaces is the method's job.
pub struct OrbitalSet {
    /// AO x MO, in this program's normalization.
    pub orbitals: Matrix<f64>,
    /// One per orbital.
    pub occupations: Vec<f64>,
    /// One per orbital.
    pub energies: Vec<f64>,
    /// One per orbital.
    pub type_indices: Vec<char>,
    /// The file is unrestricted, and this is its natural-orbital set (spin-summed density).
    pub natural: bool,
    /// The energy stored in the file, for information.
    pub energy: Option<f64>,
    /// Supersymmetry labels, one per orbital, when the file has them (`MO_SYMMETRY_LABELS`, a dataset of our own: the
    /// irreps of the point group the orbitals were made in). A run without a point group keeps them; one with a group
    /// relabels the orbitals by its own irreps.
    pub symmetry_labels: Option<Vec<i32>>,
}

/// The root energies of a CASSCF's orbital file (`write_mcscf`'s `ROOT_ENERGIES`, one per root of its CI), `None`
/// if it has none (an SCF's file, or one saved by another program).
pub fn read_root_energies(path: &Path) -> Result<Option<Vec<f64>>, String> {
    let file = H5File::open(path).map_err(|e| format!("orbital file {}: {e}", path.display()))?;
    if !file.has_dataset("ROOT_ENERGIES") {
        return Ok(None);
    }
    let (_, energies) = file.read_dataset_f64("ROOT_ENERGIES").map_err(|e| format!("orbital file {}: {e}", path.display()))?;
    Ok(Some(energies))
}

/// The CI vectors of an orbital file (`write_mcscf`), `None` if it has none. A newer format version is refused.
pub fn read_ci(path: &Path) -> Result<Option<crate::export::CiBlock>, String> {
    let described = |e: String| format!("orbital file {}: {e}", path.display());
    let file = H5File::open(path).map_err(|e| described(e.to_string()))?;
    if !file.has_dataset("CI_COEFFICIENTS") {
        return Ok(None);
    }
    let read = || -> Result<crate::export::CiBlock, String> {
        let version = scalar_i64(&file, "CI_FORMAT_VERSION")?;
        if version > crate::export::CI_FORMAT_VERSION {
            return Err(format!("its CI is in format {version}; this program reads up to {}", crate::export::CI_FORMAT_VERSION));
        }
        let (dims, coefficients) = file.read_dataset_f64("CI_COEFFICIENTS")?;
        let (key_dims, keys) = file.read_dataset_i64("CI_BASIS_KEYS")?;
        if dims.len() != 2 || key_dims != [dims[1], 3] {
            return Err(format!("CI_COEFFICIENTS {dims:?} and CI_BASIS_KEYS {key_dims:?} do not fit"));
        }
        Ok(crate::export::CiBlock {
            csfs: scalar_i64(&file, "CI_CSFS")? == 1,
            two_s: scalar_i64(&file, "CI_TWO_S")? as usize,
            two_ms: scalar_i64(&file, "CI_TWO_MS")?,
            n_electrons: scalar_i64(&file, "CI_ACTIVE_ELECTRONS")? as usize,
            n_orbitals: scalar_i64(&file, "CI_ACTIVE_ORBITALS")? as usize,
            roots: dims[0] as usize,
            dimension: dims[1] as usize,
            keys: keys.iter().map(|&k| k as u64).collect(),
            coefficients,
            fingerprint: scalar_i64(&file, "CI_ORBITAL_FINGERPRINT")?,
        })
    };
    read().map(Some).map_err(described)
}

/// One method's energies in a CASPT2 or NEVPT2 stage's file (`write_pt2`, the set `name`), `None` if the file has none
/// of that method (a CASSCF's file, or a stage that did not run it). A newer format version is refused.
pub fn read_pt2(path: &Path, name: &str) -> Result<Option<crate::export::Pt2Energies>, String> {
    let described = |e: String| format!("PT2 file {}: {e}", path.display());
    let file = H5File::open(path).map_err(|e| described(e.to_string()))?;
    if !file.has_dataset(&format!("PT2_{name}_ENERGIES")) {
        return Ok(None);
    }
    let read = || -> Result<crate::export::Pt2Energies, String> {
        let version = scalar_i64(&file, "PT2_FORMAT_VERSION")?;
        if version > crate::export::PT2_FORMAT_VERSION {
            return Err(format!("its PT2 energies are in format {version}; this program reads up to {}", crate::export::PT2_FORMAT_VERSION));
        }
        let roots = |dataset: &str| -> Result<Vec<usize>, String> {
            let (_, roots) = file.read_dataset_i64(dataset)?;
            roots.iter().map(|&r| usize::try_from(r).ok().filter(|&r| r >= 1).ok_or(format!("{dataset}: root {r}"))).collect()
        };
        let (_, energies) = file.read_dataset_f64(&format!("PT2_{name}_ENERGIES"))?;
        let treated = roots(&format!("PT2_{name}_ROOTS"))?;
        if treated.len() != energies.len() {
            return Err(format!("PT2_{name}: {} roots but {} energies", treated.len(), energies.len()));
        }
        let multistate = if file.has_dataset(&format!("PT2_{name}_MS_ENERGIES")) {
            let ms_roots = roots(&format!("PT2_{name}_MS_ROOTS"))?;
            let (_, ms_energies) = file.read_dataset_f64(&format!("PT2_{name}_MS_ENERGIES"))?;
            let (dims, data) = file.read_dataset_f64(&format!("PT2_{name}_MS_VECTORS"))?;
            let n = ms_roots.len();
            if ms_energies.len() != n || dims != [n as u64, n as u64] {
                return Err(format!("PT2_{name}_MS: {n} roots, {} energies and vectors {dims:?}", ms_energies.len()));
            }
            Some(crate::export::Pt2Multistate { roots: ms_roots, energies: ms_energies, vectors: Matrix::new_from_vec(n, n, data.into_boxed_slice()) })
        } else {
            None
        };
        Ok(crate::export::Pt2Energies { roots: treated, energies, multistate })
    };
    read().map(Some).map_err(described)
}

/// The `MO_*` orbital set of a final `.scf.h5`: for a restricted file its orbitals, for an
/// unrestricted one the natural orbitals of the total density (the set to correlate from). A raw
/// restart file is refused (it has no type indices).
pub fn read_orbital_set(path: &Path, basis: &AedelstenContext) -> Result<OrbitalSet, String> {
    let described = |e: String| format!("orbital file {}: {e}", path.display());
    let file = H5File::open(path).map_err(|e| format!("cannot read orbital file {}: {e}", path.display()))?;
    if file.has_attr("RESTART_FORMAT") {
        return Err(described("is a raw restart file; give the final .scf.h5 (it carries the orbital type indices)".to_string()));
    }
    if !is_orbital_file(&file) {
        return Err(described("not an orbital file written by this program".to_string()));
    }
    let n_ao = basis.get_n_cont();
    let read = || -> Result<OrbitalSet, String> {
        let nbas = file.read_attr_i64("NBAS")?;
        if nbas.len() != 1 || nbas[0] as usize != n_ao {
            let held = nbas.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" + ");
            return Err(format!("holds orbitals in {held} basis functions, but the current basis has {n_ao}"));
        }
        let (dims, ids) = file.read_dataset_i64("BASIS_FUNCTION_IDS")?;
        if dims != [n_ao as u64, 4] || ids != basis_function_ids(basis)? {
            return Err("was written in a different basis (its basis function ids differ from the current ones)".to_string());
        }
        let n_mo = file.read_dataset_f64("MO_OCCUPATIONS")?.1.len();
        let block = read_block(&file, "MO", n_ao, n_mo, true, basis)?;
        let (_, energies) = file.read_dataset_f64("MO_ENERGIES")?;
        let type_indices = read_type_indices(&file, "MO", n_mo)?;
        let symmetry_labels = if file.has_dataset("MO_SYMMETRY_LABELS") {
            let (_, labels) = file.read_dataset_i64("MO_SYMMETRY_LABELS")?;
            if labels.len() != n_mo {
                return Err(format!("MO_SYMMETRY_LABELS has {} entries for {n_mo} orbitals", labels.len()));
            }
            Some(labels.iter().map(|&label| label as i32).collect())
        } else {
            None
        };
        if energies.len() != n_mo {
            return Err(format!("MO_ENERGIES has {} entries for {n_mo} orbitals", energies.len()));
        }
        Ok(OrbitalSet {
            orbitals: block.orbitals,
            occupations: block.occupations,
            energies,
            type_indices,
            natural: file.has_dataset("MO_ALPHA_VECTORS"),
            energy: stored_energy(&file),
            symmetry_labels,
        })
    };
    read().map_err(described)
}

/// A final orbital file: ours (MOLCAS_MODULE), or one pegamoid saved from it (Pegamoid_version), which keeps the
/// basis, the geometry and the `MO_*` sets with the user's type indices, and drops everything else of ours (the module,
/// the energy, the basis fingerprint, the symmetry labels, the CI). A run with a point group labels such orbitals again
/// by its own irreps; the irreps by name survive as pegamoid's notes (`write_pegamoid_notes`).
fn is_orbital_file(file: &H5File) -> bool {
    (file.has_attr("MOLCAS_MODULE") || file.has_attr("Pegamoid_version")) && file.has_attr("NBAS")
}

/// `{prefix}_TYPEINDICES`, one Molcas type index per orbital, in any case (pegamoid and h5py edits).
fn read_type_indices(file: &H5File, prefix: &str, n_mo: usize) -> Result<Vec<char>, String> {
    let types = file.read_dataset_ascii(&format!("{prefix}_TYPEINDICES"))?;
    if types.len() != n_mo {
        return Err(format!("{prefix}_TYPEINDICES has {} entries for {n_mo} orbitals", types.len()));
    }
    types
        .iter()
        .enumerate()
        .map(|(j, t)| {
            let mut chars = t.trim().chars();
            match (chars.next().map(|c| c.to_ascii_uppercase()), chars.next()) {
                (Some(c @ ('F' | 'I' | '1' | '2' | '3' | 'S' | 'D')), None) => Ok(c),
                _ => Err(format!("orbital {}: type index '{t}' is none of F, I, 1, 2, 3, S, D", j + 1)),
            }
        })
        .collect()
}

/// Sorts a final file's spin block by its type indices (F, I, 1, 2, 3, S; stable) and, if that moved any orbital,
/// gives the block's occupations, largest first, to the orbitals in the new order: the type indices are what a user
/// edits to choose the occupied orbitals (module comment). Whether it moved any. Deleted orbitals (D) are refused: the
/// SCF has no way to leave them out. A reordered block whose fully occupied orbitals (`max_occupation`) are not the
/// ones typed F or I is warned about: the type indices then do not say what the restart does.
fn sort_by_type_indices(block: &mut RestartBlockData, types: &[char], prefix: &str, max_occupation: f64) -> Result<bool, String> {
    if let Some(j) = types.iter().position(|&t| t == 'D') {
        return Err(format!("{prefix} orbital {} is deleted (type index D), which an SCF restart cannot leave out", j + 1));
    }
    let rank = |t: char| "FI123S".find(t).unwrap_or(usize::MAX);
    let mut order: Vec<usize> = (0..types.len()).collect();
    order.sort_by_key(|&j| rank(types[j]));
    if order.iter().enumerate().all(|(k, &j)| k == j) {
        return Ok(false);
    }
    let mut sorted = Matrix::<f64>::new(block.orbitals.rows(), block.orbitals.cols());
    for (column, &j) in sorted.iter_mut().zip(&order) {
        column.copy_from_slice(block.orbitals.get_col(j));
    }
    block.orbitals = sorted;
    block.occupations.sort_by(|a, b| b.total_cmp(a));
    let doubly = types.iter().filter(|&&t| t == 'F' || t == 'I').count();
    let full = block.occupations.iter().filter(|&&o| o >= max_occupation - 1e-6).count();
    if doubly != full {
        report::warn(format!(
            "{prefix}: {doubly} orbitals have type index F or I but the file's occupations fill {full}; the restart occupies the first {full} after sorting by type index"
        ));
    }
    Ok(true)
}

fn stored_energy(file: &H5File) -> Option<f64> {
    file.read_attr_f64("ENERGY").ok()?.first().copied()
}

fn scalar_i64(file: &H5File, name: &str) -> Result<i64, String> {
    file.read_attr_i64(name)?.first().copied().ok_or_else(|| format!("attribute {name} is empty"))
}

fn read_raw(file: &H5File, basis: &AedelstenContext, n_ao: usize) -> Result<RestartData, String> {
    let version = scalar_i64(file, "RESTART_FORMAT")?;
    if version != RESTART_FORMAT_VERSION {
        return Err(format!("written with restart format {version}, this program reads format {RESTART_FORMAT_VERSION}"));
    }
    let (file_n_ao, n_mo, n_blocks) = (scalar_i64(file, "N_AO")? as usize, scalar_i64(file, "N_MO")? as usize, scalar_i64(file, "N_SPIN_BLOCKS")?);
    if file_n_ao != n_ao {
        return Err(format!("holds orbitals in {file_n_ao} basis functions, but the current basis has {n_ao}"));
    }
    if file.has_attr("BASIS_FINGERPRINT") && scalar_i64(file, "BASIS_FINGERPRINT")? != basis_fingerprint(basis)? {
        return Err("was written in a different basis (same number of functions, different shells)".to_string());
    }
    let prefixes: &[&str] = match n_blocks {
        1 => &["MO"],
        2 => &["MO_ALPHA", "MO_BETA"],
        n => return Err(format!("has {n} spin blocks")),
    };
    let blocks = prefixes.iter().map(|prefix| read_block(file, prefix, n_ao, n_mo, false, basis)).collect::<Result<_, _>>()?;
    Ok(RestartData { blocks, energy: stored_energy(file), reordered: false })
}

fn read_final(file: &H5File, basis: &AedelstenContext, n_ao: usize) -> Result<RestartData, String> {
    let nbas = file.read_attr_i64("NBAS")?;
    if nbas.len() != 1 || nbas[0] as usize != n_ao {
        let held = nbas.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" + ");
        return Err(format!("holds orbitals in {held} basis functions, but the current basis has {n_ao}"));
    }
    // The final file carries the full basis identity, so compare it all, not just a hash.
    let (dims, ids) = file.read_dataset_i64("BASIS_FUNCTION_IDS")?;
    if dims != [n_ao as u64, 4] || ids != basis_function_ids(basis)? {
        return Err("was written in a different basis (its basis function ids differ from the current ones)".to_string());
    }
    // An unrestricted file also has the natural set as plain MO_*; the spin orbitals are what a
    // restart wants.
    let (prefixes, max_occupation): (&[&str], f64) = if file.has_dataset("MO_ALPHA_VECTORS") { (&["MO_ALPHA", "MO_BETA"], 1.0) } else { (&["MO"], 2.0) };
    let n_mo = file.read_dataset_f64(&format!("{}_OCCUPATIONS", prefixes[0]))?.1.len();
    let (mut blocks, mut reordered) = (Vec::with_capacity(prefixes.len()), false);
    for prefix in prefixes {
        let mut block = read_block(file, prefix, n_ao, n_mo, true, basis)?;
        if file.has_dataset(&format!("{prefix}_TYPEINDICES")) {
            let types = read_type_indices(file, prefix, n_mo)?;
            reordered |= sort_by_type_indices(&mut block, &types, prefix, max_occupation)?;
        }
        blocks.push(block);
    }
    Ok(RestartData { blocks, energy: stored_energy(file), reordered })
}

/// `{prefix}_VECTORS` / `{prefix}_OCCUPATIONS`; `molcas_normalized` says whether the coefficients
/// are in Molcas's Cartesian normalization and need converting back.
fn read_block(file: &H5File, prefix: &str, n_ao: usize, n_mo: usize, molcas_normalized: bool, basis: &AedelstenContext) -> Result<RestartBlockData, String> {
    let (_, mut vectors) = file.read_dataset_f64(&format!("{prefix}_VECTORS"))?;
    let (_, occupations) = file.read_dataset_f64(&format!("{prefix}_OCCUPATIONS"))?;
    if occupations.len() != n_mo || vectors.len() != n_ao * n_mo {
        return Err(format!("{prefix}_* have {} coefficients and {} occupations, expected {} and {n_mo}", vectors.len(), occupations.len(), n_ao * n_mo));
    }
    if molcas_normalized {
        basis.unrescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, n_mo, &mut vectors).map_err(|e| e.to_string())?;
    }
    Ok(RestartBlockData { orbitals: Matrix::new_from_vec(n_ao, n_mo, vectors.into_boxed_slice()), occupations })
}

/// One spin block of the starting guess, as the SCF solver takes it: `ndim x ndim`
/// orbitals in the orthonormal basis, and `ndim` occupations.
pub struct InitialBlock {
    /// `ndim x ndim`, in the orthonormal basis.
    pub orbitals: Matrix<f64>,
    /// `ndim` of them.
    pub occupations: Vec<f64>,
    /// The occupations in the file did not match the current electron count, so the orbitals were
    /// re-occupied aufbau (worth telling the user).
    pub reoccupied: bool,
}

/// Turns `restart` into a starting guess for a calculation with `number_of_particles` electrons
/// (`[n]` restricted, `[n_alpha, n_beta]` unrestricted). `x` is the orthonormalizer (`n_B x ndim`)
/// and `s_ba` the overlap between the current basis and the restart's (`n_B x n_A`).
pub fn initial_orbitals(
    x: &Matrix<f64>,
    s_ba: &Matrix<f64>,
    restart: &RestartData,
    number_of_particles: &[f64],
) -> Result<Vec<InitialBlock>, String> {
    // (index of the restart block to take the orbitals from, its maximum occupation, this block's)
    let plan: Vec<(usize, f64, f64)> = match (restart.blocks.len(), number_of_particles.len()) {
        (1, 1) => vec![(0, 2.0, 2.0)],
        // Restricted orbitals seed both spins of an unrestricted calculation.
        (1, 2) => vec![(0, 2.0, 1.0), (0, 2.0, 1.0)],
        (2, 2) => vec![(0, 1.0, 1.0), (1, 1.0, 1.0)],
        (2, 1) => return Err("an unrestricted restart cannot seed a restricted calculation (use -u to run unrestricted)".to_string()),
        (n, m) => return Err(format!("cannot map a restart with {n} spin blocks onto {m}")),
    };

    let x_t = x.transpose();
    let ndim = x.cols();
    plan.iter()
        .zip(number_of_particles)
        .map(|(&(source, source_max, target_max), &count)| {
            let block = &restart.blocks[source];
            let (occupations, reoccupied) = occupations_for(&block.occupations, source_max, count, target_max, ndim)?;
            let orbitals = project_block(&x_t, s_ba, &block.orbitals, &occupations)?;
            Ok(InitialBlock { orbitals, occupations, reoccupied })
        })
        .collect()
}

/// The starting orbitals in the orthonormal basis: the occupied restart orbitals (those with a
/// non-zero entry in `occupations`), projected as `C_orth = X^T S_BA C_A` and Loewdin-orthonormalized
/// among themselves, each left in its own column; the other columns are an orthonormal complement of
/// them. The result is a full `ndim x ndim` orthogonal matrix. See the file header for why only the
/// occupied orbitals are treated.
fn project_block(x_t: &Matrix<f64>, s_ba: &Matrix<f64>, c: &Matrix<f64>, occupations: &[f64]) -> Result<Matrix<f64>, String> {
    let ndim = x_t.rows();
    let occupied: Vec<usize> = occupations.iter().enumerate().filter(|(_, o)| **o > 1e-12).map(|(j, _)| j).collect();
    let k = occupied.len();
    if k == 0 {
        return Ok(Matrix::new_from_vec(ndim, ndim, (0..ndim * ndim).map(|i| if i % ndim == i / ndim { 1.0 } else { 0.0 }).collect()));
    }
    let mut c_k = Matrix::<f64>::new(c.rows(), k);
    for (col, &j) in occupied.iter().enumerate() {
        c_k.get_col_mut(col).copy_from_slice(c.get_col(j));
    }

    let m = x_t.matmul(&s_ba.matmul(&c_k)); // ndim x k
    orthonormalize_and_complete(&m, occupations)
}

/// Loewdin-orthonormalizes the `k` columns of `m` (`dim x k`) and completes them to a full `dim x dim`
/// orthogonal matrix: the orthonormalized columns sit where `occupations` (length `dim`) is non-zero
/// and an orthonormal complement of them everywhere else.
fn orthonormalize_and_complete(m: &Matrix<f64>, occupations: &[f64]) -> Result<Matrix<f64>, String> {
    let ndim = m.rows();
    let k = m.cols();
    let g = m.transpose().matmul(m); // k x k, the overlap of the projected orbitals
    let (g_eigenvalues, g_eigenvectors) = g.eigenvectors();
    if g_eigenvalues[0] < 1e-8 {
        return Err("the occupied restart orbitals are (nearly) linearly dependent in the current basis".to_string());
    }
    // G^(-1/2) = V diag(1/sqrt(g)) V^T
    let mut scaled = g_eigenvectors.clone();
    for (j, &eigenvalue) in g_eigenvalues.iter().enumerate() {
        let scale = 1.0 / eigenvalue.sqrt();
        scaled.get_col_mut(j).iter_mut().for_each(|v| *v *= scale);
    }
    let c_orth = m.matmul(&scaled.matmul(&g_eigenvectors.transpose())); // ndim x k

    // The complement of the occupied space: eigenvectors of (1 - P) with eigenvalue 1. The
    // eigenvalues come back ascending, so the k zeros (the occupied space itself) are first.
    let complement = if k < ndim {
        let p = c_orth.matmul(&c_orth.transpose());
        let mut q = Matrix::<f64>::new(ndim, ndim);
        for j in 0..ndim {
            for i in 0..ndim {
                q[(i, j)] = if i == j { 1.0 } else { 0.0 } - p[(i, j)];
            }
        }
        Some(q.eigenvectors().1)
    } else {
        None
    };

    let mut full = Matrix::<f64>::new(ndim, ndim);
    let (mut next_occupied, mut next_complement) = (0, k);
    for j in 0..ndim {
        if occupations[j] > 1e-12 {
            full.get_col_mut(j).copy_from_slice(c_orth.get_col(next_occupied));
            next_occupied += 1;
        } else {
            full.get_col_mut(j).copy_from_slice(complement.as_ref().expect("k < ndim when a column is unoccupied").get_col(next_complement));
            next_complement += 1;
        }
    }
    Ok(full)
}

/// The occupations for one spin block: the file's own (rescaled to this block's maximum) if they
/// already hold exactly `target_count` electrons, else the first `target_count / target_max`
/// orbitals in the file's order fully occupied. The flag says which happened.
fn occupations_for(source: &[f64], source_max: f64, target_count: f64, target_max: f64, ndim: usize) -> Result<(Vec<f64>, bool), String> {
    let mapped: Vec<f64> = source.iter().take(ndim).map(|o| o * target_max / source_max).collect();
    let mut occupations = vec![0.0; ndim];
    if (mapped.iter().sum::<f64>() - target_count).abs() < 1e-6 {
        occupations[..mapped.len()].copy_from_slice(&mapped);
        return Ok((occupations, false));
    }
    let occupied = (target_count / target_max).round();
    if (occupied * target_max - target_count).abs() > 1e-6 {
        return Err(format!("cannot place {target_count} electrons in orbitals holding {target_max} each"));
    }
    let occupied = occupied as usize;
    if occupied > mapped.len() {
        return Err(format!("the restart has only {} orbitals but {occupied} are needed to hold the electrons", mapped.len()));
    }
    occupations[..occupied].fill(target_max);
    Ok((occupations, true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{write_final, write_natural, write_restart, FinalOrbitals, RestartBlock};
    use orbitals::SpinOrbitals;

    fn matrix(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64) -> Matrix<f64> {
        let mut m = Matrix::<f64>::new(rows, cols);
        for j in 0..cols {
            for (i, v) in m.get_col_mut(j).iter_mut().enumerate() {
                *v = f(i, j);
            }
        }
        m
    }

    /// A small positive-definite "overlap" and its orthonormalizer.
    fn overlap_and_x(n: usize) -> (Matrix<f64>, Matrix<f64>) {
        let s = matrix(n, n, |i, j| if i == j { 1.0 } else { 0.3 / (1.0 + (i as f64 - j as f64).abs()) });
        let x = orbitals::form_orthonormal_basis(&s, 1e-8).unwrap();
        (s, x)
    }

    /// A deterministic orthogonal matrix: the eigenvectors of a fixed symmetric one.
    fn orthogonal(n: usize) -> Matrix<f64> {
        matrix(n, n, |i, j| ((i * 7 + j * 3 + 1) as f64).sin() + if i == j { 2.0 } else { 0.0 }).add(&matrix(n, n, |i, j| ((j * 7 + i * 3 + 1) as f64).sin() + if i == j { 2.0 } else { 0.0 })).eigenvectors().1
    }

    fn max_abs_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        a.get_data().iter().zip(b.get_data()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    /// The largest difference between the first `k` columns of two equally tall matrices.
    fn leading_columns_difference(a: &Matrix<f64>, b: &Matrix<f64>, k: usize) -> f64 {
        (0..k).map(|j| a.get_col(j).iter().zip(b.get_col(j)).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)).fold(0.0, f64::max)
    }

    fn identity(n: usize) -> Matrix<f64> {
        matrix(n, n, |i, j| if i == j { 1.0 } else { 0.0 })
    }

    fn restricted(c: Matrix<f64>, occupations: Vec<f64>) -> RestartData {
        RestartData { blocks: vec![RestartBlockData { orbitals: c, occupations }], energy: None, reordered: false }
    }

    #[test]
    fn an_orthonormal_restart_in_the_same_basis_comes_back_as_itself() {
        let n = 5;
        let (s, x) = overlap_and_x(n);
        let u = orthogonal(n);
        let c = x.matmul(&u); // S-orthonormal by construction
        let guess = initial_orbitals(&x, &s, &restricted(c, vec![2.0, 2.0, 0.0, 0.0, 0.0]), &[4.0]).unwrap();
        // C_orth = X^T S X U = U for the occupied orbitals; the rest is some orthonormal complement.
        assert!(leading_columns_difference(&guess[0].orbitals, &u, 2) < 1e-12);
        assert!(max_abs_difference(&guess[0].orbitals.transpose().matmul(&guess[0].orbitals), &identity(n)) < 1e-12);
        assert_eq!(guess[0].occupations, vec![2.0, 2.0, 0.0, 0.0, 0.0]);
        assert!(!guess[0].reoccupied);
    }

    #[test]
    fn orbitals_that_are_no_longer_orthonormal_are_orthonormalized() {
        // As after a geometry step: perturb the coefficients so they are not S-orthonormal.
        let n = 5;
        let (s, x) = overlap_and_x(n);
        let c = x.matmul(&orthogonal(n));
        let perturbed = matrix(n, n, |i, j| c[(i, j)] * (1.0 + 0.05 * (i + j) as f64));
        let guess = initial_orbitals(&x, &s, &restricted(perturbed, vec![2.0, 2.0, 0.0, 0.0, 0.0]), &[4.0]).unwrap();
        let u = &guess[0].orbitals;
        assert!(max_abs_difference(&u.transpose().matmul(u), &identity(n)) < 1e-12, "columns are orthonormal");
    }

    #[test]
    fn a_smaller_restart_is_completed_to_a_full_orthogonal_set_keeping_its_occupied_orbital() {
        let n = 5;
        let (s, x) = overlap_and_x(n);
        let u = orthogonal(n);
        let c2 = matrix(n, 2, |i, j| x.matmul(&u)[(i, j)]); // only two orbitals in the file
        let guess = initial_orbitals(&x, &s, &restricted(c2, vec![2.0, 0.0]), &[2.0]).unwrap();
        let full = &guess[0].orbitals;
        assert!(max_abs_difference(&full.transpose().matmul(full), &identity(n)) < 1e-12);
        assert!(leading_columns_difference(full, &u, 1) < 1e-12, "the occupied orbital is kept");
        assert_eq!(guess[0].occupations, vec![2.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_badly_non_orthogonal_virtual_orbital_does_not_disturb_the_occupied_ones() {
        // The bug this guards against: orthonormalizing the WHOLE orbital set symmetrically spreads a
        // virtual's non-orthogonality over the occupied orbitals (in a real system it raised the energy
        // of the carried-over orbitals by 1.5 Eh in cc-pVTZ after one atom moved 0.04 A). Only the
        // occupied set may be orthonormalized. Here column 4 (empty) is made almost parallel to
        // occupied column 0; column 0 and 1 (occupied) must still come out exactly as they were.
        let n = 5;
        let (s, x) = overlap_and_x(n);
        let u = orthogonal(n);
        let c = x.matmul(&u);
        let spoiled = matrix(n, n, |i, j| if j == 4 { c[(i, 4)] * 0.05 + c[(i, 0)] } else { c[(i, j)] });
        let guess = initial_orbitals(&x, &s, &restricted(spoiled, vec![2.0, 2.0, 0.0, 0.0, 0.0]), &[4.0]).unwrap();
        assert!(leading_columns_difference(&guess[0].orbitals, &u, 2) < 1e-12);
        let full = &guess[0].orbitals;
        assert!(max_abs_difference(&full.transpose().matmul(full), &identity(n)) < 1e-12);
    }

    #[test]
    fn occupations_are_kept_when_they_hold_the_right_electron_count_even_if_not_aufbau() {
        let n = 5;
        let (s, x) = overlap_and_x(n);
        let c = x.matmul(&orthogonal(n));
        let guess = initial_orbitals(&x, &s, &restricted(c, vec![2.0, 0.0, 2.0, 0.0, 0.0]), &[4.0]).unwrap();
        assert_eq!(guess[0].occupations, vec![2.0, 0.0, 2.0, 0.0, 0.0]);
        assert!(!guess[0].reoccupied);
    }

    #[test]
    fn a_neutral_restart_can_seed_a_cation_or_an_anion() {
        let n = 5;
        let (s, x) = overlap_and_x(n);
        let restart = |occ: Vec<f64>| restricted(x.matmul(&orthogonal(n)), occ);
        // 4 electrons in the file; 2 wanted (restricted).
        let g = initial_orbitals(&x, &s, &restart(vec![2.0, 2.0, 0.0, 0.0, 0.0]), &[2.0]).unwrap();
        assert_eq!(g[0].occupations, vec![2.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(g[0].reoccupied);
        // Restricted orbitals for an unrestricted cation with 4 alpha and 3 beta electrons.
        let g = initial_orbitals(&x, &s, &restart(vec![2.0, 2.0, 2.0, 0.0, 0.0]), &[4.0, 3.0]).unwrap();
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].occupations, vec![1.0, 1.0, 1.0, 1.0, 0.0]);
        assert_eq!(g[1].occupations, vec![1.0, 1.0, 1.0, 0.0, 0.0]);
        // Different-sized occupied sets are orthonormalized separately, so equal to rounding error.
        assert!(leading_columns_difference(&g[0].orbitals, &g[1].orbitals, 3) < 1e-12, "both spins start from the same occupied orbitals");
        // An anion: more electrons than the file holds.
        let g = initial_orbitals(&x, &s, &restart(vec![2.0, 2.0, 0.0, 0.0, 0.0]), &[6.0]).unwrap();
        assert_eq!(g[0].occupations, vec![2.0, 2.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn unrestricted_restarts_map_alpha_to_alpha_and_beta_to_beta_and_cannot_seed_restricted_runs() {
        let n = 5;
        let (s, x) = overlap_and_x(n);
        let u = orthogonal(n);
        let alpha = x.matmul(&u);
        let beta = matrix(n, n, |i, j| x.matmul(&u)[(i, (j + 1) % n)]); // a different set
        let restart = RestartData {
            blocks: vec![
                RestartBlockData { orbitals: alpha, occupations: vec![1.0, 1.0, 1.0, 0.0, 0.0] },
                RestartBlockData { orbitals: beta, occupations: vec![1.0, 1.0, 0.0, 0.0, 0.0] },
            ],
            energy: None,
            reordered: false,
        };
        let g = initial_orbitals(&x, &s, &restart, &[3.0, 2.0]).unwrap();
        assert!(leading_columns_difference(&g[0].orbitals, &u, 3) < 1e-12);
        assert!(leading_columns_difference(&g[0].orbitals, &g[1].orbitals, 2) > 0.1, "the spins keep their own orbitals");
        assert_eq!(g[1].occupations, vec![1.0, 1.0, 0.0, 0.0, 0.0]);
        // Triplet -> singlet: the counts change, so the orbitals are re-occupied (a plain spin flip).
        let g = initial_orbitals(&x, &s, &restart, &[2.0, 2.0]).unwrap();
        assert_eq!(g[0].occupations, vec![1.0, 1.0, 0.0, 0.0, 0.0]);
        assert!(g[0].reoccupied && !g[1].reoccupied);
        assert!(initial_orbitals(&x, &s, &restart, &[4.0]).err().unwrap().contains("unrestricted restart"));
    }

    #[test]
    fn impossible_occupations_are_errors() {
        let n = 5;
        let (s, x) = overlap_and_x(n);
        let restart = restricted(matrix(n, 2, |i, j| x.matmul(&orthogonal(n))[(i, j)]), vec![2.0, 2.0]);
        // Six electrons need three doubly occupied orbitals; the file has two.
        assert!(initial_orbitals(&x, &s, &restart, &[6.0]).err().unwrap().contains("only 2 orbitals"));
        // An odd number of electrons cannot be closed-shell.
        assert!(initial_orbitals(&x, &s, &restart, &[3.0]).is_err());
    }

    // ---- a different basis (rectangular S_BA) --------------------------------------------

    #[test]
    fn orbitals_in_a_smaller_basis_that_lies_inside_the_new_one_are_reproduced_exactly() {
        // Old basis A: three functions that are linear combinations T of the five new ones, so the
        // old orbitals can be written exactly in the new basis: C_B = T C_A. The projection must give
        // exactly that (orthonormal already, so the Loewdin step changes nothing).
        let n = 5;
        let (s, x) = overlap_and_x(n); // S_BB and its orthonormalizer
        let t = matrix(n, 3, |i, j| ((i * 3 + j * 5 + 1) as f64).cos() + if i == j { 1.0 } else { 0.0 });
        let s_ba = s.matmul(&t); // <B_i | A_j> = sum_k S_ik T_kj
        let s_aa = t.transpose().matmul(&s.matmul(&t));
        let x_a = orbitals::form_orthonormal_basis(&s_aa, 1e-8).unwrap();
        let c_a = x_a.matmul(&orthogonal(3)); // S_AA-orthonormal
        let c_b_expected = t.matmul(&c_a);

        // All three old orbitals occupied (6 electrons), so all three must come out exactly.
        let guess = initial_orbitals(&x, &s_ba, &restricted(c_a, vec![2.0, 2.0, 2.0]), &[6.0]).unwrap();
        let full = &guess[0].orbitals;
        assert!(max_abs_difference(&full.transpose().matmul(full), &identity(n)) < 1e-11, "a full orthogonal set");
        // In the AO basis: X * C_orth, first three columns, must be T C_A.
        let c_b = x.matmul(full);
        for j in 0..3 {
            for i in 0..n {
                assert!((c_b[(i, j)] - c_b_expected[(i, j)]).abs() < 1e-10, "orbital {j}, AO {i}");
            }
        }
        assert_eq!(guess[0].occupations, vec![2.0, 2.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn a_restart_with_more_orbitals_than_the_new_basis_has_uses_the_first_ones() {
        // New basis B: 3 functions; old basis A: 5, from one combined positive-definite overlap.
        let (s8, _) = overlap_and_x(8);
        let s_bb = matrix(3, 3, |i, j| s8[(i, j)]);
        let s_ba = matrix(3, 5, |i, j| s8[(i, 3 + j)]);
        let x = orbitals::form_orthonormal_basis(&s_bb, 1e-8).unwrap();
        // (sin(2i + 7j + 1) alone has rank 2, which the projection rightly refuses; the diagonal fixes that.)
        let c_a = matrix(5, 5, |i, j| ((i * 2 + j * 7 + 1) as f64).sin() + if i == j { 2.0 } else { 0.0 });
        let guess = initial_orbitals(&x, &s_ba, &restricted(c_a, vec![2.0, 2.0, 0.0, 0.0, 0.0]), &[4.0]).unwrap();
        let u = &guess[0].orbitals;
        assert_eq!((u.rows(), u.cols()), (3, 3));
        // This synthetic coupling between the two bases is weak, so G is poorly conditioned and the
        // Loewdin step loses accuracy in proportion (about eps * cond(G)). Real restarts between
        // similar bases have G ~ 1 and are orthonormal to ~1e-15.
        assert!(max_abs_difference(&u.transpose().matmul(u), &identity(3)) < 1e-8);
        assert_eq!(guess[0].occupations, vec![2.0, 2.0, 0.0], "the two occupied orbitals are among the first three");
    }

    // ---- reading -------------------------------------------------------------------------

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("facett_restart_{}_{}.h5", std::process::id(), name))
    }

    fn context(tag: &str, input: &str) -> AedelstenContext {
        let path = std::env::temp_dir().join(format!("facett_restart_{}_{}.inp", std::process::id(), tag));
        std::fs::write(&path, input).unwrap();
        let ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &aedelsten_mpi::Communicator::single()).unwrap();
        std::fs::remove_file(&path).ok();
        ctx
    }

    const WATER: &str = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                         Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";

    #[test]
    fn a_raw_restart_file_reads_back_exactly() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("raw", WATER);
        let n = ctx.get_n_cont();
        let c = matrix(n, n, |i, j| (i * 10 + j) as f64 * 0.01);
        let occupations = vec![2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0];
        let path = temp("raw");
        write_restart(&path, -74.9, basis_fingerprint(&ctx).unwrap(), &[RestartBlock { orbitals: &c, occupations: &occupations }]).unwrap();

        let restart = read_restart(&path, &ctx).unwrap();
        assert_eq!(restart.blocks.len(), 1);
        assert_eq!(restart.blocks[0].orbitals.get_data(), c.get_data());
        assert_eq!(restart.blocks[0].occupations, occupations);
        assert_eq!(restart.energy, Some(-74.9));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_checkpointer_writes_on_its_cadence_and_can_skip_the_assembly_between() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("checkpoint", WATER);
        let n = ctx.get_n_cont();
        let c = matrix(n, n, |i, j| ((i * 3 + j * 7 + 1) as f64).sin() * 0.3 + if i == j { 1.0 } else { 0.0 });
        let occupations = vec![2.0; n];
        let path = temp("checkpoint");
        let mut checkpointer = crate::export::Checkpointer::new(path.clone(), 3, basis_fingerprint(&ctx).unwrap());
        assert!(checkpointer.due(), "the first build writes");
        checkpointer.tick(-1.0, &[RestartBlock { orbitals: &c, occupations: &occupations }]);
        assert!(!checkpointer.due() && read_restart(&path, &ctx).unwrap().blocks.len() == 1);
        checkpointer.skip(); // build 2
        assert!(checkpointer.due(), "build 3 is a multiple of the interval");
        checkpointer.tick(-1.0, &[RestartBlock { orbitals: &c, occupations: &occupations }]); // build 3, written
        checkpointer.skip(); // build 4
        checkpointer.skip(); // build 5
        assert!(checkpointer.due(), "build 6 writes again");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_restart_from_a_different_basis_is_refused_by_size_and_by_fingerprint() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("basis_a", WATER);
        let n = ctx.get_n_cont();
        let c = matrix(n, n, |i, j| (i + j) as f64);
        let path = temp("basis");
        write_restart(&path, 0.0, basis_fingerprint(&ctx).unwrap(), &[RestartBlock { orbitals: &c, occupations: &vec![0.0; n] }]).unwrap();

        // Same number of functions (7), different shells: H2O in a different arrangement of centres.
        let other = context("basis_b", "Basis set\n    H.STO-3G\n    H1 0.0 0.0 0.0\n    H2 0.0 0.0 1.4\n    H3 0.0 0.0 2.8\n    H4 0.0 0.0 4.2\n    H5 0.0 0.0 5.6\n    H6 0.0 0.0 7.0\n    H7 0.0 0.0 8.4\nEnd of Basis\n");
        assert_eq!(other.get_n_cont(), n);
        let err = read_restart(&path, &other).err().unwrap();
        assert!(err.contains("different basis"), "{err}");

        // A different size is caught before the fingerprint.
        let small = context("basis_c", "Basis set\n    H.STO-3G\n    H1 0.0 0.0 0.0\nEnd of Basis\n");
        assert!(read_restart(&path, &small).err().unwrap().contains("basis functions"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_moved_geometry_still_matches_the_fingerprint() {
        let a = context("geom_a", WATER);
        let b = context("geom_b", &WATER.replace("0.2217", "0.3").replace("1.4309", "1.5"));
        assert_eq!(basis_fingerprint(&a).unwrap(), basis_fingerprint(&b).unwrap());
    }

    #[test]
    fn unknown_formats_and_foreign_files_are_refused() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("foreign", WATER);
        let path = temp("foreign");
        let f = H5File::create(&path).unwrap();
        f.attr_i64("SOMETHING", 1).unwrap();
        f.close().unwrap();
        assert!(read_restart(&path, &ctx).err().unwrap().contains("neither a raw restart file"));

        let f = H5File::create(&path).unwrap();
        f.attr_i64("RESTART_FORMAT", RESTART_FORMAT_VERSION + 1).unwrap();
        f.close().unwrap();
        assert!(read_restart(&path, &ctx).err().unwrap().contains("restart format"));
        assert!(read_restart(Path::new("/nonexistent/x.h5"), &ctx).is_err());
        std::fs::remove_file(&path).ok();
    }

    /// The final file is written in Molcas's Cartesian normalization and sorted by energy; reading
    /// it must give back this program's own coefficients. Cartesian d functions make the
    /// normalization matter.
    #[test]
    fn a_final_file_reads_back_in_native_normalization_including_cartesian_shells() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("final", "Basis set\n    H.ANO-rcc\n    Cartesian d\n    H1 0.0 0.0 0.0\nEnd of Basis\n");
        let n = ctx.get_n_cont();
        let c = matrix(n, n, |i, j| 0.1 + ((i * 31 + j * 17) % 13) as f64 * 0.07);
        // Already ascending in energy, so the writer's sort leaves the order alone.
        let set = SpinOrbitals {
            orbitals: c.clone(),
            occupations: (0..n).map(|i| if i < 1 { 2.0 } else { 0.0 }).collect::<Vec<_>>().into_boxed_slice(),
            energies: (0..n).map(|i| i as f64).collect::<Vec<_>>().into_boxed_slice(),
            labels: None,
        };
        let path = temp("final");
        write_final(&path, &ctx, -0.5, &FinalOrbitals { alpha: &set, beta: None, natural: None }).unwrap();

        let restart = read_restart(&path, &ctx).unwrap();
        let back = &restart.blocks[0].orbitals;
        assert!(max_abs_difference(back, &c) < 1e-13, "native normalization restored");
        assert_eq!(restart.blocks[0].occupations[0], 2.0);
        // And the file really was rescaled on the way out (otherwise this test proves nothing).
        let raw = H5File::open(&path).unwrap().read_dataset_f64("MO_VECTORS").unwrap().1;
        assert!(raw.iter().zip(c.get_data()).any(|(a, b)| (a - b).abs() > 1e-6), "the file holds Molcas-normalized numbers");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn an_unrestricted_final_file_gives_alpha_and_beta_not_the_natural_set() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("uhf", WATER);
        let n = ctx.get_n_cont();
        let mk = |shift: f64, occ: f64| SpinOrbitals {
            orbitals: matrix(n, n, |i, j| shift + (i * 10 + j) as f64 * 0.01),
            occupations: (0..n).map(|i| if i < 3 { occ } else { 0.0 }).collect::<Vec<_>>().into_boxed_slice(),
            energies: (0..n).map(|i| i as f64).collect::<Vec<_>>().into_boxed_slice(),
            labels: None,
        };
        let (alpha, beta, natural) = (mk(0.0, 1.0), mk(1.0, 1.0), mk(2.0, 2.0));
        let path = temp("uhf_final");
        write_final(&path, &ctx, 0.0, &FinalOrbitals { alpha: &alpha, beta: Some(&beta), natural: Some(&natural) }).unwrap();
        let restart = read_restart(&path, &ctx).unwrap();
        assert_eq!(restart.blocks.len(), 2);
        assert!(max_abs_difference(&restart.blocks[0].orbitals, &alpha.orbitals) < 1e-13);
        assert!(max_abs_difference(&restart.blocks[1].orbitals, &beta.orbitals) < 1e-13);
        std::fs::remove_file(&path).ok();
    }

    /// A natural-orbital file (`write_natural`) reads back as written: the orbitals in the order given, their
    /// occupations and the given type indices (aufbau, though the occupations are fractional); an unrestricted one
    /// also gives each spin's set, as a UHF's file does.
    #[test]
    fn a_natural_orbital_file_reads_back_as_written() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("natural", WATER);
        let n = ctx.get_n_cont();
        let mk = |shift: f64, top: f64| SpinOrbitals {
            orbitals: matrix(n, n, |i, j| shift + (i * 10 + j) as f64 * 0.01),
            occupations: (0..n).map(|i| if i < 5 { top - 0.01 * i as f64 } else { 0.002 * (n - i) as f64 }).collect::<Vec<_>>().into_boxed_slice(),
            energies: (0..n).map(|i| (n - i) as f64).collect::<Vec<_>>().into_boxed_slice(),
            labels: None,
        };
        let types: Vec<char> = (0..n).map(|i| if i < 5 { 'I' } else { 'S' }).collect();
        let (natural, alpha, beta) = (mk(0.0, 2.0), mk(1.0, 1.0), mk(2.0, 1.0));
        let path = temp("natural");
        write_natural(&path, &ctx, "MP2", Some(-76.2), &natural, &types, None).unwrap();
        let set = read_orbital_set(&path, &ctx).unwrap();
        assert!(max_abs_difference(&set.orbitals, &natural.orbitals) < 1e-13, "in the order given, not by energy");
        assert_eq!((set.occupations.as_slice(), set.type_indices.as_slice(), set.natural), (&natural.occupations[..], types.as_slice(), false));
        write_natural(&path, &ctx, "MP2", None, &natural, &types, Some([(&alpha, &types), (&beta, &types)])).unwrap();
        let restart = read_restart(&path, &ctx).unwrap();
        assert!(max_abs_difference(&restart.blocks[1].orbitals, &beta.orbitals) < 1e-13);
        assert!(read_orbital_set(&path, &ctx).unwrap().natural);
        std::fs::remove_file(&path).ok();
    }

    /// A CASSCF file (`write_mcscf`) reads back: its orbitals with the type indices as written (active orbitals of
    /// occupation 2 or 0 stay active), the labels (and their irreps by name), and the CI block exactly; a file without
    /// CI gives none. A PT2 file made from it (`write_pt2`) reads as it does, with its sets exactly; a set it lacks,
    /// and the CASSCF file itself, give none.
    #[test]
    fn a_casscf_file_reads_back_with_its_ci() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let mut ctx = context("casscf", WATER);
        ctx.set_symmetry(aedelsten::PointGroupRequest::Highest, aedelsten::SymmetryOptions::default()).unwrap();
        let n = ctx.get_n_cont();
        let set = SpinOrbitals {
            orbitals: matrix(n, n, |i, j| if i == j { 1.0 } else { 0.01 * (i + 2 * j) as f64 }),
            occupations: vec![2.0, 2.0, 2.0, 2.0, 1.9, 0.1, 0.0].into_boxed_slice(),
            energies: (0..n).map(|j| j as f64).collect(),
            labels: Some(vec![0, 0, 32, 0, 48, 0, 32].into_boxed_slice()),
        };
        let types = ['I', 'I', 'I', '2', '2', '2', 'S'];
        let ci = crate::export::CiBlock {
            csfs: true,
            two_s: 0,
            two_ms: 0,
            n_electrons: 4,
            n_orbitals: 3,
            roots: 2,
            dimension: 3,
            keys: vec![3, 0, 0, 5, 0, 0, 1, 6, 1],
            coefficients: vec![0.9, -0.3, 0.1, 0.2, 0.7, -0.6],
            fingerprint: crate::export::orbital_fingerprint(&[0.5, -0.25]),
        };
        let gamma = matrix(3, 3, |i, j| if i == j { [2.0, 1.9, 0.1][i] } else { 0.0 });
        let spin = matrix(3, 3, |_, _| 0.0);
        let data = crate::export::McscfFile {
            energy: -75.0,
            orbitals: &set,
            type_indices: &types,
            n_active_electrons: 4,
            multiplicity: 1,
            iterations: 7,
            root_energies: &[-75.1, -74.9],
            weights: &[0.5, 0.5],
            densities: &[gamma.clone(), gamma.clone()],
            spin_densities: &[spin.clone(), spin.clone()],
            ci: Some(&ci),
        };
        let path = temp("casscf");
        crate::export::write_mcscf(&path, &ctx, &data).unwrap();
        let back = read_orbital_set(&path, &ctx).unwrap();
        assert_eq!(back.type_indices, types.to_vec(), "the written type indices, not ones from the occupations");
        assert_eq!(back.symmetry_labels, Some(vec![0, 0, 32, 0, 48, 0, 32]));
        // The same labels by name (C2v: A1 A2 B1 B2, the label irrep * 16 + component).
        let names = H5File::open(&path).unwrap().read_dataset_ascii("MO_SYMMETRY_IRREPS").unwrap();
        assert_eq!(names, vec!["A1", "A1", "B1", "A1", "B2", "A1", "B1"]);
        // And as pegamoid's per-orbital notes, which its save keeps.
        assert_eq!(H5File::open(&path).unwrap().read_dataset_ascii("Pegamoid_notes").unwrap(), names);
        assert!(max_abs_difference(&back.orbitals, &set.orbitals) < 1e-13);
        assert_eq!(read_ci(&path).unwrap().as_ref(), Some(&ci));

        // A pegamoid save after choosing another active space: what its `write_hdf5` copies and writes (pegamoid 2.x),
        // here with the last orbital made active. The file is read, with the new type indices and without our labels.
        let saved = temp("casscf_pegamoid");
        let script =
            "import sys\ntry:\n    import h5py, numpy\nexcept ImportError:\n    sys.exit(3)\n\
             with h5py.File(sys.argv[1], 'r', locking=False) as fi, h5py.File(sys.argv[2], 'w', locking=False) as fo:\n\
             \x20   fo.attrs['Pegamoid_version'] = 'pegamoid 2.x'\n\
             \x20   for a in ['NSYM', 'NBAS', 'NPRIM', 'IRREP_LABELS', 'NATOMS_ALL', 'NATOMS_UNIQUE']:\n\
             \x20       if a in fi.attrs: fo.attrs[a] = fi.attrs[a]\n\
             \x20   for d in ['CENTER_LABELS', 'CENTER_ATNUMS', 'CENTER_CHARGES', 'CENTER_COORDINATES', 'BASIS_FUNCTION_IDS', 'PRIMITIVES', 'PRIMITIVE_IDS',\n\
             \x20             'MO_VECTORS', 'MO_OCCUPATIONS', 'MO_ENERGIES', 'Pegamoid_notes']:\n\
             \x20       if d in fi: fo.create_dataset(d, data=fi[d][:])\n\
             \x20   types = [t.decode('ascii') for t in fi['MO_TYPEINDICES'][:]]\n\
             \x20   types[-1] = '2'\n\
             \x20   fo.create_dataset('MO_TYPEINDICES', data=numpy.array(types, dtype=numpy.bytes_))\n";
        let out = std::process::Command::new("python3").env("HDF5_USE_FILE_LOCKING", "FALSE").arg("-c").arg(script).arg(&path).arg(&saved).output();
        match out.as_ref().map(|out| out.status.code()) {
            Ok(Some(0)) => {
                let edited = read_orbital_set(&saved, &ctx).unwrap();
                assert_eq!(edited.type_indices, vec!['I', 'I', 'I', '2', '2', '2', '2']);
                assert_eq!(edited.symmetry_labels, None, "pegamoid drops our labels; a run's group relabels");
                assert!(max_abs_difference(&edited.orbitals, &set.orbitals) < 1e-13);
                assert_eq!(read_ci(&saved).unwrap(), None);
                assert_eq!(H5File::open(&saved).unwrap().read_dataset_ascii("Pegamoid_notes").unwrap(), names);
            }
            Ok(Some(3)) | Err(_) => {} // no python3/h5py
            _ => panic!("the pegamoid save failed: {}", out.map(|out| String::from_utf8_lossy(&out.stderr).into_owned()).unwrap_or_default()),
        }
        std::fs::remove_file(&saved).ok();

        let pt2_path = temp("casscf_pt2");
        let single = crate::export::Pt2Energies { roots: vec![2, 1], energies: vec![-75.3, -75.4], multistate: None };
        let coupled = crate::export::Pt2Energies {
            roots: vec![1, 2],
            energies: vec![-75.4, -75.3],
            multistate: Some(crate::export::Pt2Multistate { roots: vec![2, 1], energies: vec![-75.5, -75.2], vectors: matrix(2, 2, |i, j| [[0.8, -0.6], [0.6, 0.8]][i][j]) }),
        };
        crate::export::write_pt2(&pt2_path, &path, &[("CASPT2", &single), ("SC_NEVPT2", &coupled)]).unwrap();
        assert_eq!(read_pt2(&pt2_path, "CASPT2").unwrap(), Some(single));
        assert_eq!(read_pt2(&pt2_path, "SC_NEVPT2").unwrap(), Some(coupled));
        assert_eq!(read_pt2(&pt2_path, "PC_NEVPT2").unwrap(), None);
        assert_eq!(read_pt2(&path, "CASPT2").unwrap(), None);
        assert_eq!(read_ci(&pt2_path).unwrap().as_ref(), Some(&ci));
        assert_eq!(read_root_energies(&pt2_path).unwrap(), Some(vec![-75.1, -74.9]));
        assert!(max_abs_difference(&read_orbital_set(&pt2_path, &ctx).unwrap().orbitals, &set.orbitals) < 1e-13);
        assert!(crate::export::write_pt2(&pt2_path, &path, &[("sc-nevpt2", &crate::export::Pt2Energies { roots: vec![], energies: vec![], multistate: None })]).is_err());
        std::fs::remove_file(&pt2_path).ok();

        let without = crate::export::McscfFile { ci: None, ..data };
        crate::export::write_mcscf(&path, &ctx, &without).unwrap();
        assert_eq!(read_ci(&path).unwrap(), None);
        std::fs::remove_file(&path).ok();
    }

    /// The column `j` of `c`, for comparing reordered sets.
    fn columns(c: &Matrix<f64>, order: &[usize]) -> Matrix<f64> {
        matrix(c.rows(), order.len(), |i, k| c[(i, order[k])])
    }

    /// Type indices edited without moving anything (pegamoid swaps an I and an S): the block is sorted by type index,
    /// stably, and the file's occupations, largest first, go to the orbitals in the new order; a sorted block is left
    /// alone, whatever its occupations; deleted orbitals are refused.
    #[test]
    fn a_block_is_sorted_by_its_type_indices_and_reoccupied_in_that_order() {
        let c = matrix(4, 5, |i, j| (i * 5 + j) as f64);
        let mut block = RestartBlockData { orbitals: c.clone(), occupations: vec![2.0, 2.0, 1.0, 0.0, 0.0] };
        assert!(sort_by_type_indices(&mut block, &['I', 'S', '2', 'I', 'S'], "MO", 2.0).unwrap());
        assert_eq!(block.orbitals.get_data(), columns(&c, &[0, 3, 2, 1, 4]).get_data());
        assert_eq!(block.occupations, vec![2.0, 2.0, 1.0, 0.0, 0.0]);

        // Frozen first, then inactive, the RAS spaces in order, secondary last.
        let mut block = RestartBlockData { orbitals: c.clone(), occupations: vec![2.0, 2.0, 2.0, 0.0, 0.0] };
        assert!(sort_by_type_indices(&mut block, &['S', '3', 'I', '1', 'F'], "MO", 2.0).unwrap());
        assert_eq!(block.orbitals.get_data(), columns(&c, &[4, 2, 3, 1, 0]).get_data());

        let occupations = vec![2.0, 0.0, 2.0, 0.0, 0.0];
        let mut block = RestartBlockData { orbitals: c.clone(), occupations: occupations.clone() };
        assert!(!sort_by_type_indices(&mut block, &['I', 'I', 'S', 'S', 'S'], "MO", 2.0).unwrap(), "already in order");
        assert_eq!((block.orbitals.get_data(), &block.occupations), (c.get_data(), &occupations));

        let mut block = RestartBlockData { orbitals: c.clone(), occupations: occupations.clone() };
        assert!(sort_by_type_indices(&mut block, &['I', 'I', 'S', 'D', 'S'], "MO", 2.0).err().unwrap().contains("orbital 4 is deleted"));
    }

    /// The SCF's restart from a final file whose type indices were edited after writing (here written so by
    /// `write_mcscf`, which keeps the given ones): the orbitals the type indices occupy are the occupied ones of the
    /// restart, and the start says it reordered. An unedited file is read in its own order.
    #[test]
    fn a_restart_from_an_edited_file_occupies_what_its_type_indices_say() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("edited", WATER);
        let n = ctx.get_n_cont();
        let set = SpinOrbitals {
            orbitals: matrix(n, n, |i, j| if i == j { 1.0 } else { 0.01 * (i + 2 * j) as f64 }),
            occupations: vec![2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0].into_boxed_slice(),
            energies: (0..n).map(|j| j as f64).collect(),
            labels: None,
        };
        let gamma = matrix(1, 1, |_, _| 2.0);
        let write = |types: &[char], path: &std::path::Path| {
            let data = crate::export::McscfFile {
                energy: -75.0,
                orbitals: &set,
                type_indices: types,
                n_active_electrons: 2,
                multiplicity: 1,
                iterations: 1,
                root_energies: &[-75.0],
                weights: &[1.0],
                densities: &[gamma.clone()],
                spin_densities: &[gamma.clone()],
                ci: None,
            };
            crate::export::write_mcscf(path, &ctx, &data).unwrap();
        };
        let path = temp("edited");
        write(&['I', 'I', 'I', 'I', '2', 'S', 'S'], &path);
        let restart = read_restart(&path, &ctx).unwrap();
        assert!(!restart.reordered);
        assert!(max_abs_difference(&restart.blocks[0].orbitals, &set.orbitals) < 1e-13);

        // Orbital 3 made secondary and orbital 7 inactive, the occupations untouched.
        write(&['I', 'I', 'S', 'I', '2', 'S', 'I'], &path);
        let restart = read_restart(&path, &ctx).unwrap();
        assert!(restart.reordered);
        assert!(max_abs_difference(&restart.blocks[0].orbitals, &columns(&set.orbitals, &[0, 1, 3, 6, 4, 2, 5])) < 1e-13);
        assert_eq!(restart.blocks[0].occupations, vec![2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0]);
        std::fs::remove_file(&path).ok();
    }

    /// The guess stage's file: the restricted set in energy order with aufbau type indices, the irreps by name when
    /// labelled, no energy; read back as a restart (in its own order) and as a correlated stage's orbitals.
    #[test]
    fn a_guess_file_reads_back_as_a_restart_and_as_starting_orbitals() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let mut ctx = context("guess", WATER);
        ctx.set_symmetry(aedelsten::PointGroupRequest::Highest, aedelsten::SymmetryOptions::default()).unwrap();
        let n = ctx.get_n_cont();
        let set = SpinOrbitals {
            orbitals: matrix(n, n, |i, j| if i == j { 1.0 } else { 0.01 * (i + 2 * j) as f64 }),
            occupations: vec![2.0, 2.0, 2.0, 2.0, 1.0, 0.0, 0.0].into_boxed_slice(),
            energies: (0..n).map(|j| j as f64 - 3.0).collect(),
            labels: Some(vec![0, 0, 32, 0, 48, 0, 32].into_boxed_slice()),
        };
        let path = temp("guess");
        crate::export::write_guess(&path, &ctx, &set).unwrap();
        let restart = read_restart(&path, &ctx).unwrap();
        assert!(!restart.reordered && restart.energy.is_none());
        assert!(max_abs_difference(&restart.blocks[0].orbitals, &set.orbitals) < 1e-13);
        assert_eq!(restart.blocks[0].occupations, set.occupations.to_vec());
        let start = read_orbital_set(&path, &ctx).unwrap();
        assert_eq!(start.type_indices, vec!['I', 'I', 'I', 'I', '2', 'S', 'S']);
        assert_eq!(start.symmetry_labels, Some(vec![0, 0, 32, 0, 48, 0, 32]));
        assert_eq!(H5File::open(&path).unwrap().read_dataset_ascii("Pegamoid_notes").unwrap(), vec!["A1", "A1", "B1", "A1", "B2", "A1", "B1"]);
        std::fs::remove_file(&path).ok();
    }
}
