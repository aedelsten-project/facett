// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The two kinds of HDF5 file this driver writes, both through the thin binding in hdf5/ffi.rs.
//
//   1. The raw restart file (`write_restart`, driven during the SCF by `Checkpointer`): nothing but
//      the numbers a restart needs -- orbital coefficients and occupations in this program's own
//      normalization and orbital order, plus sizes for consistency checks. No centre labels, no
//      basis identity data, none of Molcas's layout: it is scratch (`runtime::restart`), kept only if a
//      run fails, and only this program ever reads it.
//
//   2. The final orbital file (`write_final`), written once at the end into the directory the
//      calculation was started from: Molcas's own HDF5 layout, so pegamoid can display the
//      orbitals (which is how an active space gets chosen from them), with everything pegamoid
//      reads and nothing it doesn't. It is a superset of
//      the restart data, so it can serve as a restart source too, with one caveat: it is written
//      in Molcas's AO normalization for Cartesian shells (one file rather than two, see
//      Aedelsten's rescale_cartesian_ao_rows), so a reader must undo that rescale.
//
// Both are written to a temporary name and renamed into place, so a crash mid-write can never
// leave a truncated file where a good one was. Only the root rank ever calls anything here.

use std::path::{Path, PathBuf};

use aedelsten::arrays::array3d::{Array3D, Array3DTrait};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut};
use aedelsten::{AedelstenContext, AtomKind, BasisFunctionId, CentreGeometry, Primitive, PrimitiveId, SharedCartesianReference};

use crate::ffi::H5File;
use crate::restart::OrbitalSet;
use orbitals::SpinOrbitals;

/// Bumped whenever the raw restart layout changes, so an older file is refused rather than misread.
pub const RESTART_FORMAT_VERSION: i64 = 1;

/// Fixed width of `CENTER_LABELS` entries (Molcas's own).
const LABEL_WIDTH: usize = 6;

/// An orbital counts as fully occupied (`I`) or empty (`S`) if its occupation is within this of the
/// maximum or of zero; anything in between is `2`, Molcas's "active" type (pegamoid lists those as
/// the candidates for an active space).
const ACTIVE_OCCUPATION_TOLERANCE: f64 = 1.0e-4;

/// The three subspaces of a set of natural orbitals, in the order they are written.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Subspace {
    Inactive,
    Active,
    Virtual,
}

impl Subspace {
    fn of(occupation: f64, max_occupation: f64) -> Subspace {
        if occupation >= max_occupation - ACTIVE_OCCUPATION_TOLERANCE {
            Subspace::Inactive
        } else if occupation <= ACTIVE_OCCUPATION_TOLERANCE {
            Subspace::Virtual
        } else {
            Subspace::Active
        }
    }

    /// Molcas's orbital type index: I = inactive (fully occupied), 2 = active, S = secondary (empty).
    fn type_index(self) -> char {
        match self {
            Subspace::Inactive => 'I',
            Subspace::Active => '2',
            Subspace::Virtual => 'S',
        }
    }
}

/// `BASIS_FUNCTION_IDS` flattened row-major: centre (1-based), shell ordinal, l, m per AO.
pub fn basis_function_ids(ctx: &AedelstenContext) -> Result<Vec<i64>, String> {
    let mut ids = vec![BasisFunctionId::default(); ctx.get_n_cont()];
    ctx.get_basis_function_ids(&mut ids).map_err(|e| e.to_string())?;
    Ok(ids.iter().flat_map(|i| [i.get_centre() as i64, i.get_shell() as i64, i.get_l() as i64, i.get_m() as i64]).collect())
}

/// A hash of what makes two bases interchangeable for a restart: for each AO, the element of its
/// centre, `l`, `m` and shell ordinal -- and no positions, so a moved geometry (a geometry step)
/// still matches. FNV-1a, spelled out here so the value is stable across Rust versions and
/// platforms (`std`'s hashers make no such promise). Catches restarting from a file written with a
/// different basis that merely happens to have the same number of AOs.
pub fn basis_fingerprint(ctx: &AedelstenContext) -> Result<i64, String> {
    let ids = basis_function_ids(ctx)?;
    let mut geometry = vec![CentreGeometry { atomic_number: 0, position: [0.0; 3], kind: AtomKind::Real }; ctx.get_n_centres()];
    ctx.get_centre_geometry(&mut geometry).map_err(|e| e.to_string())?;

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    feed(&(ids.len() as u64 / 4).to_le_bytes());
    for ao in ids.chunks_exact(4) {
        let element = geometry.get(ao[0] as usize - 1).map_or(0, |g| g.atomic_number);
        feed(&[element]);
        for &v in &ao[1..] {
            feed(&v.to_le_bytes());
        }
    }
    Ok(hash as i64)
}

/// Writes `path` by filling a temporary sibling and renaming it over `path` on success; on any
/// failure the temporary is removed and `path` is left exactly as it was.
fn write_atomically(path: &Path, fill: impl FnOnce(&H5File) -> Result<(), String>) -> Result<(), String> {
    write_atomically_from(path, None, fill)
}

/// `write_atomically`, the temporary a copy of the file `start` when given (`fill` adds to what it holds).
fn write_atomically_from(path: &Path, start: Option<&Path>, fill: impl FnOnce(&H5File) -> Result<(), String>) -> Result<(), String> {
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(".tmp");
    let tmp = PathBuf::from(tmp_name);

    let file = match start {
        Some(start) => {
            std::fs::copy(start, &tmp).map_err(|e| format!("cannot copy {} to {}: {e}", start.display(), tmp.display()))?;
            match H5File::open_rw(&tmp) {
                Ok(file) => file,
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e);
                }
            }
        }
        None => H5File::create(&tmp)?,
    };
    let filled = fill(&file);
    let closed = file.close();
    let outcome = filled.and(closed).and_then(|()| {
        std::fs::rename(&tmp, path).map_err(|e| format!("cannot move {} into place as {}: {e}", tmp.display(), path.display()))
    });
    if outcome.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    outcome
}

// ---------------------------------------------------------------------------------------------
// 1. Raw restart file
// ---------------------------------------------------------------------------------------------

/// One spin block's worth of restart data: AO-basis coefficients (`n_ao x n_mo`, column-major, so
/// one orbital's AO block after another) and the occupation of each orbital.
pub struct RestartBlock<'a> {
    /// AO x MO, column-major.
    pub orbitals: &'a Matrix<f64>,
    /// One per orbital.
    pub occupations: &'a [f64],
}

/// Datasets are named as in the final file (`MO_VECTORS`, ... for one block; `MO_ALPHA_*` and
/// `MO_BETA_*` for two) so one reader can take either.
pub fn write_restart(path: &Path, energy: f64, fingerprint: i64, blocks: &[RestartBlock<'_>]) -> Result<(), String> {
    let prefixes: &[&str] = match blocks.len() {
        1 => &["MO"],
        2 => &["MO_ALPHA", "MO_BETA"],
        n => return Err(format!("a restart file holds one or two spin blocks, not {n}")),
    };
    let rows = blocks[0].orbitals.rows();
    let (n_ao, n_mo) = (rows, blocks[0].orbitals.cols());

    write_atomically(path, |file| {
        file.attr_i64("RESTART_FORMAT", RESTART_FORMAT_VERSION)?;
        file.attr_i64("N_AO", n_ao as i64)?;
        file.attr_i64("N_MO", n_mo as i64)?;
        file.attr_i64("N_SPIN_BLOCKS", blocks.len() as i64)?;
        file.attr_f64("ENERGY", energy)?;
        file.attr_i64("BASIS_FINGERPRINT", fingerprint)?;
        for (block, prefix) in blocks.iter().zip(prefixes) {
            if block.orbitals.rows() != rows || block.orbitals.cols() != n_mo || block.occupations.len() != n_mo {
                return Err("restart blocks disagree in size".to_string());
            }
            file.dataset_f64(&format!("{prefix}_VECTORS"), &[(rows * n_mo) as u64], block.orbitals.get_data())?;
            file.dataset_f64(&format!("{prefix}_OCCUPATIONS"), &[n_mo as u64], block.occupations)?;
        }
        Ok(())
    })
}

/// Writes the raw restart file at a fixed cadence while the SCF runs: on the first Fock build (so
/// even an early failure leaves something) and then every `interval`-th. Best effort: a failed
/// checkpoint is reported once and checkpointing stops, but never aborts the calculation.
pub struct Checkpointer {
    path: PathBuf,
    fingerprint: i64,
    interval: usize,
    calls: usize,
    failed: bool,
}

impl Checkpointer {
    /// Writes `path` (with the basis `fingerprint`) on the first build and every `interval`-th.
    pub fn new(path: PathBuf, interval: usize, fingerprint: i64) -> Checkpointer {
        Checkpointer { path, fingerprint, interval: interval.max(1), calls: 0, failed: false }
    }

    /// Whether the next `tick` will write, so a caller that has to assemble the blocks can skip
    /// that work (and call `skip` instead) on the builds that do not.
    pub fn due(&self) -> bool {
        let next = self.calls + 1;
        !self.failed && (next == 1 || next % self.interval == 0)
    }

    /// Counts a Fock build that did not write (see `due`).
    pub fn skip(&mut self) {
        self.calls += 1;
    }

    /// Call once per Fock build with the orbitals it was built from.
    pub fn tick(&mut self, energy: f64, blocks: &[RestartBlock<'_>]) {
        let due = self.due();
        self.calls += 1;
        if !due {
            return;
        }
        if let Err(e) = write_restart(&self.path, energy, self.fingerprint, blocks) {
            report::warn(format!("could not write the restart file {} ({e}); continuing without further checkpoints.", self.path.display()));
            self.failed = true;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Final orbital file
// ---------------------------------------------------------------------------------------------

/// What a finished SCF hands the final writer: alpha orbitals (the restricted orbitals for a
/// restricted solve), and for an unrestricted one also beta and the natural orbitals.
pub struct FinalOrbitals<'a> {
    /// The restricted orbitals, or the alpha ones.
    pub alpha: &'a SpinOrbitals,
    /// The beta orbitals of an unrestricted solve.
    pub beta: Option<&'a SpinOrbitals>,
    /// The natural orbitals of an unrestricted solve.
    pub natural: Option<&'a SpinOrbitals>,
}

enum Order {
    /// Lowest energy first: what canonical (restricted, alpha, beta) orbitals get.
    ByEnergy,
    /// For natural orbitals: the inactive subspace by energy (lowest first), then the active
    /// subspace by occupation (largest first), then the virtual subspace by energy (lowest first).
    Natural,
    /// The set's own order (a CASSCF's frozen | inactive | active | secondary, sorted within each already).
    AsGiven,
}

/// The order a set is written in: indices into `set`, in file order.
fn file_order(set: &SpinOrbitals, max_occupation: f64, order: Order) -> Vec<usize> {
    let subspace = |j: usize| Subspace::of(set.occupations[j], max_occupation);
    let mut permutation: Vec<usize> = (0..set.orbitals.cols()).collect();
    match order {
        Order::AsGiven => {}
        Order::ByEnergy => permutation.sort_by(|&a, &b| set.energies[a].total_cmp(&set.energies[b])),
        Order::Natural => permutation.sort_by(|&a, &b| {
            subspace(a).cmp(&subspace(b)).then_with(|| match subspace(a) {
                Subspace::Active => set.occupations[b].total_cmp(&set.occupations[a]),
                _ => set.energies[a].total_cmp(&set.energies[b]),
            })
        }),
    }
    permutation
}

/// The set a final file holds as plain `MO_*` (occupations 0..2), and its order: the restricted orbitals, or the
/// natural orbitals of an unrestricted solve.
fn mo_set<'a>(orbitals: &FinalOrbitals<'a>) -> Result<(&'a SpinOrbitals, Order), String> {
    match (orbitals.beta, orbitals.natural) {
        (Some(_), Some(natural)) => Ok((natural, Order::Natural)),
        (None, None) => Ok((orbitals.alpha, Order::ByEnergy)),
        _ => Err("an unrestricted solve must provide beta and natural orbitals together".to_string()),
    }
}

/// The orbital set `read_orbital_set` would read back from the final file `write_final` writes for `orbitals`,
/// without the file: the same `MO_*` set, order, occupations, energies and type indices, the coefficients in this
/// program's normalization. For a correlated stage that follows the SCF in the same process, and for orbitals that
/// never were an SCF's (a diagonalized guess Fock matrix).
pub fn orbital_set(orbitals: &FinalOrbitals<'_>, energy: Option<f64>) -> Result<OrbitalSet, String> {
    let (set, order) = mo_set(orbitals)?;
    let permutation = file_order(set, 2.0, order);
    let mut ordered = Matrix::<f64>::new(set.orbitals.rows(), permutation.len());
    for (column, &j) in ordered.iter_mut().zip(&permutation) {
        column.copy_from_slice(set.orbitals.get_col(j));
    }
    let occupations: Vec<f64> = permutation.iter().map(|&j| set.occupations[j]).collect();
    Ok(OrbitalSet {
        orbitals: ordered,
        type_indices: occupations.iter().map(|&o| Subspace::of(o, 2.0).type_index()).collect(),
        energies: permutation.iter().map(|&j| set.energies[j]).collect(),
        occupations,
        natural: orbitals.beta.is_some(),
        energy,
        symmetry_labels: set.labels.as_ref().map(|labels| permutation.iter().map(|&j| labels[j]).collect()),
    })
}

/// The irreps of an orbital set by name, in file order, when a point group labels it.
type Irreps = Option<Vec<String>>;

/// Writes `{prefix}_ENERGIES/OCCUPATIONS/VECTORS/TYPEINDICES`. Coefficients are converted to Molcas's Cartesian
/// normalization (a no-op without Cartesian d or higher shells). `max_occupation` (2 for restricted and natural
/// orbitals, 1 per spin) is what "fully occupied" means for the type indices. Returns each orbital's irrep by name, in
/// file order, when the set is labelled by a point group.
fn write_orbital_set(
    file: &H5File,
    ctx: &AedelstenContext,
    prefix: &str,
    set: &SpinOrbitals,
    max_occupation: f64,
    order: Order,
    types: Option<&[char]>,
) -> Result<Irreps, String> {
    let (n_ao, n_mo) = (set.orbitals.rows(), set.orbitals.cols());

    let mut molcas = set.orbitals.get_data().to_vec();
    ctx.rescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, n_mo, &mut molcas).map_err(|e| e.to_string())?;

    let permutation = file_order(set, max_occupation, order);

    let mut vectors = Vec::with_capacity(n_ao * n_mo);
    for &j in &permutation {
        vectors.extend_from_slice(&molcas[j * n_ao..(j + 1) * n_ao]);
    }
    let energies: Vec<f64> = permutation.iter().map(|&j| set.energies[j]).collect();
    let occupations: Vec<f64> = permutation.iter().map(|&j| set.occupations[j]).collect();
    // From the occupations, unless given (a CASSCF's active orbitals may hold 2 or 0 electrons and are still active).
    let types: Vec<String> = match types {
        Some(given) => permutation.iter().map(|&j| given[j].to_string()).collect(),
        None => occupations.iter().map(|&o| Subspace::of(o, max_occupation).type_index().to_string()).collect(),
    };
    let types: Vec<&str> = types.iter().map(String::as_str).collect();

    file.dataset_f64(&format!("{prefix}_ENERGIES"), &[n_mo as u64], &energies)?;
    file.dataset_f64(&format!("{prefix}_OCCUPATIONS"), &[n_mo as u64], &occupations)?;
    file.dataset_f64(&format!("{prefix}_VECTORS"), &[(n_ao * n_mo) as u64], &vectors)?;
    // The supersymmetry labels beside the type indices, permuted with the orbitals: datasets of our own, which
    // Molcas-layout readers ignore.
    let mut irreps = None;
    if let Some(labels) = &set.labels {
        let ordered: Vec<i64> = permutation.iter().map(|&j| labels[j] as i64).collect();
        file.dataset_i64(&format!("{prefix}_SYMMETRY_LABELS"), &[n_mo as u64], &ordered)?;
        // The same, readable: the irrep of each orbital by name, with the component of a degenerate irrep ("A1",
        // "E(2)"), when the labels are a point group's (not hand-made supersymmetry).
        if let Some(group) = orbitals::PointGroup::of(ctx) {
            let names: Vec<String> = permutation.iter().map(|&j| group.describe(orbitals::PointGroup::label_of(labels[j]))).collect();
            let width = names.iter().map(String::len).max().unwrap_or(1).max(1);
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            file.dataset_ascii(&format!("{prefix}_SYMMETRY_IRREPS"), width, &refs)?;
            irreps = Some(names);
        }
    }
    file.dataset_ascii(&format!("{prefix}_TYPEINDICES"), 1, &types)?;
    Ok(irreps)
}

/// The irreps by name as pegamoid's per-orbital notes (`Pegamoid_notes`, shown and edited in its orbital list,
/// Shift+L). Pegamoid's own irrep column comes from Molcas's symmetry blocking (NSYM > 1 with a symmetry-adapted
/// basis), which an implicit-symmetry file does not have, and its save keeps nothing of ours but the notes: these are
/// what survive choosing an active space there. One note per orbital pegamoid lists on opening the file: the `MO_*`
/// set, or, when there are spin orbitals, alpha and beta interleaved.
fn write_pegamoid_notes(file: &H5File, mo: Irreps, spins: Option<(Irreps, Irreps)>) -> Result<(), String> {
    let notes: Vec<String> = match spins {
        None => match mo {
            Some(names) => names,
            None => return Ok(()),
        },
        Some((Some(alpha), Some(beta))) => alpha.into_iter().zip(beta).flat_map(|(a, b)| [a, b]).collect(),
        Some(_) => return Ok(()),
    };
    let width = notes.iter().map(String::len).max().unwrap_or(1).max(1);
    let refs: Vec<&str> = notes.iter().map(String::as_str).collect();
    file.dataset_ascii("Pegamoid_notes", width, &refs)
}

/// The final orbital file of an SCF at `path`: the basis, the geometry, `energy` and `orbitals` in Molcas's layout
/// (module `SCF`), written atomically.
pub fn write_final(path: &Path, ctx: &AedelstenContext, energy: f64, orbitals: &FinalOrbitals<'_>) -> Result<(), String> {
    let header = Header::of(ctx)?;
    let restricted = orbitals.beta.is_none();
    write_atomically(path, |file| {
        let orbital_type = if restricted { "SCF-RHF" } else { "SCF-UHF" };
        header.write(file, ctx, "SCF", Some(orbital_type), Some(energy))?;

        // Unrestricted: all three sets in the one file, as Molcas does it. The plain MO_* set is the natural
        // orbitals (the one to pick an active space from); alpha and beta are the spin orbitals themselves.
        let (mo, order) = mo_set(orbitals)?;
        let irreps = write_orbital_set(file, ctx, "MO", mo, 2.0, order, None)?;
        let spins = match orbitals.beta {
            Some(beta) => Some((
                write_orbital_set(file, ctx, "MO_ALPHA", orbitals.alpha, 1.0, Order::ByEnergy, None)?,
                write_orbital_set(file, ctx, "MO_BETA", beta, 1.0, Order::ByEnergy, None)?,
            )),
            None => None,
        };
        write_pegamoid_notes(file, irreps, spins)
    })
}

/// Natural orbitals of a correlated density, from `module` (MP2's): the plain `MO_*` set with the caller's type indices
/// `types` (what a correlated stage picks its spaces from), in the order given; with `spins` also each spin's natural
/// orbitals as `MO_ALPHA_*` and `MO_BETA_*` with theirs, as an unrestricted SCF's file holds its sets. `energy` the
/// method's, if known.
pub fn write_natural(path: &Path, ctx: &AedelstenContext, module: &str, energy: Option<f64>, natural: &SpinOrbitals, types: &[char], spins: Option<[(&SpinOrbitals, &[char]); 2]>) -> Result<(), String> {
    let header = Header::of(ctx)?;
    write_atomically(path, |file| {
        header.write(file, ctx, module, None, energy)?;
        let irreps = write_orbital_set(file, ctx, "MO", natural, 2.0, Order::AsGiven, Some(types))?;
        let spins = match spins {
            Some([(alpha, alpha_types), (beta, beta_types)]) => Some((
                write_orbital_set(file, ctx, "MO_ALPHA", alpha, 1.0, Order::AsGiven, Some(alpha_types))?,
                write_orbital_set(file, ctx, "MO_BETA", beta, 1.0, Order::AsGiven, Some(beta_types))?,
            )),
            None => None,
        };
        write_pegamoid_notes(file, irreps, spins)
    })
}

/// The orbitals of a diagonalized guess Fock matrix (`facett guess`), as a final file to inspect and edit (pegamoid)
/// and then start from (`start`: the SCF follows the edited type indices). The restricted `MO_*` set in energy order,
/// its type indices from the aufbau occupations; no energy, since nothing was solved. Module `GUESS`.
pub fn write_guess(path: &Path, ctx: &AedelstenContext, orbitals: &SpinOrbitals) -> Result<(), String> {
    let header = Header::of(ctx)?;
    write_atomically(path, |file| {
        header.write(file, ctx, "GUESS", None, None)?;
        let irreps = write_orbital_set(file, ctx, "MO", orbitals, 2.0, Order::ByEnergy, None)?;
        write_pegamoid_notes(file, irreps, None)
    })
}

/// A CASSCF's checkpoint (its restart file): the orbitals of macro-iteration `iteration` with their type indices
/// (`types`, as the final file's) and labels, in the final file's layout without the states (energies, densities, CI),
/// so `read_orbital_set` reads it as a start (the CI is solved anew there) and pegamoid shows it. `energy` is that
/// iteration's (averaged) energy. Module `RASSCF`, with `RASSCF_ITERATIONS` the iteration.
pub fn write_mcscf_checkpoint(path: &Path, ctx: &AedelstenContext, energy: f64, iteration: usize, orbitals: &SpinOrbitals, types: &[char]) -> Result<(), String> {
    let header = Header::of(ctx)?;
    write_atomically(path, |file| {
        header.write(file, ctx, "RASSCF", None, Some(energy))?;
        file.attr_i64("RASSCF_ITERATIONS", iteration as i64)?;
        let irreps = write_orbital_set(file, ctx, "MO", orbitals, 2.0, Order::AsGiven, Some(types))?;
        write_pegamoid_notes(file, irreps, None)
    })
}

/// CI vectors on an orbital file: datasets of our own, `CI_COEFFICIENTS` (roots x dimension) and `CI_BASIS_KEYS`
/// (dimension x 3: a determinant's alpha and beta strings and 0, or a CSF's doubly occupied and open masks and coupling
/// path), with `CI_*` attributes (`CI_CSFS` 1 for CSFs, 0 for determinants); never Molcas's GUGA-ordered `CI_VECTORS`.
/// The keys identify every function, so a reader matches by key whatever order the writer's engine and ranks had.
/// `fingerprint` is the active orbitals' at writing (`orbital_fingerprint`): a later reader whose orbitals give another
/// knows the CI is stale.
#[derive(Debug, Clone, PartialEq)]
pub struct CiBlock {
    /// CSFs (true) or determinants.
    pub csfs: bool,
    /// 2S.
    pub two_s: usize,
    /// 2M_s.
    pub two_ms: i64,
    /// The active electrons.
    pub n_electrons: usize,
    /// The active orbitals.
    pub n_orbitals: usize,
    /// The roots.
    pub roots: usize,
    /// The CI space's dimension.
    pub dimension: usize,
    /// Per function, its three keys (dimension x 3).
    pub keys: Vec<u64>,
    /// Roots x dimension.
    pub coefficients: Vec<f64>,
    /// `orbital_fingerprint` of the active orbitals the CI is in.
    pub fingerprint: i64,
}

/// The version of the `CI_*` datasets' layout.
pub const CI_FORMAT_VERSION: i64 = 1;

/// A fingerprint of active orbitals (AO x n_act, this program's normalization): FNV-1a over the bits of the
/// coefficients rounded to 10 significant digits, so that rounding in a write and a read does not change it and any
/// real change of the orbitals does.
pub fn orbital_fingerprint(active: &[f64]) -> i64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &x in active {
        let rounded = if x == 0.0 { 0.0 } else { format!("{x:.9e}").parse::<f64>().unwrap_or(x) };
        for byte in rounded.to_bits().to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    (hash >> 1) as i64
}

/// What a CASSCF's orbital file holds besides the basis and the geometry (`write_mcscf`).
pub struct McscfFile<'a> {
    /// The optimized energy (the weighted average for several states).
    pub energy: f64,
    /// The final orbitals (frozen | inactive | active | secondary), their energies, occupations and labels.
    pub orbitals: &'a SpinOrbitals,
    /// F, I, 2 or S per orbital: active orbitals stay active whatever their occupation.
    pub type_indices: &'a [char],
    /// The active electrons.
    pub n_active_electrons: usize,
    /// 2S + 1.
    pub multiplicity: usize,
    /// The macro-iterations taken.
    pub iterations: usize,
    /// Per root, its energy.
    pub root_energies: &'a [f64],
    /// Per root, its weight in the average.
    pub weights: &'a [f64],
    /// Per state, its 1-RDM over the final active orbitals (n_act x n_act).
    pub densities: &'a [Matrix<f64>],
    /// Per state, its spin density over the active orbitals (alpha minus beta).
    pub spin_densities: &'a [Matrix<f64>],
    /// The CI vectors in these orbitals, if the solver has them.
    pub ci: Option<&'a CiBlock>,
}

/// The orbital file of a CASSCF: the layout of Molcas's RASSCF file where the content is the same (the `MO_*` set with
/// type indices, `ROOT_ENERGIES`, `DENSITY_MATRIX` and `SPINDENSITY_MATRIX` per state over the active orbitals, the
/// state attributes), so pegamoid reads it, and so does `read_orbital_set` (a CASSCF can start from it); and the CI
/// vectors (`CiBlock`, read back by `read_ci`).
pub fn write_mcscf(path: &Path, ctx: &AedelstenContext, data: &McscfFile<'_>) -> Result<(), String> {
    let header = Header::of(ctx)?;
    let n_roots = data.root_energies.len();
    let n_active = data.type_indices.iter().filter(|&&t| t == '2').count();
    if data.densities.len() != n_roots || data.spin_densities.len() != n_roots || data.weights.len() != n_roots {
        return Err(format!("{n_roots} root energies but {}/{}/{} densities/spin densities/weights", data.densities.len(), data.spin_densities.len(), data.weights.len()));
    }
    let stacked = |matrices: &[Matrix<f64>]| -> Result<Vec<f64>, String> {
        let mut out = Vec::with_capacity(n_roots * n_active * n_active);
        for m in matrices {
            if (m.rows(), m.cols()) != (n_active, n_active) {
                return Err(format!("a state density is {} x {}, the active space {n_active}", m.rows(), m.cols()));
            }
            out.extend_from_slice(m.get_data());
        }
        Ok(out)
    };
    let (densities, spin_densities) = (stacked(data.densities)?, stacked(data.spin_densities)?);
    // Molcas's index maps: active orbital k (1-based) of the whole set, and back.
    let mut l2act = vec![0i64; data.type_indices.len()];
    let mut active = 0;
    for (slot, &t) in l2act.iter_mut().zip(data.type_indices) {
        if t == '2' {
            active += 1;
            *slot = active;
        }
    }
    let dims = [n_roots as u64, n_active as u64, n_active as u64];
    write_atomically(path, |file| {
        header.write(file, ctx, "RASSCF", None, Some(data.energy))?;
        file.attr_ascii("CI_TYPE", 3, "CAS")?;
        file.attr_i64("NACTEL", data.n_active_electrons as i64)?;
        file.attr_i64("NROOTS", n_roots as i64)?;
        file.attr_i64("NSTATES", n_roots as i64)?;
        file.attr_i64("SPINMULT", data.multiplicity as i64)?;
        file.attr_i64("LSYM", 1)?;
        file.attr_i64("RASSCF_ITERATIONS", data.iterations as i64)?;
        file.attr_i64_array("STATE_ROOTID", &(1..=n_roots as i64).collect::<Vec<_>>())?;
        file.attr_f64_array("STATE_WEIGHT", data.weights)?;
        file.attr_i64_array("L2ACT", &l2act)?;
        file.attr_i64_array("A2LEV", &l2act)?;
        let irreps = write_orbital_set(file, ctx, "MO", data.orbitals, 2.0, Order::AsGiven, Some(data.type_indices))?;
        write_pegamoid_notes(file, irreps, None)?;
        file.dataset_f64("ROOT_ENERGIES", &[n_roots as u64], data.root_energies)?;
        file.dataset_f64("DENSITY_MATRIX", &dims, &densities)?;
        file.dataset_f64("SPINDENSITY_MATRIX", &dims, &spin_densities)?;
        if let Some(ci) = data.ci {
            if ci.keys.len() != 3 * ci.dimension || ci.coefficients.len() != ci.roots * ci.dimension {
                return Err(format!("a CI block of {} roots x {} with {} keys and {} coefficients", ci.roots, ci.dimension, ci.keys.len(), ci.coefficients.len()));
            }
            file.attr_i64("CI_FORMAT_VERSION", CI_FORMAT_VERSION)?;
            file.attr_i64("CI_CSFS", i64::from(ci.csfs))?;
            file.attr_i64("CI_TWO_S", ci.two_s as i64)?;
            file.attr_i64("CI_TWO_MS", ci.two_ms)?;
            file.attr_i64("CI_ACTIVE_ELECTRONS", ci.n_electrons as i64)?;
            file.attr_i64("CI_ACTIVE_ORBITALS", ci.n_orbitals as i64)?;
            file.attr_i64("CI_ORBITAL_FINGERPRINT", ci.fingerprint)?;
            file.dataset_f64("CI_COEFFICIENTS", &[ci.roots as u64, ci.dimension as u64], &ci.coefficients)?;
            let keys: Vec<i64> = ci.keys.iter().map(|&k| k as i64).collect();
            file.dataset_i64("CI_BASIS_KEYS", &[ci.dimension as u64, 3], &keys)?;
        }
        Ok(())
    })
}

/// One perturbation theory's energies of a CASSCF's states, as a state interaction takes them (`write_pt2`,
/// `read_pt2`): each treated root's single-state energy, and the multistate result if the stage ran one.
#[derive(Debug, Clone, PartialEq)]
pub struct Pt2Energies {
    /// The roots treated, from 1.
    pub roots: Vec<usize>,
    /// Their single-state energies.
    pub energies: Vec<f64>,
    /// The multistate result, if the stage ran one.
    pub multistate: Option<Pt2Multistate>,
}

/// A multistate perturbation theory's states (MS-CASPT2, QD-NEVPT2) over the roots it coupled.
#[derive(Debug, Clone, PartialEq)]
pub struct Pt2Multistate {
    /// From 1, in the order of the vectors' rows.
    pub roots: Vec<usize>,
    /// The effective Hamiltonian's eigenvalues, ascending.
    pub energies: Vec<f64>,
    /// Its eigenvectors, a column per state over `roots`.
    pub vectors: Matrix<f64>,
}

/// The version of the `PT2_*` datasets' layout.
pub const PT2_FORMAT_VERSION: i64 = 1;

/// The file of a CASPT2 or NEVPT2 stage: the orbital file of its reference CASSCF (`reference`, written by
/// `write_mcscf`) copied whole, so it reads as that file does (pegamoid, `read_orbital_set`, `read_ci`,
/// `read_root_energies`), with the energies of each method in `sets` (a name of capitals, digits and `_`, such as
/// `SC_NEVPT2`) added: `PT2_{name}_ROOTS` and `PT2_{name}_ENERGIES`, and with a multistate result
/// `PT2_{name}_MS_ROOTS`, `PT2_{name}_MS_ENERGIES` and `PT2_{name}_MS_VECTORS` (n x n, row k the coefficients of state
/// k over the roots). Read back by `read_pt2`.
pub fn write_pt2(path: &Path, reference: &Path, sets: &[(&str, &Pt2Energies)]) -> Result<(), String> {
    for (name, set) in sets {
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') {
            return Err(format!("'{name}' is not a PT2 set name (capitals, digits and _)"));
        }
        if set.roots.len() != set.energies.len() {
            return Err(format!("{name}: {} roots but {} energies", set.roots.len(), set.energies.len()));
        }
        if let Some(ms) = &set.multistate {
            let n = ms.roots.len();
            if ms.energies.len() != n || (ms.vectors.rows(), ms.vectors.cols()) != (n, n) {
                return Err(format!("{name}: a multistate result of {n} roots with {} energies and {} x {} vectors", ms.energies.len(), ms.vectors.rows(), ms.vectors.cols()));
            }
        }
    }
    let as_i64 = |roots: &[usize]| roots.iter().map(|&r| r as i64).collect::<Vec<_>>();
    write_atomically_from(path, Some(reference), |file| {
        file.attr_i64("PT2_FORMAT_VERSION", PT2_FORMAT_VERSION)?;
        for (name, set) in sets {
            file.dataset_i64(&format!("PT2_{name}_ROOTS"), &[set.roots.len() as u64], &as_i64(&set.roots))?;
            file.dataset_f64(&format!("PT2_{name}_ENERGIES"), &[set.energies.len() as u64], &set.energies)?;
            if let Some(ms) = &set.multistate {
                let n = ms.roots.len() as u64;
                file.dataset_i64(&format!("PT2_{name}_MS_ROOTS"), &[n], &as_i64(&ms.roots))?;
                file.dataset_f64(&format!("PT2_{name}_MS_ENERGIES"), &[n], &ms.energies)?;
                // Column-major n x n read row-major: row k is column k, state k's coefficients.
                file.dataset_f64(&format!("PT2_{name}_MS_VECTORS"), &[n, n], ms.vectors.get_data())?;
            }
        }
        Ok(())
    })
}

/// What a state interaction's file holds besides the basis and the geometry (`write_si`): states of one run.
pub struct SiFile<'a> {
    /// The run's orbitals (n x n_mo, this program's normalization), frozen | inactive | active | secondary.
    pub orbitals: &'a Matrix<f64>,
    /// F, I, 2 or S per orbital.
    pub type_indices: &'a [char],
    /// The states' energies.
    pub energies: &'a [f64],
    /// The states' common 2S + 1.
    pub multiplicity: usize,
    /// `<I| E_tu |J>` over the active orbitals for every pair `I <= J`, slab `J (J + 1)/2 + I` of n_act x n_act x
    /// n_pairs (`state_interaction::TransitionDensities`).
    pub densities: &'a Array3D<f64>,
    /// The spin transition densities `<I| E^alpha_tu - E^beta_tu |J>` at M_s = S, in the same layout, for S > 0.
    pub spin_densities: Option<&'a Array3D<f64>>,
    /// With a point group, each state's irrep ("?" for a level the run's roots cut); empty without.
    pub irreps: &'a [String],
}

/// The file of a state interaction (`runs`: the states of one or several runs, each block in its own orbitals;
/// `overlap` the AO overlap, this program's normalization): Molcas's RASSI layout where pegamoid reads it
/// (`MOLCAS_MODULE` RASSI, the `STATE_*` attributes, `SFS_ENERGIES`, `AO_OVERLAP_MATRIX`, `SFS_TRANSITION_DENSITIES`),
/// so pegamoid shows the states' densities, their differences and the transition densities.
/// `SFS_TRANSITION_DENSITIES[I, J]` for `I <= J` is, as in Molcas, the AO matrix of `<J| E_pq |I>` (the higher state
/// the bra: its RASSI computes `<K| a+_p a_q |L>` for `K >= L` and stores it at `[L, K]`), `D_{mu nu} = sum_pq C_{mu p}
/// <J|E_pq|I> C_{nu q}` flat column-major at `mu + nu n`, with the doubly occupied orbitals in the diagonal ones; `J <
/// I` is not stored (a chunk never written, read as zero), as in Molcas. `SFS_TRANSITION_SPIN_DENSITIES` likewise from
/// the spin densities (no doubly occupied term: closed shells cancel in alpha minus beta), when there are any (S > 0),
/// so pegamoid shows spin densities and the alpha and beta parts of a transition. Between runs (of different spin: no
/// spin-free coupling) nothing is written either. On disk at most `n_states (n_states + 1)/2 n^2` values each; in
/// memory a few n x n matrices, the pairs written one at a time. AO matrices in Molcas's normalization of Cartesian
/// shells, as every file here. One-shot.
pub fn write_si(path: &Path, ctx: &AedelstenContext, overlap: &Matrix<f64>, runs: &[SiFile<'_>]) -> Result<(), String> {
    let header = Header::of(ctx)?;
    let n = header.n_ao;
    if (overlap.rows(), overlap.cols()) != (n, n) {
        return Err(format!("SI file: overlap {} x {} for {n} basis functions", overlap.rows(), overlap.cols()));
    }
    // Each run's orbitals in Molcas's normalization (so the AO densities are in it too), its doubly occupied density,
    // its active orbitals, and where its states start.
    struct Block<'b> {
        c: Matrix<f64>,
        doubly: Matrix<f64>,
        n_doubly: usize,
        n_active: usize,
        first: usize,
        data: &'b SiFile<'b>,
    }
    let mut blocks = Vec::with_capacity(runs.len());
    let mut first = 0;
    for data in runs {
        let n_states = data.energies.len();
        let n_doubly = data.type_indices.iter().take_while(|&&t| t == 'F' || t == 'I').count();
        let n_active = data.type_indices[n_doubly..].iter().take_while(|&&t| t == '2').count();
        if data.type_indices[n_doubly + n_active..].iter().any(|&t| t != 'S') {
            return Err("SI file: the orbitals are not ordered frozen, inactive, active, secondary".to_string());
        }
        if (data.orbitals.rows(), data.orbitals.cols()) != (n, data.type_indices.len()) {
            return Err(format!("SI file: orbitals {} x {} for {n} basis functions and {} type indices", data.orbitals.rows(), data.orbitals.cols(), data.type_indices.len()));
        }
        for densities in std::iter::once(data.densities).chain(data.spin_densities) {
            if densities.dims() != [n_active, n_active, n_states * (n_states + 1) / 2] {
                return Err(format!("SI file: densities {:?} for {n_states} states over {n_active} active orbitals", densities.dims()));
            }
        }
        let mut c = data.orbitals.clone();
        ctx.rescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, c.cols(), c.get_data_mut()).map_err(|e| e.to_string())?;
        let mut doubly = Matrix::<f64>::new(n, n);
        let c_doubly = c.view_columns(0..n_doubly);
        c_doubly.matmul_scaled_prealloc(&c_doubly.view_transposed(), &mut doubly, 2.0, 0.0);
        blocks.push(Block { c, doubly, n_doubly, n_active, first, data });
        first += n_states;
    }
    let n_states = first;
    let overlap = molcas_overlap(ctx, overlap)?;
    let energies: Vec<f64> = runs.iter().flat_map(|r| r.energies.iter().copied()).collect();
    let multiplicities: Vec<i64> = runs.iter().flat_map(|r| std::iter::repeat_n(r.multiplicity as i64, r.energies.len())).collect();
    let mut ao = Matrix::<f64>::new(n, n);
    write_atomically(path, |file| {
        write_states_header(file, &header, ctx, "state interaction", &energies, &multiplicities, &overlap)?;
        // The states' irreps, when every run has them.
        if runs.iter().all(|r| r.irreps.len() == r.energies.len() && !r.irreps.is_empty()) {
            let names: Vec<&str> = runs.iter().flat_map(|r| r.irreps.iter().map(String::as_str)).collect();
            let width = names.iter().map(|name| name.len()).max().unwrap_or(1).max(1);
            file.dataset_ascii("FACETT_STATE_IRREPS", width, &names)?;
        }
        let n_square = (n * n) as u64;
        let dims = [n_states as u64, n_states as u64, n_square];
        let with_spin = runs.iter().any(|r| r.spin_densities.is_some());
        let spin_free = file.chunked_dataset_f64("SFS_TRANSITION_DENSITIES", &dims, &[1, 1, n_square])?;
        let spin = if with_spin { Some(file.chunked_dataset_f64("SFS_TRANSITION_SPIN_DENSITIES", &dims, &[1, 1, n_square])?) } else { None };
        for block in &blocks {
            let c_active = block.c.view_columns(block.n_doubly..block.n_doubly + block.n_active);
            let mut half = Matrix::<f64>::new(n, block.n_active);
            let sets = std::iter::once((&spin_free, block.data.densities, true)).chain(spin.as_ref().zip(block.data.spin_densities).map(|(d, s)| (d, s, false)));
            for (dataset, active_densities, with_doubly) in sets {
                let mut slabs = active_densities.iter();
                for j in 0..block.data.energies.len() {
                    for i in 0..=j {
                        let gamma = slabs.next().expect("one slab per pair");
                        // <J|E_tu|I> = <I|E_ut|J>: the stored slab, transposed.
                        c_active.matmul_prealloc(&gamma.view_transposed(), &mut half);
                        let beta = if with_doubly && i == j {
                            ao.get_data_mut().copy_from_slice(block.doubly.get_data());
                            1.0
                        } else {
                            0.0
                        };
                        half.matmul_scaled_prealloc(&c_active.view_transposed(), &mut ao, 1.0, beta);
                        let (bi, bj) = ((block.first + i) as u64, (block.first + j) as u64);
                        dataset.write_block(&[bi, bj, 0], &[1, 1, n_square], ao.get_data())?;
                    }
                }
            }
        }
        Ok(())
    })
}

/// The AO overlap in Molcas's normalization of Cartesian shells (divided on both sides by what coefficients are
/// multiplied by). One-shot.
fn molcas_overlap(ctx: &AedelstenContext, overlap: &Matrix<f64>) -> Result<Matrix<f64>, String> {
    let n = overlap.rows();
    let mut overlap = overlap.clone();
    ctx.unrescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, n, overlap.get_data_mut()).map_err(|e| e.to_string())?;
    let mut overlap = overlap.transpose();
    ctx.unrescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, n, overlap.get_data_mut()).map_err(|e| e.to_string())?;
    Ok(overlap)
}

/// A states file's attributes and datasets beside its densities, in Molcas's RASSI layout (`write_si`): the header,
/// `NSTATE`, `STATE_*`, `SFS_ENERGIES`, `AO_OVERLAP_MATRIX`, and `FACETT_STATES_SOURCE`, what made the states
/// (`source`).
fn write_states_header(file: &H5File, header: &Header, ctx: &AedelstenContext, source: &str, energies: &[f64], multiplicities: &[i64], overlap: &Matrix<f64>) -> Result<(), String> {
    let (n_states, n) = (energies.len(), overlap.rows());
    header.write(file, ctx, "RASSI", None, None)?;
    file.attr_ascii(STATES_SOURCE, source.len().max(1), source)?;
    file.attr_i64("NSTATE", n_states as i64)?;
    file.attr_i64_array("STATE_SPINMULT", multiplicities)?;
    file.attr_i64_array("STATE_IRREPS", &vec![1; n_states])?;
    file.attr_i64_array("STATE_LROOT", &(1..=n_states as i64).collect::<Vec<_>>())?;
    file.dataset_f64("SFS_ENERGIES", &[n_states as u64], energies)?;
    file.dataset_f64("AO_OVERLAP_MATRIX", &[(n * n) as u64], overlap.get_data())
}

/// The attribute of a states file saying what made its states: "state interaction", or "response: " and the method.
pub const STATES_SOURCE: &str = "FACETT_STATES_SOURCE";

/// What a response stage's states file holds besides the basis and the geometry (`write_response_states`): the
/// reference (state 1) and the excitations (states 2, 3, ...).
pub struct ResponseStates<'a> {
    /// The method, e.g. "MC-RPA" or "TDHF/RPA".
    pub method: &'a str,
    /// The reference's energy.
    pub reference_energy: f64,
    /// The reference's 2S + 1, the excitations' too (spin-conserving).
    pub multiplicity: usize,
    /// The reference's AO density (this program's normalization).
    pub reference_density: &'a Matrix<f64>,
    /// Per excitation its energy (Eh). The transition densities below are `C gamma C^T` with `gamma_pq = <0|E_pq|n>`
    /// (this program's normalization), the dipole transition moments `<0|-r|n>`.
    pub omegas: &'a [f64],
    /// Per excitation, its AO transition density.
    pub transition_densities: &'a [Matrix<f64>],
    /// Per excitation, its electric dipole transition moment.
    pub dipoles: &'a [[f64; 3]],
    /// Per excitation, its oscillator strength.
    pub oscillator_strengths: &'a [f64],
    /// Per excitation, its irrep; empty without a point group.
    pub irreps: &'a [String],
}

/// The file of a response stage, in the state interaction's layout (`write_si`), so that pegamoid and the NTO stage
/// read both alike: `SFS_TRANSITION_DENSITIES[0, 0]` the reference's density and `[0, n]` the AO matrix of `<n| E_pq
/// |0>` (the transpose of the stored `gamma`), nothing between excitations (linear response gives none: those chunks
/// read as zero); `SFS_ENERGIES` the reference's energy and the excitations' (reference plus omega). Beside it
/// `FACETT_EXCITATION_ENERGIES` (omega), `FACETT_TRANSITION_DIPOLES` (n_excitations x 3), `FACETT_OSCILLATOR_STRENGTHS`
/// and, with a point group, `FACETT_TRANSITION_IRREPS`. One-shot.
pub fn write_response_states(path: &Path, ctx: &AedelstenContext, overlap: &Matrix<f64>, states: &ResponseStates<'_>) -> Result<(), String> {
    let header = Header::of(ctx)?;
    let n = header.n_ao;
    let n_excitations = states.omegas.len();
    if states.transition_densities.len() != n_excitations || states.dipoles.len() != n_excitations || states.oscillator_strengths.len() != n_excitations {
        return Err(format!("response file: {n_excitations} excitations, {} densities, {} dipoles", states.transition_densities.len(), states.dipoles.len()));
    }
    let overlap = molcas_overlap(ctx, overlap)?;
    // An AO matrix in Molcas's normalization: its rows, then its columns, scaled as coefficients are.
    let molcas = |m: &Matrix<f64>| -> Result<Matrix<f64>, String> {
        let mut m = m.clone();
        ctx.rescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, n, m.get_data_mut()).map_err(|e| e.to_string())?;
        let mut m = m.transpose();
        ctx.rescale_cartesian_ao_rows(SharedCartesianReference::MOLCAS, n, m.get_data_mut()).map_err(|e| e.to_string())?;
        Ok(m.transpose())
    };
    let n_states = n_excitations + 1;
    let energies: Vec<f64> = std::iter::once(states.reference_energy).chain(states.omegas.iter().map(|w| states.reference_energy + w)).collect();
    let multiplicities = vec![states.multiplicity as i64; n_states];
    let source = format!("response: {}", states.method);
    write_atomically(path, |file| {
        write_states_header(file, &header, ctx, &source, &energies, &multiplicities, &overlap)?;
        let n_square = (n * n) as u64;
        let dataset = file.chunked_dataset_f64("SFS_TRANSITION_DENSITIES", &[n_states as u64, n_states as u64, n_square], &[1, 1, n_square])?;
        dataset.write_block(&[0, 0, 0], &[1, 1, n_square], molcas(states.reference_density)?.get_data())?;
        for (k, gamma) in states.transition_densities.iter().enumerate() {
            dataset.write_block(&[0, (k + 1) as u64, 0], &[1, 1, n_square], molcas(&gamma.transpose())?.get_data())?;
        }
        file.dataset_f64("FACETT_EXCITATION_ENERGIES", &[n_excitations as u64], states.omegas)?;
        let dipoles: Vec<f64> = states.dipoles.iter().flatten().copied().collect();
        file.dataset_f64("FACETT_TRANSITION_DIPOLES", &[n_excitations as u64, 3], &dipoles)?;
        file.dataset_f64("FACETT_OSCILLATOR_STRENGTHS", &[n_excitations as u64], states.oscillator_strengths)?;
        if !states.irreps.is_empty() {
            let width = states.irreps.iter().map(String::len).max().unwrap_or(1).max(1);
            let names: Vec<&str> = states.irreps.iter().map(String::as_str).collect();
            file.dataset_ascii("FACETT_TRANSITION_IRREPS", width, &names)?;
        }
        Ok(())
    })
}

/// What every orbital file holds about the basis and the geometry, computed once (`Header::of`) and written by
/// `write_header` for the SCF's file and the CASSCF's alike.
struct Header {
    n_ao: usize,
    n_centres: usize,
    n_rows: usize,
    atomic_numbers: Vec<i64>,
    coordinates: Vec<f64>,
    labels: Vec<String>,
    ids: Vec<i64>,
    fingerprint: i64,
    primitive_ids: Vec<i64>,
    primitives: Vec<f64>,
}

impl Header {
    fn of(ctx: &AedelstenContext) -> Result<Header, String> {
        let describe = |e: aedelsten::AedelstenError| e.to_string();
        let n_ao = ctx.get_n_cont();

        // Every centre -- real atoms, ghost centres and orthogonality ghosts -- because the basis
        // function ids refer to them by index. Ghosts of both kinds are marked by atomic number 0,
        // which is how pegamoid (and Molcas) tell a ghost or embedding centre from an atom: it hides
        // their bonds. An orthogonality ghost is still labelled with its parent element.
        let n_centres = ctx.get_n_centres();
        let mut geometry = vec![CentreGeometry { atomic_number: 0, position: [0.0; 3], kind: AtomKind::Real }; n_centres];
        ctx.get_centre_geometry(&mut geometry).map_err(describe)?;
        let atomic_numbers: Vec<i64> =
            geometry.iter().map(|g| if g.kind == AtomKind::Real { g.atomic_number as i64 } else { 0 }).collect();
        let coordinates: Vec<f64> = geometry.iter().flat_map(|g| g.position).collect();
        let labels = (0..n_centres)
            .map(|i| {
                let label = ctx.get_centre_label(i).ok_or_else(|| format!("centre {i} has no label"))?.to_string();
                if label.len() > LABEL_WIDTH { Err(format!("centre label '{label}' is longer than {LABEL_WIDTH} characters")) } else { Ok(label) }
            })
            .collect::<Result<Vec<String>, String>>()?;

        let ids = basis_function_ids(ctx)?;
        let fingerprint = basis_fingerprint(ctx)?;

        let n_rows = ctx.get_n_primitive_rows();
        let mut primitive_ids = vec![PrimitiveId { centre: 0, l: 0, shell: 0 }; n_rows];
        let mut primitives = vec![Primitive { exponent: 0.0, coefficient: 0.0 }; n_rows];
        ctx.get_primitive_ids(&mut primitive_ids).map_err(describe)?;
        ctx.get_primitives(&mut primitives).map_err(describe)?;
        let primitive_ids: Vec<i64> = primitive_ids.iter().flat_map(|p| [p.centre as i64, p.l as i64, p.shell as i64]).collect();
        let primitives: Vec<f64> = primitives.iter().flat_map(|p| [p.exponent, p.coefficient]).collect();
        Ok(Header { n_ao, n_centres, n_rows, atomic_numbers, coordinates, labels, ids, fingerprint, primitive_ids, primitives })
    }

    /// The attributes and datasets every orbital file has: `module` (Molcas's MOLCAS_MODULE), the orbital type and
    /// the energy if any, the basis and the geometry.
    fn write(&self, file: &H5File, ctx: &AedelstenContext, module: &str, orbital_type: Option<&str>, energy: Option<f64>) -> Result<(), String> {
        let Header { n_ao, n_centres, n_rows, atomic_numbers, coordinates, labels, ids, fingerprint, primitive_ids, primitives } = self;
        let (n_ao, n_centres, n_rows, fingerprint) = (*n_ao, *n_centres, *n_rows, *fingerprint);
        let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        file.attr_ascii("MOLCAS_MODULE", module.len(), module)?;
        if let Some(orbital_type) = orbital_type {
            file.attr_ascii("ORBITAL_TYPE", 7, orbital_type)?;
        }
        file.attr_i64("NSYM", 1)?;
        file.attr_i64_array("NBAS", &[n_ao as i64])?;
        file.attr_ascii_array("IRREP_LABELS", 3, &["a"])?;
        file.attr_i64("NATOMS_UNIQUE", n_centres as i64)?;
        file.attr_i64("NPRIM", n_rows as i64)?;
        file.attr_f64("POTNUC", ctx.compute_nuclear_repulsion_energy())?;
        if let Some(energy) = energy {
            file.attr_f64("ENERGY", energy)?;
        }
        file.attr_i64("BASIS_FINGERPRINT", fingerprint)?;
        // The point group the orbitals were made in, and its irreps in order: what the `*_SYMMETRY_LABELS` integers
        // (irrep * 16 + component) refer to. Attributes of our own; Molcas's (NSYM, IRREP_LABELS) stay C1, since the
        // orbitals are not symmetry-blocked.
        if let (Ok(group), Ok(irreps)) = (ctx.get_point_group_name(), ctx.get_irreps()) {
            file.attr_ascii("POINT_GROUP", group.len().max(1), group)?;
            let names: Vec<&str> = irreps.iter().map(|irrep| irrep.name.as_str()).collect();
            let width = names.iter().map(|name| name.len()).max().unwrap_or(1).max(1);
            file.attr_ascii_array("POINT_GROUP_IRREPS", width, &names)?;
        }

        file.dataset_ascii("CENTER_LABELS", LABEL_WIDTH, &label_refs)?;
        file.dataset_i64("CENTER_ATNUMS", &[n_centres as u64], &atomic_numbers)?;
        file.dataset_f64("CENTER_COORDINATES", &[n_centres as u64, 3], &coordinates)?;
        file.dataset_i64("BASIS_FUNCTION_IDS", &[n_ao as u64, 4], &ids)?;
        file.dataset_i64("PRIMITIVE_IDS", &[n_rows as u64, 3], &primitive_ids)?;
        file.dataset_f64("PRIMITIVES", &[n_rows as u64, 2], &primitives)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixTraitMut;
    use std::process::Command;

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("facett_h5_export_{}_{}.h5", std::process::id(), name))
    }

    /// Runs `script` under python3 with h5py, giving it `path`; `None` means no python3/h5py (skip).
    fn h5py(script: &str, path: &Path) -> Option<Result<(), String>> {
        let prelude = "import sys\ntry:\n    import h5py\nexcept ImportError:\n    sys.exit(3)\nf = h5py.File(sys.argv[1], 'r')\n";
        // No file locking for the reader: HDF5 does not open files close-on-exec, so a child spawned
        // by a concurrently running test inherits (and keeps locked) a file that another test just
        // closed. Reading needs no lock.
        let out = Command::new("python3")
            .env("HDF5_USE_FILE_LOCKING", "FALSE")
            .arg("-c")
            .arg(format!("{prelude}{script}"))
            .arg(path)
            .output()
            .ok()?;
        match out.status.code() {
            Some(3) => None,
            _ if out.status.success() => Some(Ok(())),
            _ => Some(Err(String::from_utf8_lossy(&out.stderr).into_owned())),
        }
    }

    fn matrix(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64) -> Matrix<f64> {
        let mut m = Matrix::<f64>::new(rows, cols);
        for j in 0..cols {
            for (i, v) in m.get_col_mut(j).iter_mut().enumerate() {
                *v = f(i, j);
            }
        }
        m
    }

    #[test]
    fn the_restart_file_holds_raw_coefficients_and_occupations_and_nothing_else() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let path = temp("restart");
        let c = matrix(3, 2, |i, j| (10 * j + i) as f64);
        write_restart(&path, -1.5, 123, &[RestartBlock { orbitals: &c, occupations: &[2.0, 0.0] }]).unwrap();
        assert!(!path.with_extension("h5.tmp").exists() && !Path::new(&format!("{}.tmp", path.display())).exists());

        let script = r#"
assert f.attrs['RESTART_FORMAT'] == 1 and f.attrs['N_AO'] == 3 and f.attrs['N_MO'] == 2
assert f.attrs['N_SPIN_BLOCKS'] == 1 and f.attrs['ENERGY'] == -1.5 and f.attrs['BASIS_FINGERPRINT'] == 123
# one orbital's AO block after another
assert list(f['MO_VECTORS'][:]) == [0, 1, 2, 10, 11, 12]
assert list(f['MO_OCCUPATIONS'][:]) == [2.0, 0.0]
# no labels, no basis identity, nothing pegamoid-shaped
assert sorted(f.keys()) == ['MO_OCCUPATIONS', 'MO_VECTORS'], sorted(f.keys())
"#;
        if let Some(r) = h5py(script, &path) {
            r.unwrap();
        }

        // Two spin blocks are named alpha/beta.
        write_restart(&path, -1.0, 123, &[RestartBlock { orbitals: &c, occupations: &[1.0, 0.0] }, RestartBlock { orbitals: &c, occupations: &[1.0, 1.0] }]).unwrap();
        if let Some(r) = h5py("assert sorted(f.keys()) == ['MO_ALPHA_OCCUPATIONS', 'MO_ALPHA_VECTORS', 'MO_BETA_OCCUPATIONS', 'MO_BETA_VECTORS']", &path) {
            r.unwrap();
        }
        assert!(write_restart(&path, 0.0, 0, &[]).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_failed_write_leaves_the_previous_file_untouched_and_no_temporary_behind() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let path = temp("atomic");
        let c = matrix(2, 2, |i, j| (i + j) as f64);
        write_restart(&path, 1.0, 5, &[RestartBlock { orbitals: &c, occupations: &[2.0, 0.0] }]).unwrap();
        let before = std::fs::read(&path).unwrap();
        // Mismatched sizes fail inside the fill step.
        let bad = write_restart(&path, 2.0, 5, &[RestartBlock { orbitals: &c, occupations: &[2.0] }]);
        assert!(bad.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(!Path::new(&format!("{}.tmp", path.display())).exists());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_checkpointer_writes_on_the_first_build_then_every_interval() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let path = temp("cadence");
        let c = matrix(2, 2, |i, j| (i + j) as f64);
        let mut cp = Checkpointer::new(path.clone(), 3, 0);
        let block = || [RestartBlock { orbitals: &c, occupations: &[2.0, 0.0] }];
        cp.tick(-1.0, &block()); // call 1: written
        assert!(path.exists());
        let first = std::fs::read(&path).unwrap();
        cp.tick(-2.0, &block()); // call 2: skipped
        cp.tick(-3.0, &block()); // call 3: written (interval)
        assert_ne!(std::fs::read(&path).unwrap(), first, "call 3 rewrote the file");
        let third = std::fs::read(&path).unwrap();
        cp.tick(-4.0, &block()); // call 4: skipped
        assert_eq!(std::fs::read(&path).unwrap(), third);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_checkpoint_that_cannot_be_written_disables_itself_instead_of_aborting() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let c = matrix(2, 2, |i, j| (i + j) as f64);
        let mut cp = Checkpointer::new(PathBuf::from("/nonexistent-directory/x.h5"), 1, 0);
        cp.tick(0.0, &[RestartBlock { orbitals: &c, occupations: &[2.0, 0.0] }]);
        assert!(cp.failed);
        cp.tick(0.0, &[RestartBlock { orbitals: &c, occupations: &[2.0, 0.0] }]); // no panic, no retry
    }

    /// A small system with every kind of centre: real atoms, a ghost centre and an orthogonality
    /// ghost, in the order the input rules require.
    const WATER_WITH_GHOSTS: &str = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
         Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n\
         Basis set\n    H.STO-3G\n    GHOST\n    H3 0.0 0.0 6.0\nEnd of Basis\n\
         Basis set\n    Mg.EMB-AIMP.author.0s.0s.ECP.Mg0\n    ORTHOGONALITY\n    Mg 0.0 0.0 9.0\nEnd of Basis\n";

    fn context(tag: &str, input: &str) -> AedelstenContext {
        let path = std::env::temp_dir().join(format!("facett_h5_export_{}_{}.inp", std::process::id(), tag));
        std::fs::write(&path, input).unwrap();
        let ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &aedelsten_mpi::Communicator::single()).unwrap();
        std::fs::remove_file(&path).ok();
        ctx
    }

    fn orbitals(n: usize, energies: Vec<f64>, occupations: Vec<f64>) -> SpinOrbitals {
        SpinOrbitals { orbitals: matrix(n, n, |i, j| (i * 100 + j) as f64), occupations: occupations.into_boxed_slice(), energies: energies.into_boxed_slice(), labels: None }
    }

    /// What pegamoid's read_h5_basis insists on, checked from the file: consistent shapes, every
    /// (centre, l, shell) having exactly 2l+1 (or the Cartesian count) functions and at least one
    /// primitive, NBAS matching, and ghosts (atomic number 0) marked as such.
    const PEGAMOID_CHECKS: &str = r#"
import numpy as np
nbas = f.attrs['NBAS']
assert list(nbas) == [f['BASIS_FUNCTION_IDS'].shape[0]] and f.attrs['NSYM'] == 1
assert [i.decode('ascii').strip() for i in f.attrs['IRREP_LABELS']] == ['a']
labels = [str(l.decode('ascii')).strip() for l in f['CENTER_LABELS'][:]]
atn = f['CENTER_ATNUMS'][:]
coords = f['CENTER_COORDINATES'][:]
assert len(labels) == len(atn) == coords.shape[0] and coords.shape[1] == 3
ids = f['BASIS_FUNCTION_IDS'][:]
prids = f['PRIMITIVE_IDS'][:]
assert ids[:, 0].min() >= 1 and ids[:, 0].max() <= len(labels)
counts = {}
for c, s, l, m in ids:
    counts[(c, l, s)] = counts.get((c, l, s), 0) + 1
for (c, l, s), n in counts.items():
    assert (l >= 0 and n == 2 * l + 1) or (l < 0 and n == (-l + 1) * (-l + 2) // 2), (c, l, s, n)
    assert any((p[0] == c and p[1] == abs(l) and p[2] == s) for p in prids), (c, l, s)
assert f['PRIMITIVES'].shape == (prids.shape[0], 2)
"#;

    #[test]
    fn the_final_file_has_everything_pegamoid_reads_and_marks_ghosts_of_both_kinds() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("final", WATER_WITH_GHOSTS);
        let n = ctx.get_n_cont();
        // Descending "energies" so the writer's energy sort has something to do.
        let energies: Vec<f64> = (0..n).map(|i| (n - i) as f64).collect();
        let occupations: Vec<f64> = (0..n).map(|i| if i >= n - 5 { 2.0 } else { 0.0 }).collect();
        let alpha = orbitals(n, energies, occupations);
        let path = temp("final");
        write_final(&path, &ctx, -74.9, &FinalOrbitals { alpha: &alpha, beta: None, natural: None }).unwrap();
        assert!(!Path::new(&format!("{}.tmp", path.display())).exists());

        let script = format!(
            "{PEGAMOID_CHECKS}
assert labels == ['O1', 'H1', 'H2', 'X1', 'Mg1'], labels
assert list(atn) == [8, 1, 1, 0, 0], list(atn)
assert coords[3].tolist() == [0.0, 0.0, 6.0] and coords[4].tolist() == [0.0, 0.0, 9.0]
n = int(nbas[0])
assert f.attrs['ORBITAL_TYPE'].decode('ascii') == 'SCF-RHF' and f.attrs['MOLCAS_MODULE'].decode('ascii') == 'SCF'
assert f.attrs['ENERGY'] == -74.9 and f.attrs['NATOMS_UNIQUE'] == 5
e = f['MO_ENERGIES'][:]
assert list(e) == sorted(e), 'sorted by energy'
assert f['MO_VECTORS'].shape == (n * n,) and f['MO_OCCUPATIONS'].shape == (n,)
# the orbital that had the lowest energy (input column n-1, entries i*100 + (n-1)) now comes first;
# the test water has only s and p functions, so no Cartesian rescaling touches the numbers
v = f['MO_VECTORS'][:]
assert list(v[:n]) == [i * 100 + (n - 1) for i in range(n)], v[:n]
types = [t.decode('ascii') for t in f['MO_TYPEINDICES'][:]]
assert types.count('I') == 5 and types.count('S') == n - 5
assert 'MO_ALPHA_VECTORS' not in f
"
        );
        if let Some(r) = h5py(&script, &path) {
            r.unwrap();
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn type_indices_mark_fractionally_occupied_orbitals_as_active_with_a_tolerance() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("types", "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.0\nEnd of Basis\n");
        let n = ctx.get_n_cont(); // 5
        assert_eq!(n, 5);
        // Just inside and just outside the tolerance on both ends, and one clearly in between.
        let tol = ACTIVE_OCCUPATION_TOLERANCE;
        let occupations = vec![2.0, 2.0 - 0.5 * tol, 1.0, 0.5 * tol, 2.0 * tol];
        let natural = orbitals(n, vec![-1.0; n], occupations);
        let alpha = orbitals(n, (0..n).map(|i| i as f64).collect(), vec![1.0, 1.0 - 0.5 * tol, 0.5, 0.5 * tol, 0.0]);
        let beta = orbitals(n, (0..n).map(|i| i as f64).collect(), vec![1.0; n]);
        let path = temp("types");
        write_final(&path, &ctx, 0.0, &FinalOrbitals { alpha: &alpha, beta: Some(&beta), natural: Some(&natural) }).unwrap();
        let script = r#"
t = lambda name: [x.decode('ascii') for x in f[name][:]]
# natural orbitals are written inactive, active, virtual
assert t('MO_TYPEINDICES') == ['I', 'I', '2', '2', 'S'], t('MO_TYPEINDICES')
# per spin, "full" means occupation 1
assert t('MO_ALPHA_TYPEINDICES') == ['I', 'I', '2', 'S', 'S'], t('MO_ALPHA_TYPEINDICES')
assert t('MO_BETA_TYPEINDICES') == ['I'] * 5
"#;
        if let Some(r) = h5py(script, &path) {
            r.unwrap();
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn natural_orbitals_are_written_inactive_by_energy_then_active_by_occupation_then_virtual_by_energy() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("natural_order", "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.0\nEnd of Basis\n");
        let n = ctx.get_n_cont();
        assert_eq!(n, 5);
        // Input columns 0..5, deliberately jumbled: (occupation, energy)
        //   0: empty, 3.0   1: full, -1.0   2: 0.7, 0.5   3: full, -2.0   4: empty, 1.0
        let natural = orbitals(n, vec![3.0, -1.0, 0.5, -2.0, 1.0], vec![0.0, 2.0, 0.7, 2.0, 0.0]);
        let alpha = orbitals(n, vec![0.0; n], vec![1.0; n]);
        let path = temp("natural_order");
        write_final(&path, &ctx, 0.0, &FinalOrbitals { alpha: &alpha, beta: Some(&alpha), natural: Some(&natural) }).unwrap();
        // Column j of the test matrix starts with the value j, so the first entry of each written
        // orbital says which input column it is.
        let script = r#"
n = 5
first = list(f['MO_VECTORS'][:].reshape(n, n)[:, 0])
# inactive (energy -2, -1), active (0.7), virtual (energy 1.0, 3.0)
assert first == [3, 1, 2, 4, 0], first
assert list(f['MO_OCCUPATIONS'][:]) == [2.0, 2.0, 0.7, 0.0, 0.0]
assert list(f['MO_ENERGIES'][:]) == [-2.0, -1.0, 0.5, 1.0, 3.0]
"#;
        if let Some(r) = h5py(script, &path) {
            r.unwrap();
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn an_unrestricted_final_file_carries_natural_alpha_and_beta_orbitals_together() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("uhf", "Basis set\n    H.STO-3G\n    H1 0.0 0.0 0.0\n    H2 0.0 0.0 1.4\nEnd of Basis\n");
        let n = ctx.get_n_cont();
        let alpha = orbitals(n, vec![-0.5, 0.6], vec![1.0, 0.0]);
        let beta = orbitals(n, vec![-0.4, 0.7], vec![1.0, 0.0]);
        let natural = orbitals(n, vec![-0.45, 0.65], vec![1.9, 0.1]);
        let path = temp("uhf");
        write_final(&path, &ctx, -1.1, &FinalOrbitals { alpha: &alpha, beta: Some(&beta), natural: Some(&natural) }).unwrap();

        let script = format!(
            "{PEGAMOID_CHECKS}
assert f.attrs['ORBITAL_TYPE'].decode('ascii') == 'SCF-UHF'
assert list(f['MO_OCCUPATIONS'][:]) == [1.9, 0.1], 'natural set is the plain MO_* set, most occupied first'
assert list(f['MO_ALPHA_ENERGIES'][:]) == [-0.5, 0.6] and list(f['MO_BETA_ENERGIES'][:]) == [-0.4, 0.7]
assert [t.decode('ascii') for t in f['MO_ALPHA_TYPEINDICES'][:]] == ['I', 'S']
assert [t.decode('ascii') for t in f['MO_TYPEINDICES'][:]] == ['2', '2'], 'fractional natural occupations are active'
"
        );
        if let Some(r) = h5py(&script, &path) {
            r.unwrap();
        }
        // beta without natural (or the reverse) is refused rather than written half-way.
        assert!(write_final(&path, &ctx, 0.0, &FinalOrbitals { alpha: &alpha, beta: Some(&beta), natural: None }).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_orbital_set_of_an_unrestricted_file_is_its_natural_orbitals_with_their_type_indices() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("orbital_set", "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.0\nEnd of Basis\n");
        let n = ctx.get_n_cont();
        let natural = orbitals(n, vec![3.0, -1.0, 0.5, -2.0, 1.0], vec![0.0, 2.0, 0.7, 2.0, 0.0]);
        let alpha = orbitals(n, vec![0.0; n], vec![1.0; n]);
        let path = temp("orbital_set");
        write_final(&path, &ctx, -7.5, &FinalOrbitals { alpha: &alpha, beta: Some(&alpha), natural: Some(&natural) }).unwrap();
        let set = crate::read_orbital_set(&path, &ctx).unwrap();
        assert!(set.natural);
        assert_eq!(set.energy, Some(-7.5));
        assert_eq!(set.type_indices, vec!['I', 'I', '2', 'S', 'S']);
        assert_eq!(set.occupations, vec![2.0, 2.0, 0.7, 0.0, 0.0]);
        assert_eq!(set.energies, vec![-2.0, -1.0, 0.5, 1.0, 3.0]);
        // File order, as written (inactive, active, virtual): input columns 3, 1, 2, 4, 0.
        let first: Vec<f64> = (0..n).map(|j| set.orbitals[(0, j)]).collect();
        assert_eq!(first, vec![3.0, 1.0, 2.0, 4.0, 0.0]);
        std::fs::remove_file(&path).ok();
    }

    /// The in-memory set a chained stage starts from is the one an SCF followed by a separate run would read back from
    /// the file, to the bit (no Cartesian shells here, so no rescaling either way), restricted and unrestricted.
    #[test]
    fn the_in_memory_orbital_set_is_the_one_read_back_from_the_final_file() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("in_memory", "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.0\nEnd of Basis\n");
        let n = ctx.get_n_cont();
        let restricted = orbitals(n, vec![3.0, -1.0, 0.5, -2.0, 1.0], vec![0.0, 2.0, 2.0, 2.0, 0.0]);
        let natural = orbitals(n, vec![3.0, -1.0, 0.5, -2.0, 1.0], vec![0.0, 2.0, 0.7, 2.0, 0.0]);
        let spin = orbitals(n, vec![0.0; n], vec![1.0; n]);
        let path = temp("in_memory");
        for (tag, final_orbitals) in [
            ("restricted", FinalOrbitals { alpha: &restricted, beta: None, natural: None }),
            ("unrestricted", FinalOrbitals { alpha: &spin, beta: Some(&spin), natural: Some(&natural) }),
        ] {
            write_final(&path, &ctx, -7.5, &final_orbitals).unwrap();
            let file = crate::read_orbital_set(&path, &ctx).unwrap();
            let memory = orbital_set(&final_orbitals, Some(-7.5)).unwrap();
            assert_eq!(memory.orbitals.get_data(), file.orbitals.get_data(), "{tag}");
            assert_eq!((&memory.occupations, &memory.energies, &memory.type_indices), (&file.occupations, &file.energies, &file.type_indices), "{tag}");
            assert_eq!((memory.natural, memory.energy), (file.natural, file.energy), "{tag}");
        }
        std::fs::remove_file(&path).ok();
    }

    /// Users choose orbital spaces by editing MO_TYPEINDICES (pegamoid, h5py): fixed-width strings
    /// in any order are read as given, variable-length ones are refused with a message saying so.
    #[test]
    fn edited_type_indices_are_read_and_variable_length_ones_refused() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("edited_types", "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.0\nEnd of Basis\n");
        let n = ctx.get_n_cont();
        let alpha = orbitals(n, (0..n).map(|i| i as f64).collect(), vec![2.0, 2.0, 2.0, 0.0, 0.0]);
        let path = temp("edited_types");
        write_final(&path, &ctx, 0.0, &FinalOrbitals { alpha: &alpha, beta: None, natural: None }).unwrap();
        let edit = |script: &str| -> Option<bool> {
            let full = format!("import sys\ntry:\n    import h5py, numpy\nexcept ImportError:\n    sys.exit(3)\nf = h5py.File(sys.argv[1], 'r+', locking=False)\ndel f['MO_TYPEINDICES']\n{script}\nf.close()\n");
            let out = Command::new("python3").arg("-c").arg(&full).arg(&path).output().ok()?;
            match out.status.code() {
                Some(0) => Some(true),
                Some(3) => None,
                _ => panic!("editing the file failed: {}", String::from_utf8_lossy(&out.stderr)),
            }
        };
        if edit("f['MO_TYPEINDICES'] = numpy.array([b'f', b'2', b'I', b'2', b'd'], dtype='S1')").is_none() {
            std::fs::remove_file(&path).ok();
            return; // no python3/h5py
        }
        assert_eq!(crate::read_orbital_set(&path, &ctx).unwrap().type_indices, vec!['F', '2', 'I', '2', 'D']);
        edit("f.create_dataset('MO_TYPEINDICES', data=['I', '2', 'I', '2', 'S'], dtype=h5py.string_dtype())");
        let error = crate::read_orbital_set(&path, &ctx).err().expect("variable-length strings are refused");
        assert!(error.contains("variable-length"), "{error}");
        edit("f['MO_TYPEINDICES'] = numpy.array([b'I', b'X', b'I', b'2', b'S'], dtype='S1')");
        let error = crate::read_orbital_set(&path, &ctx).err().expect("an unknown letter is refused");
        assert!(error.contains("orbital 2") && error.contains("'X'"), "{error}");
        std::fs::remove_file(&path).ok();
    }

    /// The SI file in pegamoid's RASSI layout: pair `I <= J` at `[I, J]` as the column-major AO matrix of `C_A gamma^JI
    /// C_A^T` (Molcas's orientation, `gamma^JI` the transpose of the stored `gamma^IJ`), the doubly occupied orbitals'
    /// `2 C_D C_D^T` on the diagonal pairs only, `J < I` zero, checked element by element against plain loops, with
    /// non-symmetric densities so a transpose would show.
    #[test]
    fn the_si_file_holds_every_pair_upper_triangle_in_ao() {
        use aedelsten::arrays::array3d::Array3DTraitMut;
        let _serial = crate::ffi::serialize_hdf5_tests();
        let ctx = context("si", WATER_WITH_GHOSTS);
        let n = ctx.get_n_cont();
        let (n_doubly, n_active, n_states) = (2, 3, 3);
        let type_indices: Vec<char> = (0..n).map(|k| if k < n_doubly { 'I' } else if k < n_doubly + n_active { '2' } else { 'S' }).collect();
        let c = matrix(n, n, |mu, k| ((mu * 7 + k * 3) % 11) as f64 / 10.0 - 0.4);
        let overlap = matrix(n, n, |mu, nu| 1.0 / (1.0 + (mu as f64 - nu as f64).abs()));
        let mut densities = Array3D::<f64>::new(n_active, n_active, n_states * (n_states + 1) / 2);
        for (p, mut slab) in densities.iter_mut().enumerate() {
            for u in 0..n_active {
                for t in 0..n_active {
                    slab[(t, u)] = (p * 9 + t * 3 + u) as f64 * 0.1 - 0.5 * (t * u) as f64;
                }
            }
        }
        let energies = [-1.0, -0.5, -0.25];
        let path = temp("si");
        let mut spin = Array3D::<f64>::new(n_active, n_active, n_states * (n_states + 1) / 2);
        for (p, mut slab) in spin.iter_mut().enumerate() {
            for u in 0..n_active {
                for t in 0..n_active {
                    slab[(t, u)] = (p * 5 + t * 2 + 3 * u) as f64 * 0.07 - 0.3;
                }
            }
        }
        let data = SiFile { orbitals: &c, type_indices: &type_indices, energies: &energies, multiplicity: 3, densities: &densities, spin_densities: Some(&spin), irreps: &[] };
        write_si(&path, &ctx, &overlap, std::slice::from_ref(&data)).unwrap();

        let file = H5File::open(&path).unwrap();
        assert_eq!(file.read_attr_i64("NSTATE").unwrap(), vec![3]);
        assert_eq!(file.read_attr_i64("STATE_SPINMULT").unwrap(), vec![3, 3, 3]);
        assert_eq!(file.read_attr_i64("STATE_IRREPS").unwrap(), vec![1, 1, 1]);
        assert!(!file.has_attr("ENERGY"));
        assert_eq!(file.read_dataset_f64("SFS_ENERGIES").unwrap().1, energies.to_vec());
        assert_eq!(file.read_dataset_f64("AO_OVERLAP_MATRIX").unwrap().1, overlap.get_data().to_vec(), "no Cartesian shells: unchanged");
        for (name, active, with_doubly) in [("SFS_TRANSITION_DENSITIES", &densities, true), ("SFS_TRANSITION_SPIN_DENSITIES", &spin, false)] {
            let (dims, tdm) = file.read_dataset_f64(name).unwrap();
            assert_eq!(dims, vec![3, 3, (n * n) as u64]);
            for i in 0..n_states {
                for j in 0..n_states {
                    let block = &tdm[(i * n_states + j) * n * n..][..n * n];
                    if j < i {
                        assert!(block.iter().all(|&x| x == 0.0), "{name} [{i}, {j}] is not stored");
                        continue;
                    }
                    let gamma = active.view_sub_matrix(j * (j + 1) / 2 + i);
                    for nu in 0..n {
                        for mu in 0..n {
                            let mut expected = 0.0;
                            for t in 0..n_active {
                                for u in 0..n_active {
                                    expected += c[(mu, n_doubly + t)] * gamma[(u, t)] * c[(nu, n_doubly + u)];
                                }
                            }
                            if with_doubly && i == j {
                                expected += (0..n_doubly).map(|k| 2.0 * c[(mu, k)] * c[(nu, k)]).sum::<f64>();
                            }
                            let got = block[mu + nu * n];
                            assert!((got - expected).abs() < 1e-12, "{name} [{i}, {j}] ({mu}, {nu}): {got} vs {expected}");
                        }
                    }
                }
            }
        }
        drop(file);
        if let Some(r) = h5py("assert f.attrs['MOLCAS_MODULE'] == b'RASSI'", &path) {
            r.unwrap();
        }
        std::fs::remove_file(&path).ok();
    }
}
