// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The stages: each a function of the system, its parameters and its input, returning
// its result, so that a stage runs alone (a subcommand) or after another in the same process with the same numbers.
// The one link between stages is a result type. What a stage must check before any integral work (a file against the
// basis) is a separate `prepare_*` on the `SystemSetup`.
//
// The correlated stages start from orbitals with type indices (`Start`), from one of three sources, all through the
// one conversion the final orbital file is written with (`hdf5::orbital_set`): an orbital file, an SCF result in
// memory, or a guess Fock matrix diagonalized.

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMathMut, MatrixTrait, MatrixTraitMut};
use aedelsten::AedelstenContext;
use hdf5::{FinalOrbitals, OrbitalSet, RestartData};
use mcscf::{CasciParameters, CasciResult, StartingOrbitals};
use orbitals::{GuessFock, SpinOrbitals, StartFrom};
use scf::{call_scf, SCFParameters, SCFResult, StartGuess};

use crate::cli::ScfStart;
use crate::phases;
use crate::system::{System, SystemSetup};

/// The SCF's start, checked before any integral work: a restart read and validated (with the context of its basis
/// when that is not this calculation's), or the guess Fock matrix to build.
pub(crate) struct ScfInput {
    restart: Option<RestartData>,
    restart_basis: Option<AedelstenContext>,
    guess: GuessFock,
    /// Fock builds between checkpoints (0: none).
    checkpoint: usize,
    /// No `start` given: in a job after another stage, its orbitals (`continue_from`).
    from_previous: bool,
    /// For the "Calculation" block.
    pub(crate) description: String,
}

impl ScfInput {
    /// In a job, an SCF without `start` after another stage starts from that stage's orbitals, as from its final
    /// file: an unrestricted SCF's alpha and beta orbitals (an UMP2's natural orbitals per spin) for an unrestricted
    /// SCF, else the set the file holds (a restricted SCF's orbitals, the natural orbitals of an unrestricted one, of a
    /// CASSCF or of an MP2), occupied as a restart file's (`hdf5::initial_orbitals`). Only orbitals pass: each SCF
    /// builds its Fock matrices with its own functional and range separation.
    pub(crate) fn continue_from(&mut self, previous: &Start, unrestricted: bool) {
        if !self.from_previous {
            return;
        }
        let block = |orbitals: &Matrix<f64>, occupations: &[f64]| hdf5::RestartBlockData { orbitals: orbitals.clone(), occupations: occupations.to_vec() };
        let (blocks, description) = match (&previous.spins, unrestricted) {
            (Some(spins), true) => {
                let energy = previous.set.energy.map(|e| format!(" (energy {e:.10})")).unwrap_or_default();
                (spins.iter().map(|s| block(&s.orbitals, &s.occupations)).collect(), format!("the previous stage's alpha and beta orbitals{energy}"))
            }
            _ => (vec![block(&previous.set.orbitals, &previous.set.occupations)], previous.description.clone()),
        };
        self.restart = Some(RestartData { blocks, energy: previous.set.energy, reordered: false });
        self.restart_basis = None;
        self.description = description;
    }

    /// The start of an SCF at another geometry of the same input: `previous`'s orbitals (an unrestricted one's alpha
    /// and beta) projected from the basis of `old`, the context they were computed in, onto the new one's (the overlap
    /// between the two bases, as for a start file in another basis). No checkpoints.
    pub(crate) fn at_new_geometry(previous: &SCFResult, old: AedelstenContext) -> Result<ScfInput, String> {
        let start = Start::from_scf(previous)?;
        let mut input = ScfInput { restart: None, restart_basis: None, guess: GuessFock::default(), checkpoint: 0, from_previous: true, description: String::new() };
        input.continue_from(&start, previous.beta.is_some());
        input.restart_basis = Some(old);
        input.description = "the previous geometry's orbitals, projected".to_string();
        Ok(input)
    }
}

/// Checks the SCF's start flags and reads a start file (`start <file>`, `start-system`), so a wrong file or basis
/// fails before the integrals. The orbitals become a guess later, inside call_scf, where the orthonormalizer exists.
pub(crate) fn prepare_scf(setup: &SystemSetup, start: &ScfStart) -> Result<ScfInput, String> {
    let (file, guess) = match &start.start {
        Some(StartFrom::File(path)) => (Some(path), GuessFock::default()),
        Some(StartFrom::Guess(guess)) => (None, *guess),
        None => (None, GuessFock::default()),
    };
    // `restart_basis` is the context describing the basis the start file was written in, when that is
    // not this calculation's own (start-system). It only has to exist -- input resident -- so it is
    // never given shell pairs or a scratch buffer; it is used to check and read the file (the Cartesian
    // normalization to undo is its basis's) and, later, for the overlap with the current basis.
    let (restart, restart_basis, description) = match (file, &start.start_input) {
        (None, None) => (None, None, describe_guess(guess, setup.args.sap_fit())),
        (None, Some(_)) => return Err("start-system names the system of a start file, and start names none".to_string()),
        (Some(path), input) => {
            // The restart basis is built in this run's contraction type: a file written by a run with another
            // --contraction is read in the wrong one (the file does not record which), and the fingerprint (element,
            // shell, l, m per AO) may not tell a general from a segmented representation of the same basis apart.
            let restart_basis = match input {
                Some(input) => Some(
                    report::timed(phases::CONTEXT, || AedelstenContext::new(input, setup.args.contraction, &runtime::communicator::world())).map_err(|e| format!("start-system {input}: {e}"))?,
                ),
                None => None,
            };
            let data = hdf5::read_restart(std::path::Path::new(path), restart_basis.as_ref().unwrap_or(&setup.ctx))?;
            let from_basis = input.as_ref().map(|i| format!(", in the basis of {i}")).unwrap_or_default();
            let sorted = if data.reordered { ", sorted by their edited type indices" } else { "" };
            let description = match data.energy {
                Some(energy) => format!("{path} (energy {energy:.10}{sorted}){from_basis}"),
                None if data.reordered => format!("{path} (sorted by their edited type indices){from_basis}"),
                None => format!("{path}{from_basis}"),
            };
            (Some(data), restart_basis, description)
        }
    };
    Ok(ScfInput { restart, restart_basis, guess, checkpoint: start.checkpoint, from_previous: start.start.is_none(), description })
}

/// What the SCF stage hands on: its result, and a failure to write the orbital file, which the driver returns only
/// after the collective timing gather (the root must not leave the other ranks waiting in it).
pub(crate) struct ScfOutcome {
    pub(crate) result: SCFResult,
    pub(crate) file_failure: Option<String>,
}

/// The files of an SCF stage, on the root: its final orbital file and its restart file.
pub(crate) struct ScfFiles {
    pub(crate) final_path: std::path::PathBuf,
    pub(crate) restart: runtime::restart::RestartFile,
}

/// The SCF stage: the solve, the population analysis, and the final orbital file (next to the input, by the root,
/// when `files` are given; the restart file checkpointed meanwhile, removed when the SCF converged and its final file
/// is written, kept otherwise).
pub(crate) fn scf(system: &mut System, params: SCFParameters, input: ScfInput, files: Option<ScfFiles>) -> Result<ScfOutcome, String> {
    system.ensure_scratch("SCF", &crate::integral_scratch::operations::scf(params.unrestricted()))?;
    let ScfInput { restart, restart_basis, guess, checkpoint: interval, from_previous, description } = input;
    if from_previous && restart.is_some() {
        report::kv("Start", &description);
    }
    let start_guess = match restart {
        Some(data) => {
            // Same basis: the current overlap serves (None). Otherwise the overlap between the two
            // bases, which needs the scratch this context still has.
            let overlap_with_restart_basis = match &restart_basis {
                None => None,
                Some(old) => Some(report::timed(phases::RESTART_OVERLAP, || overlap_with_restart_basis(&system.ctx, old))?),
            };
            StartGuess::Restart { data, overlap_with_restart_basis }
        }
        None => StartGuess::Fock(guess_fock(system, guess)?),
    };
    drop(restart_basis);

    // The shell pairs and the scratch stay for the solve: a direct solve walks the shell quartets in every Fock build,
    // polarizable embedding evaluates its induction integrals in every build, the point group's Fock averaging takes
    // its scratch from the context's buffer, and the population analysis after the solve needs both. A stored-ERI solve
    // uses neither, but its tensor dwarfs them, and keeping them keeps the stage within its memory plan, which counts
    // them as held.

    let checkpoint = match files.as_ref().filter(|_| interval > 0) {
        Some(f) => Some(hdf5::Checkpointer::new(f.restart.path().to_path_buf(), interval, hdf5::basis_fingerprint(&system.ctx)?)),
        None => None,
    };
    report::section("SCF setup");
    let result = report::timed(phases::SCF, || call_scf(&system.ctx, &system.integrals, params, start_guess, checkpoint, &system.budget))?;
    report::section("Result");
    report::kv("Final energy", format!("{:.10} Eh", result.energy));
    report::kv("Converged", if result.converged { "yes" } else { "NO" });
    if let Some((s2, exact)) = properties::unrestricted_spin_square(&result, &system.integrals.overlap) {
        report::kv("<S^2>", format!("{s2:.6} (exact {exact:.6}, contamination {:.6})", s2 - exact));
    }
    if let Some(group) = orbitals::PointGroup::of(&system.ctx) {
        for (set, what) in [(Some(&result.alpha), if result.beta.is_some() { "Occupied alpha" } else { "Occupied" }), (result.beta.as_ref(), "Occupied beta")] {
            if let Some(labels) = set.and_then(|set| set.labels.as_ref().map(|labels| (labels, &set.occupations))) {
                let occupied: Vec<aedelsten::OrbitalLabel> =
                    labels.0.iter().zip(labels.1.iter()).filter(|&(_, &o)| o > 0.5).map(|(&id, _)| orbitals::PointGroup::label_of(id)).collect();
                report::kv(&format!("{what} per irrep"), group.count(&occupied));
            }
        }
    }
    if let Some(symmetry) = &result.symmetry {
        report::kv("Fock symmetrization", format!("largest change {} (averaged in every build)", report::short_e(symmetry.largest_change)));
        report::kv("Density asymmetry", format!("{} of the largest element", report::short_e(symmetry.density_asymmetry)));
    }

    // Not fatal: the orbital file below is still worth writing if the analysis fails.
    if system.properties != properties::Analyses::None {
        let density = properties::AoDensity::from_scf(&result);
        let position = moments_position(system)?;
        if let Err(e) = properties::population_analysis(&system.ctx, &system.integrals.overlap, &density, "SCF", system.properties, position.as_ref()) {
            report::warn(format!("population analysis failed: {e}"));
        }
    }

    // The final orbital file goes next to where the calculation was started, converged or not (a non-converged set
    // is still worth looking at). Every rank holds the same result, so only the root writes.
    let mut file_failure = None;
    if let Some(ScfFiles { final_path: path, restart }) = files {
        match report::timed(phases::FINAL_FILE, || hdf5::write_final(&path, &system.ctx, result.energy, &final_orbitals(&result))) {
            Ok(_) => {
                report::kv("Orbital file", path.display());
                if result.converged {
                    restart.finish();
                }
                // Not converged: the restart file stays, to continue from (`start`).
            }
            Err(e) => file_failure = Some(format!("could not write the orbital file {}: {e}", path.display())),
        }
    }
    Ok(ScfOutcome { result, file_failure })
}

/// Writes an SCF result's final orbital file (the root only; `path` next to where the calculation was started).
pub(crate) fn write_scf_file(system: &System, result: &SCFResult, path: &std::path::Path) -> Result<(), String> {
    if !runtime::communicator::is_root() {
        return Ok(());
    }
    report::timed(phases::FINAL_FILE, || hdf5::write_final(path, &system.ctx, result.energy, &final_orbitals(result))).map(|_| ()).map_err(|e| format!("could not write the orbital file {}: {e}", path.display()))
}

/// The orbital sets of an SCF result as the final file holds them.
fn final_orbitals(result: &SCFResult) -> FinalOrbitals<'_> {
    FinalOrbitals {
        alpha: &result.alpha,
        beta: result.beta.as_ref(),
        natural: result.natural.as_ref(),
    }
}

/// The guess Fock matrix: the model Fockian (needs the scratch), the core Hamiltonian, or the core Hamiltonian plus
/// the SAP screening (needs the scratch). The screening models the atoms' electrons, a two-electron potential, so it is
/// added to h1 as it is, after any X2C transformation, as the SCF adds J and K; h1 holds every embedding term already.
fn guess_fock(system: &System, guess: GuessFock) -> Result<Matrix<f64>, String> {
    match guess {
        GuessFock::Core => Ok(system.integrals.h1.clone()),
        GuessFock::Sap => {
            let n = system.ctx.get_n_cont();
            let mut fock = Matrix::<f64>::new(n, n);
            report::timed(phases::SAP_SCREENING, || {
                let operator = system.ctx.get_sap_screening_operator(system.sap_fit)?;
                system.ctx.compute_one_electron_integrals(fock.get_data_mut(), operator, false)
            })
            .map_err(|e| format!("could not build the SAP guess: {e}"))?;
            fock.add_in_place(&system.integrals.h1);
            Ok(fock)
        }
        GuessFock::Model => {
            let n = system.ctx.get_n_cont();
            let mut fock = Matrix::<f64>::new(n, n);
            report::timed(phases::MODEL_FOCKIAN, || system.ctx.compute_model_fockian(fock.get_data_mut()))
                .map_err(|e| format!("could not build the model Fock guess: {e}"))?;
            // Projected from a reference basis, so symmetric only up to how that was done: averaged over the point
            // group, so the guess orbitals (SCF or Start::from_guess) start from a symmetric matrix. h1 is clean
            // already.
            if let Some(group) = orbitals::PointGroup::of(&system.ctx) {
                group.average(&mut fock)?;
            }
            Ok(fock)
        }
    }
}

/// A guess as the output names it, the SAP guess with its fits.
fn describe_guess(guess: GuessFock, sap_fit: aedelsten::SapFit) -> String {
    match (guess, sap_fit) {
        (GuessFock::Sap, aedelsten::SapFit::Grasp) => format!("{}, four-component atoms (GRASP fits)", guess.describe()),
        (GuessFock::Sap, aedelsten::SapFit::HelFem) => format!("{}, nonrelativistic atoms (HelFEM fits)", guess.describe()),
        _ => guess.describe().to_string(),
    }
}

/// How many orbitals on each side of the Fermi level the guess stage lists.
const GUESS_ORBITALS_SHOWN: usize = 8;

/// The guess stage (`facett guess`): the guess Fock matrix diagonalized and occupied aufbau, `n_open` singly
/// occupied orbitals above the doubly occupied ones of `n_electrons`, labelled by irrep with a point group, and written
/// to `path` (by the root) to inspect and edit in pegamoid. An SCF or a correlated stage starts from the file
/// (`--start`; the SCF sorts the orbitals by their edited type indices). The report lists the
/// orbitals around the Fermi level, numbered as in the file, and warns when the occupied ones cut through a degenerate
/// set. Collective under MPI (every rank computes the same).
pub(crate) fn guess(system: &System, guess: GuessFock, n_electrons: usize, n_open: usize, path: &std::path::Path) -> Result<(), String> {
    let fock = guess_fock(system, guess)?;
    let x = orbitals::form_orthonormal_basis(&system.integrals.overlap, orbitals::LINEAR_DEPENDENCY_THRESHOLD)?;
    let mut set = separated_guess_orbitals(system, &fock, &x, n_electrons)?;
    let n_doubly = (n_electrons - n_open) / 2;
    let n_occupied = n_doubly + n_open;
    if n_occupied > set.occupations.len() {
        return Err(format!("{n_doubly} doubly and {n_open} singly occupied orbitals do not fit in {}", set.occupations.len()));
    }
    for (j, occupation) in set.occupations.iter_mut().enumerate() {
        *occupation = if j < n_doubly { 2.0 } else if j < n_occupied { 1.0 } else { 0.0 };
    }
    // As the SCF's final orbitals: a diagonalization can mix degenerate orbitals across irreps, so the set is made
    // symmetry-adapted and labelled; kept unlabelled, with a warning, when it cannot be (a degenerate pair of a more
    // symmetric molecule mixed across a subgroup's irreps).
    let group = orbitals::PointGroup::of(&system.ctx);
    let labels = match group.map(|group| group.adapt(&mut set.orbitals, &system.integrals.overlap, 0, &[&set.energies])) {
        Some(Ok(labels)) => Some(labels),
        Some(Err(e)) => {
            report::warn(format!("the guess orbitals are not labelled: {e}"));
            None
        }
        None => None,
    };
    set.labels = labels.as_ref().map(|labels| labels.iter().map(|&label| orbitals::PointGroup::label_id(label)).collect());

    report::section("Guess orbitals");
    report::kv("Guess", Start::guess_description(guess, system.sap_fit));
    report::kv("Occupied", if n_open > 0 { format!("{n_doubly} doubly, {n_open} singly") } else { format!("{n_doubly} doubly") });
    if let (Some(group), Some(labels)) = (group, &labels) {
        let (doubly, singly) = (&labels[..n_doubly], &labels[n_doubly..n_occupied]);
        report::kv("Doubly occupied per irrep", group.count(doubly));
        if n_open > 0 {
            report::kv("Singly occupied per irrep", group.count(singly));
        }
        let cut: Vec<String> = [("doubly occupied", doubly), ("singly occupied", singly)]
            .iter()
            .flat_map(|&(what, labels)| group.incomplete_sets(labels).into_iter().map(move |set| format!("{what}: {set}")))
            .collect();
        if !cut.is_empty() {
            report::warn(format!(
                "the guess occupations cut through degenerate sets of {} ({}): the density is not totally symmetric, and \
                 an SCF in this group from it fails. Change the type indices in the orbital file and start from it, or \
                 run in an Abelian subgroup",
                group.name(),
                cut.join("; ")
            ));
        }
    }
    report::say!("");
    report::say!("  {:>5}  {:>16}  {:>5}  {}", "Orb", "Energy (Eh)", "Occ", if labels.is_some() { "Irrep" } else { "" });
    for j in n_occupied.saturating_sub(GUESS_ORBITALS_SHOWN)..(n_occupied + GUESS_ORBITALS_SHOWN).min(set.energies.len()) {
        let irrep = match (group, &labels) {
            (Some(group), Some(labels)) => group.describe(labels[j]),
            _ => String::new(),
        };
        report::say!("  {:>5}  {:>16.8}  {:>5.1}  {irrep}", j + 1, set.energies[j], set.occupations[j]);
        if j + 1 == n_occupied {
            report::say!("  {:->5}  {:->16}  {:->5}", "", "", "");
        }
    }

    if runtime::communicator::is_root() {
        report::timed(phases::FINAL_FILE, || hdf5::write_guess(path, &system.ctx, &set)).map_err(|e| format!("could not write the orbital file {}: {e}", path.display()))?;
        report::say!("");
        report::kv("Orbital file", path.display());
        report::say!("  To occupy other orbitals, swap their type indices (I and S) in pegamoid, save, and run the SCF");
        report::say!("  with --start on the saved file: it sorts the orbitals by type index before it starts.");
    }
    Ok(())
}

/// The orbitals of the model Fockian with their eigenvalues, the reference library's orbital energies where it spans
/// them; occupations as `orbitals::guess_orbitals` sets them, for the caller to replace.
pub(crate) fn model_orbitals(system: &System, n_electrons: usize) -> Result<SpinOrbitals, String> {
    let fock = guess_fock(system, GuessFock::Model)?;
    let x = orbitals::form_orthonormal_basis(&system.integrals.overlap, orbitals::LINEAR_DEPENDENCY_THRESHOLD)?;
    separated_guess_orbitals(system, &fock, &x, n_electrons)
}

/// The guess Fock matrix diagonalized (`orbitals::guess_orbitals`), each set of equal eigenvalues then made the
/// eigenvectors of h1 within it (`pseudo_canonical_within_degenerate`). The model Fockian is zero on what its reference
/// basis does not span, and a diagonalization mixes that null space, and any other set of equal eigenvalues, across
/// irreps; h1 is totally symmetric and splits them, so a point group can label the orbitals (Cu+ in MgO, Oh: 34
/// orbitals of eigenvalue 0). Only orbitals of the same eigenvalue are rotated: the guess is the same.
fn separated_guess_orbitals(system: &System, fock: &Matrix<f64>, x: &Matrix<f64>, n_electrons: usize) -> Result<SpinOrbitals, String> {
    let mut set = orbitals::guess_orbitals(fock, x, n_electrons)?;
    orbitals::pseudo_canonical_within_degenerate(&set.energies, &mut set.orbitals, &system.integrals.h1);
    Ok(set)
}

/// The starting orbitals of a correlated stage, with a description for the report.
pub(crate) struct Start {
    pub(crate) set: OrbitalSet,
    pub(crate) description: String,
    /// CI vectors stored with the orbitals (a CASSCF's file), for the next CASSCF's first solve.
    pub(crate) ci: Option<mcscf::CiVectorsOnFile>,
    /// An unrestricted SCF's alpha and beta orbitals (`set` its natural orbitals), for UMP2.
    pub(crate) spins: Option<[SpinSet; 2]>,
    /// The converged environment of the SCF or CASSCF of this run the orbitals come from (polarizable sites: its
    /// induced dipoles' operator and energy), for a stage that keeps it fixed; `None` from a file or without one.
    pub(crate) environment: Option<integrals::FrozenEnvironment>,
}

/// One spin's orbitals of an unrestricted SCF: AO x MO, an occupation (1 or 0) per orbital.
pub(crate) struct SpinSet {
    pub(crate) orbitals: Matrix<f64>,
    pub(crate) occupations: Vec<f64>,
}

impl Start {
    /// From an orbital file (`.scf.h5`), checked against the basis; before any integral work.
    pub(crate) fn from_file(path: &str, ctx: &AedelstenContext) -> Result<Start, String> {
        // The file's labels come along (supersymmetry for a run without a point group); with a group, the stage
        // relabels and adapts the orbitals itself, so orbitals from another program or a pegamoid edit need not be
        // pure.
        let set = hdf5::read_orbital_set(std::path::Path::new(path), ctx)?;
        let description = format!("{path}{}", Start::provenance(&set));
        let ci = hdf5::read_ci(std::path::Path::new(path))?.map(|block| {
            // The file's active orbitals (type index 2, in its order): a fingerprint other than the one stored with
            // the CI means the orbitals changed since (a pegamoid edit); the CI is then only a rougher guess.
            let active: Vec<usize> = (0..set.type_indices.len()).filter(|&j| set.type_indices[j] == '2').collect();
            let columns = mcscf::spaces::OrbitalSpaces::columns(&set.orbitals, &active);
            if hdf5::orbital_fingerprint(columns.get_data()) != block.fingerprint {
                report::warn(format!("{path}: the stored CI was written for other active orbitals; it is only a starting guess"));
            }
            mcscf::CiVectorsOnFile {
                csfs: block.csfs,
                two_s: block.two_s,
                two_ms: block.two_ms,
                n_electrons: block.n_electrons,
                n_orbitals: block.n_orbitals,
                roots: block.roots,
                dimension: block.dimension,
                keys: block.keys,
                coefficients: block.coefficients,
            }
        });
        // An unrestricted file's alpha and beta sets, as the SCF wrote them.
        let spins = if set.natural {
            let restart = hdf5::read_restart(std::path::Path::new(path), ctx)?;
            let mut blocks = restart.blocks.into_iter().map(|block| SpinSet { orbitals: block.orbitals, occupations: block.occupations });
            match (blocks.next(), blocks.next()) {
                (Some(alpha), Some(beta)) => Some([alpha, beta]),
                _ => None,
            }
        } else {
            None
        };
        Ok(Start { set, description, ci, spins, environment: None })
    }

    /// `self`, read in the basis of `old` (`from_file` with that context), projected onto the system's basis space by
    /// space (`orbitals::project_orbital_spaces`): frozen and inactive, active, secondary, each by the file's type
    /// indices, then a complement (secondary, unoccupied: the eigenvectors of h1 within it, which keeps them
    /// symmetry-adapted, with their eigenvalues as energies) to this basis's dimension. Occupations, energies
    /// and type indices go with their orbitals; symmetry labels are dropped (the complement has none; a run with a
    /// point group labels the orbitals itself); the CI stays, as a guess for the projected active orbitals. Collective
    /// (the overlap between the bases); every rank computes the same.
    pub(crate) fn projected(self, old: &AedelstenContext, old_input: &str, system: &System) -> Result<Start, String> {
        let set = &self.set;
        let of_type = |types: &[char]| -> Vec<usize> { (0..set.type_indices.len()).filter(|&j| types.contains(&set.type_indices[j])).collect() };
        if set.type_indices.contains(&'D') {
            return Err("the orbital file has deleted orbitals (D): those cannot be projected onto another basis".to_string());
        }
        let (doubly, active, secondary) = (of_type(&['F', 'I']), of_type(&['2']), of_type(&['S']));
        let s_ba = report::timed(phases::RESTART_OVERLAP, || overlap_with_restart_basis(&system.ctx, old))?;
        let x = orbitals::form_orthonormal_basis(&system.integrals.overlap, orbitals::LINEAR_DEPENDENCY_THRESHOLD)?;
        // The complement as eigenvectors of h1 within it: symmetry-adapted (h1 is totally symmetric), with energies.
        let projected = orbitals::project_orbital_spaces(&x, &s_ba, &set.orbitals, &[&doubly, &active, &secondary], &system.integrals.h1)?;
        let kept = projected.origin.iter().filter(|o| o.is_some()).count();
        let pick = |values: &[f64], complement: &[f64]| -> Vec<f64> {
            projected.origin.iter().enumerate().map(|(k, o)| o.map_or_else(|| complement[k - kept], |j| values[j])).collect()
        };
        let n_complement = projected.origin.iter().filter(|o| o.is_none()).count();
        if projected.last_space_replaced {
            report::warn(format!("{}: its secondary orbitals do not fit this basis; replaced by an orthonormal complement", self.description));
        }
        let projected_set = OrbitalSet {
            occupations: pick(&set.occupations, &vec![0.0; projected.complement_energies.len()]),
            energies: pick(&set.energies, &projected.complement_energies),
            type_indices: projected.origin.iter().map(|o| o.map_or('S', |j| set.type_indices[j])).collect(),
            orbitals: projected.orbitals,
            natural: set.natural,
            energy: set.energy,
            symmetry_labels: None,
        };
        let description = format!(
            "{}, projected from the basis of {old_input} ({} -> {} functions, {n_complement} orbitals completing the space)",
            self.description,
            old.get_n_cont(),
            system.ctx.get_n_cont()
        );
        Ok(Start { set: projected_set, description, ci: self.ci, spins: None, environment: None })
    }

    /// From an SCF result of this process: the set its final file holds, without the file.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn from_scf(result: &SCFResult) -> Result<Start, String> {
        let set = hdf5::orbital_set(&final_orbitals(result), Some(result.energy))?;
        let description = format!("the SCF of this run{}", Start::provenance(&set));
        let spin = |s: &SpinOrbitals| SpinSet { orbitals: s.orbitals.clone(), occupations: s.occupations.to_vec() };
        let spins = result.beta.as_ref().map(|beta| [spin(&result.alpha), spin(beta)]);
        Ok(Start { set, description, ci: None, spins, environment: result.environment.clone() })
    }

    /// From an MP2 stage of this process: the natural orbitals of its density, as its file holds them
    /// (`write_mp2_file`): aufbau type indices, the Fock diagonals as energies, the MP2 energy; after UMP2 also each
    /// spin's natural orbitals.
    pub(crate) fn from_mp2(output: &rspt2::mp2_stage::Mp2Output) -> Start {
        use rspt2::mp2_stage::Mp2Result;
        let natural = output.result.natural();
        let energy = output.reference_energy.map(|e| e + output.result.e2());
        let unrestricted = matches!(output.result, Mp2Result::Unrestricted { .. });
        let set = OrbitalSet {
            orbitals: natural.orbitals.clone(),
            occupations: natural.occupations.clone(),
            energies: natural.energies.clone(),
            type_indices: natural.type_indices.clone(),
            natural: unrestricted,
            energy,
            symmetry_labels: natural.labels.clone(),
        };
        let spins = match &output.result {
            Mp2Result::Unrestricted { spin_natural, .. } => Some(spin_natural.each_ref().map(|n| SpinSet { orbitals: n.orbitals.clone(), occupations: n.occupations.clone() })),
            Mp2Result::Restricted { .. } => None,
        };
        let method = if unrestricted { "UMP2" } else { "MP2" };
        Start { set, description: format!("the {method} natural orbitals of this run"), ci: None, spins, environment: None }
    }

    /// From a CASSCF of this process: its final orbitals with their type indices (so a following stage takes the same
    /// spaces unless it says otherwise), labels and CI, as its orbital file holds them.
    pub(crate) fn from_mcscf(result: &mcscf::McscfResult) -> Start {
        let set = OrbitalSet {
            orbitals: result.orbitals.clone(),
            occupations: result.occupations.clone(),
            energies: result.orbital_energies.clone(),
            type_indices: result.type_indices.clone(),
            natural: false,
            energy: Some(result.energy),
            symmetry_labels: result.symmetry_labels.clone(),
        };
        let description = format!("the CASSCF of this run (energy {:.10})", result.energy);
        Start { set, description, ci: result.ci.clone(), spins: None, environment: result.environment.clone() }
    }

    /// From a guess Fock matrix diagonalized in the orthonormal basis, aufbau occupations for `n_electrons`, type
    /// indices from those occupations (so `cas` picks the space around the Fermi level). After the integrals.
    pub(crate) fn from_guess(system: &System, guess: GuessFock, n_electrons: usize) -> Result<Start, String> {
        let fock = guess_fock(system, guess)?;
        let x = orbitals::form_orthonormal_basis(&system.integrals.overlap, orbitals::LINEAR_DEPENDENCY_THRESHOLD)?;
        let alpha = separated_guess_orbitals(system, &fock, &x, n_electrons)?;
        // With a point group, the stage that uses these (CASCI, CASSCF) adapts and labels them; the degenerate sets are
        // separated by h1 above, so a diagonalization has not mixed them across irreps.
        let set = hdf5::orbital_set(&FinalOrbitals { alpha: &alpha, beta: None, natural: None }, None)?;
        Ok(Start { set, description: Start::guess_description(guess, system.sap_fit), ci: None, spins: None, environment: None })
    }

    /// What `from_guess` will describe its orbitals as, for the "Calculation" block printed before they exist.
    pub(crate) fn guess_description(guess: GuessFock, sap_fit: aedelsten::SapFit) -> String {
        format!("{} (diagonalized, aufbau occupations)", describe_guess(guess, sap_fit))
    }

    fn provenance(set: &OrbitalSet) -> String {
        format!(
            "{}{}",
            if set.natural { ", natural orbitals of an unrestricted SCF" } else { "" },
            set.energy.map(|e| format!(" (SCF energy {e:.10})")).unwrap_or_default()
        )
    }

    /// The orbitals for a stage, with the file's symmetry labels only if `with_labels` (`casscf --labels file`).
    fn starting(&self, with_labels: bool) -> StartingOrbitals<'_> {
        StartingOrbitals {
            orbitals: &self.set.orbitals,
            occupations: &self.set.occupations,
            energies: &self.set.energies,
            type_indices: &self.set.type_indices,
            symmetry_labels: self.set.symmetry_labels.as_deref().filter(|_| with_labels),
            ci: self.ci.as_ref(),
            description: self.description.clone(),
        }
    }
}

/// The CASCI stage: the CI in `start`'s orbitals for `n_electrons` electrons, self-consistent with the polarizable
/// embedding when the system has polarizable sites. Collective under MPI.
pub(crate) fn casci(system: &System, params: &CasciParameters, start: &Start, n_electrons: usize) -> Result<CasciResult, String> {
    let mut backend = system.eri_backend()?;
    let mut induction = mcscf::Induction::of(&system.ctx);
    let term = induction.as_mut().map(|t| t as &mut dyn mcscf::DensityTerm);
    let symmetry = orbitals::PointGroup::of(&system.ctx);
    mcscf::run_casci(params, &start.starting(false), n_electrons, &system.integrals, &mut backend, &system.comm, term, symmetry, &system.budget)
}

/// The active orbitals of a CI stage: `cas`'s, else the starting orbitals'.
pub(crate) fn active_orbitals(params: &CasciParameters, start: &Start) -> usize {
    params.cas.map_or_else(|| start.set.type_indices.iter().filter(|&&t| t == '2').count(), |(_, orbitals)| orbitals)
}

/// The CASSCF stage: the MCSCF with the CI as its solver, from `start`'s orbitals for `n_electrons` electrons, in the
/// system's point group if it has one, with the polarizable embedding in its functional (state-averaged) when the
/// system has polarizable sites; the macro-iterations checkpointed into `restart` (on the root) every `checkpoint` of
/// them, and the states' population analyses. Collective under MPI.
pub(crate) fn casscf(system: &mut System, params: &mcscf::McscfParameters, start: &Start, n_electrons: usize, restart: Option<&runtime::restart::RestartFile>) -> Result<mcscf::McscfResult, String> {
    system.ensure_scratch("CASSCF", &crate::integral_scratch::operations::active_space(active_orbitals(&params.ci, start)))?;
    // The checkpoint's orbital set is made per write (an n x n copy on the root), as an SCF checkpoint's file; a failed
    // write is reported once and ends the checkpoints, never the run.
    let ctx = &system.ctx;
    let mut failed = false;
    let mut write = |checkpoint: &mcscf::OrbitalCheckpoint<'_>| {
        let Some(restart) = restart.filter(|_| !failed) else { return };
        let mut active = checkpoint.active_occupations.iter();
        let occupations: Box<[f64]> = checkpoint.type_indices.iter().map(|t| match t { 'F' | 'I' => 2.0, '2' => active.next().copied().unwrap_or(0.0), _ => 0.0 }).collect();
        let orbitals = SpinOrbitals {
            orbitals: checkpoint.orbitals.clone(),
            energies: vec![0.0; occupations.len()].into_boxed_slice(),
            occupations,
            labels: checkpoint.labels.map(Box::from),
        };
        if let Err(e) = hdf5::write_mcscf_checkpoint(restart.path(), ctx, checkpoint.energy, checkpoint.iteration, &orbitals, checkpoint.type_indices) {
            report::warn(format!("could not write the restart file {} ({e}); continuing without further checkpoints.", restart.path().display()));
            failed = true;
        }
    };
    let checkpoint = restart.is_some().then_some(&mut write as &mut dyn FnMut(&mcscf::OrbitalCheckpoint<'_>));
    let mut backend = system.eri_backend_stepped()?;
    let mut induction = mcscf::Induction::of(&system.ctx);
    let term = induction.as_mut().map(|t| t as &mut dyn mcscf::DensityTerm);
    let symmetry = orbitals::PointGroup::of(&system.ctx);
    // The file's labels only on request, and only without a group (with one, the run relabels by its own irreps): a
    // run in C1 is otherwise free to break the symmetry the file's orbitals were made in.
    let with_labels = params.file_labels && symmetry.is_none();
    if params.file_labels && start.set.symmetry_labels.is_none() {
        report::warn("--labels file: the orbital file has no symmetry labels; the orbitals are not restricted");
    }
    let result = mcscf::run_mcscf(params, &start.starting(with_labels), n_electrons, &system.integrals, &mut backend, &system.comm, term, symmetry, &system.budget, checkpoint)?;
    drop(backend);
    let densities = if system.properties == properties::Analyses::None { Vec::new() } else { state_densities(&result) };
    let position = if densities.is_empty() { None } else { moments_position(system)? };
    for (k, density) in densities.into_iter().enumerate() {
        if let Err(e) = properties::population_analysis(&system.ctx, &system.integrals.overlap, &density, &format!("State {}", k + 1), system.properties, position.as_ref()) {
            report::warn(format!("population analysis of state {} failed: {e}", k + 1));
        }
    }
    Ok(result)
}

/// Whether a CASSCF's result gets the automatic SI when no `si` stage takes it: several
/// states, and their CI vectors.
pub(crate) fn has_interacting_states(result: &mcscf::McscfResult) -> bool {
    result.states.len() > 1 && result.ci.is_some()
}

/// The SI stage: the states of one converged CASSCF in its final orbitals, by the one-run
/// route, with the dipole integrals about the origin. The same call is the automatic run after an SA-CASSCF (with the
/// default parameters) and a job's `si` stage. Collective under MPI.
///
/// With X2C the dipoles are picture-changed (`SiOperators`): the scalar part for the spin-free spectrum, the spin part
/// into the SO dipoles.
pub(crate) fn state_interaction(system: &mut System, params: &state_interaction::StateInteractionParameters, run: &CasscfStates) -> Result<state_interaction::StateInteractionResult, String> {
    if run.energies.len() < 2 {
        return Err("state interaction: the CASSCF has one state, nothing to interact with".to_string());
    }
    let operators = SiOperators::of(system)?;
    let angular_momentum = operators.angular_momentum();
    let induction = system.environment_response().then_some(InductionCouplings(&system.ctx));
    let environment = induction.as_ref().map(|c| c as &dyn state_interaction::environment::InductionCouplings);
    state_interaction::run_one(params, &run.one_run(), &operators.dipoles(), system.integrals.spin_orbit.as_ref(), angular_momentum, environment, operators.x2c, &system.comm, &system.budget)
}

impl System {
    /// Whether the state interaction takes the environment's response to the transitions: polarizable sites with the
    /// response set up (the runner does whenever a state interaction can follow).
    fn environment_response(&self) -> bool {
        self.ctx.has_polarization() && self.polarization_response
    }
}

/// The polarizable embedding's couplings between densities, for the SI's environment response.
struct InductionCouplings<'a>(&'a aedelsten::AedelstenContext);

impl state_interaction::environment::InductionCouplings for InductionCouplings<'_> {
    fn couplings(&self, densities: &[f64], n_mat: usize, couplings: &mut [f64]) -> Result<(), String> {
        self.0.compute_induction_couplings(densities, n_mat, couplings).map_err(|e| format!("the environment's couplings: {e}"))
    }

    /// The fields of all the densities at the sites, which the call holds (3 doubles a site and density).
    fn call_bytes(&self, n_mat: usize) -> usize {
        let sites = self.0.count_electric_field_sites(aedelsten::SiteSelection::Polarizable).unwrap_or(0);
        3 * sites * n_mat * size_of::<f64>()
    }
}

/// The state interaction of several CASSCF runs (`state_interaction::several_runs`): a job's
/// `si` stage after several `casscf` stages, or with runs from files. With polarizable sites the Hamiltonian between
/// runs of one spin is that of one environment (`environment_of_runs`): its dipoles' potential joins h1, and the scalar
/// energy gains those runs' own bookkeeping, `E(D) - tr(D V)` of their averaged density D (a CASSCF state's energy is
/// its CI energy in h1 + V plus that), so that between the runs and within each the energies are the same ones. Runs of
/// different spins may be in environments of their own. Collective under MPI.
pub(crate) fn state_interaction_runs(system: &mut System, params: &state_interaction::StateInteractionParameters, runs: &[CasscfStates]) -> Result<state_interaction::SeveralRunsResult, String> {
    let active = runs.iter().map(|run| run.type_indices.iter().filter(|&&t| t == '2').count()).max().unwrap_or(0);
    system.ensure_scratch("SI", &crate::integral_scratch::operations::state_interaction(active))?;
    let (polarized, bookkeeping) = match environment_of_runs(system, runs)? {
        Some((environment, first)) => (Some(environment.polarized_h1(&system.integrals.h1)), bookkeeping(environment, &first.orbitals, &first.occupations)),
        None => (None, 0.0),
    };
    let runs: Vec<_> = runs.iter().map(CasscfStates::one_run).collect();
    let operators = SiOperators::of(system)?;
    let angular_momentum = operators.angular_momentum();
    // The two-electron integrals between two runs' orbitals: from the stored tensor, or a direct walk.
    let mut dense;
    let mut direct;
    let pair_integrals: &mut dyn state_interaction::between::PairIntegrals = match system.integrals.dense_eris() {
        Ok(eri) => {
            dense = state_interaction::between::DenseIntegrals { eri };
            &mut dense
        }
        Err(_) => {
            direct = DirectPairIntegrals { ctx: &system.ctx, pairwise_threshold: system.integrals.pairwise_threshold };
            &mut direct
        }
    };
    let h1 = polarized.as_ref().unwrap_or(&system.integrals.h1);
    let same_spin = state_interaction::SameSpinIntegrals { h1, scalar_energy: system.integrals.scalar_energy + bookkeeping, integrals: pair_integrals };
    let induction = system.environment_response().then_some(InductionCouplings(&system.ctx));
    let environment = induction.as_ref().map(|c| c as &dyn state_interaction::environment::InductionCouplings);
    state_interaction::several_runs(params, &runs, &system.integrals.overlap, &operators.dipoles(), system.integrals.spin_orbit.as_ref(), angular_momentum, environment, Some(same_spin), operators.x2c, &system.comm, &system.budget)
}

/// With polarizable sites, the environment of the Hamiltonian between runs of one spin: the runs of a spin that has
/// several must carry the same converged dipoles (`CasscfStates::environment`, operators equal to
/// `ENVIRONMENT_AGREEMENT`), else an error naming why (a run from a file carries none; separate CASSCFs have dipoles of
/// their own densities), and every such spin the same one (the SI takes one h1). Runs of different spins need no
/// Hamiltonian between them (only the spin-orbit coupling), so each spin's states may be in an environment of their
/// own, which the report says. The environment and a run that carries it; `None` without polarizable sites or without a
/// spin of several runs. Collective under MPI (every rank decides alike).
fn environment_of_runs<'r>(system: &System, runs: &'r [CasscfStates]) -> Result<Option<(&'r integrals::FrozenEnvironment, &'r CasscfStates)>, String> {
    if !system.ctx.has_polarization() {
        return Ok(None);
    }
    let same = |a: &integrals::FrozenEnvironment, b: &integrals::FrozenEnvironment| a.operator.get_data().iter().zip(b.operator.get_data()).all(|(x, y)| (x - y).abs() <= ENVIRONMENT_AGREEMENT);
    let mut spins: Vec<usize> = runs.iter().map(|run| run.ci.two_s).collect();
    spins.sort_unstable();
    spins.dedup();
    let mut chosen: Option<(&integrals::FrozenEnvironment, &CasscfStates, usize)> = None;
    for &two_s in &spins {
        let members: Vec<(usize, &CasscfStates)> = runs.iter().enumerate().filter(|(_, run)| run.ci.two_s == two_s).collect();
        if members.len() < 2 {
            continue;
        }
        let mut first: Option<(usize, &integrals::FrozenEnvironment)> = None;
        for &(r, run) in &members {
            let environment = run.environment.as_ref().ok_or_else(|| {
                format!("state interaction with polarizable sites: run {} ({}) carries no converged dipoles (from a file); runs of one spin (2S+1 = {}) need the Hamiltonian between them, in one environment", r + 1, run.description, two_s + 1)
            })?;
            match first {
                None => first = Some((r, environment)),
                Some((f, first_environment)) if !same(first_environment, environment) => {
                    return Err(format!(
                        "state interaction with polarizable sites: runs {} and {} (2S+1 = {}) have other induced dipoles: states of one spin in different environments have no Hamiltonian between them; one state-averaged CASSCF of all of them shares one",
                        f + 1,
                        r + 1,
                        two_s + 1
                    ));
                }
                Some(_) => {}
            }
        }
        let (r, environment) = first.expect("a spin of several runs");
        match chosen {
            Some((other, _, other_spin)) if !same(other, environment) => {
                return Err(format!(
                    "state interaction with polarizable sites: the runs of 2S+1 = {} and of 2S+1 = {} each need the Hamiltonian between them, in two different environments; give the SI one of those spins' runs at a time",
                    other_spin + 1,
                    two_s + 1
                ));
            }
            Some(_) => {}
            None => chosen = Some((environment, &runs[r], two_s)),
        }
    }
    let shared = match runs.first().and_then(|run| run.environment.as_ref()) {
        Some(first) => runs.iter().all(|run| run.environment.as_ref().is_some_and(|e| same(first, e))),
        None => false,
    };
    if spins.len() > 1 && !shared {
        report::kv("Environment", "each spin's states in their own (their CASSCF's converged dipoles, or as their file's energies hold); between spins only the spin-orbit coupling");
    }
    Ok(chosen.map(|(environment, run, _)| (environment, run)))
}

/// What a polarizable CASSCF's state energies hold beyond their CI energies in h1 + V: `E(D) - tr(D V)` of its
/// averaged density D (`orbitals` weighted by their `occupations`), the same for every state.
fn bookkeeping(environment: &integrals::FrozenEnvironment, orbitals: &Matrix<f64>, occupations: &[f64]) -> f64 {
    let mut weighted = orbitals.clone();
    for (column, &occupation) in weighted.iter_mut().zip(occupations) {
        column.iter_mut().for_each(|c| *c *= occupation);
    }
    let density = weighted.matmul(&orbitals.view_transposed());
    let held: f64 = density.get_data().iter().zip(environment.operator.get_data()).map(|(d, v)| d * v).sum();
    environment.energy - held
}

/// Two runs' frozen environments count as one when their operators agree to this (Eh), elementwise.
const ENVIRONMENT_AGREEMENT: f64 = 1e-10;

/// The integrals between two runs' orbitals by one direct walk (`compute_fock_direct_mixed_active_space`): `G = J - 1/2
/// K` of the density, given transposed (aedelsten's `K_ac = sum_bd d_bd (ab|cd)` is the state interaction's K of the
/// transpose; J sees only the symmetric part), and the mixed active integrals from the walk's pair densities' Coulomb
/// matrices M (`n (n + 1)/2 n_act^2`), one index transformed into T (`n_act^3 n`) and T into `(tu|vw)`.
struct DirectPairIntegrals<'a> {
    ctx: &'a AedelstenContext,
    pairwise_threshold: Option<f64>,
}

impl state_interaction::between::PairIntegrals for DirectPairIntegrals<'_> {
    fn pair(&mut self, d: &Matrix<f64>, c_bra: &aedelsten::arrays::matrix::MatrixView<'_, f64>, c_ket: &aedelsten::arrays::matrix::MatrixView<'_, f64>) -> Result<(Matrix<f64>, Matrix<f64>), String> {
        use aedelsten::arrays::matrix::Factor;
        let (n, m) = (d.rows(), c_bra.cols());
        let d_t = d.transpose();
        let (mut j, mut k) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
        let mut coulomb = vec![0.0; n * (n + 1) / 2 * m * m];
        self.ctx
            .compute_fock_direct_mixed_active_space(d_t.get_data(), j.get_data_mut(), k.get_data_mut(), 1.0, -0.5, c_bra.get_data(), c_ket.get_data(), m, &mut coulomb, None, self.pairwise_threshold)
            .map_err(|e| e.to_string())?;
        j.add_in_place(&k);
        // T[u, vw, mu] = sum_nu c_ket[nu, u] M[vw, mu nu].
        let mut t = vec![0.0; m * m * m * n];
        self.ctx.transform_pair_coulomb_one_index(&coulomb, m * m, c_ket.get_data(), m, &mut t).map_err(|e| e.to_string())?;
        drop(coulomb);
        // (tu|vw) = sum_mu c_bra[mu, t] T[u, vw, mu]: X = T (as (u + m vw) x mu) c_bra, then rows (t + m u).
        let x = aedelsten::arrays::matrix::MatrixView::new(m * m * m, n, &t).matmul(c_bra);
        let mut active = Matrix::<f64>::new(m * m, m * m);
        for vw in 0..m * m {
            for u in 0..m {
                for tt in 0..m {
                    active[(tt + m * u, vw)] = x[(u + m * vw, tt)];
                }
            }
        }
        Ok((j, active))
    }

    /// `D^T`, `J`, `K`; M (`n (n + 1)/2 n_act^2`) and T (`n_act^3 n`) together; `X` and the result (`n_act^4` each).
    fn peak_bytes(&self, n: usize, n_act: usize) -> usize {
        (3 * n * n + n * (n + 1) / 2 * n_act * n_act + n_act.pow(3) * n + 2 * n_act.pow(4)) * size_of::<f64>()
    }
}

/// The property integrals a state interaction uses: the dipole (with X2C picture-changed, scalar and spin part: a
/// property pass over the primitive basis, which is why the system is borrowed mutably) and, with SOC, the orbital
/// angular momentum about the centre of mass for the g-tensor.
struct SiOperators {
    x2c: bool,
    electric: properties::OneElectronOperator,
    position_spin: Option<[[Matrix<f64>; 3]; 3]>,
    angular: Option<properties::OneElectronOperator>,
}

impl SiOperators {
    fn of(system: &mut System) -> Result<SiOperators, String> {
        let x2c = system.ctx.has_picture_change();
        let (mut electric, position_spin) = if x2c {
            let pc = report::timed(phases::PICTURE_CHANGED_PROPERTIES, || integrals::picture_changed_position(&mut system.ctx, system.screening.overlap)).map_err(|e| e.to_string())?;
            (properties::OneElectronOperator::electric_dipole_of(&pc.scalar), Some(pc.spin))
        } else {
            (properties::OneElectronOperator::electric_dipole(&system.ctx)?, None)
        };
        add_effective_external_field(system, &mut electric)?;
        let angular = match system.integrals.spin_orbit {
            Some(_) => Some(properties::OneElectronOperator::angular_momentum(&system.ctx, system.ctx.compute_centre_of_mass())?),
            None => None,
        };
        Ok(SiOperators { x2c, electric, position_spin, angular })
    }

    fn dipoles(&self) -> state_interaction::DipoleIntegrals<'_> {
        state_interaction::DipoleIntegrals { electric: &self.electric, spin: self.position_spin.as_ref() }
    }

    fn angular_momentum(&self) -> Option<&properties::OneElectronOperator> {
        self.angular.as_ref()
    }
}

/// A CASSCF's states: its orbitals with their type indices, its CI vectors and
/// root energies, as its orbital file holds them; from that file (a separate run, `--from`, an SI's `runs`) or from a
/// CASSCF stage of this job, through the same type. What a CASPT2 or NEVPT2 stage starts from, and the run an SI takes.
#[derive(Clone)]
pub(crate) struct CasscfStates {
    pub(crate) orbitals: Matrix<f64>,
    pub(crate) type_indices: Vec<char>,
    /// One per orbital (what the frozen and deleted counts go by).
    pub(crate) orbital_energies: Vec<f64>,
    /// One per root, in the CI vectors' order.
    pub(crate) energies: Vec<f64>,
    pub(crate) ci: mcscf::CiVectorsOnFile,
    /// The CASSCF's next root above those it solved, when it computed one (the SI's check for a level it cut).
    pub(crate) next_energy: Option<f64>,
    pub(crate) description: String,
    /// One per orbital, the averaged density's (2 on the doubly occupied, the natural occupations on the active
    /// orbitals): with polarizable sites and no carried environment, its density induces the dipoles again.
    pub(crate) occupations: Vec<f64>,
    /// The converged environment of the CASSCF of this run (`McscfResult::environment`), for a stage that keeps it
    /// fixed; `None` from a file or without one.
    pub(crate) environment: Option<integrals::FrozenEnvironment>,
    /// The roots of each state-specific environment (`McscfResult::environments`); `None` from a file or without one.
    pub(crate) environments: Option<Vec<std::ops::Range<usize>>>,
}

impl CasscfStates {
    /// From a CASSCF's `.casscf.h5` (or a CASPT2 or NEVPT2 stage's `.pt2.h5`, which holds it), checked against the
    /// basis; before any integral work.
    pub(crate) fn from_file(path: &str, ctx: &AedelstenContext) -> Result<CasscfStates, String> {
        let start = Start::from_file(path, ctx)?;
        let ci = start.ci.ok_or_else(|| format!("{path} has no CI vectors (an SCF's file, or one saved by another program): a CASSCF's is needed"))?;
        let energies = hdf5::read_root_energies(std::path::Path::new(path))?.ok_or_else(|| format!("{path} has no root energies"))?;
        if energies.len() != ci.roots {
            return Err(format!("{path}: {} root energies for {} CI vectors", energies.len(), ci.roots));
        }
        let set = start.set;
        Ok(CasscfStates {
            orbitals: set.orbitals,
            type_indices: set.type_indices,
            orbital_energies: set.energies,
            energies,
            ci,
            next_energy: None,
            description: format!("the CASSCF of {path}"),
            occupations: set.occupations,
            environment: None,
            environments: None,
        })
    }

    /// From a CASSCF of this job: what its file holds, without the file; `None` if it kept no CI vectors.
    pub(crate) fn from_mcscf(result: &mcscf::McscfResult) -> Option<CasscfStates> {
        Some(CasscfStates {
            orbitals: result.orbitals.clone(),
            type_indices: result.type_indices.clone(),
            orbital_energies: result.orbital_energies.clone(),
            energies: result.states.iter().map(|s| s.energy).collect(),
            ci: result.ci.clone()?,
            next_energy: result.next_root_energy,
            description: format!("the CASSCF of this run (energy {:.10})", result.energy),
            occupations: result.occupations.clone(),
            environment: result.environment.clone(),
            environments: result.environments.clone(),
        })
    }

    /// The run as the SI takes it.
    fn one_run(&self) -> state_interaction::OneRun<'_> {
        state_interaction::OneRun { orbitals: &self.orbitals, type_indices: &self.type_indices, energies: &self.energies, ci: &self.ci, next_energy: self.next_energy }
    }

    /// The electrons of the reference: the doubly occupied orbitals' and the active ones.
    pub(crate) fn electrons(&self) -> usize {
        2 * self.type_indices.iter().filter(|&&t| t == 'F' || t == 'I').count() + self.ci.n_electrons
    }
}

/// The CASPT2 stage: SS-CASPT2 of the chosen roots of `input` (`rspt2::stage::run`), with the system's h1, its ERI
/// backend for the Fock matrices and a direct walk for the integral classes (the half-transformed ERIs). With stored
/// ERIs the context has no direct ERI data: they are set for the stage, unscreened as the stored tensor is, and freed
/// after it. The integral scratch was sized for its half transform at setup (`System::ensure_scratch` checks it with
/// the stage's own orbitals and ranks); the stage plans its memory against the system's budget. With `root-groups` the
/// ranks are split into groups (`rspt2::groups`) and the context's walks run over this rank's group for the stage, over
/// every rank again after it. Collective under MPI.
pub(crate) fn caspt2(system: &mut System, params: &rspt2::stage::Caspt2Parameters, input: &CasscfStates) -> Result<rspt2::stage::Caspt2Output, String> {
    let polarized = polarized_h1(system, input.environment.as_ref(), &input.orbitals, &input.occupations)?;
    release_polarization(system);
    let roots = params.roots.as_ref().map_or(input.ci.roots, Vec::len);
    let groups = rspt2::groups::RootGroups::split(&system.comm, params.root_groups, roots)?;
    let world = (groups.count > 1).then(|| system.ctx.set_communicator(&groups.group));
    let output = caspt2_over(system, params, input, polarized.as_ref(), &groups);
    if let Some(world) = world {
        system.ctx.set_communicator(&world);
    }
    output
}

/// `caspt2` over `groups`, the context's communicator already this rank's group's.
fn caspt2_over(system: &mut System, params: &rspt2::stage::Caspt2Parameters, input: &CasscfStates, polarized: Option<&Matrix<f64>>, groups: &rspt2::groups::RootGroups) -> Result<rspt2::stage::Caspt2Output, String> {
    let node_ranks = rspt2::stage::node_sharing(&groups.group, &system.ctx)?;
    let orbitals = rspt2::stage::half_transform_orbitals(&system.ctx, params, &input.type_indices)?;
    let roots = params.roots.as_ref().map_or(input.ci.roots, Vec::len);
    system.ensure_scratch(params.method.name(), &crate::integral_scratch::operations::pt2(orbitals, node_ranks, Some(roots + 1)))?;
    let stored = system.eri_storage != integrals::EriStorage::Direct;
    let eri_data = if stored { report::timed(phases::ERI_DATA, || system.ctx.set_eri_data(None)).map_err(|e| e.to_string()) } else { Ok(()) };
    let output = eri_data.and_then(|()| {
        let pairwise_threshold = if stored { None } else { system.integrals.pairwise_threshold };
        let mut backend = system.eri_backend()?;
        let reference = rspt2::stage::Reference { orbitals: &input.orbitals, type_indices: &input.type_indices, orbital_energies: &input.orbital_energies, energies: &input.energies, ci: &input.ci };
        let h1 = polarized.unwrap_or(&system.integrals.h1);
        let mut integrals = rspt2::stage::SystemIntegrals { h1, overlap: &system.integrals.overlap, backend: &mut backend, ctx: &system.ctx, pairwise_threshold };
        let output = rspt2::stage::run(params, &reference, &mut integrals, groups, &system.budget);
        drop(backend);
        if stored {
            system.ctx.free_eri_data();
        }
        output
    });
    output
}

/// The MP2 stage: closed-shell MP2 on `start`'s orbitals (`rspt2::mp2_stage::run`), with the system's h1 and ERI
/// backend for the Fock matrix and a direct walk for (ia|jb), set up as for the CASPT2 stage (`caspt2`): the direct
/// ERI data for the stage with stored ERIs, the integral scratch checked for its half transform.
/// With polarizable sites, the reference's induced dipoles are frozen and their potential joins h1 (`polarized_h1`).
/// Collective under MPI.
pub(crate) fn mp2(system: &mut System, params: &rspt2::mp2_stage::Mp2Parameters, start: &Start) -> Result<rspt2::mp2_stage::Mp2Output, String> {
    let set = &start.set;
    let polarized = polarized_h1(system, start.environment.as_ref(), &start.set.orbitals, &start.set.occupations)?;
    release_polarization(system);
    let spins = start.spins.as_ref().map(|spins| spins.each_ref().map(|spin| rspt2::mp2_stage::SpinReference { orbitals: &spin.orbitals, occupations: &spin.occupations }));
    let reference = rspt2::mp2_stage::Mp2Reference { orbitals: &set.orbitals, type_indices: &set.type_indices, orbital_energies: &set.energies, energy: set.energy, natural: set.natural, spins };
    let node_ranks = rspt2::stage::node_sharing(&system.comm, &system.ctx)?;
    let mut operations = crate::integral_scratch::operations::pt2(rspt2::mp2_stage::half_transform_orbitals(&reference), node_ranks, None);
    operations.extend(crate::integral_scratch::operations::scf(start.spins.is_some()));
    system.ensure_scratch("MP2", &operations)?;
    let stored = system.eri_storage != integrals::EriStorage::Direct;
    let eri_data = if stored { report::timed(phases::ERI_DATA, || system.ctx.set_eri_data(None)).map_err(|e| e.to_string()) } else { Ok(()) };
    let output = eri_data.and_then(|()| {
        let pairwise_threshold = if stored { None } else { system.integrals.pairwise_threshold };
        let mut backend = system.eri_backend()?;
        let h1 = polarized.as_ref().unwrap_or(&system.integrals.h1);
        let mut integrals = rspt2::stage::SystemIntegrals { h1, overlap: &system.integrals.overlap, backend: &mut backend, ctx: &system.ctx, pairwise_threshold };
        let output = rspt2::mp2_stage::run(params, &reference, &mut integrals, &system.comm, &system.budget);
        drop(backend);
        if stored {
            system.ctx.free_eri_data();
        }
        output
    });
    output
}

/// The SCF convergence (its largest orbital-gradient element) above which a response's results are warned of: their
/// errors are first order in the orbitals' (water and ZnCl2 in cc-pVDZ, the SCF to a largest gradient element of 2e-6:
/// excitation energies within about 1e-7 Eh, polarizabilities 1e-6 relative of a tightly converged SCF's).
const RESPONSE_SCF_CONVERGENCE: f64 = 2e-6;
/// The residual to which a CASSCF response solves the CASSCF's CI again for its reference vector: tight, as the
/// response's results are first order in the reference's error.
const RESPONSE_CI_CONVERGENCE: f64 = 1e-10;


/// What a response stage takes of the SCF stage before it besides its result: the functional and grid of a Kohn-Sham
/// SCF, the range separation of its exact exchange, and its convergence threshold.
pub(crate) struct ScfSettings {
    pub(crate) functional: Option<(xc::XcSelection, xc::GridSpec)>,
    pub(crate) omega: Option<f64>,
    pub(crate) convergence: f64,
}

impl ScfSettings {
    pub(crate) fn of(params: &SCFParameters) -> Result<ScfSettings, String> {
        Ok(ScfSettings {
            functional: params.functional().map(|selection| (selection.clone(), params.grid())),
            omega: params.range_separation_omega()?,
            convergence: params.max_orbital_gradient(),
        })
    }
}

/// "RHF", "UHF", "RKS" or "UKS".
pub(crate) fn scf_method(result: &SCFResult, settings: &ScfSettings) -> &'static str {
    match (settings.functional.is_some(), result.beta.is_some()) {
        (false, false) => "RHF",
        (false, true) => "UHF",
        (true, false) => "RKS",
        (true, true) => "UKS",
    }
}

/// Which coordinates of a system move, from a stage's `frozen` and `rigid-motions`: the gradient centres' geometry,
/// which of them are real atoms (ghosts never move), the frozen coordinates, and whether the rigid motions are
/// projected out.
pub(crate) struct MovingCoordinates {
    pub(crate) geometry: Vec<aedelsten::CentreGeometry>,
    pub(crate) real: Vec<bool>,
    pub(crate) frozen: gradients::FrozenCoordinates,
    pub(crate) project: bool,
}

impl MovingCoordinates {
    pub(crate) fn of(system: &System, params: &gradients::GradientParameters) -> Result<MovingCoordinates, String> {
        let n_centres = system.ctx.get_n_gradient_centres();
        let mut geometry = vec![aedelsten::CentreGeometry { atomic_number: 0, position: [0.0; 3], kind: aedelsten::AtomKind::Real }; system.ctx.get_n_centres()];
        system.ctx.get_centre_geometry(&mut geometry).map_err(|e| e.to_string())?;
        geometry.truncate(n_centres);
        let real: Vec<bool> = geometry.iter().map(|g| g.kind == aedelsten::AtomKind::Real).collect();
        let frozen = params.frozen.resolve(&real)?;
        let environment = system.ctx.has_external_multipoles() || system.ctx.has_embedding_aimp() || system.ctx.has_polarization();
        let project = params.project_rigid_motions(&frozen, environment)?;
        Ok(MovingCoordinates { geometry, real, frozen, project })
    }
}

/// The nuclear gradient of an SCF of `system` (`gradients::scf_gradient`), `(3, n_gradient_centres)` in Eh/bohr, the
/// frozen components zeroed: Hartree-Fock or Kohn-Sham (its functional on its grid, range-separated ones too),
/// restricted or unrestricted, in the system's embedding; the QM atoms move, the environment and the ghost centres do
/// not. The ERI derivative walk at the final screening level (stored ERIs: the direct data set up for it and freed
/// after). With X2C the decoupling is held at the current geometry (its own response left out), the primitive pairs
/// set up for it and freed after. Collective under MPI.
pub(crate) fn nuclear_gradient(system: &mut System, frozen: &gradients::FrozenCoordinates, result: &SCFResult, settings: &ScfSettings) -> Result<Matrix<f64>, String> {
    system.ensure_scratch("gradient", &crate::integral_scratch::operations::gradient(result.beta.is_some()))?;
    if !system.environment_kept {
        return Err("internal error: the system freed its external multipoles and embedding AIMP operators, which the gradient differentiates".to_string());
    }
    let stored = system.eri_storage != integrals::EriStorage::Direct;
    if stored {
        report::timed(phases::ERI_DATA, || system.ctx.set_eri_data(None)).map_err(|e| e.to_string())?;
    }
    let pairwise_threshold = if stored { None } else { system.integrals.pairwise_threshold };
    let reference = gradients::ScfReference { alpha: &result.alpha, beta: result.beta.as_ref() };
    let kohn_sham = settings.functional.as_ref().map(|(selection, grid)| gradients::KohnSham { selection, grid: *grid });
    let x2c = system.x2c.map(|options| gradients::X2cGradient {
        multipoles_in_transformation: options.include_multipoles,
        embedding_aimps_in_transformation: options.include_embedding_aimps,
    });
    if x2c.is_some() {
        report::timed(phases::PRIMITIVE_PAIRS, || system.ctx.set_primitive_shell_pairs(system.screening.overlap)).map_err(|e| e.to_string())?;
    }
    let computed = gradients::scf_gradient(&mut system.ctx, &reference, frozen, pairwise_threshold, kohn_sham.as_ref(), x2c);
    if x2c.is_some() {
        system.ctx.free_primitive_shell_pairs();
        system.ctx.free_primitive_shells();
        system.ctx.free_contraction_matrix();
    }
    if stored {
        system.ctx.free_eri_data();
    }
    let mut gradient = computed?.total;
    frozen.zero_frozen(&mut gradient)?;
    Ok(gradient)
}

/// The gradient stage on the SCF right before it (`nuclear_gradient`), printed per centre with its largest and RMS
/// element. Collective under MPI; the root prints.
pub(crate) fn gradient(system: &mut System, params: &gradients::GradientParameters, result: &SCFResult, settings: &ScfSettings) -> Result<(), String> {
    let moving = MovingCoordinates::of(system, params)?;
    let MovingCoordinates { real, frozen, project, .. } = &moving;

    report::section("Nuclear gradient");
    report::kv("Method", scf_method(result, settings));
    if system.x2c.is_some() {
        report::kv("Relativity", "X2C, the decoupling held at this geometry (its response left out)");
    }
    report::kv("Moving coordinates", format!("{} of {}", frozen.n_moving(), 3 * real.iter().filter(|&&r| r).count()));
    report::kv("Rigid motions", if *project { "zero modes (free molecule; not projected from this gradient)" } else { "fixed by the environment or what is frozen" });

    let gradient = nuclear_gradient(system, frozen, result, settings)?;
    print_gradient(system, &gradient, real, frozen);
    Ok(())
}

/// The gradient's table (Eh/bohr) of the real centres (`real`), the frozen components marked, then its largest and RMS
/// element over the moving coordinates.
pub(crate) fn print_gradient(system: &System, gradient: &Matrix<f64>, real: &[bool], frozen: &gradients::FrozenCoordinates) {
    report::say!("");
    report::say!("  {:>5}  {:<6}  {:>16}  {:>16}  {:>16}", "Centre", "", "x (Eh/bohr)", "y", "z");
    let mut largest = 0.0_f64;
    let mut squares = 0.0;
    for (centre, column) in gradient.iter_col().enumerate() {
        if !real[centre] {
            continue;
        }
        let label = system.ctx.get_centre_label(centre).map_or_else(|| format!("#{}", centre + 1), |l| l.to_string());
        let cell = |axis: usize| if frozen.is_frozen(centre, axis) { format!("{:>16}", "frozen") } else { format!("{:>16.10}", column[axis]) };
        report::say!("  {:>5}  {:<6}  {}  {}  {}", centre, label, cell(0), cell(1), cell(2));
        for (axis, value) in column.iter().enumerate() {
            if !frozen.is_frozen(centre, axis) {
                largest = largest.max(value.abs());
                squares += value * value;
            }
        }
    }
    report::say!("");
    report::kv("Largest element", format!("{largest:.3e} Eh/bohr"));
    report::kv("RMS", format!("{:.3e} Eh/bohr", (squares / frozen.n_moving().max(1) as f64).sqrt()));
}

/// The reference a response stage takes: the last SCF (with its settings) or CASSCF (with its parameters and electron
/// count) of the job.
pub(crate) enum ResponseReference {
    Scf(SCFResult, ScfSettings),
    Casscf { result: mcscf::McscfResult, params: mcscf::McscfParameters, n_electrons: usize },
}

/// The electric dipole of a response stage, about the origin: in an X2C run the scalar part of the picture-changed
/// position (the excitations are spin-conserving; a property pass over the primitive basis, which is why the system is
/// borrowed mutably), else the plain operator. Reported.
fn response_dipole(system: &mut System) -> Result<properties::OneElectronOperator, String> {
    let mut dipole = match picture_changed_scalar_position(system)? {
        Some(position) => {
            report::kv("Picture change", "X2C-transformed dipole: its scalar part (the excitations are spin-conserving)");
            properties::OneElectronOperator::electric_dipole_of(&position)
        }
        None => properties::OneElectronOperator::electric_dipole(&system.ctx)?,
    };
    add_effective_external_field(system, &mut dipole)?;
    Ok(dipole)
}

/// With polarizable sites, unless `no-eef` (`System::eef`), the effective external field (N. H. List, H. J. Aa. Jensen,
/// J. Kongsted, Phys. Chem. Chem. Phys. 18, 10070 (2016)) in an electronic electric dipole `-r` (`dipole`, x, y, z):
/// each component becomes `-(r_i + V^(i))`, with `V^(i)` the operator of the sites' dipoles induced by a uniform unit
/// field along i (`compute_effective_external_field`), so its matrix elements are the response to the external field
/// and a transition moment includes the dipoles the transition density induces at the sites. Reported. One-shot.
fn add_effective_external_field(system: &System, dipole: &mut properties::OneElectronOperator) -> Result<(), String> {
    if !system.eef {
        return Ok(());
    }
    let n = system.ctx.get_n_cont();
    let mut operators = vec![0.0; 3 * n * n];
    system.ctx.compute_effective_external_field(&mut operators).map_err(|e| format!("effective external field: {e}"))?;
    for (plane, v) in dipole.planes.iter_mut().zip(operators.chunks_exact(n * n)) {
        aedelsten::arrays::vector_math::add_scaled_in_place(plane.get_data_mut(), v, -1.0);
    }
    report::kv("Effective external field", "in the dipole: the polarizable sites' response to the external field (no-eef leaves it out)");
    Ok(())
}

/// In an X2C run the scalar part of the picture-changed position (AO, x, y, z: a property pass over the primitive
/// basis, which is why the system is borrowed mutably); `None` otherwise. One-shot.
fn picture_changed_scalar_position(system: &mut System) -> Result<Option<[Matrix<f64>; 3]>, String> {
    if !system.ctx.has_picture_change() {
        return Ok(None);
    }
    let pc = report::timed(phases::PICTURE_CHANGED_PROPERTIES, || integrals::picture_changed_position(&mut system.ctx, system.screening.overlap)).map_err(|e| e.to_string())?;
    Ok(Some(pc.scalar))
}

/// The position integrals of the state moments (the LoProp dipoles): in an X2C run the picture-changed ones' scalar
/// part, when the analyses include LoProp; `None` (the plain operator) otherwise.
fn moments_position(system: &mut System) -> Result<Option<[Matrix<f64>; 3]>, String> {
    if matches!(system.properties, properties::Analyses::LoProp | properties::Analyses::Both) {
        picture_changed_scalar_position(system)
    } else {
        Ok(None)
    }
}

/// The response of a single-state CASSCF of the job (`response::stage::run_cas`): its CI solved again in its final
/// orbitals, in the basis it was solved in (determinants or CSFs), for the reference vector. State-averaged CASSCFs
/// are refused (their response is not this one's).
pub(crate) fn response_casscf(system: &mut System, params: &response::stage::ResponseParameters, cas: &mcscf::McscfResult, casscf: &mcscf::McscfParameters, n_electrons: usize, file: Option<&std::path::Path>) -> Result<response::stage::ScfResponseOutput, String> {
    system.ensure_scratch("response", &crate::integral_scratch::operations::response(params.roots.max(3 * params.frequencies.len())))?;
    if cas.states.len() != 1 {
        return Err(format!("response takes a single-state CASSCF; this one averages {} states", cas.states.len()));
    }
    let count = |t: char| cas.type_indices.iter().filter(|&&x| x == t).count();
    let (n_frozen, n_inactive, n_active) = (count('F'), count('I'), count('2'));
    let n_active_electrons = n_electrons.checked_sub(2 * (n_frozen + n_inactive)).ok_or("response: more doubly occupied orbitals than electrons")?;
    let multiplicity = casscf.ci.multiplicity.unwrap_or(1 + n_active_electrons % 2);
    let mut space = ci::CiSpace::cas(n_active_electrons, n_active, multiplicity)?;
    if let Some(two_ms) = casscf.ci.two_ms {
        space = space.with_ms(two_ms)?;
    }
    let n_doubly = n_frozen + n_inactive;
    // With polarizable sites the CASSCF's converged dipoles stay: their operator joins h1 (the CI below, the products).
    if system.ctx.has_polarization() && cas.environment.is_none() {
        return Err("response: the CASSCF carries no converged dipoles for its polarizable sites".to_string());
    }
    let active = {
        let mut backend = system.eri_backend()?;
        let mut builder = mcscf::ActiveIntegralBuilder::new(&backend, cas.orbitals.rows(), cas.orbitals.cols(), n_doubly, n_active, integrals::transform::TwoElectronOperator::FullRange)?;
        builder.build(&system.integrals, &mut backend, &cas.orbitals, None, None)?;
        if let Some(environment) = &cas.environment {
            builder.add_one_electron(&cas.orbitals, &environment.operator, 1.0);
        }
        builder.into_integrals()
    };
    let dipole = response_dipole(system)?;
    let system = &*system;
    let output = match casscf.ci.basis {
        ci::CiBasis::Csfs => response_of(system, params, cas, &active, ci::csf::CsfEngine::new(&space, &system.comm)?, [n_frozen, n_inactive, n_active], &dipole),
        ci::CiBasis::Determinants => response_of(system, params, cas, &active, ci::determinant::DeterminantEngine::new(&space, ci::CiBasis::Determinants, &system.comm)?, [n_frozen, n_inactive, n_active], &dipole),
    }?;
    if let Some(path) = file {
        let density = properties::density_from_orbitals(&cas.orbitals, &cas.occupations);
        write_response_file(path, system, &output, cas.energy, multiplicity, &density)?;
    }
    Ok(output)
}

/// `response_casscf` with its engine: the reference vector (the CASCI's lowest root, which must be the CASSCF's
/// state), then the stage.
fn response_of<E: ci::CiEngine>(
    system: &System,
    params: &response::stage::ResponseParameters,
    cas: &mcscf::McscfResult,
    active: &mcscf::ActiveIntegrals,
    mut engine: E,
    [n_frozen, n_inactive, n_active]: [usize; 3],
    dipole: &properties::OneElectronOperator,
) -> Result<response::stage::ScfResponseOutput, String> {
    let hamiltonian = ci::ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
    let (vector, energy, iterations) = {
        let bound = engine.bind(&hamiltonian)?;
        let found = ci::davidson::davidson(&bound, &ci::davidson::DavidsonSettings { residual_threshold: RESPONSE_CI_CONVERGENCE, ..ci::davidson::DavidsonSettings::new(1) }, None)?;
        if !found.converged {
            return Err("response: the CASSCF's CI did not converge again in its orbitals".to_string());
        }
        (found.vectors.col(0).to_vec(), found.energies[0], found.iterations)
    };
    // A polarizable CASSCF's energy holds its environment's bookkeeping beyond the CI energy in h1 + V.
    let shift = cas.environment.as_ref().map_or(0.0, |environment| bookkeeping(environment, &cas.orbitals, &cas.occupations));
    if (energy + shift - cas.energy).abs() > 1e-6 {
        return Err(format!("response: the CI in the CASSCF's orbitals finds {:.10} Eh, not the CASSCF's {:.10}: not its state", energy + shift, cas.energy));
    }
    report::kv(
        "Reference",
        format!(
            "the CI solved again in the CASSCF's orbitals to {} ({}): {:.10} Eh, {} from the CASSCF's",
            report::short_e(RESPONSE_CI_CONVERGENCE),
            if iterations == 0 { "converged at its start".to_string() } else { format!("{iterations} iterations") },
            energy + shift,
            report::short_e(energy + shift - cas.energy)
        ),
    );
    let reference = response::CasReference { orbitals: &cas.orbitals, n_frozen, n_inactive, n_active, vector: &vector };
    let eris = system.eri_backend()?;
    let polarized = cas.environment.as_ref().map(|environment| environment.polarized_h1(&system.integrals.h1));
    let h1 = polarized.as_ref().unwrap_or(&system.integrals.h1);
    let induction = system.ctx.has_polarization().then_some(&system.ctx);
    let params = params.after_casscf(cas.gradient);
    let symmetry = orbitals::PointGroup::of(&system.ctx).map(|group| response::stage::Symmetry { group, overlap: &system.integrals.overlap });
    response::stage::run_cas(&params, &reference, &mut engine, h1, eris, induction, dipole, symmetry, &system.comm, &system.budget)
}

/// The response stage on an SCF of this job (`response::stage::run_scf`): TDHF/RPA, or TDDFT on a Kohn-Sham SCF (its
/// functional's kernel on its grid at the SCF's density, the AO values kept in up to half the memory left, its exact
/// exchange through K, range-separated with the SCF's ERIs), in the SCF's canonical orbitals (restricted: singlet
/// excitations; unrestricted: spin-conserving), the ERI backend at the final screening level, the transition moments
/// with the plain electric dipole. Fractional occupations are refused; an SCF converged more loosely than
/// `RESPONSE_SCF_CONVERGENCE` is warned of. Collective under MPI. With polarizable sites, `dipoles_respond` says
/// whether their induced dipoles respond to the transition density (the polarizable response); without, they stay at
/// the SCF's (their potential is in the orbitals): a polarizability without the sites' local-field response.
pub(crate) fn response(
    system: &mut System,
    params: &response::stage::ResponseParameters,
    scf: &SCFResult,
    settings: &ScfSettings,
    file: Option<&std::path::Path>,
    dipoles_respond: bool,
) -> Result<response::stage::ScfResponseOutput, String> {
    system.ensure_scratch("response", &crate::integral_scratch::operations::response(params.roots.max(3 * params.frequencies.len())))?;
    if settings.convergence > RESPONSE_SCF_CONVERGENCE {
        report::warn(format!(
            "response: the SCF was converged to {} (largest orbital-gradient element): the excitation energies and properties carry errors of about a twentieth of that (they are first order in the orbitals' error); give the scf stage max-orbital-gradient = {} or tighter",
            report::short_e(settings.convergence),
            report::short_e(RESPONSE_SCF_CONVERGENCE)
        ));
    }
    let dipole = response_dipole(system)?;
    let loprop_position = if params.loprop.is_some() { picture_changed_scalar_position(system)? } else { None };
    let system = &*system;
    let full = if scf.beta.is_some() { 1.0 } else { 2.0 };
    let occupied = |set: &SpinOrbitals| -> Result<usize, String> {
        let count = set.occupations.iter().take_while(|&&o| (o - full).abs() < 1e-10).count();
        if set.occupations[count..].iter().any(|&o| o.abs() > 1e-10) {
            return Err("response needs integer occupations, occupied first (the SCF's are not)".to_string());
        }
        Ok(count)
    };
    let mut spins = vec![response::SpinReference { orbitals: &scf.alpha.orbitals, energies: &scf.alpha.energies, n_occupied: occupied(&scf.alpha)? }];
    if let Some(beta) = &scf.beta {
        spins.push(response::SpinReference { orbitals: &beta.orbitals, energies: &beta.energies, n_occupied: occupied(beta)? });
    }
    // The kernel at the SCF's ground state: the total density restricted, each spin's unrestricted.
    let kernel = match &settings.functional {
        Some((selection, grid)) => {
            let densities: Vec<Matrix<f64>> = spins
                .iter()
                .map(|spin| {
                    let occupied = spin.orbitals.view_columns(0..spin.n_occupied);
                    let mut d = occupied.matmul(&occupied.view_transposed());
                    d.scale_in_place(full);
                    d
                })
                .collect();
            let refs: Vec<&Matrix<f64>> = densities.iter().collect();
            let cache_limit = system.budget.held_now().available() / 2;
            let kernel = report::timed(phases::RESPONSE_KERNEL, || xc::XcKernel::new(&system.ctx, selection, *grid, cache_limit, &refs))?;
            report::kv("Kernel", format!("{} on the SCF's grid, {} kept", grid.describe(), report::bytes(kernel.bytes())));
            Some(kernel)
        }
        None => None,
    };
    let exchange = match kernel.as_ref().map(xc::XcKernel::exchange_mixing) {
        None => response::Exchange::HARTREE_FOCK,
        Some(xc::ExchangeMixing::Global(fraction)) => response::Exchange { coeff: fraction, coeff_short: fraction },
        Some(xc::ExchangeMixing::RangeSeparated { coeff_long, coeff_short, .. }) => response::Exchange { coeff: coeff_long, coeff_short },
    };
    let eris = system.integrals.eri_backend(&system.ctx, settings.omega)?;
    let induction = (dipoles_respond && system.ctx.has_polarization()).then_some(&system.ctx);
    if !dipoles_respond && system.ctx.has_polarization() {
        report::kv("Embedding", "polarizable: the SCF's induced dipoles frozen (their potential in the orbitals, no response of theirs)");
    }
    let symmetry = orbitals::PointGroup::of(&system.ctx).map(|group| response::stage::Symmetry { group, overlap: &system.integrals.overlap });
    let output = response::stage::run_scf(params, &spins, eris, exchange, kernel, induction, &dipole, symmetry, &system.budget)?;
    if let Some(settings) = &params.loprop {
        loprop_polarizabilities(system, &output, settings, loprop_position.as_ref())?;
    }
    if let Some(path) = file {
        // 2S + 1 from the occupied counts (restricted: closed shell).
        let multiplicity = spins.get(1).map_or(1, |beta| 1 + spins[0].n_occupied - beta.n_occupied);
        write_response_file(path, system, &output, scf.energy, multiplicity, &properties::AoDensity::from_scf(scf).total)?;
    }
    Ok(output)
}

/// The LoProp partition of a static response's polarizability (`loprop-polarizabilities`), printed: per atom its
/// tensor's isotropic mean, local and charge-flow parts. With polarizable sites it divides the QM density's own
/// response, which the response's tensor exceeds by the sites' share when they respond or the effective external field
/// is on.
fn loprop_polarizabilities(system: &System, output: &response::stage::ScfResponseOutput, settings: &properties::loprop_polarizability::ChargeFlowSettings, position: Option<&[Matrix<f64>; 3]>) -> Result<(), String> {
    use properties::loprop_polarizability as lp;
    let atoms = lp::partition_atoms(&system.ctx)?;
    let radii = settings.radii_for(&atoms)?;
    let model = lp::ChargeFlowModel { radii: &radii, kind: settings.radii, exponent: settings.exponent };
    let partition = lp::loprop_polarizabilities(&system.ctx, &system.integrals.overlap, &output.first_order_densities, position, &model)?;
    lp::print(&partition, "LoProp polarizabilities", &model.describe());
    Ok(())
}

/// A response stage's states file at `path` (`hdf5::write_response_states`): the reference (its `energy`, 2S + 1
/// `multiplicity` and AO `density`) and `output`'s excitations with their transition densities. Root only.
fn write_response_file(path: &std::path::Path, system: &System, output: &response::stage::ScfResponseOutput, energy: f64, multiplicity: usize, density: &Matrix<f64>) -> Result<(), String> {
    if !runtime::communicator::is_root() {
        return Ok(());
    }
    let omegas: Vec<f64> = output.excitations.iter().map(|e| e.omega).collect();
    let dipoles: Vec<[f64; 3]> = output.excitations.iter().map(|e| e.dipole).collect();
    let strengths: Vec<f64> = output.excitations.iter().map(|e| e.oscillator_strength).collect();
    let irreps = output.root_irreps();
    let states = hdf5::ResponseStates {
        method: output.method,
        reference_energy: energy,
        multiplicity,
        reference_density: density,
        omegas: &omegas,
        transition_densities: &output.transition_densities,
        dipoles: &dipoles,
        oscillator_strengths: &strengths,
        irreps: &irreps,
    };
    report::timed(phases::FINAL_FILE, || hdf5::write_response_states(path, &system.ctx, &system.integrals.overlap, &states)).map_err(|e| format!("could not write the states file {}: {e}", path.display()))?;
    let bytes = std::fs::metadata(path).map_or(0, |m| m.len());
    report::kv("States file", format!("{} ({:.1} MB)", path.display(), bytes as f64 / 1e6));
    Ok(())
}

/// The natural orbitals of a CASPT2 or NEVPT2 stage's averaged second-order density (`Caspt2Output::natural`) as an
/// orbital file at `path` (`hdf5::write_natural`, module `module`): `MO_*` with their type indices (inactive I, active
/// 2, secondary S, deleted D), to start a CASSCF with a larger active space from.
pub(crate) fn write_pt2_natural(path: &std::path::Path, system: &System, module: &str, natural: &rspt2::natural::NaturalOrbitals) -> Result<(), String> {
    let orbitals = SpinOrbitals {
        orbitals: natural.orbitals.clone(),
        occupations: natural.occupations.clone().into_boxed_slice(),
        energies: natural.energies.clone().into_boxed_slice(),
        labels: natural.labels.clone().map(Vec::into_boxed_slice),
    };
    hdf5::write_natural(path, &system.ctx, module, None, &orbitals, &natural.type_indices, None)
}

/// The natural orbitals of an MP2 stage's `output` as an orbital file at `path` (`hdf5::write_natural`, module MP2):
/// the total density's as `MO_*` with their aufbau type indices, after UMP2 each spin's as `MO_ALPHA_*` and
/// `MO_BETA_*`; the MP2 energy when the reference's is known. What `Start::from_mp2` hands the next stage.
pub(crate) fn write_mp2_file(path: &std::path::Path, system: &System, output: &rspt2::mp2_stage::Mp2Output) -> Result<(), String> {
    use rspt2::mp2_stage::Mp2Result;
    let spin_orbitals = |n: &rspt2::natural::NaturalOrbitals| SpinOrbitals {
        orbitals: n.orbitals.clone(),
        occupations: n.occupations.clone().into_boxed_slice(),
        energies: n.energies.clone().into_boxed_slice(),
        labels: n.labels.clone().map(Vec::into_boxed_slice),
    };
    let natural = output.result.natural();
    let energy = output.reference_energy.map(|e| e + output.result.e2());
    let spins = match &output.result {
        Mp2Result::Unrestricted { spin_natural, .. } => Some(spin_natural.each_ref().map(|n| (spin_orbitals(n), n.type_indices.as_slice()))),
        Mp2Result::Restricted { .. } => None,
    };
    let spins = spins.as_ref().map(|[alpha, beta]| [(&alpha.0, alpha.1), (&beta.0, beta.1)]);
    hdf5::write_natural(path, &system.ctx, "MP2", energy, &spin_orbitals(natural), &natural.type_indices, spins)
}

/// Frees the polarization (its kept field integrals above all) when the running stage is the last that needs it
/// (`System::release_polarization`), after its polarized h1: the stage plans its memory without them.
fn release_polarization(system: &mut System) {
    if system.release_polarization && system.ctx.has_polarization() {
        let held = system.budget.held_now().committed();
        system.ctx.free_polarization();
        let freed = held.saturating_sub(system.budget.held_now().committed());
        report::kv("Polarization", format!("freed, no later stage needs it ({} for this stage)", report::Bytes(freed)));
    }
}

/// With polarizable sites, h1 plus the potential of the reference's induced dipoles, held fixed: the converged
/// dipoles of the SCF or CASSCF of this run the reference comes from (`environment`), or, for a reference from a file,
/// the dipoles that the density of its `orbitals` weighted by their `occupations` induces (the doubly occupied ones of
/// a closed-shell set, an unrestricted SCF's total density from its natural orbitals, a CASSCF's averaged density from
/// its natural active orbitals), solved for again. After a converged polarizable SCF or CASSCF, its own Hamiltonian,
/// for which its orbitals are canonical; its energy already holds the induction energy. `None` without polarizable
/// sites. Collective under MPI.
fn polarized_h1(system: &System, environment: Option<&integrals::FrozenEnvironment>, orbitals: &Matrix<f64>, occupations: &[f64]) -> Result<Option<Matrix<f64>>, String> {
    use mcscf::density_terms::DensityTerm;
    let Some(mut induction) = mcscf::density_terms::Induction::of(&system.ctx) else {
        return Ok(None);
    };
    if let Some(environment) = environment {
        report::kv("Polarization", format!("the reference's converged dipoles, frozen (induction energy {:.10}); their potential in h1", environment.energy));
        return Ok(Some(environment.polarized_h1(&system.integrals.h1)));
    }
    let mut weighted = orbitals.clone();
    for (column, &occupation) in weighted.iter_mut().zip(occupations) {
        column.iter_mut().for_each(|c| *c *= occupation);
    }
    let density = weighted.matmul(&orbitals.view_transposed());
    let n = density.rows();
    let mut h1 = Matrix::<f64>::new(n, n);
    let energy = induction.evaluate(&density, &mut h1)?;
    h1.add_in_place(&system.integrals.h1);
    report::kv("Polarization", format!("the dipoles the reference's density induces, solved for again and frozen (induction energy {energy:.10}); their potential in h1"));
    Ok(Some(h1))
}

/// The name of the PT2 file's set that holds `energies` (`hdf5::write_pt2`); `None` for the CASSCF's own.
pub(crate) fn pt2_set_name(energies: state_interaction::Energies) -> Option<&'static str> {
    use state_interaction::Energies;
    match energies {
        Energies::Casscf => None,
        Energies::Caspt2 => Some("CASPT2"),
        Energies::PcNevpt2 => Some("PC_NEVPT2"),
        Energies::ScNevpt2 => Some("SC_NEVPT2"),
    }
}

/// The perturbative `energies` (CASPT2, PC- or SC-NEVPT2) of a CASPT2 or NEVPT2 stage's `output`, as its file holds
/// them and an SI takes them (`with_pt2_energies`): each root's single-state energy, and the multistate result
/// (MS-CASPT2, QD-PC- or QD-SC-NEVPT2) if the stage ran one. An error if the stage did not run the method, or ran
/// CASPT2 with several settings (IPEA or imaginary shifts): which one is meant is not guessed. One-shot.
pub(crate) fn pt2_energies(output: &rspt2::stage::Caspt2Output, energies: state_interaction::Energies) -> Result<hdf5::Pt2Energies, String> {
    use state_interaction::Energies;
    let key = energies.key();
    let multistate = |ms: &rspt2::stage::MultistateResult| hdf5::Pt2Multistate { roots: ms.roots.clone(), energies: ms.energies.clone(), vectors: ms.vectors.clone() };
    match energies {
        Energies::Casscf => Err("si with energies = \"casscf\" takes the CASSCF's own energies".to_string()),
        Energies::Caspt2 => {
            let variant = match output.caspt2.as_slice() {
                [variant] => variant,
                [] => return Err("si with energies = \"caspt2\": the stage ran no CASPT2".to_string()),
                several => return Err(format!("si with energies = \"caspt2\" takes one CASPT2; the stage ran {} settings (one IPEA and one imaginary shift for it)", several.len())),
            };
            Ok(hdf5::Pt2Energies {
                roots: variant.states.iter().map(|state| state.root).collect(),
                energies: variant.states.iter().map(|state| state.reference_energy + state.caspt2.e2).collect(),
                multistate: variant.multistate.as_ref().map(multistate),
            })
        }
        Energies::PcNevpt2 | Energies::ScNevpt2 => {
            if output.nevpt2.is_empty() {
                return Err(format!("si with energies = \"{key}\": the stage ran no NEVPT2"));
            }
            let pc = energies == Energies::PcNevpt2;
            let e2 = |r: &rspt2::nevpt2::Nevpt2Result| rspt2::nevpt2::Nevpt2Result::total(if pc { &r.pc } else { &r.sc });
            Ok(hdf5::Pt2Energies {
                roots: output.nevpt2.iter().map(|state| state.root).collect(),
                energies: output.nevpt2.iter().map(|state| state.reference_energy + e2(&state.nevpt2)).collect(),
                multistate: output.qd_nevpt2.as_ref().map(|(qd_pc, qd_sc)| multistate(if pc { qd_pc } else { qd_sc })),
            })
        }
    }
}

/// A CASSCF run as an SI with perturbative `energies` (CASPT2, PC- or SC-NEVPT2) takes it, from the energies `pt2` of
/// the stage that treated its states (`pt2_energies`, or that stage's file):
/// - single-state (EJOB): every state's energy its SS energy of that method (one per root, any order), the states
///   and their CI vectors sorted by them;
/// - multistate (HEFF; MS-CASPT2, QD-PC- or QD-SC-NEVPT2): the run's states rotated to the effective Hamiltonian's
///   eigenvectors (CI vectors `sum_r V[(r, k)] c_r`), their energies its eigenvalues.
///
/// No bound on a next root either way (it was the CASSCF's). Returns the run and how its energies were taken, for the
/// report. One-shot.
pub(crate) fn with_pt2_energies(run: &CasscfStates, pt2: &hdf5::Pt2Energies, energies: state_interaction::Energies) -> Result<(CasscfStates, String), String> {
    let n = run.energies.len();
    let (key, name) = (energies.key(), energies.name());
    let mut taken = run.clone();
    taken.next_energy = None;
    if let Some(ms) = &pt2.multistate {
        let mut roots = ms.roots.clone();
        roots.sort_unstable();
        if roots != (1..=n).collect::<Vec<_>>() {
            return Err(format!("si with energies = \"{key}\": the {} of a CASSCF of {n} roots coupled roots {:?} (it must couple every root)", energies.multistate_name(), ms.roots));
        }
        taken.energies = ms.energies.clone();
        for (to, weights) in taken.ci.coefficients.chunks_exact_mut(run.ci.dimension).zip(ms.vectors.iter()) {
            to.fill(0.0);
            for (&root, &weight) in ms.roots.iter().zip(weights) {
                aedelsten::arrays::vector_math::add_scaled_in_place(to, run.ci.root(root - 1), weight);
            }
        }
        return Ok((taken, format!("{} (HEFF): its states, rotated from the CASSCF ones", energies.multistate_name())));
    }
    let mut by_root = vec![None; n];
    for (&root, &energy) in pt2.roots.iter().zip(&pt2.energies) {
        if let Some(slot) = root.checked_sub(1).and_then(|k| by_root.get_mut(k)) {
            *slot = Some(energy);
        }
    }
    let per_root: Vec<f64> = by_root
        .into_iter()
        .enumerate()
        .map(|(k, e)| e.ok_or(format!("si with energies = \"{key}\": root {} of a CASSCF has no {name} energy (the stage must treat every root)", k + 1)))
        .collect::<Result<_, _>>()?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| per_root[a].total_cmp(&per_root[b]));
    taken.energies = order.iter().map(|&k| per_root[k]).collect();
    for (to, &from) in taken.ci.coefficients.chunks_exact_mut(run.ci.dimension).zip(&order) {
        to.copy_from_slice(run.ci.root(from));
    }
    Ok((taken, format!("SS-{name} (EJOB)")))
}

/// A run an SI takes from a file (`runs`): the CASSCF's states of `path` (a `.casscf.h5`, or a CASPT2 or NEVPT2 stage's
/// `.pt2.h5`), with perturbative `energies` from the PT2 file's set of that method (`with_pt2_energies`). Returns the
/// run and how its energies were taken. Before any integral work.
pub(crate) fn si_run_from_file(path: &str, ctx: &AedelstenContext, energies: state_interaction::Energies) -> Result<(CasscfStates, String), String> {
    let run = CasscfStates::from_file(path, ctx)?;
    let Some(set) = pt2_set_name(energies) else {
        return Ok((run, "CASSCF".to_string()));
    };
    let pt2 = hdf5::read_pt2(std::path::Path::new(path), set)?.ok_or_else(|| {
        format!("si with energies = \"{}\": {path} has no {} energies (a caspt2 or nevpt2 stage's .pt2.h5 that ran it is needed)", energies.key(), energies.name())
    })?;
    with_pt2_energies(&run, &pt2, energies)
}

/// The PT2 stage's file (`hdf5::write_pt2`) at `path`: the orbital file of its reference CASSCF at `reference`, with
/// every set of energies an SI can take from `output` (CASPT2 with one setting; PC- and SC-NEVPT2); its size is
/// reported. Root only.
pub(crate) fn write_pt2_file(path: &std::path::Path, reference: &std::path::Path, output: &rspt2::stage::Caspt2Output) -> Result<(), String> {
    use state_interaction::Energies;
    let sets: Vec<(&str, hdf5::Pt2Energies)> = [Energies::Caspt2, Energies::PcNevpt2, Energies::ScNevpt2]
        .into_iter()
        .filter_map(|energies| Some((pt2_set_name(energies)?, pt2_energies(output, energies).ok()?)))
        .collect();
    if output.caspt2.len() > 1 {
        report::warn(format!("{}: CASPT2 of {} settings; an SI takes one, so none is in the file", path.display(), output.caspt2.len()));
    }
    let refs: Vec<(&str, &hdf5::Pt2Energies)> = sets.iter().map(|(name, set)| (*name, set)).collect();
    report::timed(phases::FINAL_FILE, || hdf5::write_pt2(path, reference, &refs))?;
    report::kv("PT2 file", format!("{} (for an SI: {})", path.display(), sets.iter().map(|(name, _)| name.to_lowercase().replace('_', "-")).collect::<Vec<_>>().join(", ")));
    Ok(())
}

/// The state interaction's file (`hdf5::write_si`, pegamoid's RASSI layout) at `path`: the states of one or several
/// CASSCF runs, each with its transition densities, in AO, each run's block in its own orbitals; its size is reported.
/// Root only.
pub(crate) fn write_si_file(path: &std::path::Path, system: &System, runs: &[(&CasscfStates, &state_interaction::TransitionDensities)]) -> Result<(), String> {
    let irreps: Vec<Vec<String>> = runs.iter().map(|(run, _)| run_irreps(system, run)).collect();
    let data: Vec<_> = runs
        .iter()
        .zip(&irreps)
        .map(|((run, densities), irreps)| hdf5::SiFile {
            orbitals: &run.orbitals,
            type_indices: &run.type_indices,
            energies: &run.energies,
            multiplicity: run.ci.two_s + 1,
            densities: &densities.gamma,
            spin_densities: densities.spin.as_ref(),
            irreps,
        })
        .collect();
    report::timed(phases::FINAL_FILE, || hdf5::write_si(path, &system.ctx, &system.integrals.overlap, &data))?;
    let bytes = std::fs::metadata(path).map_or(0, |m| m.len());
    report::kv("State-interaction file", format!("{} ({:.1} MB)", path.display(), bytes as f64 / 1e6));
    Ok(())
}

/// With a point group, the irrep of each state of `run` (`PointGroup::state_irreps` from the operations over its CI
/// vectors and active orbitals); empty without one, or when the operations cannot be had (warned of). One-shot.
fn run_irreps(system: &System, run: &CasscfStates) -> Vec<String> {
    let Some(group) = orbitals::PointGroup::of(&system.ctx) else { return Vec::new() };
    let active: Vec<usize> = run.type_indices.iter().enumerate().filter(|(_, t)| **t == '2').map(|(k, _)| k).collect();
    let active = mcscf::spaces::OrbitalSpaces::columns(&run.orbitals, &active);
    let operations = mcscf::components::operation_matrices(&group, &system.integrals.overlap, &active, &run.ci).map(|mut ops| {
        if let Some(environments) = &run.environments {
            mcscf::components::within_environments(&mut ops, environments);
        }
        ops
    });
    match operations.and_then(|operations| group.state_irreps(&operations)) {
        Ok(irreps) => irreps,
        Err(e) => {
            report::warn(format!("the states file: the states' irreps: {e}"));
            Vec::new()
        }
    }
}

/// The CASSCF's orbital file (`hdf5::write_mcscf`) at `path`: the final orbitals with their type indices and labels,
/// the states' energies, weights and active densities. Root only.
pub(crate) fn write_casscf_file(path: &std::path::Path, system: &System, result: &mcscf::McscfResult, n_electrons: usize) -> Result<(), String> {
    let n_doubly = result.type_indices.iter().filter(|&&t| t == 'F' || t == 'I').count();
    let orbitals = SpinOrbitals {
        orbitals: result.orbitals.clone(),
        occupations: result.occupations.clone().into_boxed_slice(),
        energies: result.orbital_energies.clone().into_boxed_slice(),
        labels: result.symmetry_labels.clone().map(Vec::into_boxed_slice),
    };
    // 2S + 1 from <S^2> = S(S + 1) of the first state (all states share the spin).
    let s2 = result.states.first().map_or(0.0, |s| s.s2);
    let multiplicity = (1.0 + 4.0 * s2).max(0.0).sqrt().round() as usize;
    let densities: Vec<Matrix<f64>> = result.analyses.iter().map(|a| a.gamma.clone()).collect();
    let spin_densities: Vec<Matrix<f64>> = result.analyses.iter().map(|a| a.spin_gamma.clone()).collect();
    let root_energies: Vec<f64> = result.states.iter().map(|s| s.energy).collect();
    let n_active = result.type_indices.iter().filter(|&&t| t == '2').count();
    let fingerprint = hdf5::orbital_fingerprint(result.orbitals.view_columns(n_doubly..n_doubly + n_active).get_data());
    let ci = result.ci.as_ref().map(|ci| hdf5::CiBlock {
        csfs: ci.csfs,
        two_s: ci.two_s,
        two_ms: ci.two_ms,
        n_electrons: ci.n_electrons,
        n_orbitals: ci.n_orbitals,
        roots: ci.roots,
        dimension: ci.dimension,
        keys: ci.keys.clone(),
        coefficients: ci.coefficients.clone(),
        fingerprint,
    });
    let data = hdf5::McscfFile {
        energy: result.energy,
        orbitals: &orbitals,
        type_indices: &result.type_indices,
        n_active_electrons: n_electrons - 2 * n_doubly,
        multiplicity,
        iterations: result.iterations,
        root_energies: &root_energies,
        weights: &result.weights,
        densities: &densities,
        spin_densities: &spin_densities,
        ci: ci.as_ref(),
    };
    report::timed(phases::FINAL_FILE, || hdf5::write_mcscf(path, &system.ctx, &data))
}

/// Each state's AO densities from the final orbitals: total `2 C_I C_I^T + C_A gamma C_A^T` (frozen and inactive
/// doubly occupied) and spin `C_A gamma_s C_A^T`, for the population analyses. One-shot.
fn state_densities(result: &mcscf::McscfResult) -> Vec<properties::AoDensity> {
    let c = &result.orbitals;
    let n_doubly = result.type_indices.iter().filter(|&&t| t == 'F' || t == 'I').count();
    let n_active = result.type_indices.iter().filter(|&&t| t == '2').count();
    let doubly = c.view_columns(0..n_doubly);
    let active = c.view_columns(n_doubly..n_doubly + n_active);
    let mut inactive = doubly.matmul(&doubly.view_transposed());
    inactive.scale_in_place(2.0);
    let in_ao = |gamma: &Matrix<f64>| active.matmul(gamma).matmul(&active.view_transposed());
    result
        .analyses
        .iter()
        .map(|analysis| {
            let mut total = in_ao(&analysis.gamma);
            total.add_in_place(&inactive);
            let spin_largest = analysis.spin_gamma.get_data().iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let spin = if spin_largest < 1e-12 { properties::SpinDensity::ClosedShell } else { properties::SpinDensity::Collinear(in_ao(&analysis.spin_gamma)) };
            properties::AoDensity { total, spin }
        })
        .collect()
}

/// The polarization state slots a CASCI or a CASSCF needs: one per root for state-specific polarization (one root
/// included: its loop evaluates the term per state).
pub(crate) fn casci_polarization_states(params: &CasciParameters) -> usize {
    match params.polarization {
        mcscf::Polarization::StateSpecific => params.roots,
        mcscf::Polarization::StateAveraged => 0,
    }
}

/// The overlap between the current basis (rows) and the basis a restart was written in (columns):
/// the `S_BA` of the projection in hdf5/restart.rs. Uses the current context's scratch; the old context
/// needs none.
fn overlap_with_restart_basis(ctx: &AedelstenContext, restart_basis: &AedelstenContext) -> Result<Matrix<f64>, String> {
    let mut s_ba = Matrix::<f64>::new(ctx.get_n_cont(), restart_basis.get_n_cont());
    ctx.compute_overlap_with(restart_basis, s_ba.get_data_mut()).map_err(|e| format!("cannot project the restart orbitals onto this basis: {e}"))?;
    Ok(s_ba)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::SystemArgs;
    use crate::system::{JobNeeds, Header};

    const WATER: &str = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                         Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";

    fn temp(tag: &str, extension: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("facett_stages_{}_{tag}.{extension}", std::process::id()))
    }

    /// A process's system, as `scf` or `casci` builds it: stored ERIs, everything else at its default.
    fn setup(input: &std::path::Path) -> SystemSetup {
        let args = SystemArgs { file: input.to_str().unwrap().to_string(), eri_storage_override: Some(integrals::EriStorage::Stored), ..SystemArgs::default() };
        SystemSetup::new(args).unwrap()
    }

    fn build(setup: SystemSetup) -> System {
        let header = Header { method: &[], electrons: setup.electrons(0.0), start: ("Orbitals", "test") };
        setup.build(JobNeeds::default(), &header).unwrap()
    }

    fn casci_parameters(cas: (usize, usize), roots: usize) -> CasciParameters {
        CasciParameters { cas: Some(cas), roots, ..CasciParameters::default() }
    }

    /// A CASSCF's states as an SI takes them.
    fn states(result: &mcscf::McscfResult) -> CasscfStates {
        CasscfStates::from_mcscf(result).expect("the CASSCF kept its CI vectors")
    }

    fn energies(result: &CasciResult) -> Vec<f64> {
        result.roots.iter().map(|r| r.energy).collect()
    }

    /// An SCF followed by a CASCI in one process gives the same numbers, to the bit, as an SCF that writes its
    /// orbital file and a separate `casci --orbitals` that reads it (in a system of its own); and the starting set
    /// the chain hands on is the one the file holds.
    #[test]
    fn a_chained_casci_is_the_one_run_separately_from_the_orbital_file() {
        let input = temp("chain", "inp");
        std::fs::write(&input, WATER).unwrap();
        let orbital_file = temp("chain", "scf.h5");

        let scf_setup = setup(&input);
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap();
        assert!(outcome.result.converged);
        hdf5::write_final(&orbital_file, &system.ctx, outcome.result.energy, &final_orbitals(&outcome.result)).unwrap();

        let params = casci_parameters((4, 4), 2);
        let chained_start = Start::from_scf(&outcome.result).unwrap();
        let chained = casci(&system, &params, &chained_start, 10).unwrap();

        let separate_setup = setup(&input);
        let file_start = Start::from_file(orbital_file.to_str().unwrap(), &separate_setup.ctx).unwrap();
        let separate_system = build(separate_setup);
        let separate = casci(&separate_system, &params, &file_start, 10).unwrap();

        assert_eq!(chained_start.set.orbitals.get_data(), file_start.set.orbitals.get_data());
        assert_eq!(chained_start.set.type_indices, file_start.set.type_indices);
        assert_eq!(chained_start.set.occupations, file_start.set.occupations);
        assert!(chained.converged && separate.converged);
        assert_eq!(energies(&chained), energies(&separate));
        assert_eq!(chained.core_energy, separate.core_energy);
        std::fs::remove_file(&input).ok();
        std::fs::remove_file(&orbital_file).ok();
    }

    /// A CASSCF hands the next stage what its orbital file holds: `Start::from_mcscf` equals `Start::from_file` on the
    /// `.casscf.h5` it writes (orbitals, type indices, occupations, labels, CI), so a job's chained stage and a
    /// separate run from the file start from the same thing.
    #[test]
    fn a_casscf_hands_on_what_its_file_holds() {
        let input = temp("casscf_chain", "inp");
        std::fs::write(&input, WATER).unwrap();
        let orbital_file = temp("casscf_chain", "casscf.h5");
        let scf_setup = setup(&input);
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap();
        let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((4, 4)), roots: 2, ..CasciParameters::default() }, ..Default::default() };
        let result = casscf(&mut system, &params, &Start::from_scf(&outcome.result).unwrap(), 10, None).unwrap();
        assert!(result.converged);
        write_casscf_file(&orbital_file, &system, &result, 10).unwrap();

        let chained = Start::from_mcscf(&result);
        let from_file = Start::from_file(orbital_file.to_str().unwrap(), &system.ctx).unwrap();
        let difference = chained.set.orbitals.get_data().iter().zip(from_file.set.orbitals.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(difference < 1e-13, "orbitals differ by {difference}");
        assert_eq!(chained.set.type_indices, from_file.set.type_indices);
        assert_eq!(chained.set.occupations, from_file.set.occupations);
        assert_eq!(chained.set.symmetry_labels, from_file.set.symmetry_labels);
        assert_eq!(chained.ci, from_file.ci);
        assert!(chained.ci.is_some());
        std::fs::remove_file(&input).ok();
        std::fs::remove_file(&orbital_file).ok();
    }

    /// A CASSCF checkpoints its orbitals into the restart file every macro-iteration: the last checkpoint is a start
    /// (`Start::from_file`) with the run's spaces, and a CASSCF from it reaches the same energy in fewer
    /// macro-iterations. Without checkpoints (`checkpoint = 0`) there is no file.
    #[test]
    fn a_casscf_continues_from_its_last_checkpoint() {
        let input = temp("casscf_checkpoint", "inp");
        std::fs::write(&input, WATER).unwrap();
        let final_path = temp("casscf_checkpoint", "casscf.h5");
        let restart = runtime::restart::RestartFile::for_final(&final_path);
        let scf_setup = setup(&input);
        let scf_input = prepare_scf(&scf_setup, &ScfStart::guess(GuessFock::Core)).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap();
        let tight = mcscf::OrbitalOptimization { gradient_threshold: 1e-8, energy_threshold: 1e-12, ..Default::default() };
        let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((4, 4)), ..CasciParameters::default() }, optimization: tight, ..Default::default() };
        let first = casscf(&mut system, &params, &Start::from_scf(&outcome.result).unwrap(), 10, Some(&restart)).unwrap();
        assert!(first.converged && first.iterations > 3, "{} macro-iterations", first.iterations);

        let from_checkpoint = Start::from_file(restart.path().to_str().unwrap(), &system.ctx).unwrap();
        assert_eq!(from_checkpoint.set.type_indices, first.type_indices);
        assert!(from_checkpoint.ci.is_none());
        let again = casscf(&mut system, &params, &from_checkpoint, 10, None).unwrap();
        assert!(again.converged && again.iterations < first.iterations, "{} against {} macro-iterations", again.iterations, first.iterations);
        assert!((again.energy - first.energy).abs() < 1e-10, "{} against {}", again.energy, first.energy);
        let restart_path = restart.path().to_path_buf();
        restart.finish();
        assert!(!restart_path.exists());

        let none = runtime::restart::RestartFile::for_final(&temp("casscf_no_checkpoint", "casscf.h5"));
        let off = mcscf::McscfParameters { optimization: mcscf::OrbitalOptimization { checkpoint: 0, ..params.optimization.clone() }, ..params.clone() };
        casscf(&mut system, &off, &Start::from_scf(&outcome.result).unwrap(), 10, Some(&none)).unwrap();
        assert!(!none.path().exists());
        std::fs::remove_file(&input).ok();
    }

    /// The restart file's name beside `final_path` (`RestartFile::for_final`).
    fn restart_name(final_path: &std::path::Path) -> String {
        runtime::restart::RestartFile::for_final(final_path).path().file_name().unwrap().to_string_lossy().into_owned()
    }

    /// An SCF's restart file: removed when the SCF converges, kept when it stops before, and a start (`start`) that
    /// continues from where it stopped.
    #[test]
    fn an_scf_keeps_its_restart_file_only_when_it_stops_early() {
        let input = temp("scf_checkpoint", "inp");
        std::fs::write(&input, WATER).unwrap();
        let final_path = temp("scf_checkpoint", "scf.h5");
        let run = |flags: &[&str], start: ScfStart| {
            let scf_setup = setup(&input);
            let scf_input = prepare_scf(&scf_setup, &start).unwrap();
            let mut system = build(scf_setup);
            let args: Vec<String> = flags.iter().map(|f| f.to_string()).collect();
            let params = SCFParameters::from_flags(&args.iter().map(String::as_str).collect::<Vec<_>>()).expect("valid SCF options");
            let files = ScfFiles { restart: runtime::restart::RestartFile::for_final(&final_path), final_path: final_path.clone() };
            scf(&mut system, params, scf_input, Some(files)).unwrap().result
        };
        let restart_path = final_path.with_file_name(restart_name(&final_path));
        let converged = run(&["--max-orbital-gradient", "2e-9"], ScfStart { checkpoint: 1, ..ScfStart::guess(GuessFock::Core) });
        assert!(converged.converged && !restart_path.exists());

        let stopped = run(&["--max-orbital-gradient", "2e-9", "--max-fock-builds", "3"], ScfStart { checkpoint: 1, ..ScfStart::guess(GuessFock::Core) });
        assert!(!stopped.converged && restart_path.exists());
        let start = ScfStart { start: Some(StartFrom::File(restart_path.to_str().unwrap().to_string())), ..ScfStart::default() };
        let continued = run(&["--max-orbital-gradient", "2e-9"], start);
        assert!(continued.converged && (continued.energy - converged.energy).abs() < 1e-9);
        assert!(!restart_path.exists());
        std::fs::remove_file(&input).ok();
        std::fs::remove_file(&final_path).ok();
    }

    /// The SI after an SA-CASSCF reads the CASSCF's CI vectors back by key into an engine of its own: its
    /// diagonal densities are the CASSCF's own state densities, its transition densities have zero trace (the states
    /// are orthogonal: `sum_t <I|E_tt|J> = N <I|J>`), and the oscillator strengths are OpenMolcas RASSI's (SA-CASSCF
    /// with four roots, inactive 3, ras2 4, nosym; Molcas prints those from 1e-5 up).
    #[test]
    fn the_state_interaction_after_an_sa_casscf_reads_its_states() {
        use aedelsten::arrays::array3d::Array3DTrait;
        let input = temp("state_interaction_after", "inp");
        std::fs::write(&input, WATER).unwrap();
        let scf_setup = setup(&input);
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap();
        let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((4, 4)), roots: 4, ..CasciParameters::default() }, ..Default::default() };
        let result = casscf(&mut system, &params, &Start::from_scf(&outcome.result).unwrap(), 10, None).unwrap();
        assert!(result.converged);

        assert!(has_interacting_states(&result));
        let interaction = state_interaction(&mut system, &state_interaction::StateInteractionParameters::default(), &states(&result)).unwrap();
        let densities = &interaction.densities;
        assert_eq!(densities.n_states, 4);
        for i in 0..4 {
            let own = state_interaction::TransitionDensities::pair(i, i);
            let difference = densities.gamma.view_sub_matrix(own).get_data().iter().zip(result.analyses[i].gamma.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(difference < 1e-10, "state {}: its density differs from the CASSCF's by {difference}", i + 1);
            for j in i + 1..4 {
                let gamma = densities.of(i, j);
                let trace: f64 = (0..4).map(|t| gamma[(t, t)]).sum();
                assert!(trace.abs() < 1e-8, "<{}|N|{}> = {trace}", i + 1, j + 1);
            }
        }
        assert_eq!(interaction.spectrum.levels.len(), 4);
        assert_eq!(interaction.spectrum.highest_complete, Some(true), "water's fourth root is not degenerate with a fifth");
        let molcas = [((0, 1), 1.58166291e-3), ((0, 3), 2.02196845e-1), ((1, 2), 5.59454023e-2), ((1, 3), 4.90058150e-3)];
        for t in &interaction.spectrum.transitions {
            let reference = molcas.iter().find(|(pair, _)| *pair == (t.from, t.to)).map(|(_, f)| *f);
            match reference {
                Some(f) => assert!((t.f - f).abs() < 1e-5 * f, "{} -> {}: f = {} vs Molcas {f}", t.from + 1, t.to + 1, t.f),
                None => assert!(t.f < 1e-5, "{} -> {}: f = {}, below Molcas's print threshold there", t.from + 1, t.to + 1, t.f),
            }
        }

        let one_state = mcscf::McscfParameters { ci: CasciParameters { cas: Some((4, 4)), roots: 1, ..CasciParameters::default() }, ..Default::default() };
        let single = casscf(&mut system, &one_state, &Start::from_scf(&outcome.result).unwrap(), 10, None).unwrap();
        assert!(densities.spin.is_none(), "singlets: no spin densities");

        // A triplet: the spin densities at M_s = S, each state's equal to the CASSCF's own spin density.
        let triplet = mcscf::McscfParameters { ci: CasciParameters { cas: Some((4, 4)), roots: 2, multiplicity: Some(3), ..CasciParameters::default() }, ..Default::default() };
        let result_t = casscf(&mut system, &triplet, &Start::from_scf(&outcome.result).unwrap(), 10, None).unwrap();
        assert!(result_t.converged);
        let interaction_t = state_interaction(&mut system, &state_interaction::StateInteractionParameters::default(), &states(&result_t)).unwrap();
        let spin = interaction_t.densities.spin.as_ref().expect("a triplet has spin densities");
        for i in 0..2 {
            let own = spin.view_sub_matrix(state_interaction::TransitionDensities::pair(i, i));
            let difference = own.get_data().iter().zip(result_t.analyses[i].spin_gamma.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(difference < 1e-10, "triplet state {}: its spin density differs from the CASSCF's by {difference}", i + 1);
        }
        assert!(!has_interacting_states(&single), "no automatic SI for one state");
        let e = state_interaction(&mut system, &state_interaction::StateInteractionParameters::default(), &states(&single)).err().expect("an error for one state");
        assert!(e.contains("one state"), "{e}");
        std::fs::remove_file(&input).ok();
    }

    /// A degenerate level, end to end: H3+ in an equilateral triangle (STO-3G), CAS(2,3) over every orbital, a full CI
    /// whose orbital rotations are redundant, so its E' pair is exactly degenerate whatever the state averaging. Two
    /// roots (the ground state and one E' component): the highest level is reported incomplete. Three: complete, the
    /// pair is one level, and its absorption is in plane (f_z = 0) and does not depend on how the CI mixed the pair.
    #[test]
    fn a_degenerate_level_cut_by_the_state_averaging_is_reported_incomplete() {
        let (r, half) = (1.65 / 3f64.sqrt(), 0.5 * 1.65);
        let h3 = format!(
            "Basis set\n    H.STO-3G\n    H1 {r:.15} 0.0 0.0\n    H2 {:.15} {half:.15} 0.0\n    H3 {:.15} {:.15} 0.0\nEnd of Basis\n",
            -0.5 * r,
            -0.5 * r,
            -half
        );
        let input = temp("degenerate_level", "inp");
        std::fs::write(&input, h3).unwrap();
        let scf_setup = setup(&input);
        let scf_params = SCFParameters::from_flags(&["--charge", "1"]).expect("valid SCF options");
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, scf_params, scf_input, None).unwrap();
        assert!(outcome.result.converged);
        let start = Start::from_scf(&outcome.result).unwrap();
        let mut run = |roots: usize| {
            let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((2, 3)), roots, charge: 1, ..CasciParameters::default() }, ..Default::default() };
            let result = casscf(&mut system, &params, &start, 2, None).unwrap();
            assert!(result.converged);
            let interaction = state_interaction(&mut system, &state_interaction::StateInteractionParameters::default(), &states(&result)).unwrap();
            (result, interaction)
        };

        let (cut, interaction) = run(2);
        assert!(cut.next_root_energy.is_some_and(|next| (next - cut.states[1].energy).abs() < 1e-8), "the E' partner: {:?}", cut.next_root_energy);
        assert_eq!(interaction.spectrum.levels.len(), 2);
        assert_eq!(interaction.spectrum.highest_complete, Some(false));

        let (whole, interaction) = run(3);
        let spectrum = &interaction.spectrum;
        assert_eq!(spectrum.levels.len(), 2, "{:?}", spectrum.levels);
        assert_eq!(spectrum.levels[1].states, 1..3);
        assert_eq!(spectrum.highest_complete, Some(true));
        let t = &spectrum.transitions[0];
        assert!(t.f > 1e-3 && t.f_xyz[2].abs() < 1e-10 * t.f, "A1' -> E' in plane: {t:?}");
        assert!((t.f_xyz[0] - t.f_xyz[1]).abs() < 1e-8 * t.f, "x and y alike for the whole pair: {t:?}");
        assert!((whole.states[1].energy - whole.states[2].energy).abs() < 1e-8);
        std::fs::remove_file(&input).ok();
    }

    /// A degenerate level through PT2: H3+ in an equilateral triangle (cc-pVDZ, D3h), SA-3 CASSCF(2,3) over the a1' and
    /// the e' pair, so its E' level is exactly degenerate and its two roots are some mixture of the level's components.
    /// With `symmetrize` each root's own Fock operator is projected onto the group's totally symmetric part, so
    /// the pair's CASPT2 and PC-NEVPT2 energies agree and MS/QD couples it to nothing; the natural orbitals are
    /// labelled by irrep. Without it (the default) the pair splits: its roots are aligned components (the
    /// CASSCF's), not images of each other.
    #[test]
    fn the_components_of_a_degenerate_level_get_one_pt2_energy() {
        let (r, half) = (1.65 / 3f64.sqrt(), 0.5 * 1.65);
        let h3 = format!(
            "Basis set\n    H.cc-pVDZ\n    H1 {r:.15} 0.0 0.0\n    H2 {:.15} {half:.15} 0.0\n    H3 {:.15} {:.15} 0.0\nEnd of Basis\n",
            -0.5 * r,
            -0.5 * r,
            -half
        );
        let input = temp("degenerate_pt2", "inp");
        std::fs::write(&input, h3).unwrap();
        let args = SystemArgs { file: input.to_str().unwrap().to_string(), eri_storage_override: Some(integrals::EriStorage::Stored), symmetry: crate::cli::SymmetryChoice::Highest, ..SystemArgs::default() };
        let scf_setup = SystemSetup::new(args).unwrap();
        let scf_params = SCFParameters::from_flags(&["--charge", "1"]).expect("valid SCF options");
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, scf_params, scf_input, None).unwrap();
        assert!(outcome.result.converged);
        let start = Start::from_scf(&outcome.result).unwrap();
        let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((2, 3)), roots: 3, charge: 1, ..CasciParameters::default() }, ..Default::default() };
        let result = casscf(&mut system, &params, &start, 2, None).unwrap();
        assert!(result.converged);
        assert!((result.states[1].energy - result.states[2].energy).abs() < 1e-9, "the CASSCF's E' pair");
        // The states' irreps: A1' and the E' pair.
        let irreps = &result.point_group.as_ref().expect("D3h").state_irreps;
        assert!(irreps.len() == 3 && irreps[0].starts_with("A1") && irreps[1].starts_with('E') && irreps[2] == irreps[1], "the CASSCF's irreps: {irreps:?}");
        // The same from the run's CI vectors, as the states file writes them.
        assert_eq!(&run_irreps(&system, &states(&result)), irreps);
        let mut pt2 = rspt2::stage::Caspt2Parameters { multistate: rspt2::stage::Multistate::Ms, natural: true, ..Default::default() };
        pt2.ipea = vec![0.0];
        // Converged tightly: the test is of the symmetry, not of the solve.
        pt2.settings.residual = 1e-10;
        pt2.set("symmetrize", "true").unwrap();
        let output = caspt2(&mut system, &pt2, &states(&result)).unwrap();
        let nevpt2 = caspt2(&mut system, &rspt2::stage::Caspt2Parameters { method: rspt2::stage::Method::Nevpt2, ..pt2.clone() }, &states(&result)).unwrap();
        // Without the projection: the pair split by 8.0e-6 (CASPT2) and 6.2e-7 Eh (PC-NEVPT2), MS coupling A1' to E' by
        // 1.6e-4 Eh and QD-PC by 5.4e-5, the natural orbitals unlabelled.
        let e2 = |k: usize| (output.caspt2[0].states[k].caspt2.e2, rspt2::nevpt2::Nevpt2Result::total(&nevpt2.nevpt2[k].nevpt2.pc));
        let ((caspt2_2, pc_2), (caspt2_3, pc_3)) = (e2(1), e2(2));
        assert!((caspt2_2 - caspt2_3).abs() < 1e-10 && (pc_2 - pc_3).abs() < 1e-10, "the E' pair: CASPT2 {caspt2_2} {caspt2_3}, PC-NEVPT2 {pc_2} {pc_3}");
        // The MS and QD states keep the irreps: one A1', one E' pair.
        for states in [output.caspt2[0].multistate.as_ref().unwrap(), &nevpt2.qd_nevpt2.as_ref().unwrap().0] {
            let mut irreps = states.irreps.clone();
            irreps.sort();
            assert!(irreps.len() == 3 && irreps[0].starts_with("A1") && irreps[1].starts_with('E') && irreps[2] == irreps[1], "the multistate irreps: {:?}", states.irreps);
        }
        let ms = &output.caspt2[0].multistate.as_ref().unwrap().heff;
        let qd = &nevpt2.qd_nevpt2.as_ref().unwrap().0.heff;
        for heff in [ms, qd] {
            assert!(heff[(0, 1)].abs() < 1e-10 && heff[(0, 2)].abs() < 1e-10 && heff[(1, 2)].abs() < 1e-10, "A1' and E' uncoupled, E' diagonal: {heff:?}");
        }
        assert!([&output, &nevpt2].iter().all(|o| o.natural.as_ref().is_some_and(|natural| natural.labels.is_some())), "the natural orbitals labelled by irrep");
        // Without `symmetrize`: each root's own Fock operator, and the pair splits again.
        pt2.set("symmetrize", "false").unwrap();
        let own = caspt2(&mut system, &pt2, &states(&result)).unwrap();
        let split = (own.caspt2[0].states[1].caspt2.e2 - own.caspt2[0].states[2].caspt2.e2).abs();
        assert!(split > 1e-6, "each root's own H0: the pair split ({split:e})");
        // The CASSCF's roots are E''s aligned components, but no operation of D3h maps one onto the other (C3 turns the
        // pair by 120 degrees), so with each root's own H0 they split: as a code working in a subgroup (C2v: A1 and B2)
        // would.
        let e2 = |k: usize| own.caspt2[0].states[k].caspt2.e2;
        let (caspt2_2, caspt2_3) = (e2(1), e2(2));
        assert!((caspt2_2 - caspt2_3).abs() > 1e-6, "E' components are not images of each other: {caspt2_2} {caspt2_3}");
        std::fs::remove_file(&input).ok();
    }

    /// A T level as pure components: octahedral H6 4+ (cc-pVDZ, Oh), SA-4 CASSCF(2,4) over a1g and t1u, its 1T1u level
    /// three roots, which the CASSCF makes aligned components. C3 permutes T1u's components, so each root's PT2 is
    /// another's image: with each root's own Fock operator (without `symmetrize`) the level's CASPT2 and PC-NEVPT2
    /// energies are one and MS couples nothing (the CASSCF's roots as the CI gave them split by 5e-4 Eh and coupled by
    /// 3.7e-5). The projected Fock operator also gives one energy, a different one (the level's H0, not each
    /// component's own: 2e-3 Eh lower).
    #[test]
    fn a_t_level_of_pure_components_gets_one_pt2_energy() {
        use aedelsten::arrays::array3d::Array3DTrait;
        let r = 1.8;
        let h6 = format!(
            "Basis set\n    H.cc-pVDZ\n    H1 {r} 0.0 0.0\n    H2 -{r} 0.0 0.0\n    H3 0.0 {r} 0.0\n    H4 0.0 -{r} 0.0\n    H5 0.0 0.0 {r}\n    H6 0.0 0.0 -{r}\nEnd of Basis\n"
        );
        let input = temp("t_level", "inp");
        std::fs::write(&input, h6).unwrap();
        let args = SystemArgs { file: input.to_str().unwrap().to_string(), eri_storage_override: Some(integrals::EriStorage::Stored), symmetry: crate::cli::SymmetryChoice::Highest, ..SystemArgs::default() };
        let scf_setup = SystemSetup::new(args).unwrap();
        let scf_params = SCFParameters::from_flags(&["--charge", "4"]).expect("valid SCF options");
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, scf_params, scf_input, None).unwrap();
        let start = Start::from_scf(&outcome.result).unwrap();
        let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((2, 4)), roots: 4, charge: 4, ..CasciParameters::default() }, ..Default::default() };
        let result = casscf(&mut system, &params, &start, 2, None).unwrap();
        assert!(result.converged && (result.states[1].energy - result.states[3].energy).abs() < 1e-9, "the T1u level");
        // The CASSCF's analyses are of its rotated roots: each state's density, from the stored vectors, its own.
        let interaction = state_interaction(&mut system, &state_interaction::StateInteractionParameters::default(), &states(&result)).unwrap();
        for i in 0..4 {
            let own = state_interaction::TransitionDensities::pair(i, i);
            let difference = interaction.densities.gamma.view_sub_matrix(own).get_data().iter().zip(result.analyses[i].gamma.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(difference < 1e-10, "state {}: its density differs from the CASSCF's analysis by {difference}", i + 1);
        }
        // A CASCI in the CASSCF's orbitals makes the same components: the level's natural occupations one set.
        let casci_result = casci(&system, &params.ci, &Start::from_mcscf(&result), 2).unwrap();
        let occupations = |k: usize| casci_result.roots[k].natural_occupations.clone();
        for k in 2..4 {
            let difference = occupations(k).iter().zip(occupations(1)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(difference < 1e-8, "CASCI root {}: its occupations differ from root 2's by {difference}", k + 1);
        }
        let mut run = |symmetrize: &str| {
            let mut pt2 = rspt2::stage::Caspt2Parameters { multistate: rspt2::stage::Multistate::Ms, ..Default::default() };
            pt2.settings.residual = 1e-10;
            pt2.set("symmetrize", symmetrize).unwrap();
            let out = caspt2(&mut system, &pt2, &states(&result)).unwrap();
            let nevpt2 = caspt2(&mut system, &rspt2::stage::Caspt2Parameters { method: rspt2::stage::Method::Nevpt2, ..pt2 }, &states(&result)).unwrap();
            let e2: Vec<f64> = out.caspt2[0].states.iter().map(|s| s.caspt2.e2).collect();
            let pc: Vec<f64> = nevpt2.nevpt2.iter().map(|s| rspt2::nevpt2::Nevpt2Result::total(&s.nevpt2.pc)).collect();
            (e2, pc, out.caspt2[0].multistate.as_ref().unwrap().heff.clone())
        };
        let spread = |values: &[f64]| values[1..].iter().fold(0.0f64, |m, v| m.max((v - values[1]).abs()));
        let largest_coupling = |heff: &Matrix<f64>| (0..4).flat_map(|i| (0..4).map(move |j| (i, j))).filter(|(i, j)| i != j).fold(0.0f64, |m, (i, j)| m.max(heff[(i, j)].abs()));
        let (e2, pc, heff) = run("false");
        assert!(spread(&e2) < 1e-10 && spread(&pc) < 1e-10 && largest_coupling(&heff) < 1e-10, "pure components: {e2:?} {pc:?}, coupled {:e}", largest_coupling(&heff));
        let (e2_projected, _, heff) = run("true");
        assert!(spread(&e2_projected) < 1e-10 && largest_coupling(&heff) < 1e-10);
        assert!((e2_projected[1] - e2[1]).abs() > 1e-3, "the level's H0 is another method: {} and {}", e2_projected[1], e2[1]);
        std::fs::remove_file(&input).ok();
    }

    /// One-electron SOC, physically: the hydrogen-like ion Ne9+ (point nucleus, decontracted ANO-RCC 14s9p) after an
    /// SA-CASSCF of its electron over 1s, 2s and 2p, and the SO states of the five doublets. The 2p splits into a
    /// fourfold 2p3/2 above a twofold 2p1/2, each exactly degenerate (Wigner-Eckart, the M_s phases), by 0.0166199 Eh:
    /// Dirac in the same basis (PySCF, four-component) 0.0166313 (-0.07%: sf-X2C with one-electron SO lacks the
    /// j-dependent radial relaxation); Dirac in the basis limit 0.0166966; Breit-Pauli Z^4 alpha^2 / 32 0.0166410.
    ///
    /// The intensities with the picture-changed dipole (scalar part and spin part) are pinned to the same model built
    /// independently from PySCF's own integrals (an independent script: sf-X2C decoupling, the spin parts of
    /// `(sigma.p)V(sigma.p)` and `(sigma.p)r(sigma.p)` from its spinor integrals, SO-SI over the same five orbitals):
    /// f(1s -> 2p1/2) 0.1380769054, f(1s -> 2p3/2) 0.2771063056, line-strength ratio 2.0060103267; without the spin
    /// part 0.1383534653 and 0.2768294157 (ratio exactly 2). Dirac in the same basis: 0.1383695 and 0.2768131, ratio
    /// 1.99965, which the same model diagonalized in the whole basis reproduces (the relaxation again).
    #[test]
    fn the_fine_structure_of_a_hydrogen_like_ion() {
        let input = temp("hydrogen_like", "inp");
        std::fs::write(&input, "Basis set\n    Ne.ANO-RCC...2s1p\n    Ne1 0.0 0.0 0.0\nEnd of Basis\n").unwrap();
        let args = SystemArgs {
            file: input.to_str().unwrap().to_string(),
            eri_storage_override: Some(integrals::EriStorage::Stored),
            x2c: true,
            x2c_picture_change: integrals::X2COptions { spin_orbit: true, ..Default::default() },
            nucleus: Some(crate::cli::Nucleus::Point),
            contraction: aedelsten::ContractionType::Primitive,
            ..SystemArgs::default()
        };
        let scf_setup = SystemSetup::new(args).unwrap();
        let scf_params = SCFParameters::from_flags(&["--charge", "9", "--multiplicity", "2", "--unrestricted"]).expect("valid SCF options");
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let header = Header { method: &[], electrons: scf_setup.electrons(9.0), start: ("Orbitals", "test") };
        let mut system = scf_setup.build(JobNeeds::default(), &header).unwrap();
        assert!(system.integrals.spin_orbit.is_some(), "spin-orbit gives the spin-orbit planes");
        let outcome = scf(&mut system, scf_params, scf_input, None).unwrap();
        assert!(outcome.result.converged);
        let params = mcscf::McscfParameters {
            ci: CasciParameters { cas: Some((1, 5)), roots: 5, multiplicity: Some(2), charge: 9, ..CasciParameters::default() },
            ..Default::default()
        };
        let result = casscf(&mut system, &params, &Start::from_scf(&outcome.result).unwrap(), 1, None).unwrap();
        assert!(result.converged);
        let interaction = state_interaction(&mut system, &state_interaction::StateInteractionParameters::default(), &states(&result)).unwrap();
        let so = interaction.spin_orbit.expect("SO states for doublets");
        assert_eq!(so.energies.len(), 10);

        // The 2p roots: the three spin-free states within 1e-8 Eh of each other.
        let e: Vec<f64> = result.states.iter().map(|s| s.energy).collect();
        let p: Vec<usize> = (0..5).filter(|&i| (0..5).filter(|&j| (e[i] - e[j]).abs() < 1e-8).count() == 3).collect();
        assert_eq!(p.len(), 3, "a threefold 2p among {e:?}");
        // The SO states made of them, ascending: 2p1/2 (two), then 2p3/2 (four).
        let of_p: Vec<f64> = (0..10).filter(|&k| p.iter().map(|&i| so.weights[(i, k)]).sum::<f64>() > 0.5).map(|k| so.energies[k]).collect();
        assert_eq!(of_p.len(), 6, "six SO states from the 2p: {:?}", so.energies);
        let spread = |group: &[f64]| group.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x)) - group.iter().fold(f64::INFINITY, |m, &x| m.min(x));
        assert!(spread(&of_p[..2]) < 1e-9 && spread(&of_p[2..]) < 1e-9, "2p1/2 and 2p3/2 each degenerate: {of_p:?}");
        let splitting = of_p[2] - of_p[0];
        let dirac = 0.016631343508825225;
        assert!((splitting - dirac).abs() < 2e-3 * dirac, "2p3/2 - 2p1/2 = {splitting} Eh; Dirac in this basis {dirac}");
        // The barycentre does not move: SOC shifts 2p1/2 down by twice what it shifts 2p3/2 up.
        let barycentre = (2.0 * of_p[0] + 4.0 * of_p[2]) / 6.0;
        assert!((barycentre - e[p[0]]).abs() < 1e-10, "barycentre {barycentre} vs spin-free 2p {}", e[p[0]]);

        // Intensities: 1s -> 2p spin-free (the hydrogenic 0.4162, Z-independent; here the scalar picture-changed
        // dipole), and split by SOC: the line strengths f/dE add up to the spin-free one (to second order in the
        // dipole's spin part) and stand 1 : 2 up to that spin part; the values the independent model gives; 1s -> 2s
        // dark.
        let spin_free = &interaction.spectrum;
        let level_of = |levels: &[state_interaction::Level], energy: f64| levels.iter().position(|l| (l.energy - energy).abs() < 1e-9).expect("a level at that energy");
        let to_2p = spin_free.transitions.iter().find(|t| t.from == 0 && t.to == level_of(&spin_free.levels, e[p[0]])).unwrap();
        assert!((to_2p.f - 0.4162).abs() < 0.02 * 0.4162, "spin-free f(1s -> 2p) = {}", to_2p.f);
        assert!((to_2p.f - (0.1383534653 + 0.2768294157)).abs() < 1e-6, "spin-free f(1s -> 2p) = {} vs the model's", to_2p.f);
        let (half, three_halves) = (level_of(&so.levels, of_p[0]), level_of(&so.levels, of_p[2]));
        let so_f = |to: usize| so.transitions.iter().find(|t| t.from == 0 && t.to == to).unwrap();
        let (f_half, f_three) = (so_f(half), so_f(three_halves));
        assert!((f_half.f - 0.1380769054).abs() < 1e-6 && (f_three.f - 0.2771063056).abs() < 1e-6, "f(1/2) {}, f(3/2) {}", f_half.f, f_three.f);
        let line_ratio = (f_three.f / f_three.energy) / (f_half.f / f_half.energy);
        assert!((line_ratio - 2.0060103267).abs() < 1e-6, "S(3/2)/S(1/2) = {line_ratio}");
        let conserved = f_half.f / f_half.energy + f_three.f / f_three.energy;
        assert!((conserved - to_2p.f / to_2p.energy).abs() < 1e-4 * conserved, "{conserved} vs spin-free {}", to_2p.f / to_2p.energy);
        let two_s_level = level_of(&so.levels, e[(0..5).find(|i| !p.contains(i) && *i != 0).unwrap()]);
        assert!(so_f(two_s_level).f < 1e-12, "1s -> 2s: {}", so_f(two_s_level).f);

        // g-tensors, exact for these pure j levels: the ground 1s Kramers pair g_e, isotropic (the run's own report);
        // 2p1/2 the Lande 4/3 - g_e/3 and 2p3/2 (pseudospin 3/2) 2/3 + g_e/3. The orbital part only comes out right
        // with L and S in the conventions H_SO used to form the j levels (L with the wrong sign gives 2.0008 for
        // 2p1/2).
        use aedelsten::arrays::array3d::Array3DTrait;
        use aedelsten::arrays::matrix::MatrixMath;
        let g_e = state_interaction::soc::G_ELECTRON;
        let ground = so.g_tensor.as_ref().expect("the ground doublet's g-tensor");
        assert!(ground.g.iter().all(|g| (g - g_e).abs() < 1e-9), "1s: {:?}", ground.g);
        let orbitals_active = result.orbitals.view_columns(0..5).to_owned();
        let planes = properties::angular_momentum_integrals(&system.ctx, [0.0; 3]).unwrap();
        let a_active = planes.each_ref().map(|plane| plane.congruence_transform(&orbitals_active));
        let angular = |i: usize, j: usize| -> [f64; 3] {
            let gamma = interaction.densities.gamma.view_sub_matrix(state_interaction::TransitionDensities::pair(i, j));
            a_active.each_ref().map(|a| a.frobenius_inner(&gamma))
        };
        let first_of = |energy: f64| so.energies.iter().position(|&x| (x - energy).abs() < 1e-9).unwrap();
        let half = so.g_tensor(angular, |i, j| if i == j { 1.0 } else { 0.0 }, 1, first_of(of_p[0]), [0.0; 3]).unwrap();
        let three_halves = so.g_tensor(angular, |i, j| if i == j { 1.0 } else { 0.0 }, 3, first_of(of_p[2]), [0.0; 3]).unwrap();
        for (label, g, expected) in [("2p1/2", &half.g, 4.0 / 3.0 - g_e / 3.0), ("2p3/2", &three_halves.g, 2.0 / 3.0 + g_e / 3.0)] {
            assert!(g.iter().all(|x| (x - expected).abs() < 1e-8), "{label}: g {g:?}, Lande {expected}");
        }
        let cited = instrumentation::citations();
        assert!(cited.iter().any(|r| r.reference.doi() == Some("10.1063/1.4739763")), "the g-tensor cites its reference");
        std::fs::remove_file(&input).ok();
    }

    /// States of two runs, end to end: water (STO-3G, X2C with SOC), a triplet and a singlet SA-CASSCF(4,4) of two
    /// roots each, coupled by spin-orbit coupling through their biorthonormalized orbitals (`state_interaction_runs`).
    /// The SO states are the same with the runs in either order (bra and ket swap in every coupling between them, the
    /// biorthonormalization runs the other way), and there are 2 x 3 + 2 of them.
    #[test]
    fn spin_orbit_states_of_two_runs_do_not_depend_on_their_order() {
        let input = temp("two_runs", "inp");
        std::fs::write(&input, WATER).unwrap();
        let args = SystemArgs {
            file: input.to_str().unwrap().to_string(),
            eri_storage_override: Some(integrals::EriStorage::Stored),
            x2c: true,
            x2c_picture_change: integrals::X2COptions { spin_orbit: true, ..Default::default() },
            ..SystemArgs::default()
        };
        let scf_setup = SystemSetup::new(args).unwrap();
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap();
        let start = Start::from_scf(&outcome.result).unwrap();
        let mut run = |multiplicity: usize| {
            let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((4, 4)), roots: 2, multiplicity: Some(multiplicity), ..CasciParameters::default() }, ..Default::default() };
            let result = casscf(&mut system, &params, &start, 10, None).unwrap();
            assert!(result.converged);
            result
        };
        let (triplet, singlet) = (run(3), run(1));
        let params = state_interaction::StateInteractionParameters::default();
        let forward = state_interaction_runs(&mut system, &params, &[states(&triplet), states(&singlet)]).unwrap().spin_orbit.unwrap().energies;
        let backward = state_interaction_runs(&mut system, &params, &[states(&singlet), states(&triplet)]).unwrap().spin_orbit.unwrap().energies;
        assert_eq!(forward.len(), 8);
        for (k, (x, y)) in forward.iter().zip(&backward).enumerate() {
            assert!((x - y).abs() < 1e-11, "SO state {k}: {x} (triplet run first) vs {y} (singlet run first)");
        }
        std::fs::remove_file(&input).ok();
    }

    /// An SI of runs from files is the SI of the same runs in the job: water (STO-3G, X2C with SOC), a triplet and a
    /// singlet SA-CASSCF(4,3) of two roots, each with QD-NEVPT2, each CASSCF's orbital file and its `.pt2.h5`
    /// (`write_pt2_file`) written; the runs read from the PT2 files with QD-SC energies (`si_run_from_file`) carry the
    /// energies and CI vectors of those taken in memory (`pt2_energies`, `with_pt2_energies`), and their SO states are
    /// the same. A CASSCF's file serves for CASSCF energies and is refused for NEVPT2 ones.
    #[test]
    fn an_si_of_pt2_files_is_the_si_of_the_runs_in_the_job() {
        use state_interaction::Energies;
        let input = temp("pt2_files", "inp");
        std::fs::write(&input, WATER).unwrap();
        let args = SystemArgs {
            file: input.to_str().unwrap().to_string(),
            eri_storage_override: Some(integrals::EriStorage::Stored),
            x2c: true,
            x2c_picture_change: integrals::X2COptions { spin_orbit: true, ..Default::default() },
            ..SystemArgs::default()
        };
        let scf_setup = SystemSetup::new(args).unwrap();
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap();
        let start = Start::from_scf(&outcome.result).unwrap();
        let nevpt2 = rspt2::stage::Caspt2Parameters { method: rspt2::stage::Method::Nevpt2, multistate: rspt2::stage::Multistate::Ms, ..Default::default() };
        let mut in_job = Vec::new();
        let mut files = Vec::new();
        for multiplicity in [3, 1] {
            let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((4, 3)), roots: 2, multiplicity: Some(multiplicity), ..CasciParameters::default() }, ..Default::default() };
            let result = casscf(&mut system, &params, &start, 10, None).unwrap();
            assert!(result.converged);
            let casscf_file = temp(&format!("pt2_files_{multiplicity}"), "casscf.h5");
            let pt2_file = temp(&format!("pt2_files_{multiplicity}"), "pt2.h5");
            write_casscf_file(&casscf_file, &system, &result, 10).unwrap();
            let output = caspt2(&mut system, &nevpt2, &states(&result)).unwrap();
            write_pt2_file(&pt2_file, &casscf_file, &output).unwrap();
            in_job.push(with_pt2_energies(&states(&result), &pt2_energies(&output, Energies::ScNevpt2).unwrap(), Energies::ScNevpt2).unwrap().0);
            files.push((casscf_file, pt2_file));
        }
        let read = |path: &std::path::Path, ctx: &AedelstenContext, energies: Energies| si_run_from_file(path.to_str().unwrap(), ctx, energies);
        let from_files: Vec<CasscfStates> = files.iter().map(|(_, pt2)| read(pt2, &system.ctx, Energies::ScNevpt2).unwrap().0).collect();
        for (a, b) in in_job.iter().zip(&from_files) {
            assert_eq!(a.energies, b.energies);
            assert_eq!(a.ci.coefficients, b.ci.coefficients);
            assert_eq!(a.type_indices, b.type_indices);
        }
        let params = state_interaction::StateInteractionParameters { energies: Energies::ScNevpt2, ..Default::default() };
        let so = |runs: &[CasscfStates], system: &mut System| state_interaction_runs(system, &params, runs).unwrap().spin_orbit.unwrap().energies;
        let (expected, got) = (so(&in_job, &mut system), so(&from_files, &mut system));
        assert_eq!(expected.len(), 2 * 3 + 2);
        for (k, (x, y)) in expected.iter().zip(&got).enumerate() {
            assert!((x - y).abs() < 1e-11, "SO state {k}: {x} in the job vs {y} from the files");
        }
        let (casscf_file, _) = &files[0];
        assert!(read(casscf_file, &system.ctx, Energies::Casscf).is_ok());
        let e = read(casscf_file, &system.ctx, Energies::ScNevpt2).err().expect("no NEVPT2 energies in a CASSCF's file");
        assert!(e.contains("has no SC-NEVPT2 energies"), "{e}");
        for (casscf_file, pt2_file) in &files {
            std::fs::remove_file(casscf_file).ok();
            std::fs::remove_file(pt2_file).ok();
        }
        std::fs::remove_file(&input).ok();
    }

    /// Two runs of one spin, end to end: water (STO-3G), two singlet SA-CASSCF(4,4) runs of two and three roots (their
    /// orbitals differ), the spin-free states over both. Variational: the lowest lies at or below each run's lowest.
    /// And the integrals between the runs are the same from the stored tensor and from a direct walk (the direct path's
    /// K of a non-symmetric density, given transposed, and its mixed active integrals).
    #[test]
    fn runs_of_one_spin_are_coupled_alike_with_stored_and_direct_integrals() {
        let input = temp("one_spin_runs", "inp");
        std::fs::write(&input, WATER).unwrap();
        let singlets = |storage: integrals::EriStorage| -> (Vec<f64>, f64) {
            let args = SystemArgs { file: input.to_str().unwrap().to_string(), eri_storage_override: Some(storage), ..SystemArgs::default() };
            let scf_setup = SystemSetup::new(args).unwrap();
            let scf_start = ScfStart::guess(GuessFock::Core);
            let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
            let mut system = build(scf_setup);
            let outcome = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap();
            let start = Start::from_scf(&outcome.result).unwrap();
            // Converged tightly: a state-averaged run fixes each root's energy only to first order in its gradient, and
            // the comparison is of the integrals, not of where the two runs stopped.
            let tight = mcscf::OrbitalOptimization { gradient_threshold: 1e-8, energy_threshold: 1e-12, ..Default::default() };
            let mut run = |roots: usize| {
                let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((4, 4)), roots, ..CasciParameters::default() }, optimization: tight.clone(), ..Default::default() };
                casscf(&mut system, &params, &start, 10, None).unwrap()
            };
            let (two, three) = (run(2), run(3));
            let lowest_run = two.states[0].energy.min(three.states[0].energy);
            let result = state_interaction_runs(&mut system, &state_interaction::StateInteractionParameters::default(), &[states(&two), states(&three)]).unwrap();
            (result.spin_free[0].energies.clone(), lowest_run)
        };
        let ((stored, lowest_run), (direct, _)) = (singlets(integrals::EriStorage::Stored), singlets(integrals::EriStorage::Direct));
        assert!(stored[0] <= lowest_run + 1e-10, "SI lowest {} above a run's lowest {lowest_run}", stored[0]);
        assert_eq!(stored.len(), direct.len());
        for (k, (x, y)) in stored.iter().zip(&direct).enumerate() {
            assert!((x - y).abs() < 1e-7, "singlet {k}: stored {x} vs direct {y}");
        }
        std::fs::remove_file(&input).ok();
    }

    /// Three charged, isotropically polarizable sites around the water (Bohr; charge, then polarizability).
    const SITES: &str = "3 Bohr 0 1\n 6.0 0.0 0.0 0.3 4.0\n -6.0 0.0 0.0 -0.3 4.0\n 0.0 0.0 -6.0 0.2 3.0\n";

    /// `SITES` moved off the molecule's planes: the water in them keeps no symmetry.
    const SITES_ASYMMETRIC: &str = "3 Bohr 0 1\n 6.0 0.7 0.4 0.3 4.0\n -6.0 -0.5 0.0 -0.3 4.0\n 0.8 1.0 -6.0 0.2 3.0\n";

    /// The water with `SITES` as external charges (-x) and polarizable sites (-p), with `polarization_states` state
    /// slots (and the response's batch if `response`), after a polarizable RHF from the core guess.
    fn polarizable_scf(tag: &str, polarization_states: usize, response: bool) -> (System, SCFResult, [std::path::PathBuf; 2]) {
        polarizable_scf_in(tag, SITES, polarization_states, response)
    }

    /// `polarizable_scf` with the sites of `sites_file` (an xfield file's text).
    fn polarizable_scf_in(tag: &str, sites_file: &str, polarization_states: usize, response: bool) -> (System, SCFResult, [std::path::PathBuf; 2]) {
        polarizable_scf_with(tag, sites_file, polarization_states, response, |_| {})
    }

    /// `polarizable_scf_in` with the system's flags changed by `configure` (ERI storage, symmetry).
    fn polarizable_scf_with(tag: &str, sites_file: &str, polarization_states: usize, response: bool, configure: impl FnOnce(&mut SystemArgs)) -> (System, SCFResult, [std::path::PathBuf; 2]) {
        let input = temp(tag, "inp");
        let sites = temp(tag, "xfield");
        std::fs::write(&input, WATER).unwrap();
        std::fs::write(&sites, sites_file).unwrap();
        let sites_path = sites.to_str().unwrap().to_string();
        let mut args = SystemArgs {
            file: input.to_str().unwrap().to_string(),
            eri_storage_override: Some(integrals::EriStorage::Stored),
            xfield: Some(sites_path.clone()),
            polarizable: Some(sites_path),
            ..SystemArgs::default()
        };
        configure(&mut args);
        let setup = SystemSetup::new(args).unwrap();
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&setup, &scf_start).unwrap();
        let header = Header { method: &[], electrons: setup.electrons(0.0), start: ("Orbitals", "test") };
        let mut system = setup.build(JobNeeds { polarization_states, polarization_response: response, ..JobNeeds::default() }, &header).unwrap();
        assert!(system.ctx.has_polarization());
        let result = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap().result;
        assert!(result.converged);
        (system, result, [input, sites])
    }

    /// `SITES` as a potential file (`pe-potential`): charges and the same isotropic polarizabilities, in bohr.
    const SITES_POT: &str = "@COORDINATES\n3\nAU\nX 6.0 0.0 0.0\nX -6.0 0.0 0.0\nX 0.0 0.0 -6.0\n@MULTIPOLES\nORDER 0\n3\n1 0.3\n2 -0.3\n3 0.2\n\
        @POLARIZABILITIES\nORDER 1 1\n3\n1 4.0 0 0 4.0 0 4.0\n2 4.0 0 0 4.0 0 4.0\n3 3.0 0 0 3.0 0 3.0\n";

    /// The sites from a potential file give the polarizable RHF of the same sites from an xfield file; the converted
    /// file in the scratch area serves as both -x and -p and is removed once the system is built.
    #[test]
    fn a_potential_file_gives_the_polarizable_scf_of_its_xfield() {
        let (_, from_xfield, files) = polarizable_scf("pe_xfield", 0, false);
        let input = temp("pe_pot", "inp");
        let pot = temp("pe_pot", "pot");
        std::fs::write(&input, WATER).unwrap();
        std::fs::write(&pot, SITES_POT).unwrap();
        let args = SystemArgs {
            file: input.to_str().unwrap().to_string(),
            eri_storage_override: Some(integrals::EriStorage::Stored),
            pot: Some(pot.to_str().unwrap().to_string()),
            ..SystemArgs::default()
        };
        let setup = SystemSetup::new(args).unwrap();
        let converted = setup.args.xfield.clone().expect("the converted multipoles");
        assert_eq!(setup.args.polarizable.as_deref(), Some(converted.as_str()));
        assert!(std::path::Path::new(&converted).exists());
        let scf_input = prepare_scf(&setup, &ScfStart::guess(GuessFock::Core)).unwrap();
        let header = Header { method: &[], electrons: setup.electrons(0.0), start: ("Orbitals", "test") };
        let mut system = setup.build(JobNeeds::default(), &header).unwrap();
        assert!(!std::path::Path::new(&converted).exists(), "{converted} left behind");
        let from_pot = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap().result;
        assert!((from_pot.energy - from_xfield.energy).abs() < 1e-10, "{} against {}", from_pot.energy, from_xfield.energy);
        files.iter().chain([&input, &pot]).for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// A polarizable CAS(2,1) in polarizable-RHF orbitals is one determinant, the SCF's: its density is the SCF
    /// density, so the environment it polarizes is the SCF's, and its energy (CI energy in h1 + V, minus tr(D V),
    /// plus E_ind) is the polarizable SCF energy. Pins the driver's wiring of the induction into the CASCI and the
    /// energy expression against an independent implementation (the SCF's).
    #[test]
    fn a_polarizable_one_determinant_casci_is_the_polarizable_scf() {
        let (system, result, files) = polarizable_scf("pe_scf", 1, false);
        let start = Start::from_scf(&result).unwrap();
        for polarization in [mcscf::Polarization::StateAveraged, mcscf::Polarization::StateSpecific] {
            let params = CasciParameters { polarization, residual_threshold: 1e-10, ..casci_parameters((2, 1), 1) };
            let casci_result = casci(&system, &params, &start, 10).unwrap();
            assert!(casci_result.converged && casci_result.term_iterations > 0);
            let energy = casci_result.roots[0].energy;
            assert!((energy - result.energy).abs() < 1e-8, "{polarization:?}: CAS(2,1) {energy} vs polarizable SCF {}", result.energy);
            assert!(casci_result.roots[0].term_energy.unwrap() < 0.0, "induction lowers the energy");
        }
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// A polarizable CAS(2,1) is one determinant: from the polarizable RHF's orbitals, and from them rotated away (the
    /// HOMO with the LUMO, and HOMO-1 with LUMO+1), the polarizable CASSCF is the polarizable SCF, its energy (CI
    /// energy in h1 + V, minus tr(D V), plus E_ind) the SCF's: the induction in the MCSCF's functional against the
    /// SCF's.
    #[test]
    fn a_polarizable_one_determinant_casscf_is_the_polarizable_scf() {
        let (mut system, result, files) = polarizable_scf("pe_casscf_scf", 0, false);
        let params = mcscf::McscfParameters {
            ci: CasciParameters { residual_threshold: 1e-11, polarization_threshold: Some(1e-9), ..casci_parameters((2, 1), 1) },
            optimization: mcscf::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-8, max_iterations: 100, ..Default::default() },
            ..Default::default()
        };
        for angle in [0.0, 0.15] {
            let mut start = Start::from_scf(&result).unwrap();
            rotate(&mut start.set.orbitals, (4, 5), angle);
            rotate(&mut start.set.orbitals, (3, 6), angle);
            let cas = casscf(&mut system, &params, &start, 10, None).unwrap();
            assert!(cas.converged, "rotated by {angle}");
            assert!((cas.energy - result.energy).abs() < 1e-8, "rotated by {angle}: CASSCF(2,1) {} vs polarizable SCF {}", cas.energy, result.energy);
            let environment = cas.environment.as_ref().unwrap();
            assert!(environment.energy < 0.0 && cas.states[0].term_energy == Some(environment.energy));
            // Carried to the stages after it, with the orbitals.
            assert_eq!(Start::from_mcscf(&cas).environment.map(|e| e.energy), Some(environment.energy));
        }
        assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some("10.1063/1.4811835")), "a polarizable CASSCF cites the PE-MCSCF");
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// `c`'s columns p and q rotated by `angle` into each other (an orthogonal transformation).
    fn rotate(c: &mut Matrix<f64>, (p, q): (usize, usize), angle: f64) {
        let (cos, sin) = (angle.cos(), angle.sin());
        let (a, b) = (c.get_col(p).to_vec(), c.get_col(q).to_vec());
        for (target, (x, y)) in c.get_col_mut(p).iter_mut().zip(a.iter().zip(&b)) {
            *target = cos * x + sin * y;
        }
        for (target, (x, y)) in c.get_col_mut(q).iter_mut().zip(a.iter().zip(&b)) {
            *target = -sin * x + cos * y;
        }
    }

    /// A polarizable CASSCF(4,3) of water among sites that leave it no symmetry is stationary in its functional (the
    /// states' <H0> plus E_ind of their density): the polarizable CASCI, self-consistent with the environment, gives
    /// its energy in its final orbitals, and in those orbitals rotated by +-delta along every inactive-active,
    /// inactive-secondary and active-secondary pair its first derivative (central difference) vanishes. Without the
    /// environment (a CASCI without the term) the derivative along some pair of each block does not: the induction
    /// moves the optimum.
    #[test]
    fn a_polarizable_casscf_is_stationary_in_its_functional() {
        let (mut system, result, files) = polarizable_scf_in("pe_casscf_fd", SITES_ASYMMETRIC, 0, false);
        let params = mcscf::McscfParameters {
            ci: CasciParameters { residual_threshold: 1e-11, polarization_threshold: Some(1e-10), ..casci_parameters((4, 3), 1) },
            optimization: mcscf::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-9, max_iterations: 200, ..Default::default() },
            ..Default::default()
        };
        let cas = casscf(&mut system, &params, &Start::from_scf(&result).unwrap(), 10, None).unwrap();
        assert!(cas.converged);
        let of = |t: char| -> Vec<usize> { (0..cas.type_indices.len()).filter(|&k| cas.type_indices[k] == t).collect() };
        let (inactive, active, secondary) = (of('I'), of('2'), of('S'));
        let ci = CasciParameters { cas: None, roots: 1, residual_threshold: 1e-12, polarization_threshold: Some(1e-11), polarization_max_iterations: 200, ..CasciParameters::default() };
        // The CASCI in the CASSCF's orbitals rotated along (p, q) by `angle`, with the environment or without it.
        let energy = |pair: (usize, usize), angle: f64, environment: bool| {
            let mut start = Start::from_mcscf(&cas);
            rotate(&mut start.set.orbitals, pair, angle);
            if environment {
                let found = casci(&system, &ci, &start, 10).unwrap();
                assert!(found.converged);
                found.roots[0].energy
            } else {
                let mut backend = system.eri_backend().unwrap();
                let found = mcscf::run_casci(&ci, &start.starting(false), 10, &system.integrals, &mut backend, &system.comm, None, None, &system.budget).unwrap();
                found.roots[0].energy
            }
        };
        assert!((energy((0, 0), 0.0, true) - cas.energy).abs() < 1e-9, "the CASCI in the final orbitals against the CASSCF's {}", cas.energy);
        let delta = 1e-3;
        for (name, lower, upper) in [("inactive-active", &inactive, &active), ("inactive-secondary", &inactive, &secondary), ("active-secondary", &active, &secondary)] {
            let mut largest_without = 0.0f64;
            for &q in lower {
                for &p in upper {
                    let slope = |environment: bool| (energy((p, q), delta, environment) - energy((p, q), -delta, environment)) / (2.0 * delta);
                    let with = slope(true);
                    assert!(with.abs() < 2e-6, "pair ({p}, {q}): dE/dkappa {with:.3e} with the environment");
                    largest_without = largest_without.max(slope(false).abs());
                }
            }
            assert!(largest_without > 1e-4, "{name}: dE/dkappa at most {largest_without:.3e} without the environment (the test needs it to move the optimum)");
        }
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// MP2 after a polarizable SCF takes the SCF's frozen dipoles, carried with its orbitals (`Start::environment`): in
    /// h1 plus their potential the SCF's orbitals are canonical and MP2 runs (E2 below zero, the density keeping the
    /// electron count); with the bare h1 the same orbitals are refused as not canonical, so the dipoles' potential is
    /// what makes them the reference's. The same orbitals without the carried dipoles (as from a file: solved for again
    /// from their density) give the same E2 to the dipole solver's tolerance.
    #[test]
    fn mp2_after_a_polarizable_scf_keeps_its_dipoles() {
        let (mut system, result, files) = polarizable_scf("pe_mp2", 0, false);
        let start = Start::from_scf(&result).unwrap();
        let carried = start.environment.as_ref().expect("the SCF's converged dipoles carried");
        assert!(carried.energy < 0.0 && carried.operator.rows() == system.integrals.h1.rows());
        let params = rspt2::mp2_stage::Mp2Parameters::default();
        let output = mp2(&mut system, &params, &start).unwrap();
        let rspt2::mp2_stage::Mp2Result::Restricted { rmp2, density, .. } = &output.result else { panic!("a restricted MP2") };
        assert!(rmp2.e2 < 0.0, "E2 {}", rmp2.e2);
        let trace: f64 = (0..density.rows()).map(|k| density[(k, k)]).sum();
        assert!((trace - 10.0).abs() < 1e-10, "electrons {trace}");
        let solved_again = Start { environment: None, ..Start::from_scf(&result).unwrap() };
        let again = mp2(&mut system, &params, &solved_again).unwrap();
        assert!((again.result.e2() - rmp2.e2).abs() < 1e-8, "E2 with the carried dipoles {} against solved again {}", rmp2.e2, again.result.e2());
        let set = &start.set;
        let reference = rspt2::mp2_stage::Mp2Reference { orbitals: &set.orbitals, type_indices: &set.type_indices, orbital_energies: &set.energies, energy: set.energy, natural: set.natural, spins: None };
        let mut backend = system.eri_backend().unwrap();
        let mut integrals = rspt2::stage::SystemIntegrals { h1: &system.integrals.h1, overlap: &system.integrals.overlap, backend: &mut backend, ctx: &system.ctx, pairwise_threshold: None };
        let e = rspt2::mp2_stage::run(&params, &reference, &mut integrals, &system.comm, &system.budget).unwrap_err();
        assert!(e.contains("not canonical"), "{e}");
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// CASPT2 and NEVPT2 after a polarizable CASSCF keep its converged dipoles: on a polarizable CAS(2,1), one
    /// determinant (the polarizable SCF's), CASPT2 is the polarizable SCF's MP2 (its Fock H0 is MP2's there), with the
    /// CASSCF's dipoles carried (`CasscfStates::environment`) and with them solved again from its density, as for a
    /// `from` file; PC- and SC-NEVPT2, which take the same F^I from h1, give the same E2 either way (Dyall's H0 keeps
    /// (tt|tt) in the active space, so they are not MP2 here). The reference energy is the CASSCF's (E_ind included).
    #[test]
    fn pt2_after_a_polarizable_casscf_keeps_its_dipoles() {
        let (mut system, result, files) = polarizable_scf("pe_pt2", 0, false);
        let scf_start = Start::from_scf(&result).unwrap();
        let mp2_output = mp2(&mut system, &rspt2::mp2_stage::Mp2Parameters::default(), &scf_start).unwrap();
        let e2_mp2 = mp2_output.result.e2();
        let params = mcscf::McscfParameters {
            ci: CasciParameters { residual_threshold: 1e-11, ..casci_parameters((2, 1), 1) },
            optimization: mcscf::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-8, max_iterations: 100, ..Default::default() },
            ..Default::default()
        };
        let cas = casscf(&mut system, &params, &scf_start, 10, None).unwrap();
        assert!(cas.converged && (cas.energy - result.energy).abs() < 1e-8);
        // An empty active space is refused, by the CASSCF and the CASCI alike (the SCF, and MP2 after it, are its).
        let empty = mcscf::McscfParameters { ci: casci_parameters((0, 0), 1), ..Default::default() };
        let e = casscf(&mut system, &empty, &scf_start, 10, None).unwrap_err();
        assert!(e.contains("no active orbitals"), "{e}");
        let e = casci(&system, &casci_parameters((0, 0), 1), &scf_start, 10).unwrap_err();
        assert!(e.contains("no active orbitals"), "{e}");
        let pt2 = rspt2::stage::Caspt2Parameters::default();
        let nevpt2_params = rspt2::stage::Caspt2Parameters { method: rspt2::stage::Method::Nevpt2, ..Default::default() };
        let carried = states(&cas);
        assert!(carried.environment.is_some());
        let solved_again = CasscfStates { environment: None, ..states(&cas) };
        let mut nevpt2_e2 = Vec::new();
        for (what, input) in [("carried", &carried), ("solved again", &solved_again)] {
            let output = caspt2(&mut system, &pt2, input).unwrap();
            let caspt2_e2 = output.caspt2[0].states[0].caspt2.e2;
            assert!((caspt2_e2 - e2_mp2).abs() < 1e-8, "{what}: CASPT2 E2 {caspt2_e2} against the polarizable MP2's {e2_mp2}");
            assert_eq!(output.caspt2[0].states[0].reference_energy, cas.states[0].energy, "{what}: the CASSCF's reference energy");
            let nevpt2_output = caspt2(&mut system, &nevpt2_params, input).unwrap();
            let nevpt2 = &nevpt2_output.nevpt2[0].nevpt2;
            nevpt2_e2.push([rspt2::nevpt2::Nevpt2Result::total(&nevpt2.pc), rspt2::nevpt2::Nevpt2Result::total(&nevpt2.sc)]);
        }
        for (k, method) in ["PC-NEVPT2", "SC-NEVPT2"].iter().enumerate() {
            let (a, b) = (nevpt2_e2[0][k], nevpt2_e2[1][k]);
            assert!(a < 0.0 && (a - b).abs() < 1e-8, "{method}: E2 {a} with the carried dipoles, {b} solved again");
        }
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// The SI after a polarizable SA-CASSCF: of its run alone, its levels are the CASSCF's states (E_ind included); of
    /// the run taken twice (one environment), the spin-free states over both are the CASSCF's again, the duplicates
    /// dropped, which holds only with the dipoles' potential in the Hamiltonian between the runs. Two singlet runs of
    /// separate polarizable CASSCFs (dipoles of their own densities) and a singlet run without its dipoles (as from a
    /// file) are refused; a triplet run with dipoles of its own goes with the singlets (no Hamiltonian between spins),
    /// each spin's states as their own run has them.
    #[test]
    fn the_state_interaction_of_a_polarizable_casscf_keeps_its_environment() {
        let (mut system, result, files) = polarizable_scf("pe_si", 0, false);
        let start = Start::from_scf(&result).unwrap();
        let sa = |roots: usize| mcscf::McscfParameters {
            ci: CasciParameters { residual_threshold: 1e-11, ..casci_parameters((4, 4), roots) },
            optimization: mcscf::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-8, max_iterations: 200, ..Default::default() },
            ..Default::default()
        };
        let cas = casscf(&mut system, &sa(3), &start, 10, None).unwrap();
        assert!(cas.converged && cas.environment.is_some());
        let run = states(&cas);
        let alone = state_interaction(&mut system, &state_interaction::StateInteractionParameters::default(), &run).unwrap();
        let level_energies: Vec<f64> = alone.spectrum.levels.iter().map(|l| l.energy).collect();
        for (level, state) in level_energies.iter().zip(&cas.states) {
            assert!((level - state.energy).abs() < 1e-10, "level {level} against the CASSCF's state {}", state.energy);
        }
        let twice = state_interaction_runs(&mut system, &state_interaction::StateInteractionParameters::default(), &[run.clone(), run.clone()]).unwrap();
        let spin_free = &twice.spin_free[0];
        assert_eq!(spin_free.dropped, 3);
        for (e, state) in spin_free.energies.iter().zip(&cas.states) {
            assert!((e - state.energy).abs() < 1e-7, "over both runs {e} against the CASSCF's state {}", state.energy);
        }
        let other = states(&casscf(&mut system, &sa(2), &start, 10, None).unwrap());
        let e = state_interaction_runs(&mut system, &state_interaction::StateInteractionParameters::default(), &[run.clone(), other]).err().unwrap();
        assert!(e.contains("other induced dipoles"), "{e}");
        let without = CasscfStates { environment: None, ..run.clone() };
        let e = state_interaction_runs(&mut system, &state_interaction::StateInteractionParameters::default(), &[run.clone(), without]).err().unwrap();
        assert!(e.contains("carries no converged dipoles"), "{e}");
        let triplet_params = mcscf::McscfParameters { ci: CasciParameters { multiplicity: Some(3), ..sa(2).ci }, ..sa(2) };
        let triplets = casscf(&mut system, &triplet_params, &start, 10, None).unwrap();
        assert!(triplets.converged);
        let triplets = states(&triplets);
        let mixed = state_interaction_runs(&mut system, &state_interaction::StateInteractionParameters::default(), &[run.clone(), run, triplets.clone()]).unwrap();
        let of_spin = |two_s: usize| mixed.spin_free.iter().find(|s| s.two_s == two_s).unwrap();
        for (e, state) in of_spin(2).energies.iter().zip(&triplets.energies) {
            assert!((e - state).abs() < 1e-10, "the triplets as their run has them: {e} against {state}");
        }
        for (e, state) in of_spin(0).energies.iter().zip(&cas.states) {
            assert!((e - state.energy).abs() < 1e-7, "the singlets over both runs: {e} against {}", state.energy);
        }
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// `SITES` made symmetric under the water's C2v (the two sites on the x axis equal): averaging the environment over
    /// the group leaves it as it is.
    const SITES_C2V: &str = "3 Bohr 0 1\n 6.0 0.0 0.0 0.3 4.0\n -6.0 0.0 0.0 0.3 4.0\n 0.0 0.0 -6.0 0.2 3.0\n";

    /// A polarizable CASSCF(4,4) and the CASPT2 after it (no secondary orbitals in STO-3G) are the same with stored and
    /// with direct ERIs (the Schwarz levels stepped, F^A from the change of the active density), and in the molecule's
    /// point group with sites that C2v maps onto each other (F^I, F^A and the dipoles' operator averaged over it change
    /// nothing): in the C2v CASSCF's orbitals the polarizable CASCI in C1 (self-consistent with its dipoles) has its
    /// energy and E_ind, and CASPT2 in C1 on its states (the dipoles of their density solved again, unaveraged) its E2.
    /// (In C1 the CASSCF itself leaves the symmetric solution, a saddle point there.)
    #[test]
    fn a_polarizable_casscf_is_the_same_with_direct_eris_and_in_its_point_group() {
        use crate::cli::SymmetryChoice;
        let params = mcscf::McscfParameters {
            ci: CasciParameters { residual_threshold: 1e-11, ..casci_parameters((4, 4), 1) },
            optimization: mcscf::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-8, max_iterations: 200, ..Default::default() },
            ..Default::default()
        };
        // The CASSCF from the system's SCF and the CASPT2 after it.
        let run = |tag: &str, storage: integrals::EriStorage, symmetry: SymmetryChoice| {
            let (mut system, result, files) = polarizable_scf_with(tag, SITES_C2V, 0, false, |args| {
                args.eri_storage_override = Some(storage);
                args.symmetry = symmetry;
            });
            let cas = casscf(&mut system, &params, &Start::from_scf(&result).unwrap(), 10, None).unwrap();
            assert!(cas.converged, "{tag}");
            let pt2 = caspt2(&mut system, &rspt2::stage::Caspt2Parameters::default(), &states(&cas)).unwrap();
            files.iter().for_each(|f| drop(std::fs::remove_file(f)));
            let grouped = orbitals::PointGroup::of(&system.ctx).is_some_and(|g| g.name() != "C1");
            (cas.clone(), [cas.energy, cas.environment.as_ref().unwrap().energy, pt2.caspt2[0].states[0].caspt2.e2], grouped)
        };
        let close = |what: &str, a: [f64; 3], b: [f64; 3]| {
            for (name, (x, y)) in ["CASSCF", "E_ind", "CASPT2 E2"].iter().zip(a.iter().zip(&b)) {
                assert!((x - y).abs() < 1e-8, "{what}: {name} {x} against {y}");
            }
        };
        let (_, stored, _) = run("pe_c1_stored", integrals::EriStorage::Stored, SymmetryChoice::C1);
        let (_, direct, _) = run("pe_c1_direct", integrals::EriStorage::Direct, SymmetryChoice::C1);
        close("direct ERIs", direct, stored);
        let (symmetric, in_group, grouped) = run("pe_c2v", integrals::EriStorage::Stored, SymmetryChoice::Highest);
        assert!(grouped, "the water's group");
        let (mut system, _, files) = polarizable_scf_with("pe_c2v_in_c1", SITES_C2V, 0, false, |args| args.symmetry = SymmetryChoice::C1);
        let ci = CasciParameters { cas: None, residual_threshold: 1e-12, polarization_threshold: Some(1e-11), polarization_max_iterations: 200, ..CasciParameters::default() };
        let casci_result = casci(&system, &ci, &Start::from_mcscf(&symmetric), 10).unwrap();
        assert!(casci_result.converged);
        let solved_again = CasscfStates { environment: None, ..states(&symmetric) };
        let pt2 = caspt2(&mut system, &rspt2::stage::Caspt2Parameters::default(), &solved_again).unwrap();
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
        let root = &casci_result.roots[0];
        close("the point group", in_group, [root.energy, root.term_energy.unwrap(), pt2.caspt2[0].states[0].caspt2.e2]);
    }

    /// The response of a polarizable CASSCF: its static polarizability alpha_zz (the CASSCF's dipoles in h1, the
    /// induced dipoles' response in the products) against the polarizable CASSCF's energies in finite fields on the
    /// electrons (`h1 + f z`, five-point, field 2e-3; the dipoles respond to the electrons' density, as in the
    /// response), water/STO-3G CASSCF(4,3) among `SITES` (their mirror plane kept along z), to 1e-5 relative; without
    /// the induced dipoles' response in the products it is 7e-4 off. The CASSCF from the SCF may stop at a higher
    /// stationary point (9 mEh above, on some machines) that a restart leaves by rounding: the reference is the CASSCF
    /// converged again from it, whose energy the zero-field point reproduces, so that the response and the finite
    /// fields see the same state.
    #[test]
    fn the_polarizable_casscf_polarizability_matches_finite_fields() {
        let (mut system, result, files) = polarizable_scf("pe_cas_alpha", 0, true);
        // The finite fields act on the electrons only: the dipole without the effective external field.
        system.eef = false;
        let params = mcscf::McscfParameters {
            ci: CasciParameters { residual_threshold: 1e-12, polarization_threshold: Some(1e-11), ..casci_parameters((4, 3), 1) },
            optimization: mcscf::OrbitalOptimization { energy_threshold: 1e-13, gradient_threshold: 1e-9, max_iterations: 400, ..Default::default() },
            ..Default::default()
        };
        let first = casscf(&mut system, &params, &Start::from_scf(&result).unwrap(), 10, None).unwrap();
        assert!(first.converged);
        let cas = casscf(&mut system, &params, &Start::from_mcscf(&first), 10, None).unwrap();
        assert!(cas.converged);
        let response_params = response::stage::ResponseParameters { roots: 0, frequencies: vec![0.0], convergence: Some(1e-8), max_iterations: 200, subspace: Some(60), degeneracy: 1e-5, first_order_densities: false, loprop: None };
        let output = response_casscf(&mut system, &response_params, &cas, &params, 10, None).unwrap();
        let alpha = output.polarizabilities[0].1[2][2];
        let dipole = properties::OneElectronOperator::electric_dipole(&system.ctx).unwrap();
        let h1 = system.integrals.h1.clone();
        let field = 2e-3;
        let e: Vec<f64> = [-2.0, -1.0, 0.0, 1.0, 2.0]
            .iter()
            .map(|k| {
                system.integrals.h1.get_data_mut().copy_from_slice(h1.get_data());
                system.integrals.h1.add_scaled_in_place(&dipole.planes[2], k * field);
                let in_field = casscf(&mut system, &params, &Start::from_mcscf(&cas), 10, None).unwrap();
                assert!(in_field.converged);
                in_field.energy
            })
            .collect();
        system.integrals.h1.get_data_mut().copy_from_slice(h1.get_data());
        assert!((e[2] - cas.energy).abs() < 1e-9, "the zero-field point {:.10} is another state than the reference {:.10}", e[2], cas.energy);
        let finite = -(-e[0] + 16.0 * e[1] - 30.0 * e[2] + 16.0 * e[3] - e[4]) / (12.0 * field * field);
        assert!((alpha - finite).abs() < 1e-5 * finite.abs(), "alpha_zz {alpha:.8} against finite fields {finite:.8}");
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// UMP2 on a UHF: the water cation's, chained and from its orbital file, gives the same E2, and each spin's density
    /// keeps its electrons (5 alpha, 4 beta); a singlet UHF of the neutral water (the RHF state) gives RMP2's E2. The
    /// UHF's Fock matrices are what the stage checks the spin orbitals against.
    #[test]
    fn ump2_on_a_uhf_chained_or_from_its_file() {
        use rspt2::mp2_stage::{Mp2Parameters, Mp2Result};
        let input = temp("ump2", "inp");
        std::fs::write(&input, WATER).unwrap();
        let scf_with = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|f| f.to_string()).collect();
            let params = SCFParameters::from_flags(&args.iter().map(String::as_str).collect::<Vec<_>>()).expect("valid SCF options");
            params
        };
        let run_scf = |params: SCFParameters| {
            let scf_setup = setup(&input);
            let scf_input = prepare_scf(&scf_setup, &ScfStart::guess(GuessFock::Core)).unwrap();
            let mut system = build(scf_setup);
            let result = scf(&mut system, params, scf_input, None).unwrap().result;
            assert!(result.converged);
            (system, result)
        };
        let e2 = |output: &rspt2::mp2_stage::Mp2Output| output.result.e2();

        let (mut system, result) = run_scf(scf_with(&["--charge", "1", "--multiplicity", "2", "--max-orbital-gradient", "2e-9"]));
        let chained = mp2(&mut system, &Mp2Parameters::default(), &Start::from_scf(&result).unwrap()).unwrap();
        let Mp2Result::Unrestricted { ump2, densities, .. } = &chained.result else { panic!("an unrestricted MP2") };
        assert!(ump2.e2 < 0.0 && ump2.same_spin[1] < 0.0, "E2 {:?}", ump2);
        for (density, electrons) in densities.iter().zip([5.0, 4.0]) {
            let trace: f64 = (0..density.rows()).map(|k| density[(k, k)]).sum();
            assert!((trace - electrons).abs() < 1e-10, "{trace} electrons, expected {electrons}");
        }
        let orbital_file = temp("ump2", "scf.h5");
        hdf5::write_final(&orbital_file, &system.ctx, result.energy, &final_orbitals(&result)).unwrap();
        let file_setup = setup(&input);
        let file_start = Start::from_file(orbital_file.to_str().unwrap(), &file_setup.ctx).unwrap();
        assert!(file_start.spins.is_some(), "the file's alpha and beta sets");
        let mut file_system = build(file_setup);
        let from_file = mp2(&mut file_system, &Mp2Parameters::default(), &file_start).unwrap();
        assert!((e2(&from_file) - e2(&chained)).abs() < 1e-10, "from the file {} vs chained {}", e2(&from_file), e2(&chained));

        let (mut system, restricted) = run_scf(scf_with(&["--max-orbital-gradient", "2e-9"]));
        let rmp2 = mp2(&mut system, &Mp2Parameters::default(), &Start::from_scf(&restricted).unwrap()).unwrap();
        let (mut system, unrestricted) = run_scf(scf_with(&["--unrestricted", "--max-orbital-gradient", "2e-9"]));
        let ump2 = mp2(&mut system, &Mp2Parameters::default(), &Start::from_scf(&unrestricted).unwrap()).unwrap();
        assert!(matches!(ump2.result, Mp2Result::Unrestricted { .. }));
        assert!((e2(&ump2) - e2(&rmp2)).abs() < 1e-8, "UMP2 of the singlet UHF {} vs RMP2 {}", e2(&ump2), e2(&rmp2));
        // Its natural occupations (total density) are RMP2's.
        let (restricted_occupations, unrestricted_occupations) = (&rmp2.result.natural().occupations, &ump2.result.natural().occupations);
        let mut sorted = [restricted_occupations.clone(), unrestricted_occupations.clone()];
        sorted.iter_mut().for_each(|o| o.sort_by(|a, b| b.total_cmp(a)));
        let largest = sorted[0].iter().zip(&sorted[1]).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(largest < 1e-8, "natural occupations of UMP2 and RMP2 differ by {largest:e}");
        for f in [input, orbital_file] {
            std::fs::remove_file(f).ok();
        }
    }

    /// The response stage on an SCF of the job: TDHF of water and its cation (unrestricted) in STO-3G, the excitation
    /// energies and oscillator strengths against PySCF 2.11's TDHF, alpha(0) against its finite fields (the references
    /// of the response crate's tests, made with this library's STO-3G); a Kohn-Sham SCF gives TDDFT.
    /// A CASSCF response's levels labelled from the configuration parts alone: H3+ (STO-3G, D3h), CAS(2,3) over every
    /// orbital, so that no orbital rotation exists. Its singlet excitations are 1E' (from a1' to e', and of e'^2) and
    /// 1A1' (of e'^2); E' is dipole-allowed in D3h, A1' is not. Three roots asked for would cut the second E': the
    /// solver keeps it whole.
    #[test]
    fn a_full_space_cas_response_is_labelled_from_its_configurations() {
        let (r, half) = (1.65 / 3f64.sqrt(), 0.5 * 1.65);
        let h3 = format!(
            "Basis set\n    H.STO-3G\n    H1 {r:.15} 0.0 0.0\n    H2 {:.15} {half:.15} 0.0\n    H3 {:.15} {:.15} 0.0\nEnd of Basis\n",
            -0.5 * r,
            -0.5 * r,
            -half
        );
        let input = temp("response_ci_irreps", "inp");
        std::fs::write(&input, h3).unwrap();
        let args = SystemArgs { file: input.to_str().unwrap().to_string(), eri_storage_override: Some(integrals::EriStorage::Stored), symmetry: crate::cli::SymmetryChoice::Highest, ..SystemArgs::default() };
        let scf_setup = SystemSetup::new(args).unwrap();
        let scf_params = SCFParameters::from_flags(&["--charge", "1"]).expect("valid SCF options");
        let scf_input = prepare_scf(&scf_setup, &ScfStart::guess(GuessFock::Core)).unwrap();
        let mut system = build(scf_setup);
        let outcome = scf(&mut system, scf_params, scf_input, None).unwrap();
        assert!(outcome.result.converged);
        let params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((2, 3)), charge: 1, ..CasciParameters::default() }, ..Default::default() };
        let cas = casscf(&mut system, &params, &Start::from_scf(&outcome.result).unwrap(), 2, None).unwrap();
        assert!(cas.converged);
        // Every excitation of the space: 1E' (a1' to e'), then e'^2's 1E' and 1A1', in some order.
        let response_params = response::stage::ResponseParameters { roots: 5, convergence: Some(1e-8), ..Default::default() };
        let output = response_casscf(&mut system, &response_params, &cas, &params, 2, None).unwrap();
        let omegas: Vec<f64> = output.excitations.iter().map(|e| e.omega).collect();
        assert_eq!(output.irreps.len(), 3, "three levels: {omegas:?}, {:?}", output.irreps);
        let mut start = 0;
        for irrep in &output.irreps {
            let irrep = irrep.as_deref().expect("labelled");
            let pair = start + 1 < omegas.len() && (omegas[start + 1] - omegas[start]).abs() < 1e-6;
            let f: f64 = output.excitations[start..start + 1 + usize::from(pair)].iter().map(|e| e.oscillator_strength).sum();
            if pair {
                assert!(irrep.starts_with('E') && !irrep.contains('"'), "a pair is E': {irrep}");
                assert!(f > 1e-8, "E' allowed: f {f}");
            } else {
                assert!(irrep.starts_with("A1") && !irrep.contains('"'), "the single root A1': {irrep}");
                assert!(f < 1e-10, "A1' forbidden: f {f}");
            }
            start += 1 + usize::from(pair);
        }
        // Three roots would cut the second E' level: the solver adds its partner (the next Ritz value within the
        // degeneracy window), and both levels are whole.
        let cut = response::stage::ResponseParameters { roots: 3, ..response_params };
        let output = response_casscf(&mut system, &cut, &cas, &params, 2, None).unwrap();
        assert_eq!(output.excitations.len(), 4, "the level kept whole: {:?}", output.excitations.iter().map(|e| e.omega).collect::<Vec<_>>());
        assert!(output.irreps.iter().all(|irrep| irrep.as_deref().is_some_and(|i| i.starts_with('E'))), "two E' levels: {:?}", output.irreps);
        std::fs::remove_file(&input).ok();
    }

    /// With a point group each level is labelled by the irrep of its transitions: water (STO-3G, C2v), RHF; in C2v
    /// only A2 transitions are dipole-forbidden, and transitions polarized along different axes differ in irrep.
    #[test]
    fn the_response_labels_its_levels_by_irrep() {
        let input = temp("response_irreps", "inp");
        std::fs::write(&input, WATER).unwrap();
        let args = SystemArgs { file: input.to_str().unwrap().to_string(), eri_storage_override: Some(integrals::EriStorage::Stored), symmetry: crate::cli::SymmetryChoice::Highest, ..SystemArgs::default() };
        let scf_setup = SystemSetup::new(args).unwrap();
        let scf_input = prepare_scf(&scf_setup, &ScfStart::guess(GuessFock::Core)).unwrap();
        let mut system = build(scf_setup);
        let scf_params = SCFParameters::from_flags(&["--max-orbital-gradient", "2e-10"]).expect("valid SCF options");
        let settings = ScfSettings::of(&scf_params).unwrap();
        let result = scf(&mut system, scf_params, scf_input, None).unwrap().result;
        assert!(result.converged);
        let params = response::stage::ResponseParameters { roots: 6, convergence: Some(1e-8), ..Default::default() };
        let output = response(&mut system, &params, &result, &settings, None, true).unwrap();
        assert_eq!(output.irreps.len(), 6, "one label per level (no degeneracy in C2v): {:?}", output.irreps);
        let mut by_axis: [Option<String>; 3] = [None, None, None];
        for (excitation, irrep) in output.excitations.iter().zip(&output.irreps) {
            let irrep = irrep.as_deref().expect("every level labelled");
            let dark = excitation.oscillator_strength < 1e-10;
            assert_eq!(dark, irrep == "A2", "omega {}: f {} and irrep {irrep}", excitation.omega, excitation.oscillator_strength);
            if !dark {
                let axis = (0..3).max_by(|&a, &b| excitation.dipole[a].abs().total_cmp(&excitation.dipole[b].abs())).unwrap();
                let seen = by_axis[axis].get_or_insert_with(|| irrep.to_string());
                assert_eq!(seen, irrep, "one irrep per polarization");
            }
        }
        let seen: Vec<&String> = by_axis.iter().flatten().collect();
        assert!(seen.windows(2).all(|w| w[0] != w[1]) && (seen.len() < 3 || seen[0] != seen[2]), "each polarization its own irrep: {by_axis:?}");
        std::fs::remove_file(&input).ok();
    }

    #[test]
    fn the_response_stage_on_an_scf_of_the_job() {
        use response::stage::ResponseParameters;
        let input = temp("response", "inp");
        std::fs::write(&input, WATER).unwrap();
        let run_scf = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|f| f.to_string()).collect();
            let params = SCFParameters::from_flags(&args.iter().map(String::as_str).collect::<Vec<_>>()).expect("valid SCF options");
            let settings = ScfSettings::of(&params).unwrap();
            let scf_setup = setup(&input);
            let scf_input = prepare_scf(&scf_setup, &ScfStart::guess(GuessFock::Core)).unwrap();
            let mut system = build(scf_setup);
            let result = scf(&mut system, params, scf_input, None).unwrap().result;
            assert!(result.converged);
            (system, result, settings)
        };
        let params = ResponseParameters { roots: 3, frequencies: vec![0.0], convergence: Some(1e-8), ..ResponseParameters::default() };
        let cases: [(&[&str], [f64; 3], [f64; 3], [f64; 3]); 2] = [
            (&["--max-orbital-gradient", "2e-10"], [0.483082110169, 0.555983941883, 0.612252931025], [0.0032599037, 0.0, 0.0664665209], [0.04190679, 5.20994973, 2.12750157]),
            (&["--charge", "1", "--multiplicity", "2", "--max-orbital-gradient", "2e-10"], [0.086378088523, 0.298546037914, 0.587825776193], [0.0020138832, 0.0, 0.0009650805], [1.63271514, 4.02966516, 1.67055654]),
        ];
        for (flags, omegas, strengths, alpha) in cases {
            let (mut system, result, settings) = run_scf(flags);
            let output = response(&mut system, &params, &result, &settings, None, true).unwrap();
            for (r, excitation) in output.excitations.iter().enumerate() {
                assert!((excitation.omega - omegas[r]).abs() < 1e-7, "{flags:?}, root {r}: {} against {}", excitation.omega, omegas[r]);
                assert!((excitation.oscillator_strength - strengths[r]).abs() < 1e-7, "{flags:?}, root {r}: f {} against {}", excitation.oscillator_strength, strengths[r]);
            }
            let (omega, tensor) = output.polarizabilities[0];
            assert_eq!(omega, 0.0);
            for x in 0..3 {
                assert!((tensor[x][x] - alpha[x]).abs() < 1e-5 * alpha[x], "{flags:?}: alpha_{x}{x} {} against {}", tensor[x][x], alpha[x]);
            }
        }
        for doi in ["10.1103/RevModPhys.36.844", "10.1016/0021-9991(88)90081-2", "10.1063/1.1522407", "10.1063/1.5092613"] {
            assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some(doi)), "{doi} not cited");
        }
        // A Kohn-Sham SCF: TDDFT, cited.
        let (mut system, result, settings) = run_scf(&["--xc", "b3lyp", "--grid", "50,110", "--max-orbital-gradient", "2e-10"]);
        let output = response(&mut system, &params, &result, &settings, None, true).unwrap();
        assert!(output.excitations[0].omega > 0.2 && output.excitations[0].omega < 0.5, "{:?}", output.excitations[0]);
        assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some("10.1103/PhysRevLett.52.997")), "TDDFT not cited");
        std::fs::remove_file(input).ok();
    }

    /// The response stage's LoProp polarizabilities (`loprop-polarizabilities`): water in ANO-RCC, Bragg-Slater's radii
    /// by default, cited; Shannon's need every element's ion (an error naming the key without one), and refuse an ion
    /// whose radius is not positive (H+, whose ionic radius in the table is negative).
    #[test]
    fn the_response_stage_divides_the_polarizability_by_loprop() {
        let input = temp("response_loprop", "inp");
        std::fs::write(&input, "Basis set\n    O.ANO-RCC...3s2p1d\n    O1 0.0 0.0 0.2217\nEnd of Basis\nBasis set\n    H.ANO-RCC...2s1p\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n").unwrap();
        let scf_setup = setup(&input);
        let scf_input = prepare_scf(&scf_setup, &ScfStart::guess(GuessFock::Core)).unwrap();
        let mut system = build(scf_setup);
        let scf_params = SCFParameters::from_flags(&["--max-orbital-gradient", "2e-9"]).expect("valid SCF options");
        let settings = ScfSettings::of(&scf_params).unwrap();
        let result = scf(&mut system, scf_params, scf_input, None).unwrap().result;
        let mut params = response::stage::ResponseParameters { roots: 0, frequencies: vec![0.0], convergence: Some(1e-8), ..Default::default() };
        params.set("loprop-polarizabilities", "true").unwrap();
        response(&mut system, &params, &result, &settings, None, false).unwrap();
        let cited = |doi: &str| instrumentation::citations().iter().any(|r| r.reference.doi() == Some(doi));
        assert!(cited("10.1063/1.1778131") && cited("10.1063/1.1725697"), "LoProp and the Bragg-Slater radii not cited");
        params.set("charge-flow-radii", "shannon").unwrap();
        params.set("shannon-ions", "H 1 1").unwrap();
        let error = response(&mut system, &params, &result, &settings, None, false).err().unwrap();
        assert!(error.contains("O1") && error.contains("shannon-ions"), "{error}");
        params.set("shannon-ions", "O -2 2, H 1 2").unwrap();
        let error = response(&mut system, &params, &result, &settings, None, false).err().unwrap();
        assert!(error.contains("H1") && error.contains("not positive"), "{error}");
        std::fs::remove_file(input).ok();
    }

    /// The response stage after a polarizable SCF of the job: alpha(0) with the induced dipoles' response, against the
    /// polarizable SCF's energies in finite fields on the electrons (the response crate's
    /// `the_polarizable_polarizability_matches_finite_fields`, the same water and sites; to the SCF's default
    /// convergence here), cited.
    #[test]
    fn the_response_stage_takes_the_polarizable_embedding() {
        let (mut system, result, files) = polarizable_scf("pe_response", 0, true);
        // The finite fields act on the electrons only: the dipole without the effective external field.
        system.eef = false;
        let params = response::stage::ResponseParameters { roots: 2, frequencies: vec![0.0], convergence: Some(1e-8), ..Default::default() };
        let settings = ScfSettings::of(&SCFParameters::default()).unwrap();
        let output = response(&mut system, &params, &result, &settings, None, true).unwrap();
        let (_, tensor) = output.polarizabilities[0];
        for (x, expected) in [0.04169265, 5.24632995, 2.14464611].into_iter().enumerate() {
            assert!((tensor[x][x] - expected).abs() < 1e-4 * expected, "alpha_{x}{x} {} against {expected}", tensor[x][x]);
        }
        assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some("10.1063/1.4914922")), "the embedding's response not cited");
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// The response stage on a CASSCF of the job: LiH/STO-3G CASSCF(2,2) (a minimum: water's small CASSCFs in STO-3G
    /// are saddle points in C1, which the stage refuses) in CSFs and in determinants gives the same
    /// singlet excitation energies (the determinant reference also has the M_s = 0 triplets, so its singlets are found
    /// among more roots), positive and converged, and cites the MCSCF response; a state-averaged CASSCF is refused.
    #[test]
    fn the_response_stage_takes_a_casscf_of_the_job() {
        use response::stage::ResponseParameters;
        let input = temp("response_casscf", "inp");
        std::fs::write(&input, "Basis set\n    Li.STO-3G\n    Li1 0.0 0.0 0.0\nEnd of Basis\nBasis set\n    H.STO-3G\n    H1 0.0 0.0 3.015\nEnd of Basis\n").unwrap();
        let scf_setup = setup(&input);
        let scf_input = prepare_scf(&scf_setup, &ScfStart::guess(GuessFock::Core)).unwrap();
        let mut system = build(scf_setup);
        let result = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap().result;
        let start = Start::from_scf(&result).unwrap();
        let tight = mcscf::OrbitalOptimization { gradient_threshold: 1e-8, energy_threshold: 1e-12, ..Default::default() };
        let params = ResponseParameters { roots: 4, frequencies: vec![], convergence: Some(1e-7), ..ResponseParameters::default() };
        let mut run = |basis: ci::CiBasis, roots: usize| {
            let casscf_params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((2, 2)), basis, ..CasciParameters::default() }, optimization: tight.clone(), ..Default::default() };
            let cas = casscf(&mut system, &casscf_params, &start, 4, None).unwrap();
            let params = ResponseParameters { roots, ..params.clone() };
            response_casscf(&mut system, &params, &cas, &casscf_params, 4, None).unwrap().excitations.iter().map(|e| e.omega).collect::<Vec<_>>()
        };
        let csfs = run(ci::CiBasis::Csfs, 2);
        let determinants = run(ci::CiBasis::Determinants, 4);
        assert!(csfs.iter().all(|&w| w > 0.0), "{csfs:?}");
        for w in &csfs {
            assert!(determinants.iter().any(|d| (d - w).abs() < 1e-6), "singlet {w} not among the determinant reference's {determinants:?}");
        }
        assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some("10.1063/1.454885")), "MCSCF response not cited");
        // The states file: the reference and the excitations, their moments, and `<n|E|0>` at [0, n], whose contraction
        // with the dipole integrals is the moment (STO-3G: no Cartesian shells to rescale).
        let file = temp("response_casscf", "states.h5");
        let casscf_params = mcscf::McscfParameters { ci: CasciParameters { cas: Some((2, 2)), ..CasciParameters::default() }, optimization: tight.clone(), ..Default::default() };
        let cas = casscf(&mut system, &casscf_params, &start, 4, None).unwrap();
        let output = response_casscf(&mut system, &ResponseParameters { roots: 2, ..params.clone() }, &cas, &casscf_params, 4, Some(&file)).unwrap();
        {
            let states = hdf5::StatesOnFile::open(&file, &system.ctx).unwrap();
            assert!(states.source.starts_with("response: MC-RPA"), "{}", states.source);
            assert_eq!(states.n_states(), output.excitations.len() + 1);
            assert!((states.energies[0] - cas.energy).abs() < 1e-12 && (states.energies[1] - cas.energy - output.excitations[0].omega).abs() < 1e-12, "{:?}", states.energies);
            let dipole = properties::OneElectronOperator::electric_dipole(&system.ctx).unwrap();
            for (k, excitation) in output.excitations.iter().enumerate() {
                // [0, n]: <n|E|0>, whose moments with a real operator are <0|A|n>'s.
                let density = states.density(&system.ctx, 0, k + 1).unwrap();
                let mut moments = [0.0; 3];
                dipole.moments_ao(&density, &mut moments);
                for (m, d) in moments.iter().zip(excitation.dipole) {
                    assert!((m - d).abs() < 1e-9, "root {k}: the file's density gives {moments:?}, the stage {:?}", excitation.dipole);
                }
            }
            // Nothing between excitations.
            assert!(states.density(&system.ctx, 1, 2).unwrap().get_data().iter().all(|&x| x == 0.0));
        }
        // The NTOs of the file and their starting orbitals: an orbital file of every orbital, orthonormal, with its
        // active space between the inactive and the secondary orbitals.
        let orbital_file = temp("response_casscf", "nto.h5");
        crate::nto::run(&system, &crate::nto::NtoParameters::default(), &file, Some(&orbital_file)).unwrap();
        let set = hdf5::read_orbital_set(&orbital_file, &system.ctx).unwrap();
        let n = system.integrals.overlap.rows();
        assert_eq!(set.type_indices.len(), n);
        let order: String = set.type_indices.iter().collect();
        assert!(order.trim_start_matches('I').trim_start_matches('2').trim_start_matches('S').is_empty() && order.contains('2'), "{order}");
        let gram = set.orbitals.view_transposed().matmul(&system.integrals.overlap.matmul(&set.orbitals));
        for i in 0..n {
            for j in 0..n {
                assert!((gram[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-8, "orthonormal: ({i}, {j}) {}", gram[(i, j)]);
            }
        }
        assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some("10.1063/1.1558471")), "NTOs not cited");
        std::fs::remove_file(&orbital_file).ok();
        std::fs::remove_file(&file).ok();
        let averaged = mcscf::McscfParameters { ci: CasciParameters { cas: Some((2, 2)), roots: 2, ..CasciParameters::default() }, optimization: tight.clone(), ..Default::default() };
        let cas = casscf(&mut system, &averaged, &start, 4, None).unwrap();
        let e = response_casscf(&mut system, &params, &cas, &averaged, 4, None).unwrap_err();
        assert!(e.contains("single-state"), "{e}");
        std::fs::remove_file(input).ok();
    }

    /// MP2's natural orbitals start the next stage: in memory (`Start::from_mp2`) the set its file gives back
    /// (aufbau type indices, the occupations summing to the electrons), and a CASCI runs from it.
    #[test]
    fn mp2_natural_orbitals_start_the_next_stage() {
        let input = temp("mp2_natural", "inp");
        std::fs::write(&input, WATER).unwrap();
        let scf_setup = setup(&input);
        let scf_input = prepare_scf(&scf_setup, &ScfStart::guess(GuessFock::Core)).unwrap();
        let mut system = build(scf_setup);
        let result = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap().result;
        let output = mp2(&mut system, &rspt2::mp2_stage::Mp2Parameters::default(), &Start::from_scf(&result).unwrap()).unwrap();
        let chained = Start::from_mp2(&output);
        let total: f64 = chained.set.occupations.iter().sum();
        assert!((total - 10.0).abs() < 1e-10, "{total} electrons");
        assert_eq!(chained.set.type_indices, (0..7).map(|j| if j < 5 { 'I' } else { 'S' }).collect::<Vec<_>>());
        let file = temp("mp2_natural", "mp2.h5");
        write_mp2_file(&file, &system, &output).unwrap();
        let from_file = Start::from_file(file.to_str().unwrap(), &system.ctx).unwrap();
        let largest = from_file.set.orbitals.get_data().iter().zip(chained.set.orbitals.get_data()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(largest < 1e-12, "the file's orbitals differ by {largest:e}");
        assert_eq!((&from_file.set.type_indices, &from_file.set.occupations), (&chained.set.type_indices, &chained.set.occupations));
        let casci_result = casci(&system, &casci_parameters((4, 4), 1), &chained, 10).unwrap();
        assert!(casci_result.converged);
        for f in [input, file] {
            std::fs::remove_file(f).ok();
        }
    }

    /// Several roots: state-averaged and state-specific polarization both converge, the ground state lies below the
    /// unpolarized one, and state-specific roots see environments of their own (different induction energies).
    #[test]
    fn several_roots_are_polarized_state_averaged_and_state_specific() {
        let (system, result, files) = polarizable_scf("pe_roots", 3, false);
        let start = Start::from_scf(&result).unwrap();
        let mut energies = Vec::new();
        for polarization in [mcscf::Polarization::StateAveraged, mcscf::Polarization::StateSpecific] {
            let params = CasciParameters { polarization, ..casci_parameters((4, 4), 3) };
            let casci_result = casci(&system, &params, &start, 10).unwrap();
            assert!(casci_result.converged, "{polarization:?}");
            let term: Vec<f64> = casci_result.roots.iter().map(|r| r.term_energy.unwrap()).collect();
            match polarization {
                mcscf::Polarization::StateAveraged => assert!(term.windows(2).all(|w| w[0] == w[1]), "one environment: {term:?}"),
                mcscf::Polarization::StateSpecific => assert!((term[0] - term[1]).abs() > 1e-8, "own environments: {term:?}"),
            }
            energies.push(casci_result.roots[0].energy);
        }
        // The ground state polarized by its own density alone sits below the average polarization of three roots.
        assert!(energies[1] < energies[0], "state-specific ground state {} vs state-averaged {}", energies[1], energies[0]);
        files.iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// A full CI (every orbital active) does not depend on the orbitals: started from a diagonalized guess Fock
    /// matrix (no SCF at all) it gives the energies it gives in the SCF's orbitals, to the CI's convergence.
    #[test]
    fn a_full_ci_from_the_guess_orbitals_is_the_one_from_the_scf_orbitals() {
        let input = temp("fci", "inp");
        std::fs::write(&input, WATER).unwrap();
        let scf_setup = setup(&input);
        let scf_start = ScfStart::guess(GuessFock::Core);
        let scf_input = prepare_scf(&scf_setup, &scf_start).unwrap();
        let mut system = build(scf_setup);
        let n = system.ctx.get_n_cont();
        let result = scf(&mut system, SCFParameters::default(), scf_input, None).unwrap().result;

        let params = CasciParameters { residual_threshold: 1e-9, ..casci_parameters((10, n), 3) };
        let from_scf = casci(&system, &params, &Start::from_scf(&result).unwrap(), 10).unwrap();
        for guess in [GuessFock::Core, GuessFock::Model] {
            let start = Start::from_guess(&system, guess, 10).unwrap();
            assert_eq!(start.set.type_indices.iter().filter(|&&t| t == 'I').count(), 5, "{guess:?}: aufbau, five doubly occupied");
            let from_guess = casci(&system, &params, &start, 10).unwrap();
            assert!(from_scf.converged && from_guess.converged);
            for (a, b) in energies(&from_scf).iter().zip(energies(&from_guess)) {
                assert!((a - b).abs() < 1e-9, "{guess:?}: {a} vs {b}");
            }
        }
        std::fs::remove_file(&input).ok();
    }

    /// The calls of the spans labelled `label` on this thread, over their places in the tree.
    fn span_calls(label: &str) -> u64 {
        instrumentation::tree().nodes().iter().filter(|node| node.label == label).map(|node| node.calls).sum()
    }

    /// The SAP guess is h1 plus a screening that feels no embedding: with point charges in h1, by either route (added
    /// after the X2C transformation, as without one, or taken into it with their pVp), the guess changes by h1's change
    /// alone, the charges' operator computed once (for h1) and the screening once. The screening is repulsive (its
    /// diagonal positive), and the two fit sets give different ones.
    #[test]
    fn the_sap_guess_is_h1_plus_a_screening_without_the_embedding() {
        let input = temp("sap_embedding", "inp");
        let charges = temp("sap_embedding", "xfield");
        std::fs::write(&input, WATER).unwrap();
        std::fs::write(&charges, SITES).unwrap();
        let system = |x2c: bool, include_multipoles: bool, with_charges: bool, sap_fit: aedelsten::SapFit| {
            let args = SystemArgs {
                file: input.to_str().unwrap().to_string(),
                eri_storage_override: Some(integrals::EriStorage::Stored),
                x2c,
                x2c_picture_change: integrals::X2COptions { include_multipoles, ..integrals::X2COptions::default() },
                xfield: with_charges.then(|| charges.to_str().unwrap().to_string()),
                sap_fit: Some(sap_fit),
                ..SystemArgs::default()
            };
            build(SystemSetup::new(args).unwrap())
        };
        let screening = |system: &System| {
            let mut w = guess_fock(system, GuessFock::Sap).unwrap();
            w.add_scaled_in_place(&system.integrals.h1, -1.0);
            w
        };
        let largest_difference = |a: &Matrix<f64>, b: &Matrix<f64>| a.get_data().iter().zip(b.get_data()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        for (x2c, include_multipoles) in [(false, false), (true, false), (true, true)] {
            let route = format!("x2c {x2c}, multipoles in the transformation {include_multipoles}");
            let bare = screening(&system(x2c, include_multipoles, false, aedelsten::SapFit::HelFem));
            instrumentation::reset();
            let embedded_system = system(x2c, include_multipoles, true, aedelsten::SapFit::HelFem);
            let embedded = screening(&embedded_system);
            assert_eq!(span_calls(integrals::phases::POINT_CHARGES), 1, "{route}");
            assert_eq!(span_calls(crate::phases::SAP_SCREENING), 1, "{route}");
            assert!(largest_difference(&bare, &embedded) < 1e-12, "{route}: the screening changed with the charges");
            assert!((0..bare.rows()).all(|k| bare[(k, k)] > 0.0), "{route}: a repulsive screening");
        }
        let helfem = screening(&system(false, false, false, aedelsten::SapFit::HelFem));
        let grasp = screening(&system(false, false, false, aedelsten::SapFit::Grasp));
        assert!(largest_difference(&helfem, &grasp) > 1e-6, "the fit sets give the same screening");
        [input, charges].iter().for_each(|f| drop(std::fs::remove_file(f)));
    }

    /// The SAP guess starts the water's RHF lower than the core Hamiltonian does: the energy of the first Fock build,
    /// an SCF stopped there.
    #[test]
    fn the_sap_guess_starts_below_the_core_guess() {
        let input = temp("sap_first_energy", "inp");
        std::fs::write(&input, WATER).unwrap();
        let first_energy = |guess: GuessFock| {
            let setup = setup(&input);
            let scf_input = prepare_scf(&setup, &ScfStart::guess(guess)).unwrap();
            let mut system = build(setup);
            let params = SCFParameters::from_flags(&["--max-fock-builds", "1"]).expect("valid SCF options");
            scf(&mut system, params, scf_input, None).unwrap().result.energy
        };
        let (sap, core) = (first_energy(GuessFock::Sap), first_energy(GuessFock::Core));
        assert!(sap < core, "SAP {sap} vs core {core}");
        std::fs::remove_file(&input).ok();
    }

    /// EJOB's run: the CASPT2 energies in, the states sorted by them with their CI vectors, the next-root bound
    /// dropped; a root without a CASPT2 energy refused. HEFF's run: the states rotated to H_eff's eigenvectors, with
    /// its energies; an MS-CASPT2 of some roots only refused.
    #[test]
    fn caspt2_energies_reorder_or_rotate_a_run_and_its_vectors() {
        let run = CasscfStates {
            orbitals: Matrix::<f64>::new(1, 1),
            type_indices: vec!['2'],
            orbital_energies: vec![0.0],
            energies: vec![-2.0, -1.0],
            ci: mcscf::CiVectorsOnFile { csfs: true, two_s: 0, two_ms: 0, n_electrons: 2, n_orbitals: 1, roots: 2, dimension: 2, keys: vec![1, 2], coefficients: vec![1.0, 0.0, 0.0, 1.0] },
            next_energy: Some(-0.5),
            description: String::new(),
            occupations: vec![1.0],
            environment: None,
            environments: None,
        };
        let pt2 = |root: usize, reference_energy: f64, e2: f64| rspt2::stage::StateResult {
            root,
            reference_energy,
            caspt2: rspt2::caspt2::Caspt2Result { e2, e2_nonvariational: e2, reference_weight: 0.9, per_case: vec![], diagonal: vec![], iterations: 0, residual: 0.0, converged: true },
        };
        // Root 2 falls below root 1: -1.0 - 1.5 < -2.0 - 0.1.
        let output = |states: Vec<rspt2::stage::StateResult>, multistate: Option<rspt2::stage::MultistateResult>| rspt2::stage::Caspt2Output {
            caspt2: vec![rspt2::stage::Caspt2Variant { settings: Default::default(), states, multistate }],
            nevpt2: vec![],
            qd_nevpt2: None,
            natural: None,
        };
        let ss = |states: Vec<rspt2::stage::StateResult>| output(states, None);
        use state_interaction::Energies;
        let taken = |output: &rspt2::stage::Caspt2Output, energies: Energies| pt2_energies(output, energies).and_then(|pt2| with_pt2_energies(&run, &pt2, energies));
        let caspt2_of = |output: &rspt2::stage::Caspt2Output| taken(output, Energies::Caspt2).map(|_| ());
        let (sorted, how) = taken(&ss(vec![pt2(2, -1.0, -1.5), pt2(1, -2.0, -0.1)]), Energies::Caspt2).unwrap();
        assert_eq!(sorted.energies, vec![-2.5, -2.1]);
        assert_eq!(sorted.ci.coefficients, vec![0.0, 1.0, 1.0, 0.0]);
        assert_eq!(sorted.next_energy, None);
        assert!(how.contains("EJOB"), "{how}");
        let e = caspt2_of(&ss(vec![pt2(1, -2.0, -0.1)])).err().expect("refused");
        assert!(e.contains("root 2") && e.contains("every root"), "{e}");

        // HEFF: H_eff's eigenvectors a rotation by 0.3 over roots (2, 1), as the MS stage would list them.
        let (c, s) = (0.3f64.cos(), 0.3f64.sin());
        let mut vectors = Matrix::<f64>::new(2, 2);
        vectors[(0, 0)] = c;
        vectors[(1, 0)] = s;
        vectors[(0, 1)] = -s;
        vectors[(1, 1)] = c;
        let ms = |roots: Vec<usize>| rspt2::stage::MultistateResult { roots, coupling: Matrix::new(2, 2), heff: Matrix::new(2, 2), energies: vec![-2.3, -0.9], vectors: vectors.clone(), irreps: Vec::new() };
        let heff = output(vec![pt2(1, -2.0, -0.1), pt2(2, -1.0, -1.5)], Some(ms(vec![2, 1])));
        let (rotated, how) = taken(&heff, Energies::Caspt2).unwrap();
        assert_eq!(rotated.energies, vec![-2.3, -0.9]);
        assert!(how.contains("HEFF"), "{how}");
        // Root 2 is (0, 1), root 1 (1, 0): MS state 1 = c root 2 + s root 1, state 2 = -s root 2 + c root 1.
        let expected = [s, c, c, -s];
        for (x, y) in rotated.ci.coefficients.iter().zip(expected) {
            assert!((x - y).abs() < 1e-15, "{:?} vs {expected:?}", rotated.ci.coefficients);
        }
        assert!(rotated.next_energy.is_none());
        let partial = output(vec![], Some(ms(vec![1, 1])));
        let e = caspt2_of(&partial).err().expect("refused");
        assert!(e.contains("every root"), "{e}");
        // Several CASPT2 settings, or none: refused, not guessed.
        let mut two = ss(vec![pt2(1, -2.0, -0.1), pt2(2, -1.0, -1.5)]);
        two.caspt2.push(two.caspt2[0].clone());
        assert!(caspt2_of(&two).err().expect("refused").contains("ran 2 settings"));
        let none = rspt2::stage::Caspt2Output { caspt2: vec![], nevpt2: vec![], qd_nevpt2: None, natural: None };
        assert!(caspt2_of(&none).err().expect("refused").contains("no CASPT2"));

        // NEVPT2: the PC or the SC energies as asked, and the QD-PC or QD-SC effective Hamiltonian. PC sorts root 2
        // below root 1 (-1.0 - 1.5 < -2.0 - 0.1), SC keeps the order (-2.0 - 0.3 < -1.0 - 0.2).
        use rspt2::cases::Case;
        let nevpt2 = |root: usize, reference_energy: f64, pc: f64, sc: f64| rspt2::stage::Nevpt2State {
            root,
            reference_energy,
            nevpt2: rspt2::nevpt2::Nevpt2Result { pc: vec![(Case::A, pc)], sc: vec![(Case::A, sc)], sc_external: vec![], pc_reference_weight: 1.0, sc_reference_weight: 1.0 },
        };
        let states = vec![nevpt2(1, -2.0, -0.1, -0.3), nevpt2(2, -1.0, -1.5, -0.2)];
        let ss_nevpt2 = rspt2::stage::Caspt2Output { caspt2: vec![], nevpt2: states.clone(), qd_nevpt2: None, natural: None };
        let (pc, _) = taken(&ss_nevpt2, Energies::PcNevpt2).unwrap();
        assert_eq!((pc.energies, pc.ci.coefficients), (vec![-2.5, -2.1], vec![0.0, 1.0, 1.0, 0.0]));
        let (sc, _) = taken(&ss_nevpt2, Energies::ScNevpt2).unwrap();
        assert_eq!((sc.energies, sc.ci.coefficients), (vec![-2.3, -1.2], vec![1.0, 0.0, 0.0, 1.0]));
        let qd = |energies: Vec<f64>| rspt2::stage::MultistateResult { roots: vec![2, 1], coupling: Matrix::new(2, 2), heff: Matrix::new(2, 2), energies, vectors: vectors.clone(), irreps: Vec::new() };
        let qd_nevpt2 = rspt2::stage::Caspt2Output { natural: None, caspt2: vec![], nevpt2: states, qd_nevpt2: Some((qd(vec![-2.6, -0.8]), qd(vec![-2.4, -1.0]))) };
        assert_eq!(taken(&qd_nevpt2, Energies::PcNevpt2).unwrap().0.energies, vec![-2.6, -0.8]);
        let (qd_sc, _) = taken(&qd_nevpt2, Energies::ScNevpt2).unwrap();
        assert_eq!(qd_sc.energies, vec![-2.4, -1.0]);
        for (x, y) in qd_sc.ci.coefficients.iter().zip(expected) {
            assert!((x - y).abs() < 1e-15, "QD-SC rotation: {:?} vs {expected:?}", qd_sc.ci.coefficients);
        }
        // A CASPT2 stage gives no NEVPT2 energies, and a NEVPT2 stage no CASPT2 ones.
        assert!(taken(&heff, Energies::ScNevpt2).err().expect("refused").contains("no NEVPT2"));
        assert!(caspt2_of(&qd_nevpt2).err().expect("refused").contains("no CASPT2"));
    }

    /// AMFI in the spin-orbit planes (`spin-orbit = amfi`): they stay antisymmetric and gain the atomic two-electron mean field,
    /// which screens the one-electron term on oxygen (smaller planes than `spin-orbit = one-electron`'s). On H2 (no occupied
    /// shells in hydrogen's atomic mean field) the two are equal.
    #[test]
    fn amfi_screens_the_one_electron_spin_orbit_term() {
        use aedelsten::arrays::matrix::MatrixTrait;
        use aedelsten::arrays::vector_math::{norm, subtract_in_place};
        const H2: &str = "Basis set\n    H.STO-3G\n    H1 0.0 0.0 0.0\n    H2 0.0 0.0 1.4\nEnd of Basis\n";
        let planes = |molecule: &str, tag: &str, amfi: bool| {
            let input = temp(tag, "inp");
            std::fs::write(&input, molecule).unwrap();
            let args = SystemArgs {
                file: input.to_str().unwrap().to_string(),
                eri_storage_override: Some(integrals::EriStorage::Stored),
                x2c: true,
                x2c_picture_change: integrals::X2COptions { spin_orbit: true, amfi, ..Default::default() },
                ..SystemArgs::default()
            };
            let system = build(SystemSetup::new(args).unwrap());
            let _ = std::fs::remove_file(&input);
            system.integrals.spin_orbit.expect("spin-orbit gives the spin-orbit planes")
        };
        let size = |planes: &[Matrix<f64>; 3]| planes.iter().map(|a| norm(a.get_data()).powi(2)).sum::<f64>().sqrt();

        let (one_electron, with_amfi) = (planes(WATER, "amfi_off", false), planes(WATER, "amfi_on", true));
        for plane in &with_amfi {
            let n = plane.rows();
            let asymmetry = (0..n).flat_map(|q| (0..n).map(move |p| (p, q))).map(|(p, q)| (plane[(p, q)] + plane[(q, p)]).abs()).fold(0.0, f64::max);
            assert!(asymmetry < 1e-12, "a plane with AMFI is not antisymmetric: {asymmetry:.2e}");
        }
        let ratio = size(&with_amfi) / size(&one_electron);
        println!("water: |A with AMFI| / |A one-electron| = {ratio:.6}");
        // 0.5996 (STO-3G): the mean field cancels about 40% of oxygen's one-electron term; a wrong sign gives more than
        // 1, the mean field counted twice about 0.2.
        assert!(ratio > 0.4 && ratio < 0.8, "AMFI should screen the one-electron term, ratio {ratio}");

        let (mut h2_with, h2_without) = (planes(H2, "amfi_h2_on", true), planes(H2, "amfi_h2_off", false));
        for (with, without) in h2_with.iter_mut().zip(&h2_without) {
            subtract_in_place(with.get_data_mut(), without.get_data());
        }
        assert!(size(&h2_with) < 1e-14, "AMFI on H2: {:.2e}", size(&h2_with));
    }
}
