// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Running a job: one or more stages on one system. A single-stage subcommand is a
// job of one stage, so there is one way to run anything:
//
//   1. the system's setup (context, nuclear model, point group), then every stage's preparation before any integral:
//      the SCF's start (restart files read and checked), the correlated stages' orbital files read and checked;
//   2. the job's needs (range separation, polarization state slots) from every stage, and the system built once:
//      embedding, the ERI decision, the "Calculation" block, the integrals. Every stage then uses the same integrals;
//   3. the stages in order. A correlated stage without `orbitals` or `guess` starts from the previous stage's
//      orbitals in memory (an SCF's final set, a CASCI's starting set, a CASSCF's final orbitals with its CI), which
//      are the ones that stage's file holds. An `si` stage takes the states of the CASSCF stages since the previous
//      `si` (checked by job::check_state_interactions), then those of its `runs` files (read in step 1); a converged
//      CASSCF of several states that no `si` stage takes gets the same state interaction automatically, with the
//      default parameters. A `caspt2` stage takes the last CASSCF stage's states, or with `from` an
//      orbital file's (read in step 1, as a separate `caspt2 --from` run does), and writes its reference's orbital
//      file with its energies added (`.pt2.h5`), a run for a later SI's `runs`.
//
// The chain stops at the first stage that fails or does not converge; the timing table and the warnings are printed
// once, at the end.

use orbitals::{GuessFock, StartFrom};
use scf::SCFParameters;

use crate::cli::{Stage, SystemArgs};
use crate::stages::{self, Start};
use crate::system::{self, SystemSetup};

/// A stage once its input files are read, before the system is built.
enum Prepared {
    Scf { params: Box<SCFParameters>, input: stages::ScfInput },
    Casci { params: mcscf::CasciParameters, start: Source, n_electrons: usize },
    /// `taken_by_si`: a later `si` stage takes its states, so it gets no automatic state interaction.
    Casscf { params: Box<mcscf::McscfParameters>, start: Source, n_electrons: usize, taken_by_si: bool },
    /// `files`: the runs of its `runs` key, read, with how their energies were taken.
    StateInteraction { params: state_interaction::StateInteractionParameters, files: Vec<(stages::CasscfStates, String)> },
    /// `input`: read from the stage's `from` file; `None`: the previous CASSCF stage's states.
    Caspt2 { params: rspt2::stage::Caspt2Parameters, input: Option<stages::CasscfStates> },
    /// `start`: read from the stage's `orbitals` file; `None`: the previous stage's orbitals.
    Mp2 { params: rspt2::mp2_stage::Mp2Parameters, start: Option<Start> },
    /// On the last SCF stage before it (job::check_response).
    Response { params: response::stage::ResponseParameters },
    /// On its `from` file, or the job's last states file.
    Nto { params: crate::nto::NtoParameters },
    /// On the SCF stage right before it (job::check_gradient).
    Gradient { params: gradients::GradientParameters },
    /// From the SCF stage right before it (job::check_gradient).
    Optimize { params: gradients::OptimizeParameters },
}

impl Prepared {
    fn method(&self) -> &'static str {
        match self {
            Prepared::Scf { .. } => "SCF",
            Prepared::Casci { .. } => "CASCI",
            Prepared::Casscf { .. } => "CASSCF",
            Prepared::StateInteraction { .. } => "SI",
            Prepared::Caspt2 { params, .. } => params.method.name(),
            Prepared::Mp2 { .. } => "MP2",
            Prepared::Response { .. } => "Response",
            Prepared::Nto { .. } => "NTO",
            Prepared::Gradient { .. } => "Gradient",
            Prepared::Optimize { .. } => "Optimize",
        }
    }
}

/// The largest of the stages' least memory, estimated from their parameters before any integral, over `n` basis
/// functions: the SCF's solver and matrices, the CASCI's and CASSCF's CI at its least (and the
/// CASSCF's orbital step), the CASPT2's X arrays. A stage whose spaces are not known yet (orbitals from a previous
/// stage or a guess, without `cas`) is left out, and so is a CASPT2 after it. The orbitals a CASPT2 or MP2 stage will
/// freeze are estimated from the centres of `ctx` (`rspt2::stage::frozen_estimate`).
fn stages_minimum(prepared: &[Prepared], ctx: &aedelsten::AedelstenContext) -> Result<Option<(&'static str, usize)>, String> {
    let n = ctx.get_n_cont();
    let mut largest: Option<(&'static str, usize)> = None;
    // The spaces of the last CASSCF (doubly occupied, active, secondary), for a CASPT2 of its states.
    let mut last_casscf: Option<[usize; 3]> = None;
    for stage in prepared {
        let estimate = match stage {
            Prepared::Scf { params, .. } => Some(("SCF", scf::minimum_bytes(n, params))),
            Prepared::Casci { params, start, n_electrons } => {
                spaces_of(params, start, *n_electrons).map(|s| ("CASCI", mcscf::orbital_optimization::minimum_bytes(n, s.sizes(n), s.active_electrons, s.multiplicity, params.roots, false)))
            }
            Prepared::Casscf { params, start, n_electrons, .. } => {
                let spaces = spaces_of(&params.ci, start, *n_electrons);
                last_casscf = spaces.as_ref().map(|s| s.sizes(n));
                spaces.map(|s| ("CASSCF", mcscf::orbital_optimization::minimum_bytes(n, s.sizes(n), s.active_electrons, s.multiplicity, params.ci.roots, true)))
            }
            Prepared::Caspt2 { params, input } => {
                let dims = match input {
                    Some(input) => {
                        let count = |kinds: &[char]| input.type_indices.iter().filter(|t| kinds.contains(t)).count();
                        let frozen = rspt2::stage::frozen_estimate(ctx, params.frozen, &params.core, count(&['F']), count(&['F', 'I']))?;
                        Some([count(&['F', 'I']) - frozen, count(&['2']), count(&['S'])])
                    }
                    None => match last_casscf {
                        Some([doubly, active, secondary]) => Some([doubly - rspt2::stage::frozen_estimate(ctx, params.frozen, &params.core, 0, doubly)?, active, secondary]),
                        None => None,
                    },
                };
                let ranks = rspt2::groups::ranks_per_group(&runtime::communicator::world(), params.root_groups)?;
                dims.map(|dims| (params.method.name(), rspt2::stage::minimum_bytes(n, dims, ranks)))
            }
            Prepared::Mp2 { params, start: Some(start) } => {
                let count = |kinds: &[char]| start.set.type_indices.iter().filter(|t| kinds.contains(t)).count();
                let frozen = rspt2::stage::frozen_estimate(ctx, params.frozen, &params.core, count(&['F']), count(&['F', 'I']))?;
                Some(("MP2", rspt2::mp2_stage::minimum_bytes(n, count(&['F', 'I']) - frozen, count(&['S']))))
            }
            _ => None,
        };
        if let Some(estimate) = estimate
            && largest.is_none_or(|(_, bytes)| estimate.1 > bytes)
        {
            largest = Some(estimate);
        }
    }
    Ok(largest)
}

/// The integral library's operations the stages run, as far as they are known before any integral (`JobNeeds::scratch`,
/// `integral_scratch::operations`): a stage whose spaces are not known yet (as for `stages_minimum`) checks its own at
/// its start (`System::ensure_scratch`). The CASPT2's and MP2's ranks a node are not known before they split: both the
/// single rank's half transform and the node's are asked for.
fn stages_scratch(prepared: &[Prepared], ctx: &aedelsten::AedelstenContext) -> Result<Vec<aedelsten::ScratchOperation>, String> {
    use crate::integral_scratch::operations;
    let n = ctx.get_n_cont();
    let world = runtime::communicator::world();
    let mut ops = Vec::new();
    let mut unrestricted = false;
    // The last CASSCF's spaces and roots, for a CASPT2 or an SI of its states.
    let mut last_casscf: Option<([usize; 3], usize)> = None;
    for stage in prepared {
        match stage {
            Prepared::Scf { params, .. } => {
                unrestricted = params.unrestricted();
                ops.extend(operations::scf(unrestricted));
            }
            Prepared::Casci { params, start, n_electrons } => {
                if let Some(spaces) = spaces_of(params, start, *n_electrons) {
                    ops.extend(operations::active_space(spaces.active));
                }
            }
            Prepared::Casscf { params, start, n_electrons, .. } => {
                let spaces = spaces_of(&params.ci, start, *n_electrons);
                last_casscf = spaces.as_ref().map(|s| (s.sizes(n), params.ci.roots));
                if let Some(spaces) = spaces {
                    ops.extend(operations::active_space(spaces.active));
                    ops.extend(operations::state_interaction(spaces.active));
                }
            }
            Prepared::StateInteraction { files, .. } => {
                let actives = files.iter().map(|(run, _)| run.type_indices.iter().filter(|&&t| t == '2').count());
                let active = actives.chain(last_casscf.map(|([_, active, _], _)| active)).max();
                if let Some(active) = active {
                    ops.extend(operations::state_interaction(active));
                }
            }
            Prepared::Caspt2 { params, input } => {
                let known = match input {
                    Some(input) => {
                        let count = |kinds: &[char]| input.type_indices.iter().filter(|t| kinds.contains(t)).count();
                        let frozen = rspt2::stage::frozen_estimate(ctx, params.frozen, &params.core, count(&['F']), count(&['F', 'I']))?;
                        Some((count(&['F', 'I']) - frozen + count(&['2']), input.ci.roots))
                    }
                    None => match last_casscf {
                        Some(([doubly, active, _], roots)) => Some((doubly - rspt2::stage::frozen_estimate(ctx, params.frozen, &params.core, 0, doubly)? + active, roots)),
                        None => None,
                    },
                };
                if let Some((orbitals, roots)) = known {
                    let roots = params.roots.as_ref().map_or(roots, Vec::len);
                    let group = rspt2::groups::ranks_per_group(&world, params.root_groups)?;
                    ops.extend(operations::pt2(orbitals, group, Some(roots + 1)));
                }
            }
            Prepared::Mp2 { start: Some(start), .. } => {
                let orbitals = match &start.spins {
                    Some(spins) if start.set.natural => spins.iter().map(|spin| spin.occupations.iter().filter(|&&x| x > 0.5).count()).sum(),
                    _ => start.set.type_indices.iter().filter(|t| matches!(t, 'F' | 'I')).count(),
                };
                ops.extend(operations::pt2(orbitals, world.size(), None));
                ops.extend(operations::scf(start.spins.is_some()));
            }
            Prepared::Response { params } => ops.extend(operations::response(params.roots.max(3 * params.frequencies.len()))),
            Prepared::Gradient { .. } | Prepared::Optimize { .. } => ops.extend(operations::gradient(unrestricted)),
            _ => {}
        }
    }
    Ok(ops)
}

/// A CI stage's spaces as far as they are known before any integral: from `cas`, or from the starting file's type
/// indices.
struct KnownSpaces {
    doubly: usize,
    active: usize,
    active_electrons: usize,
    multiplicity: usize,
}

impl KnownSpaces {
    /// `[doubly occupied, active, secondary]` over `n` basis functions (deleted orbitals counted as secondary).
    fn sizes(&self, n: usize) -> [usize; 3] {
        [self.doubly, self.active, n.saturating_sub(self.doubly + self.active)]
    }
}

fn spaces_of(params: &mcscf::CasciParameters, start: &Source, n_electrons: usize) -> Option<KnownSpaces> {
    let (doubly, active, active_electrons) = match (params.cas, start) {
        (Some((electrons, orbitals)), _) => (n_electrons.saturating_sub(electrons) / 2, orbitals, electrons),
        (None, Source::File(start) | Source::Projected { start, .. }) => {
            let types = &start.set.type_indices;
            let doubly = types.iter().filter(|t| matches!(t, 'F' | 'I')).count();
            (doubly, types.iter().filter(|&&t| t == '2').count(), n_electrons.saturating_sub(2 * doubly))
        }
        (None, _) => return None,
    };
    Some(KnownSpaces { doubly, active, active_electrons, multiplicity: params.multiplicity.unwrap_or(1 + active_electrons % 2) })
}

/// Where a correlated stage's orbitals come from.
enum Source {
    File(Start),
    /// A file in another basis, read in that basis (`old`, from `input`), projected once the system exists.
    Projected { start: Start, old: aedelsten::AedelstenContext, input: String },
    Guess(GuessFock),
    Previous,
}

impl Source {
    fn of(params: &mcscf::CasciParameters, setup: &SystemSetup) -> Result<Source, String> {
        Ok(match (&params.start, params.start_input.as_deref()) {
            // The file's basis only has to exist (input resident): it is checked against the file and, later,
            // overlapped with this one. Built in this run's contraction type, as the SCF's start-system.
            (Some(StartFrom::File(path)), Some(input)) => {
                let old = report::timed(crate::phases::CONTEXT, || aedelsten::AedelstenContext::new(input, setup.args.contraction, &runtime::communicator::world())).map_err(|e| format!("start-system {input}: {e}"))?;
                Source::Projected { start: Start::from_file(path, &old)?, old, input: input.to_string() }
            }
            (Some(StartFrom::File(path)), None) => Source::File(Start::from_file(path, &setup.ctx)?),
            (Some(StartFrom::Guess(guess)), _) => Source::Guess(*guess),
            (None, _) => Source::Previous,
        })
    }

    fn describe(&self, sap_fit: aedelsten::SapFit) -> String {
        match self {
            Source::File(start) => start.description.clone(),
            Source::Projected { start, input, .. } => format!("{}, projected from the basis of {input}", start.description),
            Source::Guess(guess) => Start::guess_description(*guess, sap_fit),
            Source::Previous => "the previous stage's".to_string(),
        }
    }

    /// The starting orbitals, once the system exists.
    fn start(self, system: &system::System, n_electrons: usize, previous: &mut Option<Start>) -> Result<Start, String> {
        match self {
            Source::File(start) => Ok(start),
            Source::Projected { start, old, input } => start.projected(&old, &input, system),
            Source::Guess(guess) => Start::from_guess(system, guess, n_electrons),
            Source::Previous => previous.take().ok_or_else(|| "no previous stage to take orbitals from".to_string()),
        }
    }
}

pub(crate) fn run_stages(system_args: SystemArgs, stages: Vec<Stage>) -> Result<(), String> {
    crate::job::check_range_separation(&stages)?;
    let several = stages.len() > 1;
    let input_file = system_args.file.clone();
    // Everything up to the stages (reading the input, the one-electron integrals, the ERIs' setup) under one span.
    let setup_span = instrumentation::span("Setup");
    let setup_memory = report::StageMemory::start("Setup");
    // An optimization builds a system per geometry from the same settings.
    let rebuild_args = stages.iter().any(|stage| matches!(stage, Stage::Optimize(_))).then(|| system_args.clone());
    let setup = SystemSetup::new(system_args)?;

    // 1. Every stage's input, before any integral.
    let mut prepared = Vec::with_capacity(stages.len());
    let (mut omega, mut polarization_states, mut polarization_response) = (None::<f64>, 0, false);
    let mut header_lines: Vec<(&str, String)> = Vec::new();
    let (mut header_electrons, mut header_start) = (None, None);
    for stage in stages {
        let (lines, electrons, start_line, stage) = match stage {
            Stage::Scf { params, start } => {
                let input = stages::prepare_scf(&setup, &start)?;
                if let Some(w) = params.range_separation_omega()? {
                    if omega.is_some_and(|o| o != w) {
                        return Err(format!("two SCF stages with different range separations ({} and {w}): one set of ERIs serves the job", omega.unwrap_or(w)));
                    }
                    omega = Some(w);
                }
                let electrons = setup.electrons(params.total_charge());
                let start_line = ("Start", input.description.clone());
                (params.describe(), electrons, start_line, Prepared::Scf { params: Box::new(params), input })
            }
            Stage::Casci(params) => {
                let electrons = setup.electrons(params.charge as f64);
                let n_electrons = system::whole_electrons(electrons)?;
                let source = Source::of(&params, &setup)?;
                polarization_states = polarization_states.max(stages::casci_polarization_states(&params));
                // Several roots get an SI, which with polarizable sites takes the environment's couplings.
                polarization_response |= params.roots > 1;
                let lines = vec![("Method", "CASCI".to_string()), ("Charge", params.charge.to_string())];
                let start_line = ("Orbitals", source.describe(setup.args.sap_fit()));
                (lines, electrons, start_line, Prepared::Casci { params, start: source, n_electrons })
            }
            Stage::Casscf(params) => {
                let electrons = setup.electrons(params.ci.charge as f64);
                let n_electrons = system::whole_electrons(electrons)?;
                let source = Source::of(&params.ci, &setup)?;
                polarization_states = polarization_states.max(stages::casci_polarization_states(&params.ci));
                polarization_response |= params.ci.roots > 1;
                let lines = vec![("Method", "CASSCF".to_string()), ("Charge", params.ci.charge.to_string())];
                let start_line = ("Orbitals", source.describe(setup.args.sap_fit()));
                (lines, electrons, start_line, Prepared::Casscf { params: Box::new(params), start: source, n_electrons, taken_by_si: false })
            }
            // Its files read and checked now. The first stage only with files (job::check_state_interactions): the
            // header's then.
            Stage::StateInteraction(params) => {
                polarization_response = true;
                let files = params.runs.iter().map(|path| stages::si_run_from_file(path, &setup.ctx, params.energies)).collect::<Result<Vec<_>, String>>()?;
                match files.first() {
                    Some((run, _)) => {
                        let lines = vec![("Method", "SI".to_string())];
                        let electrons = run.electrons() as f64;
                        let start_line = ("States", params.runs.join(", "));
                        (lines, electrons, start_line, Prepared::StateInteraction { params, files })
                    }
                    None => {
                        prepared.push(Prepared::StateInteraction { params, files });
                        continue;
                    }
                }
            }
            // From a file (a run on its own, or `from` in a job), read and checked now; else the previous CASSCF
            // stage's (never the first stage, job::check_caspt2).
            Stage::Caspt2(params) => match params.from.as_deref() {
                Some(path) => {
                    let input = stages::CasscfStates::from_file(path, &setup.ctx)?;
                    let what = params.method.name();
                    let states = if params.multistate == rspt2::stage::Multistate::Ms { "multistate" } else { "single state" };
                    let lines = vec![("Method", format!("{what} ({states})"))];
                    let electrons = input.electrons() as f64;
                    let start_line = ("Reference", input.description.clone());
                    (lines, electrons, start_line, Prepared::Caspt2 { params, input: Some(input) })
                }
                None => {
                    prepared.push(Prepared::Caspt2 { params, input: None });
                    continue;
                }
            },
            // From a file (a run on its own, or `from` in a job), read and checked now; else the previous stage's.
            Stage::Mp2(params) => match params.from.as_deref() {
                Some(path) => {
                    let start = Start::from_file(path, &setup.ctx)?;
                    let lines = vec![("Method", "MP2".to_string())];
                    let electrons = start.set.occupations.iter().sum::<f64>();
                    let start_line = ("Reference", start.description.clone());
                    (lines, electrons, start_line, Prepared::Mp2 { params, start: Some(start) })
                }
                None => {
                    prepared.push(Prepared::Mp2 { params, start: None });
                    continue;
                }
            },
            Stage::Response(params) => {
                polarization_response = true;
                prepared.push(Prepared::Response { params });
                continue;
            }
            Stage::Gradient(params) => {
                prepared.push(Prepared::Gradient { params });
                continue;
            }
            Stage::Optimize(params) => {
                prepared.push(Prepared::Optimize { params });
                continue;
            }
            Stage::Nto(params) => match params.from.clone() {
                Some(path) => {
                    let lines = vec![("Method", "NTO".to_string())];
                    (lines, setup.electrons(0.0), ("States", path), Prepared::Nto { params })
                }
                None => {
                    prepared.push(Prepared::Nto { params });
                    continue;
                }
            },
            Stage::Symmetry => return Err("the symmetry stage runs on its own, not in a job".to_string()),
            Stage::Guess(_) => return Err("the guess stage runs on its own, not in a job".to_string()),
        };
        if header_electrons.is_none() {
            header_lines = lines;
            header_electrons = Some(electrons);
            header_start = Some(start_line);
        }
        prepared.push(stage);
    }
    let mut si_later = false;
    for stage in prepared.iter_mut().rev() {
        match stage {
            Prepared::StateInteraction { .. } => si_later = true,
            Prepared::Casscf { taken_by_si, .. } => *taken_by_si = si_later,
            _ => {}
        }
    }
    if several {
        let chain: Vec<&str> = prepared.iter().map(Prepared::method).collect();
        header_lines.insert(0, ("Job", format!("{} stages: {}", chain.len(), chain.join(", then "))));
    }

    // 2. The system, once.
    let (start_label, start_text) = header_start.ok_or("a job needs at least one stage")?;
    let header = system::Header { method: &header_lines, electrons: header_electrons.unwrap_or(0.0), start: (start_label, &start_text) };
    let stages = stages_minimum(&prepared, &setup.ctx)?;
    let keep_environment = prepared.iter().any(|stage| matches!(stage, Prepared::Gradient { .. } | Prepared::Optimize { .. }));
    let scratch = stages_scratch(&prepared, &setup.ctx)?;
    let needs = system::JobNeeds { range_separation_omega: omega, polarization_states, polarization_response, stages, keep_environment, scratch };
    let rebuild = rebuild_args.map(|args| crate::optimize::Rebuild { args, needs: needs.clone() });
    let mut system = setup.build(needs, &header)?;
    drop(setup_memory);
    drop(setup_span);

    // 3. The stages.
    let n_stages = prepared.len();
    let mut previous: Option<Start> = None;
    // The parameters of the last SCF stage, for a following optimize stage's geometries.
    let mut last_scf: Option<SCFParameters> = None;
    // The last SCF or CASSCF, for a following response stage.
    let mut last_reference: Option<stages::ResponseReference> = None;
    let mut casscf_count = 0;
    // The CASSCF results the next `si` stage takes, each with the outputs of the caspt2 and nevpt2 stages that treated
    // its states (for perturbative `energies`: EJOB after a single-state method, HEFF after a multistate one).
    let mut for_si: Vec<(mcscf::McscfResult, Vec<rspt2::stage::Caspt2Output>)> = Vec::new();
    // Whether the last CASSCF is the last of `for_si` (a following caspt2 without `from` treats its states).
    let mut last_casscf_for_si = false;
    // The last CASSCF's orbital file, the reference file of a following caspt2 without `from`.
    let mut last_casscf_file: Option<std::path::PathBuf> = None;
    let mut pt2_count = 0;
    let mut mp2_count = 0;
    // The last CASSCF's states, for a following caspt2 stage without `from`.
    let mut for_caspt2: Option<stages::CasscfStates> = None;
    let mut states_count = 0;
    // The last states file written, for a following nto stage without `from`; and the nto stages' orbital files.
    let mut last_states: Option<std::path::PathBuf> = None;
    let mut nto_count = 0;
    let stem = std::path::Path::new(&input_file).file_stem().and_then(|s| s.to_str()).unwrap_or("job").to_string();
    // A states file (a state interaction's or a response's) next to where the calculation was started, as the
    // CASSCF's; the second in a job gets its number.
    let states_path = |count: usize| -> Result<std::path::PathBuf, String> {
        let name = if count == 1 { format!("{stem}.states.h5") } else { format!("{stem}.states.{count}.h5") };
        Ok(std::env::current_dir().map_err(|e| e.to_string())?.join(name))
    };
    // The root writes.
    let write_si = |system: &system::System, count: usize, last: &mut Option<std::path::PathBuf>, runs: &[(&stages::CasscfStates, &state_interaction::TransitionDensities)]| -> Result<(), String> {
        let path = states_path(count)?;
        *last = Some(path.clone());
        if !runtime::communicator::is_root() {
            return Ok(());
        }
        stages::write_si_file(&path, system, runs).map_err(|e| format!("could not write the states file {}: {e}", path.display()))
    };
    // The last stage that needs the polarization: every stage but an nto (a CASPT2 or MP2 for its polarized h1).
    let last_polarized = prepared.iter().rposition(|stage| !matches!(stage, Prepared::Nto { .. }));
    let outcome = (|| -> Result<(), String> {
        for (k, stage) in prepared.into_iter().enumerate() {
            system.release_polarization = Some(k) == last_polarized;
            if several {
                report::section(&format!("Stage {} of {n_stages}: {}", k + 1, stage.method()));
            }
            let _stage_span = instrumentation::span(stage.method());
            let _stage_memory = report::StageMemory::start(format!("{}. {}", k + 1, stage.method()));
            match stage {
                Prepared::Scf { params, mut input } => {
                    if let Some(previous) = previous.as_ref() {
                        input.continue_from(previous, params.unrestricted());
                    }
                    // Next to where the calculation was started; the root writes.
                    let files = if runtime::communicator::is_root() {
                        let final_path = std::env::current_dir().map_err(|e| e.to_string())?.join(format!("{stem}.scf.h5"));
                        Some(stages::ScfFiles { restart: runtime::restart::RestartFile::for_final(&final_path), final_path })
                    } else {
                        None
                    };
                    let settings = stages::ScfSettings::of(&params)?;
                    last_scf = Some((*params).clone());
                    let outcome = stages::scf(&mut system, *params, input, files)?;
                    if let Some(failure) = outcome.file_failure {
                        return Err(failure);
                    }
                    if !outcome.result.converged {
                        return Err("SCF did not converge".to_string());
                    }
                    previous = Some(Start::from_scf(&outcome.result)?);
                    last_reference = Some(stages::ResponseReference::Scf(outcome.result, settings));
                }
                Prepared::Response { params } => {
                    match last_reference.as_ref().ok_or("response takes the SCF or CASSCF of a stage before it; there is none")? {
                        stages::ResponseReference::Scf(result, settings) => {
                            let path = if params.roots > 0 {
                                states_count += 1;
                                Some(states_path(states_count)?)
                            } else {
                                None
                            };
                            drop(stages::response(&mut system, &params, result, settings, path.as_deref(), true)?);
                            last_states = path.or(last_states.take());
                        }
                        stages::ResponseReference::Casscf { result, params: casscf, n_electrons } => {
                            let path = if params.roots > 0 {
                                states_count += 1;
                                Some(states_path(states_count)?)
                            } else {
                                None
                            };
                            drop(stages::response_casscf(&mut system, &params, result, casscf, *n_electrons, path.as_deref())?);
                            last_states = path.or(last_states.take());
                        }
                    }
                }
                Prepared::Gradient { params } => match last_reference.as_ref() {
                    Some(stages::ResponseReference::Scf(result, settings)) => stages::gradient(&mut system, &params, result, settings)?,
                    _ => return Err("gradient takes the SCF of the stage before it; there is none".to_string()),
                },
                Prepared::Optimize { params } => {
                    let (Some(stages::ResponseReference::Scf(result, settings)), Some(scf), Some(rebuild)) = (last_reference.take(), last_scf.as_ref(), rebuild.as_ref()) else {
                        return Err("optimize takes the SCF of the stage before it; there is none".to_string());
                    };
                    let result = crate::optimize::run(&mut system, rebuild, &params, scf, result, &settings, &stem)?;
                    previous = Some(Start::from_scf(&result)?);
                    last_reference = Some(stages::ResponseReference::Scf(result, settings));
                }
                Prepared::Nto { params } => {
                    let file = match &params.from {
                        Some(path) => std::path::PathBuf::from(path),
                        None => last_states.clone().ok_or("nto takes the states file of an si or response stage before it, or from = \"<file>.states.h5\"; there is neither")?,
                    };
                    nto_count += 1;
                    let name = if nto_count == 1 { format!("{stem}.nto.h5") } else { format!("{stem}.nto.{nto_count}.h5") };
                    let orbital_file = std::env::current_dir().map_err(|e| e.to_string())?.join(name);
                    // The root reads, prints and writes (the states file is the root's, written by an earlier stage).
                    if runtime::communicator::is_root() {
                        crate::nto::run(&system, &params, &file, params.orbitals.then_some(orbital_file.as_path()))?;
                    }
                }
                Prepared::Casci { params, start, n_electrons } => {
                    let start = start.start(&system, n_electrons, &mut previous)?;
                    system.ensure_scratch("CASCI", &crate::integral_scratch::operations::active_space(stages::active_orbitals(&params, &start)))?;
                    let result = stages::casci(&system, &params, &start, n_electrons)?;
                    if !result.converged {
                        return Err("CASCI did not converge".to_string());
                    }
                    previous = Some(start);
                }
                Prepared::Casscf { params, start, n_electrons, taken_by_si } => {
                    let start = start.start(&system, n_electrons, &mut previous)?;
                    casscf_count += 1;
                    // Next to where the calculation was started, as the SCF's final file; a second CASSCF in a job gets
                    // its number. Every rank holds the same result; the root writes, and checkpoints into the restart
                    // file meanwhile.
                    let name = if casscf_count == 1 { format!("{stem}.casscf.h5") } else { format!("{stem}.casscf.{casscf_count}.h5") };
                    let path = std::env::current_dir().map_err(|e| e.to_string())?.join(name);
                    let restart = runtime::communicator::is_root().then(|| runtime::restart::RestartFile::for_final(&path));
                    let result = stages::casscf(&mut system, &params, &start, n_electrons, restart.as_ref())?;
                    last_reference = Some(stages::ResponseReference::Casscf { result: result.clone(), params: (*params).clone(), n_electrons });
                    if let Some(restart) = restart {
                        stages::write_casscf_file(&path, &system, &result, n_electrons).map_err(|e| format!("could not write the orbital file {}: {e}", path.display()))?;
                        report::kv("Orbital file", path.display());
                        if result.converged {
                            restart.finish();
                        }
                    }
                    last_casscf_file = Some(path);
                    if !result.converged {
                        return Err("CASSCF did not converge".to_string());
                    }
                    previous = Some(Start::from_mcscf(&result));
                    for_caspt2 = stages::CasscfStates::from_mcscf(&result);
                    last_casscf_for_si = taken_by_si;
                    if taken_by_si {
                        for_si.push((result, Vec::new()));
                    } else if let Some(run) = stages::CasscfStates::from_mcscf(&result).filter(|_| stages::has_interacting_states(&result)) {
                        // Several states: their interaction (oscillator strengths) on the fly.
                        let interaction = stages::state_interaction(&mut system, &state_interaction::StateInteractionParameters::default(), &run)?;
                        states_count += 1;
                        write_si(&system, states_count, &mut last_states, &[(&run, &interaction.densities)])?;
                    }
                }
                Prepared::StateInteraction { params, files } => {
                    // The runs since the previous si stage (job::check_state_interactions), then its files: one, or
                    // several of any spins.
                    let taken = std::mem::take(&mut for_si);
                    last_casscf_for_si = false;
                    // Perturbative energies: each run with its states' single-state energies, sorted by them (EJOB),
                    // or rotated to its multistate states (HEFF), from the last stage after it that ran the method.
                    let energies = params.energies;
                    let ran = |output: &rspt2::stage::Caspt2Output| match energies {
                        state_interaction::Energies::Caspt2 => !output.caspt2.is_empty(),
                        _ => !output.nevpt2.is_empty(),
                    };
                    let mut runs: Vec<stages::CasscfStates> = Vec::with_capacity(taken.len() + files.len());
                    for (r, (result, outputs)) in taken.iter().enumerate() {
                        let run = stages::CasscfStates::from_mcscf(result).ok_or("state interaction: a CASSCF kept no CI vectors")?;
                        if !energies.perturbative() {
                            runs.push(run);
                            continue;
                        }
                        let output = outputs.iter().rev().find(|output| ran(output)).ok_or(format!(
                            "si with energies = \"{}\": a casscf stage it takes has no stage after it that ran {}",
                            energies.key(),
                            energies.name()
                        ))?;
                        let (run, how) = stages::with_pt2_energies(&run, &stages::pt2_energies(output, energies)?, energies)?;
                        report::kv(&format!("Run {} energies", r + 1), how);
                        runs.push(run);
                    }
                    for (run, how) in files {
                        let r = runs.len() + 1;
                        report::kv(&format!("Run {r}"), &run.description);
                        if energies.perturbative() {
                            report::kv(&format!("Run {r} energies"), how);
                        }
                        runs.push(run);
                    }
                    states_count += 1;
                    if let [run] = runs.as_slice() {
                        let interaction = stages::state_interaction(&mut system, &params, run)?;
                        write_si(&system, states_count, &mut last_states, &[(run, &interaction.densities)])?;
                    } else {
                        let several = stages::state_interaction_runs(&mut system, &params, &runs)?;
                        let blocks: Vec<_> = runs.iter().zip(&several.runs).map(|(run, interaction)| (run, &interaction.densities)).collect();
                        write_si(&system, states_count, &mut last_states, &blocks)?;
                    }
                }
                Prepared::Caspt2 { params, input } => {
                    let input = match input {
                        Some(input) => input,
                        None => for_caspt2.clone().ok_or("caspt2 takes the states of a casscf stage before it, which kept no CI vectors")?,
                    };
                    report::kv("Reference", &input.description);
                    let treats_last_casscf = params.from.is_none();
                    let output = stages::caspt2(&mut system, &params, &input)?;
                    // The reference's orbital file with the energies added, next to where the calculation was
                    // started; a second in a job gets its number. The root writes.
                    let reference = match params.from.as_deref() {
                        Some(from) => Some(std::path::PathBuf::from(from)),
                        None => last_casscf_file.clone(),
                    };
                    if let Some(reference) = reference {
                        pt2_count += 1;
                        if runtime::communicator::is_root() {
                            let name = if pt2_count == 1 { format!("{stem}.pt2.h5") } else { format!("{stem}.pt2.{pt2_count}.h5") };
                            let path = std::env::current_dir().map_err(|e| e.to_string())?.join(name);
                            stages::write_pt2_file(&path, &reference, &output).map_err(|e| format!("could not write the PT2 file {}: {e}", path.display()))?;
                        }
                    }
                    // The natural orbitals of the method's averaged second-order density, beside it.
                    if let (Some(natural), true) = (&output.natural, runtime::communicator::is_root()) {
                        let method = params.method.name();
                        let what = method.to_lowercase();
                        let name = if pt2_count <= 1 { format!("{stem}.{what}.nat.h5") } else { format!("{stem}.{what}.nat.{pt2_count}.h5") };
                        let path = std::env::current_dir().map_err(|e| e.to_string())?.join(name);
                        stages::write_pt2_natural(&path, &system, method, natural).map_err(|e| format!("could not write the {method} natural orbitals {}: {e}", path.display()))?;
                        report::kv("Orbital file", path.display());
                    }
                    if treats_last_casscf && last_casscf_for_si {
                        if let Some((_, outputs)) = for_si.last_mut() {
                            outputs.push(output);
                        }
                    }
                }
                // Its natural orbitals, written next to where the calculation was started (a second in a job gets its
                // number; the root writes), are the next stage's orbitals.
                Prepared::Mp2 { params, start } => {
                    let start = start.as_ref().or(previous.as_ref()).ok_or("mp2 takes the orbitals of a stage before it, or of a file (from = \"mol.scf.h5\"); there is neither")?;
                    report::kv("Reference", &start.description);
                    let output = stages::mp2(&mut system, &params, start)?;
                    mp2_count += 1;
                    if runtime::communicator::is_root() {
                        let name = if mp2_count == 1 { format!("{stem}.mp2.h5") } else { format!("{stem}.mp2.{mp2_count}.h5") };
                        let path = std::env::current_dir().map_err(|e| e.to_string())?.join(name);
                        stages::write_mp2_file(&path, &system, &output).map_err(|e| format!("could not write the MP2 natural orbitals {}: {e}", path.display()))?;
                        report::kv("Orbital file", path.display());
                    }
                    previous = Some(Start::from_mp2(&output));
                }
            }
        }
        Ok(())
    })();

    report::print_timing_breakdown()?;
    report::print_references(&crate::bibtex_path(&input_file)?);
    report::print_warning_summary();
    outcome
}
