// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

use std::{env, eprintln};

mod citations;
mod cli;
mod help;
mod integral_scratch;
mod job;
mod nto;
mod optimize;
mod point_group;
mod scei_stage;
mod potfile;
mod runner;
mod stages;
mod system;

use cli::{parse_args, GuessParameters, Stage, SystemArgs};
use system::SystemSetup;

/// The labels of the driver's own timed phases. The others belong to the crates that do the work.
mod phases {
    /// `AedelstenContext::new`: reading the input and, with core AIMPs, building their operators (an unscreened
    /// direct J/K walk per AIMP).
    pub const CONTEXT: &str = "Input and core AIMP setup";
    pub const SHELL_PAIRS: &str = "Shell pairs";
    pub const SCRATCH: &str = "Scratch";
    pub const EMBEDDING_AIMP_OPERATORS: &str = "Embedding AIMP operators";
    pub const ERI_DATA: &str = "ERI data (Direct)";
    /// The primitive shell pairs and contraction of an X2C gradient.
    pub const PRIMITIVE_PAIRS: &str = "Primitive shell pairs";
    pub const RESTART_OVERLAP: &str = "Overlap with restart basis";
    pub const MODEL_FOCKIAN: &str = "Model Fock guess";
    pub const SAP_SCREENING: &str = "SAP guess screening";
    pub const SCF: &str = "SCF iterations";
    pub const FINAL_FILE: &str = "Orbital file";
    pub const PICTURE_CHANGED_PROPERTIES: &str = "Picture-changed property integrals";
    /// The exchange-correlation kernel's ground state on the grid (a response stage of a Kohn-Sham SCF).
    pub const RESPONSE_KERNEL: &str = "Exchange-correlation kernel setup";
}

fn main() -> std::process::ExitCode {
    // MPI for the whole process, initialized here and finalized when the session drops at the end: before anything
    // else runs, in particular before the first AedelstenContext::new, which finds MPI up. Its world is every
    // distributed computation's communicator and decides which rank writes the report and the files.
    let session = match aedelsten_mpi::Session::init(runtime::communicator::THREAD_LEVEL)
        .and_then(|session| Ok((session.world()?, session)))
        .map_err(|e| format!("MPI: {e}"))
        .and_then(|(world, session)| runtime::communicator::set_world(world).map(|()| session))
    {
        Ok(session) => session,
        Err(e) => {
            eprintln!("Error: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    report::init();
    let outcome = run();
    report::flush_c_output();
    // Everything run() owned (in particular the scratch guard) is dropped by now; this is the one
    // place a failure is reported, once.
    let code = match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            report::error(&with_integral_scratch_hint(e));
            std::process::ExitCode::FAILURE
        }
    };
    drop(session);
    code
}

/// `error`, with the setting to change when it is the integral library's scratch that was too small.
fn with_integral_scratch_hint(error: String) -> String {
    if error.contains("scratch of") && error.contains("too small") {
        format!("{error}\n  The integral scratch is measured from the basis unless --integral-scratch <MiB> sets it (in a job file, integral-scratch = <MiB> under [system]); a stage needing more is a bug to report.")
    } else {
        error
    }
}

fn run() -> Result<(), String> {
    // `job <file>`: the stages of a job file; otherwise one stage from the command line.
    let argv: Vec<String> = env::args().collect();
    if matches!(argv.get(1).map(String::as_str), Some("help" | "--help" | "-h")) {
        print!("{}", help::run(argv.get(2).map(String::as_str))?);
        return Ok(());
    }
    let (system_args, stages) = if argv.get(1).map(String::as_str) == Some("job") {
        let path = argv.get(2).ok_or("job needs a job file: facett job <file.toml>")?;
        if argv.len() > 3 {
            return Err(format!("job takes only the job file; '{}' and the rest belong in it", argv[3]));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read the job file {path}: {e}"))?;
        let parsed = job::parse(&text).map_err(|e| format!("job file {path}, {e}"))?;
        if job::is_scei(&parsed) {
            let scei = scei_stage::job_from(&parsed).map_err(|e| format!("job file {path}:\n{e}"))?;
            report::say!("{}", version_line());
            citations::program();
            if let Some(error) = mpi_launch_error(cfg!(feature = "mpi"), launched_mpi_ranks(|name| env::var(name).ok())) {
                return Err(error);
            }
            return scei_stage::run(scei, &bibtex_path(path)?);
        }
        job::job_from(&parsed).map_err(|e| format!("job file {path}:\n{e}"))?
    } else {
        let (system_args, stage) = parse_args()?;
        (system_args, vec![stage])
    };
    if system_args.file.is_empty() {
        return Err("no system file given: --system <file> (in a job file, system = \"<file>\" under [system])".to_string());
    }
    report::say!("{}", version_line());
    citations::program();
    if let Some(error) = mpi_launch_error(cfg!(feature = "mpi"), launched_mpi_ranks(|name| env::var(name).ok())) {
        return Err(error);
    }
    match stages.as_slice() {
        [Stage::Symmetry] => run_symmetry(system_args),
        [Stage::Guess(params)] => run_guess(system_args, *params),
        _ => runner::run_stages(system_args, stages),
    }
}

/// The `symmetry` stage: the point group of the QM region and how to ask for it, then exit; no integrals.
/// Succeeds whatever it finds; only an unreadable input is a failure.
fn run_symmetry(system_args: SystemArgs) -> Result<(), String> {
    let mut setup = SystemSetup::without_symmetry(system_args)?;
    point_group::dry_run(&mut setup.ctx, &setup.args)?;
    report::print_references(&bibtex_path(&setup.args.file)?);
    report::print_warning_summary();
    Ok(())
}

/// The `guess` stage: the guess orbitals only, written as `<input>.guess.h5` next to where the run was started, to
/// inspect and edit before an SCF restarts from them (`stages::guess`). Needs no two-electron integrals, so none are
/// stored.
fn run_guess(mut system_args: SystemArgs, params: GuessParameters) -> Result<(), String> {
    system_args.eri_storage_override = Some(integrals::EriStorage::Direct);
    let setup = SystemSetup::new(system_args)?;
    let electrons = setup.electrons(params.charge);
    let n_electrons = system::whole_electrons(electrons)?;
    let n_open = params.multiplicity.map_or(n_electrons % 2, |m| m - 1);
    if n_open > n_electrons || (n_electrons - n_open) % 2 != 0 {
        return Err(format!("multiplicity {} does not fit {n_electrons} electrons", n_open + 1));
    }
    let stem = std::path::Path::new(&setup.args.file).file_stem().and_then(|s| s.to_str()).unwrap_or("guess").to_string();
    let path = env::current_dir().map_err(|e| e.to_string())?.join(format!("{stem}.guess.h5"));
    let bib = bibtex_path(&setup.args.file)?;
    let method = [("Method", "guess orbitals only (no SCF)".to_string()), ("Charge", params.charge.to_string()), ("Multiplicity", (n_open + 1).to_string())];
    let start = stages::Start::guess_description(params.guess, setup.args.sap_fit());
    let header = system::Header { method: &method, electrons, start: ("Guess", &start) };
    let system = setup.build(system::JobNeeds::default(), &header)?;
    let outcome = stages::guess(&system, params.guess, n_electrons, n_open, &path);
    report::print_timing_breakdown()?;
    report::print_references(&bib);
    report::print_warning_summary();
    outcome
}

/// The run's BibTeX file, `<input stem>.bib`, next to where the run was started, as its other files.
fn bibtex_path(input: &str) -> Result<std::path::PathBuf, String> {
    let stem = std::path::Path::new(input).file_stem().and_then(|s| s.to_str()).unwrap_or("facett");
    Ok(env::current_dir().map_err(|e| e.to_string())?.join(format!("{stem}.bib")))
}

/// The run's first line: this program's version and the Ädelsten it was built with, each with its source commit
/// when built from a git checkout, then the build (MPI, unchecked arrays).
fn version_line() -> String {
    versions_of(
        (env!("CARGO_PKG_VERSION"), option_env!("FACETT_SOURCE_COMMIT")),
        (aedelsten::get_version(), aedelsten::get_source_commit()),
        &build_description(),
    )
}

fn versions_of(facett: (&str, Option<&str>), aedelsten: (&str, Option<&str>), build: &str) -> String {
    let with_commit = |(version, commit): (&str, Option<&str>)| match commit {
        Some(commit) => format!("{version}, commit {commit}"),
        None => version.to_string(),
    };
    format!("Facett {} ({build}), Ädelsten {}", with_commit(facett), with_commit(aedelsten))
}

/// What this binary was built with, for the run header.
fn build_description() -> String {
    let mut parts = Vec::new();
    if cfg!(feature = "mpi") {
        parts.push(format!("MPI, {} rank{}", runtime::communicator::world().size(), if runtime::communicator::world().size() == 1 { "" } else { "s" }));
    } else {
        parts.push("no MPI".to_string());
    }
    if cfg!(feature = "unchecked-arrays") {
        parts.push("unchecked arrays".to_string());
    }
    parts.join(", ")
}

/// The number of ranks the launcher started this process with, from the environment it announces
/// them in (Open MPI, and MPICH/Intel MPI); `None` if not launched under MPI.
fn launched_mpi_ranks(var: impl Fn(&str) -> Option<String>) -> Option<usize> {
    ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE"].iter().filter_map(|name| var(name)).filter_map(|v| v.parse::<usize>().ok()).find(|&ranks| ranks > 1)
}

/// Without the `mpi` feature every process believes it is the only one: launched as `mpirun -n 4`, the
/// four copies would each run the whole calculation and write the same output files, so that is an
/// error, not something to run through.
fn mpi_launch_error(built_with_mpi: bool, launched_ranks: Option<usize>) -> Option<String> {
    match launched_ranks {
        Some(ranks) if !built_with_mpi => Some(format!(
            "started under MPI with {ranks} ranks, but this binary was built without the `mpi` feature: each of the \
             {ranks} processes would run the whole calculation and write the same files. Rebuild with `--features mpi`, \
             or run without mpirun."
        )),
        _ => None,
    }
}

#[cfg(test)]
mod launch_tests {
    use super::*;

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string())
    }

    /// Both programs' versions, each with its commit when it was built from a git checkout.
    #[test]
    fn the_version_line_names_both_programs_and_their_commits() {
        assert_eq!(
            versions_of(("0.5.0", Some("0123456789ab")), ("0.5.0", Some("ba9876543210")), "no MPI"),
            "Facett 0.5.0, commit 0123456789ab (no MPI), Ädelsten 0.5.0, commit ba9876543210"
        );
        assert_eq!(versions_of(("0.5.0", None), ("0.5.0", None), "MPI, 4 ranks"), "Facett 0.5.0 (MPI, 4 ranks), Ädelsten 0.5.0");
        assert!(version_line().contains(&format!("Ädelsten {}", aedelsten::get_version())));
    }

    #[test]
    fn the_launcher_environment_gives_the_rank_count() {
        assert_eq!(launched_mpi_ranks(env(&[("OMPI_COMM_WORLD_SIZE", "4")])), Some(4));
        assert_eq!(launched_mpi_ranks(env(&[("PMI_SIZE", "8")])), Some(8));
        assert_eq!(launched_mpi_ranks(env(&[])), None);
        assert_eq!(launched_mpi_ranks(env(&[("OMPI_COMM_WORLD_SIZE", "1")])), None, "one rank is an ordinary run");
        assert_eq!(launched_mpi_ranks(env(&[("OMPI_COMM_WORLD_SIZE", "many")])), None);
    }

    #[test]
    fn a_binary_without_mpi_refuses_to_run_under_mpirun_and_one_with_mpi_does_not() {
        let error = mpi_launch_error(false, Some(4)).expect("an error");
        assert!(error.contains("4 ranks") && error.contains("--features mpi"), "{error}");
        assert_eq!(mpi_launch_error(true, Some(4)), None);
        assert_eq!(mpi_launch_error(false, None), None, "no mpirun: nothing to refuse");
    }

    #[test]
    fn a_too_small_scratch_names_the_setting_and_other_errors_are_unchanged() {
        let error = with_integral_scratch_hint("scratch of 64.00 MiB too small: needs at least 94.53 MiB (99122400 bytes); pass a larger size to set_scratch".to_string());
        assert!(error.contains("--integral-scratch <MiB>") && error.contains("integral-scratch = <MiB>"), "{error}");
        assert_eq!(with_integral_scratch_hint("cannot read the job file".to_string()), "cannot read the job file");
    }
}
