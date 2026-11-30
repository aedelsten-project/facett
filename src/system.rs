// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The system a run computes on, built once per process and shared by every stage: the
// aedelsten context with its nuclear model and embedding, the ERI storage and screening chosen for the whole job, the
// integrals, and the communicator. Two phases, so that a stage can check its input files against the basis before any
// integral is computed (a wrong file fails at once):
//
//   SystemSetup::new    the context, its nuclear model and its point group (cheap: the input is parsed, nothing
//                       computed)
//   SystemSetup::build  external multipoles and polarizable sites, the ERI decision from every stage's needs and the
//                       memory budget, the "Calculation" block, the integrals, the system's memory plan

use aedelsten::AedelstenContext;
use integrals::{EriBackend, EriStorage, IntegralInput, SchwarzLevels, Screening};
use runtime::communicator::Communicator;

use crate::cli::{Nucleus, SymmetryChoice, SystemArgs};
use crate::phases;

/// The context before any integral work: what a stage checks its inputs against.
pub(crate) struct SystemSetup {
    pub(crate) ctx: AedelstenContext,
    pub(crate) args: SystemArgs,
    /// The BLAS threads per rank and where the count came from (`--threads`).
    pub(crate) threads: runtime::threads::Resolved,
    /// The xfield file converted from `pe-potential`, which `args.xfield` and `args.polarizable` name; removed once read.
    pub(crate) converted: Option<ConvertedPotential>,
}

/// An xfield file in the scratch area made from a potential file (`pe-potential`), and its description for the header.
/// Removed when dropped.
pub(crate) struct ConvertedPotential {
    path: std::path::PathBuf,
    description: String,
}

impl ConvertedPotential {
    /// `pot` converted into the scratch area (one file per rank, named by the process), with `args.xfield` and
    /// `args.polarizable` set to it as far as it has multipoles and polarizabilities.
    fn convert(pot: &str, args: &mut SystemArgs) -> Result<ConvertedPotential, String> {
        let text = std::fs::read_to_string(pot).map_err(|e| format!("pe-potential {pot}: {e}"))?;
        let potential = crate::potfile::Potential::parse(&text, pot)?;
        let stem = std::path::Path::new(pot).file_stem().and_then(|s| s.to_str()).unwrap_or("pot");
        let path = runtime::temporary::base_dir().join(format!("facett_{}_{stem}.xfield", std::process::id()));
        std::fs::write(&path, potential.to_xfield()).map_err(|e| format!("pe-potential {pot}: writing {}: {e}", path.display()))?;
        let name = path.to_str().ok_or_else(|| format!("the scratch path {} is not UTF-8", path.display()))?.to_string();
        if potential.has_multipoles() {
            args.xfield = Some(name.clone());
        }
        if potential.has_polarizabilities() {
            args.polarizable = Some(name);
        }
        Ok(ConvertedPotential { description: format!("{pot}: {}", potential.describe()), path })
    }
}

impl Drop for ConvertedPotential {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).ok();
    }
}

/// What the stages of a job need from the system, decided before any integral is computed.
#[derive(Default, Clone)]
pub(crate) struct JobNeeds {
    /// The range-separation parameter of a range-separated hybrid (long- and short-range ERIs when stored).
    pub(crate) range_separation_omega: Option<f64>,
    /// States the polarizable embedding keeps induced dipoles for (state-specific polarization of several roots;
    /// 0 otherwise). Fixed when the polarization is set up.
    pub(crate) polarization_states: usize,
    /// Whether a response stage needs the induced dipoles' response (one density per call).
    pub(crate) polarization_response: bool,
    /// The largest of the stages' least memory, estimated from their parameters (`runner::stages_minimum`): the stage
    /// and its bytes. The ERI choice keeps room for it, and a budget that cannot hold it is warned of at once.
    pub(crate) stages: Option<(&'static str, usize)>,
    /// Whether a stage differentiates the energy (a gradient): the external multipoles and the embedding AIMP
    /// operators stay after h1 is built, instead of being freed.
    pub(crate) keep_environment: bool,
    /// The integral library's operations the stages run, as far as they are known before any integral: the integral
    /// scratch is sized for them (with the ERI data and the restricted Fock build every job has; `integral_scratch`).
    pub(crate) scratch: Vec<aedelsten::ScratchOperation>,
}

/// The stage-specific lines of the "Calculation" block.
pub(crate) struct Header<'a> {
    pub(crate) method: &'a [(&'a str, String)],
    pub(crate) electrons: f64,
    /// Label and description of where the orbitals start from.
    pub(crate) start: (&'a str, &'a str),
}

pub(crate) struct System {
    pub(crate) ctx: AedelstenContext,
    pub(crate) integrals: IntegralInput,
    pub(crate) eri_storage: EriStorage,
    pub(crate) screening: Screening,
    pub(crate) comm: Communicator,
    /// The memory budget per rank (`runtime::budget`): a stage plans against `budget.held_now()`, the budget less what
    /// the process holds when the stage starts (the system's data and what earlier stages kept).
    pub(crate) budget: runtime::budget::Budget,
    /// The population analyses to print (`--properties`).
    pub(crate) properties: properties::Analyses,
    /// The integral scratch in bytes (the library's scratch): the need measured at setup, or `--integral-scratch`.
    pub(crate) scratch: usize,
    /// `--integral-scratch`, the scratch's override.
    pub(crate) scratch_override: Option<usize>,
    /// The basis the scratch's query is cached for (with X2C, the ERI data on the primitive blocks too).
    pub(crate) scratch_basis: crate::integral_scratch::BasisKey,
    /// The fits of the SAP guess (`--sap-fit`, resolved).
    pub(crate) sap_fit: aedelsten::SapFit,
    /// The effective external field in the dipole operators of the response and state-interaction stages: polarizable
    /// sites, unless `no-eef`.
    pub(crate) eef: bool,
    /// Whether the external multipoles and embedding AIMP operators were kept after h1 (`JobNeeds::keep_environment`).
    pub(crate) environment_kept: bool,
    /// The X2C options of the one-electron Hamiltonian (`--x2c`), `None` without X2C.
    pub(crate) x2c: Option<integrals::X2COptions>,
    /// Whether the running stage is the last that needs the polarization (`runner`): a CASPT2 or MP2 stage then frees
    /// it once it has its polarized h1, so that its memory (the kept field integrals) is the stage's.
    pub(crate) release_polarization: bool,
    /// Whether the polarization was set up for the induction's response (`JobNeeds::polarization_response`): the
    /// response stage and the state interaction's environment response need it.
    pub(crate) polarization_response: bool,
}

impl SystemSetup {
    /// The context of `args.file`, in the contraction type `--contraction` picks, with the nuclear model of
    /// `--nucleus`: right after the context is built, since the nuclear repulsion and attraction depend on it and a
    /// polarization state that caches the static field refuses the change. Then the point group of `--symmetry`
    /// (none by default), before any integral: aedelsten cleans what it computes once the group is set.
    pub(crate) fn new(args: SystemArgs) -> Result<SystemSetup, String> {
        let mut setup = Self::without_symmetry(args)?;
        crate::point_group::set(&mut setup.ctx, &setup.args)?;
        Ok(setup)
    }

    /// `new` with the gradient centres (the QM atoms and ghosts) moved to `positions` (`(3, n_gradient_centres)`, bohr)
    /// before the point group is set: the same input at another geometry, its environment where it was.
    pub(crate) fn at_positions(args: SystemArgs, positions: &[f64]) -> Result<SystemSetup, String> {
        let mut setup = Self::without_symmetry(args)?;
        setup.ctx.set_centre_positions(positions).map_err(|e| e.to_string())?;
        crate::point_group::set(&mut setup.ctx, &setup.args)?;
        Ok(setup)
    }

    /// `new` without the point group: for the `symmetry` stage, which detects it itself and reports a failure
    /// instead of ending on it.
    pub(crate) fn without_symmetry(mut args: SystemArgs) -> Result<SystemSetup, String> {
        let converted = args.pot.clone().map(|pot| ConvertedPotential::convert(&pot, &mut args)).transpose()?;
        let threads = runtime::threads::set_threads(args.threads, &runtime::communicator::world())?;
        let mut ctx = report::timed(phases::CONTEXT, || AedelstenContext::new(&args.file, args.contraction, &runtime::communicator::world())).map_err(|e| e.to_string())?;
        match args.nucleus() {
            Nucleus::Point => {}
            Nucleus::Gaussian => ctx.set_finite_nuclear_model(aedelsten::FiniteModel::VisscherDyall).map_err(|e| e.to_string())?,
        }
        Ok(SystemSetup { ctx, args, threads, converted })
    }

    /// The electron count at total charge `charge`.
    pub(crate) fn electrons(&self, charge: f64) -> f64 {
        self.ctx.compute_nuclear_charge() - charge
    }

    /// The embedding, the ERI decision, the "Calculation" block and the integrals.
    pub(crate) fn build(self, needs: JobNeeds, header: &Header<'_>) -> Result<System, String> {
        let SystemSetup { mut ctx, args, threads, converted } = self;
        // External point charges/multipoles (`multipoles`): folded into h1 and the scalar energy by the one-electron
        // integrals whenever the context has them.
        if let Some(xfield) = &args.xfield {
            ctx.set_external_multipoles(xfield).map_err(|e| e.to_string())?;
        }
        // Polarizable embedding (`polarizable-sites`). After the external multipoles (part of the static field at the
        // polarizable sites, which set_polarization computes once and keeps unless --recompute-static-field) and
        // before they are freed in compute_integrals. The induction needs shell pairs and the scratch on every Fock
        // build, so those are kept alive whenever this is on.
        let JobNeeds { range_separation_omega, polarization_states, polarization_response, stages, keep_environment, scratch } = needs;
        // The integral scratch, from the input alone: before the ERI choice, which keeps room for it.
        let basis = crate::integral_scratch::BasisKey::of(&ctx, &args.file)?;
        let mut operations = vec![aedelsten::ScratchOperation::EriData, aedelsten::ScratchOperation::RestrictedFock];
        // AMFI's integrals, made with the one-electron ones when the spin-orbit coupling includes them.
        if args.x2c_options().is_some_and(|x2c| x2c.amfi) {
            operations.push(aedelsten::ScratchOperation::Amfi);
        }
        for operation in scratch {
            if !operations.iter().any(|known| format!("{known:?}") == format!("{operation:?}")) {
                operations.push(operation);
            }
        }
        let measured = crate::integral_scratch::measure(&ctx, &basis, &operations, args.x2c)?;
        let scratch_bytes = crate::integral_scratch::size(&measured, args.scratch);
        let reserved = stages.map_or(0, |(_, bytes)| bytes);
        if let Some(polarizable) = &args.polarizable {
            let setup = ctx.set_polarizable_sites(polarizable).and_then(|()| {
                ctx.set_polarization(aedelsten::PolarizationOptions {
                    damping: if args.thole_damping { aedelsten::Damping::thole() } else { aedelsten::Damping::None },
                    static_field: if args.recompute_static_field {
                        aedelsten::StaticFieldPolicy::Recompute
                    } else {
                        aedelsten::StaticFieldPolicy::Cache
                    },
                    state_slots: polarization_states,
                    response_batch: if polarization_response { integrals::POLARIZATION_RESPONSE_BATCH } else { 0 },
                    chunking: aedelsten::SiteChunking::Budget(Some(integrals::POLARIZATION_CHUNK)),
                    // None kept yet: their budget is set once the system is built (`keep_field_integrals`).
                    resident_field_budget: None,
                    ..aedelsten::PolarizationOptions::default()
                })
            });
            setup.map_err(|e| e.to_string())?;
        }

        check_budget_against_machine(&args.memory);
        let eri_storage = choose_eri_storage(&args, &ctx, range_separation_omega.is_some(), scratch_bytes + reserved);
        let (schwarz_levels, overlap_threshold) = resolve_screening(args.schwarz_threshold, args.overlap_threshold);
        let screening = Screening::from_levels(schwarz_levels, overlap_threshold);
        if let Some(warning) = screening_warning(schwarz_levels.last, overlap_threshold) {
            report::warn(warning);
        }
        print_calculation(&args, header, &ctx, &threads, eri_storage, (schwarz_levels, overlap_threshold));
        // The converted potential file was read by the embedding's setters above.
        if let Some(converted) = converted {
            report::kv("Potential file", &converted.description);
        }
        crate::point_group::print(&ctx)?;
        crate::integral_scratch::report(&measured, args.scratch, scratch_bytes);
        let integrals = compute_integrals(&mut ctx, &args, eri_storage, screening, range_separation_omega, keep_environment, scratch_bytes)?;
        crate::point_group::print_integral_reports(&ctx)?;
        let plan = memory_plan(&ctx, &integrals);
        report::memory_plan(&plan, &args.memory);
        if !plan.fits(&args.memory) {
            return Err(report::memory_overrun(&plan, &args.memory));
        }
        if args.polarizable.is_some() {
            keep_field_integrals(&mut ctx, &args.memory, reserved)?;
        }
        if let Some((stage, bytes)) = stages {
            report::memory_note("Kept for the stages", format_args!("{} ({stage}'s least, estimated)", report::Bytes(bytes)));
            // Measured, so that the kept field integrals count.
            let left = args.memory.held_now().available();
            if bytes > left {
                report::warn(format!(
                    "the {stage} stage needs about {} at least and the budget leaves {} after the system: it will likely stop there; give --memory {:.1} or more",
                    report::bytes(bytes),
                    report::bytes(left),
                    ((args.memory.bytes() - left + bytes) as f64 / (1u64 << 30) as f64 * 10.0).ceil() / 10.0,
                ));
            }
        }
        drop(plan);
        let comm = runtime::communicator::world();
        let eef = args.eef && args.polarizable.is_some();
        let x2c = args.x2c_options();
        Ok(System { ctx, integrals, eri_storage, screening, comm, budget: args.memory, properties: args.properties, scratch: scratch_bytes, scratch_override: args.scratch, scratch_basis: basis, sap_fit: args.sap_fit(), eef, environment_kept: keep_environment, x2c, release_polarization: false, polarization_response: polarization_response && args.polarizable.is_some() })
    }
}

impl System {
    /// The integral scratch large enough for `operations`, which a stage is about to run: measured as at setup
    /// (cached), and grown if they need more than it has (an operation not known at setup: a CASSCF's active space from
    /// an earlier stage); with `--integral-scratch`, a warning instead. `stage` names the stage in the report.
    pub(crate) fn ensure_scratch(&mut self, stage: &str, operations: &[aedelsten::ScratchOperation]) -> Result<(), String> {
        let measured = crate::integral_scratch::measure(&self.ctx, &self.scratch_basis, operations, false)?;
        let need = measured.need();
        if need <= self.scratch {
            return Ok(());
        }
        if self.scratch_override.is_some() {
            report::warn(format!("the {stage} stage needs {} of integral scratch, more than the {} given (--integral-scratch)", report::bytes(need), report::bytes(self.scratch)));
            return Ok(());
        }
        report::kv("Integral scratch", format!("grown to {} for the {stage} stage (its operations were not known at setup)", report::bytes(need)));
        self.ctx.free_scratch();
        self.ctx.set_scratch(integrals::size_of_bytes(need)).map_err(|e| format!("the integral scratch for the {stage} stage: {e}"))?;
        self.scratch = need;
        Ok(())
    }

    /// The full-range ERI backend over this system's integrals.
    pub(crate) fn eri_backend(&self) -> Result<EriBackend<'_>, String> {
        self.integrals.eri_backend(&self.ctx, None)
    }

    /// `eri_backend` for an iterative stage (a CASSCF): a Direct one starts at the first Schwarz level.
    pub(crate) fn eri_backend_stepped(&self) -> Result<EriBackend<'_>, String> {
        self.integrals.eri_backend_stepped(&self.ctx, None)
    }
}

/// The share of what the budget leaves, after the system and the stages' least, that the polarizable sites' field
/// integrals may take: the rest covers the estimate's error and what the stages make beside their least.
const FIELD_INTEGRALS_SHARE: f64 = 0.9;

/// The bytes the field integrals may take of `available`, after `room` for the stages' least.
fn field_integral_budget(available: usize, room: usize) -> usize {
    (available.saturating_sub(room) as f64 * FIELD_INTEGRALS_SHARE) as usize
}

/// Keeps the polarizable sites' field integrals once the system is built: each rank those of the first of its sites
/// that `field_integral_budget` of what its budget leaves now (measured), after `reserved` for the stages' least,
/// holds; the rest are evaluated in every induction. Then the memory plan's note (`report_field_integrals`).
/// Collective.
fn keep_field_integrals(ctx: &mut aedelsten::AedelstenContext, memory: &runtime::budget::Budget, reserved: usize) -> Result<(), String> {
    let held = memory.held_now();
    let budget = field_integral_budget(held.available(), reserved);
    ctx.set_resident_field_budget(Some((budget >> 20, aedelsten::arrays::scratch::ByteUnit::MiB))).map_err(|e| format!("the field integrals kept: {e}"))?;
    report_field_integrals(ctx, held.committed(), reserved)
}

/// Where the polarizable sites' field integrals are held, in the memory plan: the kept ones of each rank (its first
/// sites, as far as its budget holds them, `held` bytes held then and `room` kept for the stages); the rest are
/// evaluated in every induction, twice a Fock build, handed out over the ranks. The plan gives the `--memory` that
/// keeps them all, a rank's and the node's; a warning repeats it when some are evaluated. Collective.
fn report_field_integrals(ctx: &aedelsten::AedelstenContext, held: usize, room: usize) -> Result<(), String> {
    let storage = ctx.get_polarization_storage().map_err(|e| e.to_string())?;
    // Collective, so every rank asks for the node's size whatever it keeps.
    let node_ranks = runtime::communicator::world().node().map_err(|e| e.to_string())?.size().max(1);
    let evaluated = storage.sites - storage.sites_in_memory;
    let mut parts = vec![format!("{} in memory ({})", storage.sites_in_memory, report::Bytes(storage.sites_in_memory * storage.bytes_per_site))];
    if evaluated > 0 {
        parts.push(format!("{evaluated} evaluated in each induction"));
    }
    report::memory_note("Field integrals", format_args!("of a rank's {} sites (rank 0's): {}", storage.sites, parts.join(", ")));
    // The budget is given in whole MiB: a MiB more each way.
    let gib = (held + room) as f64 / (1u64 << 30) as f64 + (storage.bytes_to_keep + 2 * (1 << 20)) as f64 / FIELD_INTEGRALS_SHARE / (1u64 << 30) as f64;
    let all = format!(
        "--memory {:.1} ({} a rank, {} for the node's {node_ranks} ranks)",
        (gib * 10.0).ceil() / 10.0,
        report::Bytes(storage.bytes_to_keep),
        report::Bytes(storage.bytes_to_keep.saturating_mul(node_ranks))
    );
    report::memory_note("  all kept with", &all);
    if evaluated > 0 {
        report::warn(format!(
            "the field integrals of {evaluated} of a rank's {} polarizable sites are evaluated twice in every Fock build; {all} keeps them all in memory, and more nodes share them out",
            storage.sites
        ));
    }
    Ok(())
}

/// `electrons` as a count: a whole, non-negative number, or an error.
pub(crate) fn whole_electrons(electrons: f64) -> Result<usize, String> {
    let n = electrons.round();
    if (electrons - n).abs() > 1e-8 || n < 0.0 {
        return Err(format!("{electrons} electrons is not a whole, non-negative number"));
    }
    Ok(n as usize)
}

/// The Schwarz thresholds an iterative stage's direct walks start at and end at when none are given.
const SCHWARZ_LEVELS_DEFAULT: SchwarzLevels = SchwarzLevels { start: 1e-9, last: 1e-11 };

/// The overlap screening threshold sits this factor below the final Schwarz threshold: dropping primitive pairs by
/// overlap is an approximation on top of the Schwarz screening, and the shell pairs it forms are fixed for the run, so
/// it is set for the final level, below the error that level allows.
const OVERLAP_SAFETY_FACTOR: f64 = 0.01;

/// The thresholds to use: the given values, else `SCHWARZ_LEVELS_DEFAULT` and an overlap threshold
/// `OVERLAP_SAFETY_FACTOR` times the final Schwarz one (so tightening the Schwarz thresholds tightens both; with
/// Schwarz screening off, no overlap screening either).
fn resolve_screening(schwarz: Option<SchwarzLevels>, overlap: Option<f64>) -> (SchwarzLevels, f64) {
    let schwarz = schwarz.unwrap_or(SCHWARZ_LEVELS_DEFAULT);
    (schwarz, overlap.unwrap_or(OVERLAP_SAFETY_FACTOR * schwarz.last))
}

/// A warning if the overlap threshold is not at least `1 / OVERLAP_SAFETY_FACTOR` times smaller than
/// the final Schwarz threshold. A Schwarz threshold of 0 means no Schwarz screening, so there is nothing
/// for the overlap screening to be small relative to. (The tiny relative slack keeps the defaults,
/// which sit exactly on the factor, from tripping over floating-point representation.)
fn screening_warning(schwarz: f64, overlap: f64) -> Option<String> {
    if schwarz > 0.0 && overlap > OVERLAP_SAFETY_FACTOR * schwarz * (1.0 + 1e-9) {
        Some(format!(
            "the overlap screening threshold ({}) is not at least {:.0} times smaller than the \
             Schwarz threshold ({}), so dropping primitive pairs by overlap can cost as much accuracy as \
             the Schwarz screening is meant to allow. Use --overlap-threshold {} or smaller, or raise \
             --schwarz-threshold.",
            report::short_e(overlap),
            1.0 / OVERLAP_SAFETY_FACTOR,
            report::short_e(schwarz),
            report::short_e(OVERLAP_SAFETY_FACTOR * schwarz),
        ))
    } else {
        None
    }
}

/// How the two-electron integrals are held: an explicit --eri-storage wins; under MPI with more than one rank, Direct
/// (every rank would hold its own n^4); otherwise stored while the dense
/// tensor(s) fit what the budget leaves after what the process holds and `reserved` (the integral scratch and the room
/// kept for the stages), and the stored-ERI cap.
fn choose_eri_storage(args: &SystemArgs, ctx: &AedelstenContext, range_separated: bool, reserved: usize) -> EriStorage {
    args.eri_storage_override.unwrap_or_else(|| {
        if runtime::communicator::world().size() > 1 {
            return EriStorage::Direct;
        }
        // What the process holds now (the parsed input, the polarization with its kept field integrals) is measured;
        // the integral scratch comes later, with the integrals, and is in `reserved` with the stages' least.
        let available = args.memory.held_now().available().saturating_sub(reserved);
        integrals::choose_eri_storage(ctx.get_n_cont(), range_separated, available)
    })
}

/// A warning when the budget exceeds the memory this process could have (a cgroup limit, else the machine's); the
/// budget is the user's, detection only checks it. Under MPI the ranks on a node share that memory, which this check
/// does not take into account.
fn check_budget_against_machine(budget: &runtime::budget::Budget) {
    if let Some(machine) = integrals::detect_budget_bytes()
        && budget.bytes() as u64 > machine
    {
        report::warn(format!(
            "the memory budget ({} per rank) exceeds this machine's or job's memory ({}): lower --memory",
            report::bytes(budget.bytes()),
            report::bytes(machine as usize),
        ));
    }
}

/// The system's memory plan, made once its integrals exist: what it holds for the whole job, measured (the integral
/// library's own breakdown, the "Integral library memory" block; `IntegralInput::memory_bytes`; the rest of the live
/// Rust heap, the parsed input and the program's own data, as "Other").
fn memory_plan(ctx: &AedelstenContext, integrals: &IntegralInput) -> runtime::budget::Plan {
    let mut plan = runtime::budget::Plan::new("system");
    let mut breakdown = [0usize; aedelsten::MEMORY_BREAKDOWN_FIELDS.len()];
    let library = if ctx.memory_breakdown(&mut breakdown).is_ok() { breakdown.iter().sum() } else { 0 };
    plan.persistent("Integral library", library, "scratch included");
    let label = match (integrals.eri_storage, integrals.sr_eris.is_some()) {
        (EriStorage::Stored, false) => "Integrals, stored ERIs",
        (EriStorage::Stored, true) => "Integrals, stored ERIs (x2)",
        _ => "One-electron integrals",
    };
    plan.persistent(label, integrals.memory_bytes(), "");
    let other = instrumentation::memory::live_bytes().saturating_sub(library + integrals.memory_bytes());
    plan.persistent("Other", other, "the rest of the heap, measured");
    plan
}

/// The integrals every method starts from: shell pairs and scratch, embedding AIMP operators,
/// the Direct ERI data when Direct, then the one-electron matrices and (when stored) the ERIs.
/// External multipoles and embedding AIMPs are freed afterwards (they are in h1 by then) unless `keep_environment`
/// (a gradient differentiates their operators); shell pairs and scratch stay (Direct and the properties need them).
fn compute_integrals(
    ctx: &mut AedelstenContext,
    args: &SystemArgs,
    eri_storage: EriStorage,
    screening: Screening,
    range_separation_omega: Option<f64>,
    keep_environment: bool,
    scratch: usize,
) -> Result<IntegralInput, String> {
    report::timed(phases::SHELL_PAIRS, || ctx.set_shell_pairs(screening.overlap)).map_err(|e| e.to_string())?;
    report::timed(phases::SCRATCH, || ctx.set_scratch(integrals::size_of_bytes(scratch))).map_err(|e| e.to_string())?;
    // Embedding AIMP projection/exchange operators are opt-in (unlike core AIMPs, which are always
    // resident once the input is), and the one-electron integrals read them whenever the input has any.
    if ctx.has_embedding_aimp() {
        report::timed(phases::EMBEDDING_AIMP_OPERATORS, || ctx.set_embedding_aimp_operators()).map_err(|e| e.to_string())?;
    }
    // Direct's precondition: Hermite coefficients and Schwarz bounds, cached once for every Fock build.
    if eri_storage == EriStorage::Direct {
        report::timed(phases::ERI_DATA, || ctx.set_eri_data(screening.schwarz)).map_err(|e| e.to_string())?;
    }
    let integrals = IntegralInput::set_integrals(
        ctx,
        args.x2c_options(),
        eri_storage,
        range_separation_omega.is_some(),
        range_separation_omega.unwrap_or(0.0),
        screening,
    )
    .map_err(|e| e.to_string())?;
    print_memory(ctx);
    if !keep_environment {
        if ctx.has_external_multipoles() {
            ctx.free_external_multipoles();
        }
        if ctx.has_embedding_aimp() {
            ctx.free_embedding_aimp_operators();
        }
    }
    Ok(integrals)
}

/// The "Calculation" block: what is being run and with which settings, defaults resolved.
fn print_calculation(args: &SystemArgs, header: &Header<'_>, ctx: &AedelstenContext, threads: &runtime::threads::Resolved, eri_storage: EriStorage, thresholds: (SchwarzLevels, f64)) {
    report::section("Calculation");
    report::kv("System file", &args.file);
    report::kv("Basis functions", ctx.get_n_cont());
    report::kv("Contraction", match args.contraction {
        aedelsten::ContractionType::General => "general",
        aedelsten::ContractionType::Segmented => "segmented",
        aedelsten::ContractionType::Primitive => "primitive (decontracted)",
    });
    for (label, value) in header.method {
        report::kv(label, value);
    }
    report::kv("Electrons", format!("{}", header.electrons.round()));
    report::kv("BLAS", format!("{} per rank", aedelsten::arrays::blas::info()));
    report::kv("Threads", match threads.count {
        1 => format!("1 per rank ({})", threads.origin),
        k => format!("{k} per rank in the large products (CI sigma, 3-RDM, Kollmar, MRPT2 cases), 1 elsewhere ({})", threads.origin),
    });
    if let Some(x2c) = args.x2c_options() {
        let mut picture_changed = Vec::new();
        if x2c.include_multipoles {
            picture_changed.push("multipoles");
        }
        if x2c.include_embedding_aimps {
            picture_changed.push("embedding AIMPs");
        }
        if picture_changed.is_empty() {
            report::kv("Relativity", "X2C (spin-free)");
        } else {
            report::kv("Relativity", format!("X2C (spin-free; picture change of {})", picture_changed.join(", ")));
        }
        if x2c.spin_orbit {
            let terms = if x2c.amfi { "one-electron (sf-X2C picture change) and AMFI's atomic two-electron mean field" } else { "one-electron (sf-X2C picture change)" };
            report::kv("Spin-orbit coupling", format!("{terms}; used by the state interaction, ignored by spin-free stages"));
        }
    }
    report::kv("Nucleus", match args.nucleus() {
        Nucleus::Point => "point",
        Nucleus::Gaussian => "Gaussian",
    });
    report::kv("Population analysis", args.properties.describe());
    let mut embedding = Vec::new();
    if ctx.has_core_aimp() {
        embedding.push("core AIMPs");
    }
    if ctx.has_embedding_aimp() {
        embedding.push("embedding AIMPs");
    }
    if args.xfield.is_some() {
        embedding.push("external multipoles");
    }
    if args.polarizable.is_some() {
        embedding.push(if args.eef { "polarizable sites (effective external field in the dipoles)" } else { "polarizable sites (dipoles without the effective external field: --eef off)" });
    }
    if !embedding.is_empty() {
        report::kv("Environment", embedding.join(", "));
    }
    report::kv("Symmetry", match (&args.symmetry, ctx.get_point_group_name()) {
        (SymmetryChoice::C1, _) | (_, Err(_)) => "C1 (`facett symmetry --system <file>` shows the molecule's group)".to_string(),
        (SymmetryChoice::Highest, Ok(group)) => format!("{group}, the molecule's group (--symmetry auto)"),
        (SymmetryChoice::Named(_), Ok(group)) => format!("{group}, set by --symmetry"),
    });
    report::kv(header.start.0, header.start.1);
    let storage = match eri_storage {
        EriStorage::Direct => "Direct",
        EriStorage::Stored => "Stored, S1 (dense)",
    };
    let how = if args.eri_storage_override.is_some() { "set by --eri-storage" } else { "chosen automatically" };
    report::kv("ERI storage", format!("{storage}, {how}"));
    let (schwarz, overlap) = thresholds;
    let schwarz = if schwarz.start > schwarz.last {
        format!("Schwarz {} to {} in steps of 10 (the ERI data and the stages after the SCF at {})", report::short_e(schwarz.start), report::short_e(schwarz.last), report::short_e(schwarz.last))
    } else {
        format!("Schwarz {}", report::short_e(schwarz.last))
    };
    report::kv("Screening", format!("{schwarz}, overlap {}", report::short_e(overlap)));
    report::kv("Temporary files", runtime::temporary::base_dir().display());
}

/// The integral library's memory block: what Aedelsten holds after the integrals are done, by
/// component. It does not include what the SCF keeps (that is reported when the SCF starts) nor the
/// C++ solver's (see the whole-run peaks at the end).
fn print_memory(ctx: &AedelstenContext) {
    let mut breakdown = [0usize; aedelsten::MEMORY_BREAKDOWN_FIELDS.len()];
    if ctx.memory_breakdown(&mut breakdown).is_err() {
        return;
    }
    report::section("Integral library memory (per rank)");
    for (field, &bytes) in aedelsten::MEMORY_BREAKDOWN_FIELDS.iter().zip(breakdown.iter()) {
        if bytes > 0 {
            report::kv(&field.to_str().unwrap_or("?").replace('_', " "), report::bytes(bytes));
        }
    }
    report::kv("Total", report::bytes(breakdown.iter().sum()));
}

#[cfg(test)]
mod screening_tests {
    use super::*;

    #[test]
    fn unset_thresholds_resolve_to_schwarz_1e_9_to_1e_11_and_overlap_a_hundredth_of_the_final_one() {
        let (schwarz, overlap) = resolve_screening(None, None);
        assert_eq!((schwarz, overlap), (SchwarzLevels { start: 1e-9, last: 1e-11 }, 0.01 * 1e-11));
        // The defaults sit exactly on the safety factor: no warning.
        assert_eq!(screening_warning(schwarz.last, overlap), None);
    }

    #[test]
    fn given_values_win_and_an_unset_overlap_threshold_follows_the_final_schwarz_one() {
        let one = |x: f64| SchwarzLevels { start: x, last: x };
        assert_eq!(resolve_screening(Some(one(1e-12)), None), (one(1e-12), 0.01 * 1e-12));
        assert_eq!(resolve_screening(None, Some(1e-13)), (SCHWARZ_LEVELS_DEFAULT, 1e-13));
        assert_eq!(resolve_screening(Some(one(0.0)), Some(0.0)), (one(0.0), 0.0), "zero is a value, not 'unset'");
        assert_eq!(resolve_screening(Some(one(0.0)), None), (one(0.0), 0.0), "no Schwarz screening: no overlap screening either");
    }

    #[test]
    fn a_warning_is_produced_when_the_overlap_threshold_is_within_the_safety_factor() {
        // Overlap only 2x below Schwarz: within the factor of 100.
        let w = screening_warning(1e-9, 5e-10).expect("warns");
        assert!(w.contains("5e-10") && w.contains("1e-9") && w.contains(" 100 ") && w.contains("--overlap-threshold"), "{w}");
        // Larger than Schwarz itself.
        assert!(screening_warning(1e-9, 1e-8).is_some());
        // Tightening only the Schwarz threshold tightens the default overlap threshold with it.
        let (schwarz, overlap) = resolve_screening(Some(SchwarzLevels { start: 1e-12, last: 1e-12 }), None);
        assert_eq!(screening_warning(schwarz.last, overlap), None);
        // A given overlap threshold that the tighter Schwarz threshold leaves too large.
        assert!(screening_warning(1e-12, 1e-12).is_some());
        // Comfortably below: fine. Exactly on the factor: fine; a tenth: too large.
        assert_eq!(screening_warning(1e-9, 1e-12), None);
        assert_eq!(screening_warning(1e-11, 1e-13), None);
        assert!(screening_warning(1e-10, 1e-11).is_some());
        // No Schwarz screening at all: nothing to be small relative to.
        assert_eq!(screening_warning(0.0, 1e-11), None);
    }

    #[test]
    fn an_electron_count_is_whole_and_not_negative() {
        assert_eq!(whole_electrons(10.0), Ok(10));
        assert_eq!(whole_electrons(10.0 + 1e-10), Ok(10));
        assert!(whole_electrons(9.5).is_err());
        assert!(whole_electrons(-2.0).is_err());
    }
}
