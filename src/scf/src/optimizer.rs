// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixTrait};

use integrals::IntegralInput;
use hdf5::{self, InitialBlock, RestartData};
use crate::solver::{EnergyModel, Settings, Solver, Start, GRADIENT_PER_ERROR};
use crate::stability::Verdict;
use crate::incremental::{Incremental, IncrementalSettings};
use crate::state::FockBuilderState;
use orbitals as math;
use crate::restricted::RestrictedState;
use crate::unrestricted::UnrestrictedState;
use crate::symmetry::FockSymmetry;
use xc::ExchangeMixing;
use xc::RestrictedXc;
use xc::XcSelection;
use xc::UnrestrictedXc;
use runtime::keys::{Key, KeyKind};

const LINEAR_DEPENDENCY_THRESHOLD_DEFAULT: f64 = orbitals::LINEAR_DEPENDENCY_THRESHOLD;
const MAX_ORBITAL_GRADIENT_DEFAULT: f64 = 2e-6;
/// With polarizable sites, the density criterion is this many times the solver's error at convergence (half the
/// largest orbital-gradient element) unless given: near convergence the density changes by about ten times the largest
/// error element per iteration, so the criterion holds the induced dipoles to what the orbitals are converged to, not
/// tighter.
const DENSITY_PER_ERROR: f64 = 10.0;
const MAX_FOCK_BUILDS_DEFAULT: usize = 128;
const CHARGE_DEFAULT: f64 = 0.0;
const MULTIPLICITY_DEFAULT: i32 = 1;
const VERBOSITY_DEFAULT: i32 = 1;
const FULL_FOCK_INTERVAL_DEFAULT: usize = 10;
const INCREMENTAL_SCHWARZ_FACTOR_DEFAULT: f64 = 0.1;
const QUASI_NEWTON_GRADIENT_DEFAULT: f64 = 2e-2;

/// The SCF's settings, from the command line or a job file (`KEYS`, `set`).
#[derive(Clone)]
pub struct SCFParameters {
    total_charge: f64,
    // Overlap eigenvalues at or below this are dropped from the SCF's orthonormal basis (`--linear-dependence`).
    linear_dependency_threshold: f64,
    // Converged at a largest orbital-gradient element at or below this (`--max-orbital-gradient`).
    max_orbital_gradient: f64,
    // With polarizable sites, the density change between accepted iterations at or below which the induced dipoles
    // count as self-consistent (`--polarization-density-change`; `None`: `DENSITY_PER_ERROR` times
    // `max_orbital_gradient / GRADIENT_PER_ERROR`).
    polarization_density_change: Option<f64>,
    // Fock builds at most (`--max-fock-builds`).
    max_fock_builds: usize,
    // With direct ERIs, a full Fock build every this many builds, the others incremental (`--full-fock-interval`; 1:
    // every build full).
    full_fock_interval: usize,
    // The factor on the Schwarz threshold in force with which an incremental Fock build screens the difference
    // density (`--incremental-schwarz-factor`).
    incremental_schwarz_factor: f64,
    // The largest orbital-gradient element at or below which the solver's steps are quasi-Newton steps
    // (`--quasi-newton-gradient`; 0: never).
    quasi_newton_gradient: f64,
    // The L-BFGS pairs the quasi-Newton steps keep (`--quasi-newton-pairs`).
    quasi_newton_pairs: usize,
    // Whether a converged solution is checked for being a minimum (`--stability`).
    stability: bool,
    multiplicity: i32,
    restricted: bool,
    verbosity: i32,
    // None runs plain Hartree-Fock (the default); Some picks a DFT exchange-
    // correlation functional -- see XcSelection::parse for what's accepted
    // (built-in names like "pbe"/"b3lyp", or an arbitrary libxc id/name
    // list).
    functional: Option<XcSelection>,
    // The functional as the user wrote it, for the run header.
    functional_spec: Option<String>,
    // The DFT grid: `--grid <radial>,<angular>` and `--pruning`.
    grid: xc::GridSpec,
}

pub use orbitals::SpinOrbitals;

/// Converged results. `beta` is `None` for a restricted solve, `Some` for
/// unrestricted -- explicit about which case you're in rather than a
/// silently-meaningless-for-restricted field.
pub struct SCFResult {
    /// The restricted orbitals, or the alpha ones.
    pub alpha: SpinOrbitals,
    /// The beta orbitals of an unrestricted solve.
    pub beta: Option<SpinOrbitals>,
    /// The natural orbitals of the total density (occupations 0..2), unrestricted solves only:
    /// an unrestricted solve has no single set of orbitals with occupation 2 and 0, so this is
    /// the one to look at when choosing an active space.
    pub natural: Option<SpinOrbitals>,
    /// The SCF energy (Eh).
    pub energy: f64,
    /// Whether the solve converged.
    pub converged: bool,
    /// The Fock builds the solve took (each an iteration's cost).
    pub iterations: usize,
    /// With a point group (restricted and unrestricted solves): what averaging the Fock matrix removed, and how far
    /// the converged densities are from totally symmetric.
    pub symmetry: Option<crate::symmetry::FockSymmetrisation>,
    /// With polarizable sites: the induced dipoles of the final density held fixed (their operator and energy), for
    /// the stages after that keep them; `None` without.
    pub environment: Option<integrals::FrozenEnvironment>,
}

/// Where the SCF starts.
pub enum StartGuess {
    /// A Fock matrix to diagonalize for the starting orbitals (in the AO basis), already built: the
    /// model Fockian, or any other guess. Built by the caller so that whatever it needed (the
    /// scratch, for the model Fockian) does not have to stay alive for the whole SCF.
    Fock(Matrix<f64>),
    /// Start from orbitals read from a restart file (see hdf5/restart.rs): no guess Fock matrix is built.
    /// `overlap_with_restart_basis` is the overlap between the current basis and the one the restart
    /// was written in; `None` means the same basis, i.e. the current overlap matrix.
    Restart { data: hdf5::RestartData, overlap_with_restart_basis: Option<Matrix<f64>> },
}

impl Default for SCFParameters {
    fn default() -> Self {
        SCFParameters {
            total_charge: CHARGE_DEFAULT,
            linear_dependency_threshold: LINEAR_DEPENDENCY_THRESHOLD_DEFAULT,
            max_orbital_gradient: MAX_ORBITAL_GRADIENT_DEFAULT,
            polarization_density_change: None,
            max_fock_builds: MAX_FOCK_BUILDS_DEFAULT,
            full_fock_interval: FULL_FOCK_INTERVAL_DEFAULT,
            incremental_schwarz_factor: INCREMENTAL_SCHWARZ_FACTOR_DEFAULT,
            quasi_newton_gradient: QUASI_NEWTON_GRADIENT_DEFAULT,
            quasi_newton_pairs: orbitals::DEFAULT_QUASI_NEWTON_PAIRS,
            stability: false,
            multiplicity: MULTIPLICITY_DEFAULT,
            restricted: true,
            verbosity: VERBOSITY_DEFAULT,
            functional: None,
            functional_spec: None,
            grid: xc::GridSpec::default(),
        }
    }
}

impl SCFParameters {
    /// The SCF's keys (the start and checkpoint keys are the driver's: `ScfStart`).
    pub const KEYS: &'static [Key] = &[
        Key { name: "charge", kind: KeyKind::Number, default: "0", help: "The total charge." },
        Key { name: "multiplicity", kind: KeyKind::Integer, default: "1", help: "The spin multiplicity (2S+1). Above 1 the SCF is unrestricted." },
        Key { name: "unrestricted", kind: KeyKind::Switch, default: "off", help: "Unrestricted even at multiplicity 1." },
        Key { name: "xc", kind: KeyKind::Text, default: "none: Hartree-Fock", help: "The exchange-correlation functional: a built-in name (pbe, b3lyp, ...) or libxc functionals by name or number, comma-separated (the manual's SCF chapter)." },
        Key { name: "grid", kind: KeyKind::Text, default: "by row", help: "The DFT grid of every atom, `<radial>,<angular>` (the manual's SCF chapter)." },
        Key { name: "pruning", kind: KeyKind::Switch, default: "off", help: "Fewer angular points on the inner radial shells." },
        Key { name: "max-orbital-gradient", kind: KeyKind::Number, default: "2e-6", help: "Converged once the largest orbital-gradient element is at most this." },
        Key { name: "max-fock-builds", kind: KeyKind::Integer, default: "128", help: "Fock builds at most." },
        Key { name: "polarization-density-change", kind: KeyKind::Number, default: "5 x max-orbital-gradient", help: "With polarizable sites: converged only once the density (Frobenius norm, orthonormal basis) changes by at most this between accepted iterations." },
        Key { name: "full-fock-interval", kind: KeyKind::Integer, default: "10", help: "With integral-direct builds, every n-th Fock build is full and the others incremental (the J and K of the density's change since the last build, cheaper as the SCF converges). The builds are full after a solver restart and for good once the SCF would converge on an incremental one; the best density is then built again exactly (`best density, exact` in the table). `1`: every build full." },
        Key { name: "incremental-schwarz-factor", kind: KeyKind::Number, default: "0.1", help: "The density screening of an incremental build at this times the Schwarz threshold (above 0, at most 1)." },
        Key { name: "quasi-newton-gradient", kind: KeyKind::Number, default: "2e-2", help: "Once the best density is aufbau and its largest orbital-gradient element is at most this, the steps are quasi-Newton steps on the orbital rotations (limited-memory BFGS from the orbital-energy differences), each accepted only if it lowers the energy. A rejected step is followed by a search along its rotation; after 5 rejected in a row the extrapolations take over again. `0`: never." },
        Key { name: "quasi-newton-pairs", kind: KeyKind::Integer, default: "8", help: "The pairs of steps and gradient changes the quasi-Newton steps keep." },
        Key { name: "stability", kind: KeyKind::Switch, default: "off", help: "Once converged, checks that the solution is a minimum (the manual's SCF chapter)." },
        Key { name: "linear-dependence", kind: KeyKind::Number, default: "1e-7", help: "Overlap eigenvalues at or below this are linear dependencies, dropped from the orthonormal basis; the output says how many functions remain." },
        Key { name: "verbosity", kind: KeyKind::Integer, default: "1", help: "`0`: no iteration table; `1`: a line per iteration; `5`: also the extrapolation weights; `10`: also each Fock build's energy terms." },
    ];

    /// Sets one key from its text value (`"true"` for a switch). Unknown keys and bad values are errors, never
    /// ignored: a functional silently replaced by Hartree-Fock is a different calculation from the one asked for.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let positive = |what: &str| -> Result<f64, String> {
            match value.parse::<f64>() {
                Ok(v) if v > 0.0 && v.is_finite() => Ok(v),
                _ => Err(format!("{key}: '{value}' is not {what}")),
            }
        };
        let count = || -> Result<usize, String> {
            match value.parse::<usize>() {
                Ok(n) if n >= 1 => Ok(n),
                _ => Err(format!("{key}: '{value}' is not a positive integer")),
            }
        };
        match key {
            "charge" => match value.parse::<f64>() {
                Ok(q) if q.is_finite() => self.total_charge = q,
                _ => return Err(format!("charge: '{value}' is not a number")),
            },
            "multiplicity" => {
                self.multiplicity = i32::try_from(count()?).map_err(|_| format!("multiplicity: '{value}' is too large"))?;
                if self.multiplicity > 1 {
                    self.restricted = false;
                }
            }
            "unrestricted" => {
                if runtime::keys::switch(key, value)? {
                    self.restricted = false;
                }
            }
            "xc" => {
                let selection = XcSelection::parse(value).map_err(|e| format!("xc: '{value}': {e}"))?;
                self.functional = Some(selection);
                self.functional_spec = Some(value.to_string());
            }
            "grid" => self.grid = self.grid.with_sizes(value).map_err(|e| format!("grid: '{value}': {e}"))?,
            "pruning" => {
                if runtime::keys::switch(key, value)? {
                    self.grid.pruning = xc::Pruning::TreutlerAhlrichs;
                }
            }
            "max-orbital-gradient" => self.max_orbital_gradient = positive("a number above 0")?,
            "max-fock-builds" => self.max_fock_builds = count()?,
            "polarization-density-change" => self.polarization_density_change = Some(positive("a number above 0")?),
            "full-fock-interval" => self.full_fock_interval = count()?,
            "incremental-schwarz-factor" => {
                let factor = positive("a number above 0, at most 1")?;
                if factor > 1.0 {
                    return Err(format!("incremental-schwarz-factor: '{value}' is not a number above 0, at most 1"));
                }
                self.incremental_schwarz_factor = factor;
            }
            "quasi-newton-gradient" => match value.parse::<f64>() {
                Ok(g) if g >= 0.0 && g.is_finite() => self.quasi_newton_gradient = g,
                _ => return Err(format!("quasi-newton-gradient: '{value}' is not a number, 0 or more")),
            },
            "quasi-newton-pairs" => self.quasi_newton_pairs = count()?,
            "stability" => self.stability = runtime::keys::switch(key, value)?,
            "linear-dependence" => {
                let threshold = positive("a number above 0, below 1")?;
                if threshold >= 1.0 {
                    return Err(format!("linear-dependence: '{value}' is not a number above 0, below 1"));
                }
                self.linear_dependency_threshold = threshold;
            }
            "verbosity" => self.verbosity = value.parse::<i32>().map_err(|_| format!("verbosity: '{value}' is not an integer"))?,
            _ => return Err(format!("'{key}' is not an SCF option")),
        }
        Ok(())
    }

    /// The SCF of the command-line options `flags` (`--key value`, a switch alone), for tests and the drivers that
    /// build one from their own options; every error in one message.
    pub fn from_flags(flags: &[&str]) -> Result<SCFParameters, String> {
        let args: Vec<String> = flags.iter().map(|s| s.to_string()).collect();
        let mut params = SCFParameters::default();
        runtime::keys::walk(&args, &[SCFParameters::KEYS], "the SCF", |key, value| params.set(key, value)).map_err(|e| e.join("\n"))?;
        Ok(params)
    }

    /// The solver's L-BFGS pairs, `None` without rotations (neither quasi-Newton steps nor, with `stability`, the
    /// stability check).
    fn solver_pairs(&self, stability: bool) -> Option<usize> {
        (self.quasi_newton_gradient > 0.0 || stability).then_some(self.quasi_newton_pairs)
    }

    /// Unrestricted (`--unrestricted`): a block per spin.
    pub fn unrestricted(&self) -> bool {
        !self.restricted
    }

    /// The total charge.
    pub fn total_charge(&self) -> f64 {
        self.total_charge
    }

    /// The convergence threshold on the largest orbital-gradient element (`--max-orbital-gradient`).
    pub fn max_orbital_gradient(&self) -> f64 {
        self.max_orbital_gradient
    }

    /// With polarizable sites, the density change (Frobenius, orthonormal basis) between accepted iterations at or
    /// below which the SCF counts as self-consistent with the induced dipoles: `--polarization-density-change`, else
    /// `DENSITY_PER_ERROR` times the solver's error at convergence.
    pub fn polarization_density_change(&self) -> f64 {
        self.polarization_density_change.unwrap_or(DENSITY_PER_ERROR * (self.max_orbital_gradient / GRADIENT_PER_ERROR))
    }

    /// The functional of a Kohn-Sham SCF, `None` for Hartree-Fock.
    pub fn functional(&self) -> Option<&xc::XcSelection> {
        self.functional.as_ref()
    }

    /// The DFT integration grid (`--grid`, `--pruning`).
    pub fn grid(&self) -> xc::GridSpec {
        self.grid
    }

    /// The method, as `(label, value)` lines for the run header.
    pub fn describe(&self) -> Vec<(&'static str, String)> {
        let reference = if self.restricted {
            "restricted"
        } else {
            "unrestricted"
        };
        let method = match &self.functional_spec {
            Some(spec) => format!("DFT ({spec}), {reference}"),
            None => format!("Hartree-Fock, {reference}"),
        };
        let mut lines = vec![
            ("Method", method),
            ("Charge / multiplicity", format!("{} / {}", self.total_charge, self.multiplicity)),
            ("SCF convergence", format!("{:e} (largest orbital-gradient element), at most {} Fock builds", self.max_orbital_gradient, self.max_fock_builds)),
        ];
        if self.functional.is_some() {
            lines.push(("DFT grid", self.grid.describe()));
        }
        lines
    }

    /// The range-separation constant the selected functional needs, if
    /// any -- `None` if there's no functional (plain HF) or it isn't
    /// range-separated. Meant to be called before ERI computation, so the
    /// caller knows whether to ask for a single full-range tensor or a
    /// long-/short-range pair -- see XcSelection::range_separation_omega,
    /// which this just forwards to.
    pub fn range_separation_omega(&self) -> Result<Option<f64>, String> {
        self.functional.as_ref().map(|f| f.range_separation_omega()).transpose().map(Option::flatten)
    }
}

/// Splits `nr_electrons` into `[n_alpha, n_beta]` for an unrestricted solve
/// at the given `multiplicity`, after checking the two are compatible
/// (multiplicity and electron count must have matching parity).
fn alpha_beta_split(nr_electrons: i64, multiplicity: i32) -> Result<(f64, f64), String> {
    let even_number_of_electrons = nr_electrons % 2 == 0;
    let even_multiplicity = (multiplicity - 1) % 2 == 0;
    if even_number_of_electrons != even_multiplicity {
        return Err(format!(
            "Cannot have multiplicity {} with {} electrons!",
            multiplicity, nr_electrons
        ));
    }
    let n_alpha = (nr_electrons + multiplicity as i64 - 1) / 2;
    let n_beta = nr_electrons - n_alpha;
    Ok((n_alpha as f64, n_beta as f64))
}

/// The restart's orbitals as an initial guess for this solve, or `None` when not restarting. The
/// projection uses the overlap with the restart's basis if one was given, else the current overlap
/// (same basis).
fn restart_guess(
    x: &Matrix<f64>,
    overlap: &Matrix<f64>,
    restart: Option<&(RestartData, Option<Matrix<f64>>)>,
    number_of_particles: &[f64],
) -> Result<Option<Vec<InitialBlock>>, String> {
    let Some((data, overlap_with_restart_basis)) = restart else { return Ok(None) };
    let s_ba = overlap_with_restart_basis.as_ref().unwrap_or(overlap);
    // With a point group, restart orbitals that are not symmetric (another basis, geometry or program) are caught by
    // the density check of the first Fock build (scf/symmetry.rs), not projected here.
    hdf5::initial_orbitals(x, s_ba, data, number_of_particles).map(Some)
}

/// The least an SCF of `params` over `n` basis functions takes, estimated before any integral for the job's check: the
/// solver's history, a dozen matrices per block (the orthonormalizer, orbitals, Fock and density scratch) and the
/// incremental builds' references (direct ERIs only, counted always); a DFT grid comes on top and is measured when the
/// SCF runs.
pub fn minimum_bytes(n: usize, params: &SCFParameters) -> usize {
    let (dim, blocks) = if params.restricted { (n, 1) } else { (n, 2) };
    Solver::bytes(blocks, dim, params.solver_pairs(params.stability), params.stability) + 12 * dim * dim * blocks * size_of::<f64>() + Incremental::bytes(n, blocks)
}

/// The SCF of `params` on `integrals` in the context `ctx`, from `start_guess`, planned against `budget`, the raw
/// restart file written through `checkpoint` as it goes: the solve, the converged orbitals made canonical (and, with
/// a point group, symmetry-adapted and labelled), and the result. Collective under MPI.
pub fn call_scf(
    ctx: &aedelsten::AedelstenContext,
    integrals: &IntegralInput,
    params: SCFParameters,
    start_guess: StartGuess,
    checkpoint: Option<hdf5::Checkpointer>,
    budget: &runtime::budget::Budget,
) -> Result<SCFResult, String> {
    // Rust-heap bytes before this function builds anything: what the SCF adds is measured against it,
    // not summed struct by struct (`instrumentation::memory`).
    let heap_before = instrumentation::memory::live_bytes();
    let integrals_bytes = integrals.memory_bytes();
    let n = integrals.n_cont;
    let nr_electrons = integrals.nuclear_charge - params.total_charge;
    // Recomputed here (not threaded through IntegralInput) since it's cheap
    // and this is the one place that actually needs it for the Direct
    // backend; the job computed the same earlier to decide
    // whether to ask for a long-/short-range ERI pair.
    let omega = params.range_separation_omega()?;
    let incremental_builds = IncrementalSettings { interval: params.full_fock_interval, threshold_scale: params.incremental_schwarz_factor };

    // A Fock matrix to diagonalize for the starting orbitals -- or, for a restart, none at all: the
    // orbitals come straight from the file (see hdf5/restart.rs) and nothing needs building first.
    let (start_fock, restart) = match start_guess {
        StartGuess::Fock(fock) => (Some(fock), None),
        StartGuess::Restart { data, overlap_with_restart_basis } => (None, Some((data, overlap_with_restart_basis))),
    };

    let x = math::form_orthonormal_basis(&integrals.overlap, params.linear_dependency_threshold)?;
    let ndim = x.cols();
    // x^T * start_fock * x, the Fock guess in the orthonormal basis. start_fock is symmetric with a point group (h1
    // cleaned by aedelsten, the model Fockian averaged by the stage).
    let fock_guess_orthonormal = start_fock.as_ref().map(|f| f.congruence_transform(&x));

    // The DFT grid keeps its AO values if they fit in what the budget leaves after the rest of the SCF.
    let xc_cache_limit = budget.held_now().available().saturating_sub(minimum_bytes(n, &params));
    let (n_blocks, number_of_particles, state, initial): (usize, Vec<f64>, FockBuilderState<'_>, Option<Vec<InitialBlock>>) = if params.restricted {
        if (nr_electrons.round() as i64) % 2 != 0 {
            return Err("Number of electrons must be even for restricted SCF.".to_string());
        }
        let xc = params.functional.as_ref().map(|selection| RestrictedXc::new(ctx, selection, params.grid, xc_cache_limit)).transpose()?;
        let eri_backend = integrals.eri_backend_stepped(ctx, omega)?;
        debug_assert_eq!(
            matches!(xc.as_ref().map(|xc| xc.exchange_mixing()), Some(ExchangeMixing::RangeSeparated { .. })),
            eri_backend.is_range_separated(),
            "functional's range separation and precomputed ERIs disagree -- main.rs should have queried \
             XcSelection::range_separation_omega from this same functional before computing eris/sr_eris",
        );
        let induction = ctx.has_polarization().then_some(ctx);
        let initial = restart_guess(&x, &integrals.overlap, restart.as_ref(), &[nr_electrons])?;
        let mut state = RestrictedState::new(n, x, &integrals.h1, eri_backend, integrals.scalar_energy, params.verbosity, xc, induction, incremental_builds);
        if let Some(symmetry) = FockSymmetry::new(ctx) {
            state.set_symmetry(symmetry);
        }
        (1, vec![nr_electrons], FockBuilderState::Restricted(state), initial)
    } else {
        let (n_alpha, n_beta) = alpha_beta_split(nr_electrons.round() as i64, params.multiplicity)?;
        let xc = params.functional.as_ref().map(|selection| UnrestrictedXc::new(ctx, selection, params.grid, xc_cache_limit)).transpose()?;
        let eri_backend = integrals.eri_backend_stepped(ctx, omega)?;
        debug_assert_eq!(
            matches!(xc.as_ref().map(|xc| xc.exchange_mixing()), Some(ExchangeMixing::RangeSeparated { .. })),
            eri_backend.is_range_separated(),
            "functional's range separation and precomputed ERIs disagree -- main.rs should have queried \
             XcSelection::range_separation_omega from this same functional before computing eris/sr_eris",
        );
        let induction = ctx.has_polarization().then_some(ctx);
        let initial = restart_guess(&x, &integrals.overlap, restart.as_ref(), &[n_alpha, n_beta])?;
        let mut state = UnrestrictedState::new(n, x, &integrals.h1, eri_backend, integrals.scalar_energy, params.verbosity, xc, induction, incremental_builds);
        if let Some(symmetry) = FockSymmetry::new(ctx) {
            state.set_symmetry(symmetry);
        }
        (2, vec![n_alpha, n_beta], FockBuilderState::Unrestricted(state), initial)
    };

    // A restart's orbitals and occupations, used as they are for the first build; else the guess Fock matrix,
    // the same for every block (spin-unpolarized).
    if initial.as_deref().is_some_and(|blocks| blocks.iter().any(|b| b.reoccupied)) {
        report::warn("the occupations in the restart file do not match the electron count of this calculation; the restart orbitals are re-occupied aufbau.");
    }

    let model = if params.functional.is_none() && !ctx.has_polarization() { EnergyModel::Ediis } else { EnergyModel::Adiis };
    // The check's rotations break the point group's symmetry, whose builds refuse such densities.
    let stability = params.stability && orbitals::PointGroup::of(ctx).is_none();
    if params.stability && !stability {
        report::warn("the stability check runs without a point group only (symmetry = \"off\" or C1); skipped.");
    }
    let settings = Settings {
        particles: number_of_particles,
        maximum_occupation: if params.restricted { 2.0 } else { 1.0 },
        threshold: params.max_orbital_gradient / GRADIENT_PER_ERROR,
        maximum_iterations: params.max_fock_builds,
        model,
        quasi_newton_error: params.quasi_newton_gradient / GRADIENT_PER_ERROR,
        quasi_newton_pairs: params.quasi_newton_pairs,
        stability,
        verbosity: params.verbosity,
        density_threshold: ctx.has_polarization().then(|| params.polarization_density_change()),
    };
    if let Some(threshold) = settings.density_threshold {
        report::kv("Environment", format!("self-consistent once the density changes by at most {threshold:.1e} between accepted iterations"));
        report::kv("Induced dipoles", integrals::dipole_threshold_rule(integrals::DIPOLES_PER_ERROR / GRADIENT_PER_ERROR));
    }

    let mut state = state;
    if state.is_incremental() {
        let screening = integrals.pairwise_threshold.map_or(String::new(), |t| format!(", difference densities screened at {:.0e}", t * params.incremental_schwarz_factor));
        report::kv("Fock builds", format!("incremental, full every {} builds and after a solver restart{screening}", params.full_fock_interval));
    }
    if let Some(checkpoint) = checkpoint {
        state.set_checkpoint(checkpoint);
    }

    // Everything the SCF keeps on the Rust heap for the whole run is allocated by now (measured, held); the plan adds
    // the solver's history, and refuses before the first iteration if it does not fit.
    let working_bytes = instrumentation::memory::live_bytes().saturating_sub(heap_before);
    let mut plan = runtime::budget::Plan::new("SCF stage");
    let history_note = match (params.solver_pairs(stability), stability) {
        (Some(pairs), false) => format!("densities, Fock matrices and errors of 10 iterations, {pairs} quasi-Newton pairs"),
        (Some(pairs), true) => format!("densities, Fock matrices and errors of 10 iterations, {pairs} quasi-Newton pairs, the stability check"),
        (None, _) => "densities, Fock matrices and errors of 10 iterations".to_string(),
    };
    plan.persistent("Solver history", Solver::bytes(n_blocks, ndim, params.solver_pairs(stability), stability), history_note);
    let budget = budget.held_now();
    report::memory_plan(&plan, &budget);
    report::memory_note("of which the SCF's own", format_args!("{} (orthonormalizer, orbitals, Fock/density scratch, incremental builds' references, DFT grid), with {} of integrals", report::Bytes(working_bytes), report::Bytes(integrals_bytes)));
    if !plan.fits(&budget) {
        return Err(report::memory_overrun(&plan, &budget));
    }
    report::section("SCF iterations");

    let mut solver = Solver::new(settings, ndim);
    let start = match (&fock_guess_orthonormal, initial) {
        (_, Some(blocks)) => Start::Orbitals(blocks.into_iter().map(|b| (b.orbitals, b.occupations)).collect()),
        (Some(fock), None) => Start::Fock(fock),
        (None, None) => return Err("the SCF has neither a guess Fock matrix nor restart orbitals".to_string()),
    };
    // A refused density (scf/symmetry.rs) or a broken setup ends a build by panicking; the state says why.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| solver.run(&mut state, start)));
    drop(solver);
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(payload) => {
            let reason = payload.downcast_ref::<String>().map(String::as_str).or_else(|| payload.downcast_ref::<&str>().copied());
            return Err(match (state.symmetry_failure(), reason) {
                (Some(reason), _) => reason.to_string(),
                (None, Some(reason)) => format!("SCF calculation failed: {reason}"),
                (None, None) => "SCF calculation failed (see stderr for the underlying error)".to_string(),
            });
        }
    };
    crate::citations::scf(params.restricted, params.functional.is_some(), model, state.is_incremental(), outcome.quasi_newton, outcome.stability.is_some(), ctx.has_polarization());
    match outcome.stability {
        Some(Verdict::Unstable { curvature, .. }) => report::warn(format!(
            "the SCF solution is a saddle point, not a minimum (a curvature of {curvature:.3e} Eh/rad^2 along a rotation of its orbitals), and the iterations did not leave it."
        )),
        Some(Verdict::Undecided { .. }) => report::warn("the stability check did not decide whether the SCF solution is a minimum."),
        _ => {}
    }
    let symmetry = state.symmetry_outcome()?;
    let environment = state.frozen_environment()?;
    let (mut alpha, mut beta, mut natural) = state.into_converged();
    // With a point group, the final sets (canonical and natural orbitals, from diagonalizations that can mix degenerate
    // orbitals across irreps) are made symmetry-adapted and labelled, for the report, the file and the stages after.
    // A set that cannot be adapted (degenerate orbitals of a more symmetric molecule mixed across a subgroup's irreps)
    // is kept as it is, unlabelled, with a warning.
    if let Some(group) = orbitals::PointGroup::of(ctx) {
        for (set, what) in [(Some(&mut alpha), "alpha"), (beta.as_mut(), "beta"), (natural.as_mut(), "natural")] {
            let Some(set) = set else { continue };
            // Degenerate sets by energy; the natural orbitals' by occupation and their (spin-averaged) Fock energy.
            let degenerate: Vec<&[f64]> = if what == "natural" { vec![&set.occupations, &set.energies] } else { vec![&set.energies] };
            match group.adapt(&mut set.orbitals, &integrals.overlap, 0, &degenerate) {
                Ok(labels) => set.labels = Some(labels.iter().map(|&label| orbitals::PointGroup::label_id(label)).collect()),
                Err(e) => report::warn(format!("the final {what} orbitals are not labelled: {e}")),
            }
        }
    }

    Ok(SCFResult {
        alpha,
        beta,
        natural,
        energy: outcome.energy,
        converged: outcome.converged,
        iterations: outcome.builds,
        symmetry,
        environment,
    })
}

#[cfg(test)]
mod argument_tests {
    use super::*;

    fn parse(list: &[&str]) -> SCFParameters {
        SCFParameters::from_flags(list).expect("valid SCF options")
    }

    /// The error of options that are not valid.
    fn error(list: &[&str]) -> String {
        SCFParameters::from_flags(list).err().expect("an error")
    }

    /// With polarizable sites the density criterion is ten times the solver's error at convergence (half the largest
    /// orbital-gradient element) unless given; a given one is kept whatever that, and a value that is no positive
    /// number is an error.
    #[test]
    fn the_polarization_density_change_follows_the_orbital_gradient_unless_given() {
        assert_eq!(parse(&[]).polarization_density_change(), 10.0 * 1e-6);
        assert_eq!(parse(&["--max-orbital-gradient", "2e-9"]).polarization_density_change(), 1e-8);
        assert_eq!(parse(&["--max-orbital-gradient", "2e-9", "--polarization-density-change", "1e-6"]).polarization_density_change(), 1e-6);
        assert!(error(&["--polarization-density-change", "-1"]).contains("polarization-density-change"));
    }

    #[test]
    fn a_known_functional_is_accepted() {
        assert!(parse(&["--xc", "pbe"]).functional.is_some());
    }

    #[test]
    fn an_unknown_functional_is_an_error_and_never_falls_back_to_hartree_fock() {
        let e = error(&["--xc", "no_such_functional"]);
        assert!(e.contains("no_such_functional") && e.contains("xc"), "{e}");
    }

    #[test]
    fn a_functional_without_a_value_is_an_error() {
        assert_eq!(error(&["--xc"]), "--xc needs a value");
    }

    /// One name per option: no short forms, no aliases.
    #[test]
    fn short_forms_and_aliases_are_not_options() {
        assert!(error(&["-c", "1"]).contains("unexpected argument '-c'"));
        assert!(error(&["--functional", "pbe"]).starts_with("--functional is not an option of the SCF"));
    }

    /// Bad values are errors, never a default in their place.
    #[test]
    fn charge_multiplicity_and_verbosity_refuse_what_is_not_a_number() {
        assert!(error(&["--charge", "x"]).contains("charge"));
        assert!(error(&["--multiplicity", "0"]).contains("multiplicity"));
        assert!(error(&["--verbosity", "loud"]).contains("verbosity"));
        assert!(parse(&["--multiplicity", "3"]).unrestricted());
        assert!(parse(&["--unrestricted"]).unrestricted());
    }

    #[test]
    fn the_grid_takes_its_sizes_and_pruning_in_either_order() {
        let expected = xc::GridSpec { sizes: xc::GridSizes::Fixed { n_radial: 99, n_angular: 590 }, pruning: xc::Pruning::TreutlerAhlrichs };
        for flags in [&["--xc", "pbe", "--grid", "99,590", "--pruning"][..], &["--pruning", "--grid", "99, 590", "--xc", "pbe"][..]] {
            assert_eq!(parse(flags).grid, expected);
        }
        assert_eq!(SCFParameters::default().grid, xc::GridSpec::default());
    }

    #[test]
    fn the_quasi_newton_switch_takes_a_number_and_zero_turns_it_off() {
        assert_eq!(SCFParameters::default().quasi_newton_gradient, QUASI_NEWTON_GRADIENT_DEFAULT);
        assert_eq!(parse(&["--quasi-newton-gradient", "0"]).quasi_newton_gradient, 0.0);
        assert_eq!(parse(&["--quasi-newton-gradient", "1e-3"]).quasi_newton_gradient, 1e-3);
        for bad in ["-1e-3", "x", "inf"] {
            assert!(error(&["--quasi-newton-gradient", bad]).contains("quasi-newton-gradient"), "{bad}");
        }
    }

    #[test]
    fn the_quasi_newton_pairs_take_a_positive_count() {
        assert_eq!(SCFParameters::default().quasi_newton_pairs, orbitals::DEFAULT_QUASI_NEWTON_PAIRS);
        assert_eq!(parse(&["--quasi-newton-pairs", "30"]).quasi_newton_pairs, 30);
        for bad in ["0", "-1", "x"] {
            assert!(error(&["--quasi-newton-pairs", bad]).contains("quasi-newton-pairs"), "{bad}");
        }
    }

    #[test]
    fn the_stability_check_is_off_unless_asked_for() {
        assert!(!SCFParameters::default().stability);
        assert!(parse(&["--stability"]).stability);
    }

    #[test]
    fn the_linear_dependence_threshold_takes_a_number_below_one() {
        assert_eq!(SCFParameters::default().linear_dependency_threshold, orbitals::LINEAR_DEPENDENCY_THRESHOLD);
        assert_eq!(parse(&["--linear-dependence", "1e-7"]).linear_dependency_threshold, 1e-7);
        for bad in ["0", "-1e-7", "1", "x"] {
            assert!(error(&["--linear-dependence", bad]).contains("linear-dependence"), "{bad}");
        }
        assert_eq!(error(&["--linear-dependence"]), "--linear-dependence needs a value");
    }

    #[test]
    fn a_grid_without_a_lebedev_laikov_size_is_an_error() {
        for bad in ["75,300", "75", "0,302", "75,302,1", "a,302"] {
            assert!(error(&["--grid", bad]).contains("grid"), "{bad}");
        }
    }
}

#[cfg(test)]
mod canonical_run_tests {
    use aedelsten::arrays::matrix::{Factor, MatrixMathMut, MatrixTraitMut};

    use super::*;
    use integrals::{EriStorage, IntegralInput, Screening};

    const WATER: &str = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                         Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";

    fn context(tag: &str) -> aedelsten::AedelstenContext {
        let path = std::env::temp_dir().join(format!("facett_canonical_{}_{}.inp", std::process::id(), tag));
        std::fs::write(&path, WATER).unwrap();
        let ctx = aedelsten::AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
        std::fs::remove_file(&path).ok();
        ctx
    }

    fn parse(list: &[&str]) -> SCFParameters {
        let argv: Vec<String> = list.iter().map(|s| s.to_string()).collect();
        let params = SCFParameters::from_flags(&argv.iter().map(String::as_str).collect::<Vec<_>>()).expect("valid SCF options");
        params
    }

    /// The Fock matrix of one spin, rebuilt from scratch from the result's densities:
    /// `h + sum_cd P_cd (ab|cd) - sum_cd P_spin,cd (ac|bd)`.
    fn fock(integrals: &IntegralInput, total: &Matrix<f64>, spin: &Matrix<f64>) -> Matrix<f64> {
        let eri = integrals.dense_eris().unwrap();
        let n = total.rows();
        let mut f = integrals.h1.clone();
        for b in 0..n {
            for a in 0..n {
                let mut v = 0.0;
                for d in 0..n {
                    for c in 0..n {
                        v += total[(c, d)] * eri[(a, b, c, d)] - spin[(c, d)] * eri[(a, c, b, d)];
                    }
                }
                f[(a, b)] += v;
            }
        }
        f
    }

    fn density(orbitals: &SpinOrbitals, scale: f64) -> Matrix<f64> {
        let (n, m) = (orbitals.orbitals.rows(), orbitals.orbitals.cols());
        let mut d = Matrix::<f64>::new(n, n);
        for k in 0..m {
            let w = orbitals.occupations[k] * scale;
            for j in 0..n {
                for i in 0..n {
                    d[(i, j)] += w * orbitals.orbitals[(i, k)] * orbitals.orbitals[(j, k)];
                }
            }
        }
        d
    }

    /// Orbitals of `set` are canonical in `f`: occupied first, `C^T F C` diagonal within each
    /// occupation group with the reported energies on the diagonal, ascending within a group.
    fn assert_canonical(label: &str, set: &SpinOrbitals, f: &Matrix<f64>) {
        let c = &set.orbitals;
        let f_mo = c.transpose().matmul(&f.matmul(c));
        let m = c.cols();
        assert!(set.occupations.windows(2).all(|w| w[0] >= w[1]), "{label}: occupied first: {:?}", set.occupations);
        for i in 0..m {
            assert!((f_mo[(i, i)] - set.energies[i]).abs() < 1e-8, "{label}: energy {i}: {} vs {}", f_mo[(i, i)], set.energies[i]);
            for j in 0..m {
                if i != j && set.occupations[i] == set.occupations[j] {
                    assert!(f_mo[(i, j)].abs() < 1e-8, "{label}: F[{i},{j}] = {:e}", f_mo[(i, j)]);
                }
            }
            if i > 0 && set.occupations[i] == set.occupations[i - 1] {
                assert!(set.energies[i] >= set.energies[i - 1] - 1e-12, "{label}: energies ascend within a group");
            }
        }
    }

    /// With direct ERIs, incremental Fock builds (a full one only at the start, and every third build) converge to the
    /// energy of full builds, restricted and unrestricted, Hartree-Fock, a hybrid functional and a range-separated one
    /// (whose long-range exchange pass is screened at the incremental builds' threshold too).
    #[test]
    fn incremental_fock_builds_converge_to_the_full_builds_energy() {
        let cases: [(&str, Vec<&str>); 6] = [
            ("inc_rhf", vec![]),
            ("inc_uhf", vec!["--charge", "1", "--multiplicity", "2"]),
            ("inc_rks", vec!["--xc", "b3lyp", "--grid", "50,110"]),
            ("inc_uks", vec!["--charge", "1", "--multiplicity", "2", "--xc", "b3lyp", "--grid", "50,110"]),
            ("inc_rks_rsh", vec!["--xc", "hyb_gga_xc_cam_b3lyp", "--grid", "50,110"]),
            ("inc_uks_rsh", vec!["--charge", "1", "--multiplicity", "2", "--xc", "hyb_gga_xc_cam_b3lyp", "--grid", "50,110"]),
        ];
        for (tag, flags) in cases {
            let mut energies = Vec::new();
            for interval in ["1", "3", "1000"] {
                let mut ctx = context(&format!("{tag}_{interval}"));
                let screening = Screening::from_thresholds(1e-12, 1e-14);
                ctx.set_shell_pairs(screening.overlap).unwrap();
                ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
                ctx.set_eri_data(screening.schwarz).unwrap();
                let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Direct, false, 0.0, screening).unwrap();
                let mut list = flags.clone();
                list.extend(["--max-orbital-gradient", "2e-9", "--verbosity", "0", "--full-fock-interval", interval]);
                let params = parse(&list);
                let result = call_scf(&ctx, &integrals, params, StartGuess::Fock(integrals.h1.clone()), None, &runtime::budget::Budget::default()).unwrap();
                assert!(result.converged, "{tag}, a full build every {interval}");
                energies.push(result.energy);
            }
            for (energy, interval) in energies[1..].iter().zip([3, 1000]) {
                assert!((energy - energies[0]).abs() < 1e-10, "{tag}: every {interval} {energy:.12} against full {:.12}", energies[0]);
            }
        }
        assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some("10.1002/jcc.540030314")));
    }

    /// A scratch buffer too small for a direct Fock build ends the SCF with an error that gives the library's reason
    /// and the setting that raises it.
    #[test]
    fn a_scratch_too_small_for_a_direct_build_is_an_error_naming_it() {
        use aedelsten::arrays::scratch::ByteUnit;
        let mut ctx = context("small_scratch");
        let screening = Screening::from_thresholds(1e-12, 1e-14);
        ctx.set_shell_pairs(screening.overlap).unwrap();
        ctx.set_scratch((1, ByteUnit::MiB)).unwrap();
        ctx.set_eri_data(screening.schwarz).unwrap();
        let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Direct, false, 0.0, screening).unwrap();
        ctx.resize_scratch((1, ByteUnit::KiB)).unwrap();
        let params = parse(&["--verbosity", "0"]);
        match call_scf(&ctx, &integrals, params, StartGuess::Fock(integrals.h1.clone()), None, &runtime::budget::Budget::default()) {
            Ok(_) => panic!("a 1 KiB scratch was enough for a direct build"),
            Err(error) => assert!(error.contains("too small") && error.contains("`integral-scratch`"), "{error}"),
        }
    }

    /// The direct builds' threshold scale reaches the library's density screening: for a density of a difference
    /// density's size at a loose Schwarz threshold, J and K move toward those of the tightest screening as the scale
    /// shrinks.
    #[test]
    fn the_threshold_scale_tightens_the_direct_builds_screening() {
        let mut ctx = context("threshold_scale");
        let screening = Screening::from_thresholds(1e-6, 1e-14);
        ctx.set_shell_pairs(screening.overlap).unwrap();
        ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
        ctx.set_eri_data(screening.schwarz).unwrap();
        let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Direct, false, 0.0, screening).unwrap();
        let mut eris = integrals.eri_backend(&ctx, None).unwrap();
        let mut density = integrals.overlap.clone();
        // Small enough that at scale 1 the screening skips quartets of even this compact molecule.
        density.scale_in_place(1e-6);
        let n = density.rows();
        let mut build = |scale: f64| {
            let (mut j, mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
            eris.set_threshold_scale(scale);
            eris.build_j_and_k(&density, &mut j, &mut k, &mut scratch, 1.0, 0.0);
            [j, k]
        };
        let reference = build(1e-10);
        let (coarse, fine) = (build(1.0), build(1e-3));
        let difference = |x: &[Matrix<f64>; 2]| {
            x.iter().zip(&reference).flat_map(|(a, b)| a.get_data().iter().zip(b.get_data()).map(|(p, q)| (p - q).abs())).fold(0.0, f64::max)
        };
        assert!(difference(&coarse) > 0.0, "the screening at scale 1 skips nothing");
        assert!(difference(&fine) < difference(&coarse), "scale 1e-3: {:e} against {:e} at 1", difference(&fine), difference(&coarse));
    }

    /// A Hartree-Fock or global-hybrid SCF on ERIs stored range-split (as a job holds them when another stage is
    /// range-separated) gives the energy of the full-range ERIs: its exchange is the long- and the short-range part at
    /// one coefficient.
    #[test]
    fn full_range_exchange_on_range_split_eris_is_the_full_exchange() {
        for flags in [vec![], vec!["--xc", "b3lyp", "--grid", "50,110"]] {
            let energies: Vec<f64> = [false, true]
                .iter()
                .map(|&range_separated| {
                    let mut ctx = context(&format!("range_split_{range_separated}_{}", flags.len()));
                    let screening = Screening::from_thresholds(1e-14, 1e-14);
                    ctx.set_shell_pairs(screening.overlap).unwrap();
                    ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
                    let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Stored, range_separated, 0.33, screening).unwrap();
                    let mut list = flags.clone();
                    list.extend(["--max-orbital-gradient", "2e-9", "--verbosity", "0"]);
                    let result = call_scf(&ctx, &integrals, parse(&list), StartGuess::Fock(integrals.h1.clone()), None, &runtime::budget::Budget::default()).unwrap();
                    assert!(result.converged, "{flags:?}, range split {range_separated}");
                    result.energy
                })
                .collect();
            assert!((energies[0] - energies[1]).abs() < 1e-9, "{flags:?}: full-range ERIs {:.10}, range-split {:.10}", energies[0], energies[1]);
        }
    }

    /// J and K of a non-symmetric density from a direct walk equal those from the stored tensor, with plain and with
    /// range-separated exchange, and K is not symmetric.
    #[test]
    fn the_direct_general_build_equals_the_stored_one_for_a_nonsymmetric_density() {
        let omega = 0.33;
        for range_separated in [false, true] {
            let build = |storage: EriStorage| {
                let mut ctx = context(&format!("general_{storage:?}_{range_separated}"));
                let screening = Screening::from_thresholds(1e-14, 1e-14);
                ctx.set_shell_pairs(screening.overlap).unwrap();
                ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
                ctx.set_eri_data(screening.schwarz).unwrap();
                let integrals = IntegralInput::set_integrals(&mut ctx, None, storage, range_separated, omega, screening).unwrap();
                let mut eris = integrals.eri_backend(&ctx, range_separated.then_some(omega)).unwrap();
                let n = integrals.overlap.rows();
                let mut density = Matrix::<f64>::new(n, n);
                for (j, column) in density.iter_mut().enumerate() {
                    for (i, d) in column.iter_mut().enumerate() {
                        *d = ((3 * i + 7 * j) % 5) as f64 * 0.1 - 0.2 + 0.03 * i as f64;
                    }
                }
                let (mut j, mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
                eris.build_j_and_k_general(&density, &mut j, &mut k, &mut scratch, 2.0, -0.65, -0.19);
                (j, k)
            };
            let (stored, direct) = (build(EriStorage::Stored), build(EriStorage::Direct));
            for (what, a, b) in [("J", &stored.0, &direct.0), ("K", &stored.1, &direct.1)] {
                let largest = a.get_data().iter().zip(b.get_data()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                assert!(largest < 1e-10, "{what} (range separated: {range_separated}): direct differs from stored by {largest:e}");
            }
            let k = &direct.1;
            let n = k.rows();
            let asymmetry = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| (k[(i, j)] - k[(j, i)]).abs()).fold(0.0, f64::max);
            assert!(asymmetry > 1e-3, "K of a non-symmetric density came out symmetric ({asymmetry:e})");
        }
    }

    /// `--linear-dependence` sets the SCF's orthonormal basis: a threshold above some of the overlap's eigenvalues
    /// leaves fewer orbitals and, the variational space smaller, an energy no lower.
    #[test]
    fn the_linear_dependence_threshold_reaches_the_orthonormal_basis() {
        let mut ctx = context("linear_dependence");
        let screening = Screening::from_thresholds(1e-14, 1e-14);
        ctx.set_shell_pairs(screening.overlap).unwrap();
        ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
        let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Stored, false, 0.0, screening).unwrap();
        let n = integrals.overlap.rows();
        let run = |flags: &[&str]| {
            let result = call_scf(&ctx, &integrals, parse(flags), StartGuess::Fock(integrals.h1.clone()), None, &runtime::budget::Budget::default()).unwrap();
            assert!(result.converged, "{flags:?}");
            (result.alpha.orbitals.cols(), result.energy)
        };
        let (n_default, e_default) = run(&["--verbosity", "0"]);
        let (n_loose, e_loose) = run(&["--verbosity", "0", "--linear-dependence", "0.6"]);
        assert_eq!(n_default, n);
        assert_eq!(n_loose, math::form_orthonormal_basis(&integrals.overlap, 0.6).unwrap().cols());
        assert!(n_loose < n, "{n_loose} of {n} orbitals kept");
        assert!(e_loose > e_default + 1e-6, "{e_loose} against {e_default}");
    }

    #[test]
    fn restricted_and_unrestricted_orbitals_come_out_canonical() {
        for (tag, flags) in [("rhf", vec![]), ("uhf", vec!["--charge", "1", "--multiplicity", "2", "--unrestricted"])] {
            let mut ctx = context(tag);
            let screening = Screening::from_thresholds(1e-14, 1e-14);
            ctx.set_shell_pairs(screening.overlap).unwrap();
            // Far more than STO-3G needs (a few KB); real runs measure it from the basis (the driver's integral
            // scratch).
            ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
            let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Stored, false, 0.0, screening).unwrap();
            let guess = StartGuess::Fock(integrals.h1.clone());
            let result = call_scf(&ctx, &integrals, parse(&flags), guess, None, &runtime::budget::Budget::default()).unwrap();
            assert!(result.converged, "{tag}: SCF converged");
            let doi = if tag == "rhf" { "10.1103/RevModPhys.23.69" } else { "10.1063/1.1740120" };
            for doi in [doi, "10.1016/0009-2614(80)80396-4", "10.1051/m2an/2021069", "10.1063/1.1470195", "10.1063/1.4740249", "10.1002/1097-461X(2000)79:2<82::AID-QUA3>3.0.CO;2-I"] {
                assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some(doi)), "{tag}: {doi} not cited");
            }
            match &result.beta {
                None => {
                    let total = density(&result.alpha, 1.0);
                    let half = density(&result.alpha, 0.5);
                    assert_canonical(tag, &result.alpha, &fock(&integrals, &total, &half));
                }
                Some(beta) => {
                    let (da, db) = (density(&result.alpha, 1.0), density(beta, 1.0));
                    let mut total = da.clone();
                    total.add_in_place(&db);
                    assert_canonical("uhf alpha", &result.alpha, &fock(&integrals, &total, &da));
                    assert_canonical("uhf beta", beta, &fock(&integrals, &total, &db));
                }
            }
        }
    }
}
