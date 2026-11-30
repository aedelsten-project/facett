// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// CASCI: the CI in a fixed set of orbitals. The orbital spaces come from the starting set's type
// indices or an explicit CAS (spaces.rs), the active-space Hamiltonian from the integrals
// (active_integrals.rs), and the roots from Davidson on the CI engine (CSFs by default,
// determinants on request). Reports the energies, <S^2> and the natural occupations of every root.

use std::ops::Range;

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixViewMut};
use aedelsten::arrays::vector_math;
use ci::csf::CsfEngine;
use ci::davidson::{davidson, DavidsonResult, DavidsonSettings};
use ci::determinant::DeterminantEngine;
use ci::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors};
use integrals::{EriBackend, IntegralInput};
use orbitals::StartFrom;
use runtime::communicator::Communicator;

use crate::active_integrals::ActiveIntegralBuilder;
use crate::components::Alignment;
use crate::density_terms::DensityTerm;
use crate::spaces::OrbitalSpaces;
use crate::{Key, KeyKind};

/// How a CASCI is run. Filled from the command line (`--key value`) or a job file (`key = value`)
/// through `set`, from the one key table `CasciParameters::KEYS`.
#[derive(Debug, Clone)]
pub struct CasciParameters {
    /// Where to start: an orbital file (a `.scf.h5` or `.casscf.h5`), or the orbitals of a guess Fock matrix (for a
    /// full CI, say, which does not depend on the orbitals; the driver builds and diagonalizes it). `None`: in a job,
    /// the previous stage's orbitals.
    pub start: Option<StartFrom>,
    /// The input that describes the basis the start file was written in, when that is not this calculation's: the
    /// orbitals are then projected onto this basis space by space (`orbitals::project_orbital_spaces`).
    pub start_input: Option<String>,
    /// CAS(n_el, n_orb) around the Fermi level; `None`: the orbital file's type indices.
    pub cas: Option<(usize, usize)>,
    /// The roots solved for.
    pub roots: usize,
    /// 2S + 1; `None`: the lowest the active electrons allow (singlet or doublet).
    pub multiplicity: Option<usize>,
    /// 2 M_s; `None`: M_s = S.
    pub two_ms: Option<i64>,
    /// CSFs or determinants.
    pub basis: CiBasis,
    /// Total charge (the electron count is the nuclear charge minus this).
    pub charge: i64,
    /// Davidson's residual threshold.
    pub residual_threshold: f64,
    /// Davidson's iteration cap.
    pub max_iterations: usize,
    /// Davidson subspace per root solved for (wanted and extra) before collapsing.
    pub subspace_per_root: usize,
    /// Size of the explicit subspace Davidson's guess diagonalizes.
    pub guess_size: usize,
    /// Roots solved for beyond the wanted ones; `None`: Davidson's default (2 for more than one
    /// root, none for one).
    pub extra_roots: Option<usize>,
    /// One line per Davidson iteration (`ci-print = iterations`).
    pub print_iterations: bool,
    /// The norm of the generic vector added to each guess vector (`DavidsonSettings::guess_perturbation`; 0: none).
    pub guess_perturbation: f64,
    /// State-averaging weights, one per root, as given (normalized by `state_weights`); `None`: equal weights.
    pub weights: Option<Vec<f64>>,
    /// With a density-dependent term (polarizable embedding): how several roots are polarized.
    pub polarization: Polarization,
    /// The self-consistency with the term is converged when the AO density (each root's, state-specific) changes by
    /// less than this (Frobenius norm) between iterations; the energy error is about its square. `None`: the CASCI's
    /// `POLARIZATION_THRESHOLD`; a CASSCF's own default (`McscfParameters::polarization_threshold`).
    pub polarization_threshold: Option<f64>,
    /// The cap on the self-consistency iterations with a density-dependent term.
    pub polarization_max_iterations: usize,
    /// With a point group, each degenerate level's roots made pure, aligned components of their irrep
    /// (`components::align`; `pure-components`, the default) or left as the solver found them.
    pub pure_components: bool,
}

impl CasciParameters {
    /// The state-averaging weights of `roots` roots, normalized to sum to 1: as given (one per root, else an error),
    /// or equal.
    pub fn state_weights(&self, roots: usize) -> Result<Vec<f64>, String> {
        match &self.weights {
            None => Ok(vec![1.0 / roots as f64; roots]),
            Some(w) if w.len() != roots => Err(format!("weights: {} given for {roots} root(s); give one per root", w.len())),
            Some(w) => {
                let total: f64 = w.iter().sum();
                Ok(w.iter().map(|x| x / total).collect())
            }
        }
    }
}

/// A polarizable CASCI's self-consistency threshold on the density change, unless given
/// (`polarization-density-change`).
pub const POLARIZATION_THRESHOLD: f64 = 1e-6;

/// How the roots of a polarizable CASCI are polarized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarization {
    /// By the roots' average density: one environment, one Hamiltonian, orthogonal roots. The default.
    StateAveraged,
    /// Each root by its own density: each an eigenstate of its own Hamiltonian, so the roots are not orthogonal.
    StateSpecific,
}

impl Default for CasciParameters {
    fn default() -> Self {
        CasciParameters {
            start: None,
            start_input: None,
            cas: None,
            roots: 1,
            multiplicity: None,
            two_ms: None,
            basis: CiBasis::Csfs,
            charge: 0,
            residual_threshold: 1e-7,
            max_iterations: 200,
            subspace_per_root: 8,
            guess_size: 400,
            extra_roots: None,
            print_iterations: false,
            guess_perturbation: 1e-2,
            weights: None,
            polarization: Polarization::StateAveraged,
            polarization_threshold: None,
            polarization_max_iterations: 50,
            pure_components: true,
        }
    }
}

fn parse<T: std::str::FromStr>(key: &str, value: &str, what: &str) -> Result<T, String> {
    value.trim().parse::<T>().map_err(|_| format!("{key}: '{value}' is not {what}"))
}

impl CasciParameters {
    /// The CASCI keys.
    pub const KEYS: &'static [Key] = &[
        Key { name: "start", kind: KeyKind::Text, default: "in a job, the previous stage's orbitals", help: "an orbital file (a .scf.h5, unrestricted: its natural orbitals; a .casscf.h5), or a guess Fock matrix's orbitals: model, core or sap (needs cas)" },
        Key { name: "start-system", kind: KeyKind::Text, default: "(none)", help: "the system file the start file was written for, if not this one: the orbitals projected onto this basis" },
        Key { name: "cas", kind: KeyKind::Text, default: "type indices", help: "n_el,n_orb: active space around the Fermi level (overrides the file's type indices)" },
        Key { name: "roots", kind: KeyKind::Integer, default: "1", help: "number of CI roots" },
        Key { name: "multiplicity", kind: KeyKind::Integer, default: "lowest", help: "2S+1 of the roots (default: 1 or 2, by the active electron count)" },
        Key { name: "ms", kind: KeyKind::Number, default: "S", help: "M_s of the determinant sector, -S..S (e.g. 0, -1, 0.5)" },
        Key { name: "ci-basis", kind: KeyKind::Text, default: "csf", help: "csf or determinants" },
        Key { name: "charge", kind: KeyKind::Integer, default: "0", help: "total charge" },
        Key { name: "ci-residual", kind: KeyKind::Number, default: "1e-7", help: "Davidson residual norm at convergence" },
        Key { name: "ci-max-iterations", kind: KeyKind::Integer, default: "200", help: "Davidson iteration limit" },
        Key { name: "ci-subspace", kind: KeyKind::Integer, default: "8", help: "Davidson vectors per root solved for (extra roots included) before collapsing" },
        Key { name: "ci-guess-size", kind: KeyKind::Integer, default: "400", help: "basis functions of the explicit subspace the guess diagonalizes (0: unit vectors)" },
        Key { name: "ci-extra-roots", kind: KeyKind::Integer, default: "2 if roots > 1", help: "roots solved for beyond the wanted ones, against skipped roots" },
        Key { name: "ci-guess-perturbation", kind: KeyKind::Number, default: "1e-2", help: "norm of a generic vector added to each guess vector, against a guess orthogonal to a state by symmetry (0: none)" },
        Key { name: "ci-print", kind: KeyKind::Text, default: "summary", help: "summary, or iterations: one line per Davidson iteration (subspace size, each root's energy and residual)" },
        Key { name: "weights", kind: KeyKind::Text, default: "equal", help: "state-averaging weights, one per root, normalized (2,1,1: 50 %, 25 %, 25 %)" },
        Key { name: "polarization", kind: KeyKind::Text, default: "state-averaged", help: "with polarizable sites, several roots: state-averaged (sa) or state-specific (ss)" },
        Key { name: "polarization-density-change", kind: KeyKind::Number, default: "1e-6 (casscf: 10 x max-orbital-gradient)", help: "change of the AO density (Frobenius) at self-consistency with the environment" },
        Key { name: "polarization-max-iterations", kind: KeyKind::Integer, default: "50", help: "self-consistency iterations with the environment" },
        Key { name: "no-pure-components", kind: KeyKind::Switch, default: "off", help: "with a point group: each degenerate level's roots left as the CI found them, not rotated onto pure, aligned components of its irrep (the rotation keeps the state average: a level's roots have equal weights)" },
    ];

    /// Sets one key from its text value (the command line's `--key value` or a job file's
    /// `key = value`). Unknown keys and bad values are errors, never ignored.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "start" => self.start = Some(StartFrom::parse(value)),
            "start-system" => self.start_input = Some(value.to_string()),
            "cas" => {
                let parts: Vec<&str> = value.split(',').collect();
                if parts.len() != 2 {
                    return Err(format!("cas: '{value}' is not n_el,n_orb"));
                }
                self.cas = Some((parse(key, parts[0], "an electron count")?, parse(key, parts[1], "an orbital count")?));
            }
            "roots" => {
                self.roots = parse(key, value, "a positive integer")?;
                if self.roots == 0 {
                    return Err("roots: at least one".to_string());
                }
            }
            "multiplicity" => {
                let m: usize = parse(key, value, "a positive integer")?;
                if m == 0 {
                    return Err("multiplicity: 2S+1 is at least 1".to_string());
                }
                self.multiplicity = Some(m);
            }
            "ms" => {
                let ms: f64 = parse(key, value, "a number")?;
                let two_ms = 2.0 * ms;
                if (two_ms - two_ms.round()).abs() > 1e-9 {
                    return Err(format!("ms: {value} is not a multiple of 1/2"));
                }
                self.two_ms = Some(two_ms.round() as i64);
            }
            "ci-basis" => {
                self.basis = match value.to_ascii_lowercase().as_str() {
                    "csf" | "csfs" => CiBasis::Csfs,
                    "det" | "dets" | "determinant" | "determinants" => CiBasis::Determinants,
                    _ => return Err(format!("ci-basis: '{value}' is neither csf nor determinants")),
                }
            }
            "charge" => self.charge = parse(key, value, "an integer")?,
            "ci-residual" => {
                self.residual_threshold = parse(key, value, "a number")?;
                if !(self.residual_threshold > 0.0) {
                    return Err("ci-residual: must be > 0".to_string());
                }
            }
            "ci-max-iterations" => self.max_iterations = parse(key, value, "a positive integer")?,
            "ci-guess-size" => self.guess_size = parse(key, value, "a non-negative integer")?,
            "ci-extra-roots" => self.extra_roots = Some(parse(key, value, "a non-negative integer")?),
            "ci-guess-perturbation" => {
                self.guess_perturbation = parse(key, value, "a non-negative number")?;
                if !(self.guess_perturbation >= 0.0 && self.guess_perturbation.is_finite()) {
                    return Err(format!("ci-guess-perturbation: '{value}' is not a non-negative number"));
                }
            }
            "ci-print" => {
                self.print_iterations = match value.to_ascii_lowercase().as_str() {
                    "summary" => false,
                    "iterations" => true,
                    _ => return Err(format!("ci-print: '{value}' is neither summary nor iterations")),
                }
            }
            "weights" => {
                let weights = value.split(',').map(|w| parse::<f64>(key, w, "a list of numbers")).collect::<Result<Vec<f64>, String>>()?;
                if weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) || !(weights.iter().sum::<f64>() > 0.0) {
                    return Err(format!("weights: '{value}' must be numbers >= 0, not all zero"));
                }
                self.weights = Some(weights);
            }
            "polarization" => {
                self.polarization = match value.to_ascii_lowercase().as_str() {
                    "sa" | "state-averaged" | "averaged" => Polarization::StateAveraged,
                    "ss" | "state-specific" | "specific" => Polarization::StateSpecific,
                    _ => return Err(format!("polarization: '{value}' is neither state-averaged nor state-specific")),
                }
            }
            "polarization-density-change" => {
                let threshold: f64 = parse(key, value, "a number")?;
                if !(threshold > 0.0) {
                    return Err("polarization-density-change: must be > 0".to_string());
                }
                self.polarization_threshold = Some(threshold);
            }
            "polarization-max-iterations" => self.polarization_max_iterations = parse(key, value, "a positive integer")?,
            "no-pure-components" => self.pure_components = !runtime::keys::switch(key, value)?,
            "ci-subspace" => {
                self.subspace_per_root = parse(key, value, "a positive integer")?;
                if self.subspace_per_root < 3 {
                    return Err("ci-subspace: at least 3 vectors per root".to_string());
                }
            }
            _ => {
                let known: Vec<&str> = CasciParameters::KEYS.iter().map(|k| k.name).collect();
                return Err(format!("casci has no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

/// One root.
#[derive(Debug, Clone)]
pub struct CasciRoot {
    /// The energy.
    pub energy: f64,
    /// `<S^2>`.
    pub s2: f64,
    /// Natural occupations of the active orbitals, largest first.
    pub natural_occupations: Vec<f64>,
    /// The density-dependent term's energy `E(D)` in `energy` (the average density's for state-averaged
    /// polarization, the root's own for state-specific); `None` without such a term.
    pub term_energy: Option<f64>,
}

/// The CASCI result: its roots, the core energy, how the solves went.
#[derive(Debug, Clone)]
pub struct CasciResult {
    /// The roots, lowest first.
    pub roots: Vec<CasciRoot>,
    /// The core energy of the active-space Hamiltonian.
    pub core_energy: f64,
    /// Davidson converged, and so did the self-consistency with a density-dependent term if there is one.
    pub converged: bool,
    /// Davidson iterations, summed over every CI solve.
    pub iterations: usize,
    /// The CI space's dimension.
    pub dimension: usize,
    /// Self-consistency iterations with a density-dependent term (0 without one).
    pub term_iterations: usize,
}

/// Where the starting orbitals came from, for the report.
pub struct StartingOrbitals<'a> {
    /// The orbitals, n x n_mo.
    pub orbitals: &'a Matrix<f64>,
    /// Their occupations.
    pub occupations: &'a [f64],
    /// One per orbital: an energy (canonical orbitals' own, natural orbitals' Fock diagonal), which orders orbitals of
    /// equal occupation when `cas` chooses the spaces.
    pub energies: &'a [f64],
    /// Their type indices (F, I, 2, S, D).
    pub type_indices: &'a [char],
    /// Supersymmetry labels, one integer per orbital: orbitals with different labels are never mixed by an orbital
    /// optimization. Any integers will do (irreps of a point group, or groups chosen by hand); `None`: no
    /// restriction. A CASCI ignores them.
    pub symmetry_labels: Option<&'a [i32]>,
    /// CI vectors stored with these orbitals (a CASSCF's file): the first solve's warm start when they fit the space
    /// (`ActiveSpaceSolver::seed`). The CASCI ignores them.
    pub ci: Option<&'a crate::CiVectorsOnFile>,
    /// Where they came from.
    pub description: String,
}

/// Runs a CASCI in `start`'s orbitals for `n_electrons` electrons: spaces, active integrals, CI, report. With a
/// density-dependent `term` (polarizable embedding), the CI is made self-consistent with it
/// (`params.polarization`). With a point group (`symmetry`; implicit symmetry) the orbitals are made
/// symmetry-adapted and labelled first, spaces that cut a degenerate set are refused, and F^I is averaged.
/// Collective under MPI (every rank calls it with the same input).
#[allow(clippy::too_many_arguments)]
pub fn run_casci(
    params: &CasciParameters,
    start: &StartingOrbitals<'_>,
    n_electrons: usize,
    integrals: &IntegralInput,
    backend: &mut EriBackend<'_>,
    comm: &Communicator,
    term: Option<&mut dyn DensityTerm>,
    symmetry: Option<orbitals::PointGroup<'_>>,
    budget: &runtime::budget::Budget,
) -> Result<CasciResult, String> {
    let (spaces, space) = choose_spaces(params, start, n_electrons, "CASCI")?;

    // Inactive | active: a CASCI needs no (pu|vw) beyond the active p, so the secondary orbitals are left out.
    let order: Vec<usize> = spaces.doubly_occupied().chain(&spaces.active).copied().collect();
    let n_doubly = spaces.frozen.len() + spaces.inactive.len();
    let mut orbitals = OrbitalSpaces::columns(start.orbitals, &order);
    if let Some(group) = symmetry {
        let sizes = [("frozen", spaces.frozen.len()), ("inactive", spaces.inactive.len()), ("active", spaces.active.len())];
        let (occupations, energies): (Vec<f64>, Vec<f64>) = order.iter().map(|&j| (start.occupations[j], start.energies[j])).unzip();
        crate::orbital_optimization::assign_labels(group, &sizes, spaces.frozen.len(), &mut orbitals, &integrals.overlap, &occupations, &energies)?;
    }
    let operator = integrals::transform::TwoElectronOperator::FullRange;
    let mut builder = ActiveIntegralBuilder::new(backend, integrals.h1.rows(), orbitals.cols(), n_doubly, spaces.active.len(), operator)?;
    report::timed(crate::phases::ACTIVE_INTEGRALS, || builder.build(integrals, backend, &orbitals, None, symmetry).map(|_| ()))?;
    let core_energy = builder.integrals().core_energy;
    report::kv("Core energy", format!("{core_energy:.10} Eh"));
    if params.weights.is_some() {
        let weights: Vec<String> = params.state_weights(params.roots)?.iter().map(|w| format!("{w:.4}")).collect();
        report::kv("State weights", weights.join(" "));
    }
    if let Some(term) = &term {
        let how = match params.polarization {
            Polarization::StateAveraged => "state-averaged (the roots' weighted average density)",
            Polarization::StateSpecific => "state-specific (with a point group each degenerate level its components' averaged density, else each root its own; roots of different environments are not orthogonal)",
        };
        report::kv("Environment", format!("{}, {how}", term.name()));
    }

    // With a point group, each degenerate level's roots made pure, aligned components of their irrep.
    let aligning = symmetry.filter(|_| params.pure_components).map(|group| Aligning {
        group,
        overlap: &integrals.overlap,
        active: OrbitalSpaces::columns(&orbitals, &(n_doubly..orbitals.cols()).collect::<Vec<_>>()),
    });
    let aligning = aligning.as_ref();
    let (solved, alignment) = report::timed(crate::phases::CI, || runtime::threads::threaded(|| match params.basis {
        CiBasis::Csfs => solve(&mut CsfEngine::with_vectors_per_pass(&space, comm, 1)?, &builder, &orbitals, params, term, aligning, budget),
        CiBasis::Determinants => solve(&mut DeterminantEngine::with_vectors_per_pass(&space, CiBasis::Determinants, comm, 1)?, &builder, &orbitals, params, term, aligning, budget),
    }))?;
    let result = CasciResult { core_energy, ..solved };

    report::kv(
        "CI",
        format!(
            "{}, dimension {}; {} after {} Davidson iterations{}",
            if params.basis == CiBasis::Csfs { "CSFs" } else { "determinants" },
            result.dimension,
            if result.converged { "converged" } else { "NOT converged" },
            result.iterations,
            if result.term_iterations > 0 { format!(", {} with the environment", result.term_iterations) } else { String::new() },
        ),
    );
    for (k, root) in result.roots.iter().enumerate() {
        let term = root.term_energy.map(|e| format!("   E_env = {e:.10}")).unwrap_or_default();
        report::kv(&format!("Root {}", k + 1), format!("{:.10} Eh   <S^2> = {:.6}{term}", root.energy, root.s2));
    }
    if let Some(alignment) = alignment {
        alignment.report();
    }
    for (k, root) in result.roots.iter().enumerate() {
        let occupations: Vec<String> = root.natural_occupations.iter().map(|o| format!("{o:.4}")).collect();
        report::kv(&format!("Root {} occupations", k + 1), occupations.join(" "));
    }
    Ok(result)
}

/// The orbital spaces (from `params.cas` around the Fermi level, else the type indices) and the CI space of a CAS
/// method (`method`, "CASCI" or "CASSCF", heads the report section), reported.
pub(crate) fn choose_spaces(params: &CasciParameters, start: &StartingOrbitals<'_>, n_electrons: usize, method: &str) -> Result<(OrbitalSpaces, CiSpace), String> {
    let spaces = match params.cas {
        Some((n_el, n_orb)) => OrbitalSpaces::around_fermi_level(start.occupations, start.energies, start.type_indices, n_electrons, n_el, n_orb)?,
        None => OrbitalSpaces::from_type_indices(start.type_indices)?,
    };
    let n_active_electrons = spaces.active_electrons(n_electrons)?;
    let n_active = spaces.active.len();
    if n_active == 0 {
        return Err(format!("{method}: no active orbitals; an active space of at least one orbital is needed (an SCF, or MP2 after it, is the empty one's)"));
    }
    let multiplicity = params.multiplicity.unwrap_or(1 + n_active_electrons % 2);
    let mut space = CiSpace::cas(n_active_electrons, n_active, multiplicity)?;
    if let Some(two_ms) = params.two_ms {
        space = space.with_ms(two_ms)?;
    }

    report::section(method);
    report::kv("Orbitals", &start.description);
    report::kv(
        "Orbital spaces",
        format!(
            "{}{} inactive, {} active, {} secondary{}{}",
            if spaces.frozen.is_empty() { String::new() } else { format!("{} frozen, ", spaces.frozen.len()) },
            spaces.inactive.len(),
            n_active,
            spaces.secondary.len(),
            if spaces.deleted.is_empty() { String::new() } else { format!(", {} deleted", spaces.deleted.len()) },
            if params.cas.is_some() { " (CAS around the Fermi level)" } else { " (from the type indices)" },
        ),
    );
    // An explicit CAS overrides the file's spaces: say so plainly, here and in the warning summary.
    if params.cas.is_some() {
        let describe = |sp: &OrbitalSpaces| format!("{} frozen, {} inactive, {} active", sp.frozen.len(), sp.inactive.len(), sp.active.len());
        let from_file = match OrbitalSpaces::from_type_indices(start.type_indices) {
            Ok(file) if file.frozen == spaces.frozen && file.inactive == spaces.inactive && file.active == spaces.active => None,
            Ok(file) => Some(describe(&file)),
            Err(_) => None, // the file defines no active space: nothing is overridden
        };
        if let Some(file) = from_file {
            let message = format!("the orbital file's type indices give {file}; using --cas instead: {}", describe(&spaces));
            report::kv("Override", &message);
            report::warn(format!("{}: {message}", method.to_lowercase()));
        }
    }
    if !spaces.frozen.is_empty() {
        report::kv("Frozen", format!("{} orbital(s) marked F: doubly occupied, never rotated", spaces.frozen.len()));
    }
    let one_based = |v: &[usize]| v.iter().map(|j| (j + 1).to_string()).collect::<Vec<_>>().join(" ");
    report::kv("Active orbitals", format!("{} (in the file's numbering)", one_based(&spaces.active)));
    // Chosen by occupation: what they hold, and the nearest left out on each side, to judge the choice by.
    if params.cas.is_some() {
        let describe = |j: usize| format!("{} ({:.6}, {:.6})", j + 1, start.occupations[j], start.energies[j]);
        report::kv("By occupation", format!("{} (occupation, energy)", spaces.active.iter().map(|&j| describe(j)).collect::<Vec<_>>().join(", ")));
        let (inactive, secondary) = spaces.nearest_left_out(start.occupations, start.energies);
        let side = |what: &str, j: Option<usize>| j.map(|j| format!("{what} {}", describe(j)));
        let left_out: Vec<String> = [side("inactive", inactive), side("secondary", secondary)].into_iter().flatten().collect();
        if !left_out.is_empty() {
            report::kv("Nearest left out", left_out.join(", "));
        }
    }
    report::kv(
        "Active space",
        format!("CAS({n_active_electrons},{n_active}), 2S+1 = {multiplicity}, M_s = {}", space.two_ms() as f64 / 2.0),
    );
    Ok((spaces, space))
}

/// Davidson for `roots` roots, the settings from `params`: the subspace `ci-subspace` per root solved for, the extra
/// ones included.
pub(crate) fn settings(params: &CasciParameters, roots: usize) -> DavidsonSettings {
    let defaults = DavidsonSettings::new(roots);
    let extra_roots = params.extra_roots.unwrap_or(defaults.extra_roots);
    DavidsonSettings {
        residual_threshold: params.residual_threshold,
        max_iterations: params.max_iterations,
        max_subspace: params.subspace_per_root * (roots + extra_roots),
        explicit_subspace: params.guess_size,
        extra_roots,
        print_iterations: params.print_iterations,
        guess_perturbation: params.guess_perturbation,
        ..defaults
    }
}

/// One CI solve in `hamiltonian`, warm-started from `guess`: the roots, and for the roots `which` (into `gammas`
/// and `s2`, one per root of `which`) the 1-RDM and <S^2>.
fn ci_step<E: CiEngine>(
    engine: &mut E,
    hamiltonian: &ActiveHamiltonian<'_>,
    settings: &DavidsonSettings,
    guess: Option<&CiVectors>,
    which: Range<usize>,
    gammas: &mut [Matrix<f64>],
    s2: &mut [f64],
) -> Result<DavidsonResult, String> {
    let bound = engine.bind(hamiltonian)?;
    let found = davidson(&bound, settings, guess)?;
    for ((k, gamma), s2) in which.zip(gammas.iter_mut()).zip(s2.iter_mut()) {
        let x = found.vectors.col(k);
        *s2 = bound.s2(x)?;
        let (n, m) = (gamma.rows(), gamma.cols());
        bound.rdm12(x, x, &mut MatrixViewMut::new(n, m, gamma.get_data_mut()), None)?;
    }
    Ok(found)
}

/// A root of the result: its natural occupations from its 1-RDM.
pub(crate) fn root(energy: f64, s2: f64, gamma: &Matrix<f64>, term_energy: Option<f64>) -> CasciRoot {
    let (mut occupations, _) = gamma.eigenvectors();
    occupations.reverse();
    CasciRoot { energy, s2, natural_occupations: occupations.to_vec(), term_energy }
}

/// The CI, made self-consistent with `term` if there is one. The first solve is the plain CASCI (and, with a term,
/// its unpolarized start). Before it, the stage's memory plan against `budget` less what is held (measured: the
/// system, the engine built with one vector per pass, the integral builder): the CI's knobs (`plan_ci`; its
/// solver's size is a bound of a CASCI's, which keeps no warm start), and with a state-specific environment every
/// root's own solve kept (the lowest k + 1 roots for root k).
fn solve<E: CiEngine>(
    engine: &mut E,
    builder: &ActiveIntegralBuilder,
    orbitals: &Matrix<f64>,
    params: &CasciParameters,
    term: Option<&mut dyn DensityTerm>,
    aligning: Option<&Aligning<'_>>,
    budget: &runtime::budget::Budget,
) -> Result<(CasciResult, Option<Alignment>), String> {
    let base = builder.integrals();
    let n_act = base.h.rows();
    let hamiltonian = ActiveHamiltonian::new(base.core_energy, &base.h, &base.eri);
    let (dimension, local) = {
        let bound = engine.bind(&hamiltonian)?;
        (bound.dimension(), bound.local_dimension())
    };
    let mut plan = runtime::budget::Plan::new("CASCI stage");
    if term.is_some() && params.polarization == Polarization::StateSpecific {
        let roots = params.roots.min(dimension);
        plan.persistent("State-specific solves", roots * (roots + 1) / 2 * local * size_of::<f64>(), "an environment's lowest roots up to its last, at most");
    }
    let planned = crate::active_space_solver::plan_ci(engine, params, n_act, &hamiltonian, plan, budget)?;
    let params = &planned;
    let roots = params.roots.min(dimension);
    if roots < params.roots {
        report::warn(format!("asked for {} roots of a CI space of dimension {dimension}; computing {roots}", params.roots));
    }
    let mut gammas: Vec<Matrix<f64>> = (0..roots).map(|_| Matrix::new(n_act, n_act)).collect();
    let weights = params.state_weights(roots)?;
    let mut s2 = vec![0.0; roots];
    let found = ci_step(engine, &hamiltonian, &settings(params, roots), None, 0..roots, &mut gammas, &mut s2)?;
    let mut ci = CiState { found, gammas, s2, weights, dimension, roots };
    match (term, params.polarization) {
        (None, _) => {
            let alignment = aligning.map(|a| align_roots(engine, &hamiltonian, &mut ci, a)).transpose()?;
            let roots = (0..roots).map(|k| root(ci.found.energies[k], ci.s2[k], &ci.gammas[k], None)).collect();
            Ok((CasciResult { roots, core_energy: base.core_energy, converged: ci.found.converged, iterations: ci.found.iterations, dimension, term_iterations: 0 }, alignment))
        }
        (Some(term), Polarization::StateAveraged) => polarize_averaged(engine, builder, orbitals, params, term, ci, aligning),
        (Some(term), Polarization::StateSpecific) => polarize_specific(engine, builder, orbitals, params, term, ci, aligning),
    }
}

/// What the CASCI's roots are aligned under: the point group, the AO overlap, the active orbitals (AO x active).
struct Aligning<'a> {
    group: orbitals::PointGroup<'a>,
    overlap: &'a Matrix<f64>,
    active: Matrix<f64>,
}

/// `ci`'s degenerate levels rotated onto pure, aligned components (`components::align`), their energies, <S^2> and
/// 1-RDMs with them; `hamiltonian` binds the engine (any of these sizes). One-shot; it allocates (the roots gathered
/// onto every rank). Collective.
fn align_roots<E: CiEngine>(engine: &mut E, hamiltonian: &ActiveHamiltonian<'_>, ci: &mut CiState, aligning: &Aligning<'_>) -> Result<Alignment, String> {
    let bound = engine.bind(hamiltonian)?;
    let stored = crate::active_space_solver::gather_vectors(&bound, &ci.found.vectors, ci.roots, ci.dimension)?;
    let alignment = crate::components::align(aligning.group, aligning.overlap, &aligning.active, &ci.found.energies[..ci.roots], &ci.weights, &stored)?;
    let local = ci.found.vectors.local_len();
    alignment.rotate(ci.found.vectors.cols_mut(0..ci.roots), local);
    alignment.rotate_energies(&mut ci.found.energies[..ci.roots]);
    for k in alignment.rotated_roots() {
        let x = ci.found.vectors.col(k);
        ci.s2[k] = bound.s2(x)?;
        let gamma = &mut ci.gammas[k];
        let (n, m) = (gamma.rows(), gamma.cols());
        bound.rdm12(x, x, &mut MatrixViewMut::new(n, m, gamma.get_data_mut()), None)?;
    }
    Ok(alignment)
}

/// The unpolarized solve a polarization loop starts from.
struct CiState {
    found: DavidsonResult,
    gammas: Vec<Matrix<f64>>,
    s2: Vec<f64>,
    /// The state-averaging weights, normalized.
    weights: Vec<f64>,
    dimension: usize,
    roots: usize,
}

/// One line of the self-consistency log.
fn report_iteration(iteration: usize, energy: f64, previous: Option<f64>, change: Option<f64>, term_energy: f64, ci_iterations: usize) {
    let delta = previous.map(|p| format!("{:+.3e}", energy - p)).unwrap_or_else(|| "-".to_string());
    let change = change.map(|c| format!("{c:.3e}")).unwrap_or_else(|| "-".to_string());
    report::say!("  {iteration:>4}  {energy:>18.10}  {delta:>11}  {change:>10}  {term_energy:>15.10}  {ci_iterations:>5}");
}

fn report_iteration_header(energy: &str) {
    report::say!("  {:>4}  {energy:>18}  {:>11}  {:>10}  {:>15}  {:>5}", "iter", "dE", "|dD|", "E_env", "CI it");
}

/// The Frobenius norm of `new - old`, then `old = new`.
fn change_and_keep(new: &Matrix<f64>, old: &mut Matrix<f64>) -> f64 {
    vector_math::subtract_in_place(old.get_data_mut(), new.get_data());
    let change = vector_math::norm(old.get_data());
    old.get_data_mut().copy_from_slice(new.get_data());
    change
}

/// Polarizable CASCI, state-averaged: one environment for every root, the one the roots' weighted average AO density
/// `D = sum_k w_k D_k` polarizes. Each iteration solves the CI in `h1 + V(D)` (warm-started) for the next `D`, until
/// `D` changes by less than the threshold. The energy of root k is `E_CI,k - tr(D V) + E(D)`; their weighted average
/// is the state-averaged energy `sum_k w_k <H0>_k + E(D)`, which the CI makes stationary.
fn polarize_averaged<E: CiEngine>(
    engine: &mut E,
    builder: &ActiveIntegralBuilder,
    orbitals: &Matrix<f64>,
    params: &CasciParameters,
    term: &mut dyn DensityTerm,
    mut ci: CiState,
    aligning: Option<&Aligning<'_>>,
) -> Result<(CasciResult, Option<Alignment>), String> {
    let base = builder.integrals();
    let (n, n_act, roots) = (orbitals.rows(), base.h.rows(), ci.roots);
    let settings = settings(params, roots);
    // Allocated once for the loop: the operator the current CI was solved in and the next one, the average density
    // and the previous one, the active-space shift and Hamiltonian, the average 1-RDM.
    let (mut v, mut v_next, mut d, mut d_previous) = (Matrix::new(n, n), Matrix::new(n, n), Matrix::new(n, n), Matrix::new(n, n));
    let mut half = Matrix::new(n, n_act);
    let (mut h_shift, mut h, mut gamma) = (Matrix::new(n_act, n_act), Matrix::new(n_act, n_act), Matrix::new(n_act, n_act));
    let mut core_shift = 0.0;
    let (mut term_energy, mut held, mut previous, mut converged) = (0.0, 0.0, None, false);
    let mut ci_iterations = ci.found.iterations;
    let mut iterations = 0;
    report_iteration_header("E (average)");
    for iteration in 1..=params.polarization_max_iterations {
        iterations = iteration;
        gamma.get_data_mut().fill(0.0);
        for (g, &w) in ci.gammas.iter().zip(&ci.weights) {
            gamma.add_scaled_in_place(g, w);
        }
        builder.total_density(orbitals, &gamma, &mut half, &mut d);
        // tr(D V) of the operator the CI was solved in: what the CI energies hold of it.
        held = core_shift + vector_math::dot(gamma.get_data(), h_shift.get_data());
        term_energy = term.evaluate(&d, &mut v_next)?;
        let energy = vector_math::dot(&ci.found.energies[..roots], &ci.weights) - held + term_energy;
        let change = (iteration > 1).then(|| change_and_keep(&d, &mut d_previous));
        if iteration == 1 {
            d_previous.get_data_mut().copy_from_slice(d.get_data());
        }
        report_iteration(iteration, energy, previous, change, term_energy, ci.found.iterations);
        previous = Some(energy);
        if change.is_some_and(|c| c < params.polarization_threshold.unwrap_or(POLARIZATION_THRESHOLD)) {
            converged = true;
            break;
        }
        if iteration == params.polarization_max_iterations {
            break;
        }
        std::mem::swap(&mut v, &mut v_next);
        core_shift = builder.one_electron_shift(orbitals, &v, &mut half, &mut h_shift);
        h.get_data_mut().copy_from_slice(base.h.get_data());
        h.add_in_place(&h_shift);
        let hamiltonian = ActiveHamiltonian::new(base.core_energy + core_shift, &h, &base.eri);
        ci.found = ci_step(engine, &hamiltonian, &settings, Some(&ci.found.vectors), 0..roots, &mut ci.gammas, &mut ci.s2)?;
        ci_iterations += ci.found.iterations;
    }
    if !converged {
        report::warn(format!("polarizable CASCI: not self-consistent with the environment after {iterations} iterations"));
    }
    // The unpolarized Hamiltonian only binds the engine: the rotation needs the roots, their energies are the solve's.
    let unpolarized = ActiveHamiltonian::new(base.core_energy, &base.h, &base.eri);
    let alignment = aligning.map(|a| align_roots(engine, &unpolarized, &mut ci, a)).transpose()?;
    let out = (0..roots).map(|k| root(ci.found.energies[k] - held + term_energy, ci.s2[k], &ci.gammas[k], Some(term_energy))).collect();
    Ok((
        CasciResult {
            roots: out,
            core_energy: base.core_energy,
            converged: converged && ci.found.converged,
            iterations: ci_iterations,
            dimension: ci.dimension,
            term_iterations: iterations,
        },
        alignment,
    ))
}

/// One environment of a state-specific polarizable CASCI: its roots, its shift of the active-space Hamiltonian, its
/// last CI solve (the warm start of its next) and `E(Dbar_e)`.
struct SpecificEnvironment {
    roots: Range<usize>,
    settings: DavidsonSettings,
    h_shift: Matrix<f64>,
    core_shift: f64,
    term_energy: f64,
    solve: Option<DavidsonResult>,
}

/// Polarizable CASCI, state-specific: the roots fall into environments, with a point group (`aligning`) the degenerate
/// levels of the plain solve, else one per root. Environment e is the one its roots' weighted average AO density
/// `Dbar_e` polarizes, `h1 + V_e` with `V_e = V(Dbar_e)`; its roots are those of its range, by energy order, of that
/// Hamiltonian. With a point group `Dbar_e` is totally symmetric, so is `V_e`, and a level's components stay degenerate
/// partners (made pure, aligned components at the end, as without an environment). Each iteration solves the CI once
/// per environment (the lowest roots up to its last, warm-started) and evaluates the term for every environment's
/// density at once, until no `Dbar_e` changes by more than the threshold. Root k's energy is `E_CI,k - tr(D_k V_e) +
/// E(Dbar_e)`. Roots of different environments are eigenstates of different Hamiltonians, so not orthogonal. Without a
/// point group, degenerate roots each polarize their own environment and may swap from iteration to iteration (warned
/// of).
fn polarize_specific<E: CiEngine>(
    engine: &mut E,
    builder: &ActiveIntegralBuilder,
    orbitals: &Matrix<f64>,
    params: &CasciParameters,
    term: &mut dyn DensityTerm,
    mut ci: CiState,
    aligning: Option<&Aligning<'_>>,
) -> Result<(CasciResult, Option<Alignment>), String> {
    let base = builder.integrals();
    let (n, n_act, roots) = (orbitals.rows(), base.h.rows(), ci.roots);
    let levels = crate::components::degenerate_levels(&ci.found.energies[..roots], &ci.weights)?;
    let ranges: Vec<Range<usize>> = if aligning.is_some() {
        levels
    } else {
        if let Some(level) = levels.iter().find(|level| level.len() > 1) {
            report::warn(format!(
                "state-specific polarization without a point group: roots {}-{} are degenerate, each polarizes its own environment (they may swap and not converge; with symmetry a level shares one)",
                level.start + 1,
                level.end
            ));
        }
        (0..roots).map(|k| k..k + 1).collect()
    };
    if ranges.iter().any(|r| r.len() > 1) {
        report::kv("Environments", ranges.iter().map(|r| if r.len() > 1 { format!("roots {}-{}", r.start + 1, r.end) } else { format!("root {}", r.start + 1) }).collect::<Vec<_>>().join(", "));
    }
    // Allocated once for the loop: per environment its state, averaged density, previous density and operator; per root
    // its CI energy and tr(D_k V_e); one active-space Hamiltonian, one AO operator, one averaged 1-RDM and the scratch.
    let mut environments: Vec<SpecificEnvironment> = ranges
        .iter()
        .map(|r| SpecificEnvironment { roots: r.clone(), settings: settings(params, r.end), h_shift: Matrix::new(n_act, n_act), core_shift: 0.0, term_energy: 0.0, solve: None })
        .collect();
    let count = environments.len();
    let mut densities = Array3D::<f64>::new(n, n, count);
    let mut previous_densities = Array3D::<f64>::new(n, n, count);
    let mut operators = Array3D::<f64>::new(n, n, count);
    let mut term_energies = vec![0.0; count];
    let mut ci_energies = ci.found.energies[..roots].to_vec();
    let mut held = vec![0.0; roots];
    let (mut half, mut d, mut v, mut h, mut gamma) = (Matrix::new(n, n_act), Matrix::new(n, n), Matrix::new(n, n), Matrix::new(n_act, n_act), Matrix::new(n_act, n_act));
    let (mut previous, mut converged, mut iterations) = (None, false, 0);
    let (mut ci_iterations, mut ci_converged) = (ci.found.iterations, ci.found.converged);
    let energy_of = |environments: &[SpecificEnvironment], ci_energies: &[f64], held: &[f64], k: usize| -> f64 {
        let e = environments.iter().find(|env| env.roots.contains(&k)).map_or(0.0, |env| env.term_energy);
        ci_energies[k] - held[k] + e
    };
    report_iteration_header("E (average)");
    for iteration in 1..=params.polarization_max_iterations {
        iterations = iteration;
        for (env, mut slab) in environments.iter().zip(densities.iter_mut()) {
            gamma.get_data_mut().fill(0.0);
            let total: f64 = ci.weights[env.roots.clone()].iter().sum();
            for k in env.roots.clone() {
                held[k] = env.core_shift + vector_math::dot(ci.gammas[k].get_data(), env.h_shift.get_data());
                gamma.add_scaled_in_place(&ci.gammas[k], ci.weights[k] / total);
            }
            builder.total_density(orbitals, &gamma, &mut half, &mut d);
            slab.get_data_mut().copy_from_slice(d.get_data());
        }
        term.evaluate_states(&densities, &mut operators, &mut term_energies)?;
        for (env, &e) in environments.iter_mut().zip(&term_energies) {
            env.term_energy = e;
        }
        let energy = (0..roots).map(|k| ci.weights[k] * energy_of(&environments, &ci_energies, &held, k)).sum::<f64>();
        let change = (iteration > 1).then(|| {
            vector_math::subtract_in_place(previous_densities.get_data_mut(), densities.get_data());
            previous_densities.iter().map(|slab| vector_math::norm(slab.get_data())).fold(0.0, f64::max)
        });
        previous_densities.get_data_mut().copy_from_slice(densities.get_data());
        let average_term = environments.iter().map(|env| env.term_energy * ci.weights[env.roots.clone()].iter().sum::<f64>()).sum::<f64>();
        report_iteration(iteration, energy, previous, change, average_term, ci_iterations);
        previous = Some(energy);
        if change.is_some_and(|c| c < params.polarization_threshold.unwrap_or(POLARIZATION_THRESHOLD)) {
            converged = true;
            break;
        }
        if iteration == params.polarization_max_iterations {
            break;
        }
        ci_iterations = 0;
        ci_converged = true;
        for (env, operator) in environments.iter_mut().zip(operators.iter()) {
            v.get_data_mut().copy_from_slice(operator.get_data());
            env.core_shift = builder.one_electron_shift(orbitals, &v, &mut half, &mut env.h_shift);
            h.get_data_mut().copy_from_slice(base.h.get_data());
            h.add_in_place(&env.h_shift);
            let hamiltonian = ActiveHamiltonian::new(base.core_energy + env.core_shift, &h, &base.eri);
            let guess = env.solve.as_ref().map(|s| &s.vectors).unwrap_or(&ci.found.vectors);
            // The lowest roots up to the environment's last; its own, by energy order.
            let range = env.roots.clone();
            let found = ci_step(engine, &hamiltonian, &env.settings, Some(guess), range.clone(), &mut ci.gammas[range.clone()], &mut ci.s2[range.clone()])?;
            for k in range {
                ci_energies[k] = found.energies[k];
            }
            ci_iterations += found.iterations;
            ci_converged &= found.converged;
            env.solve = Some(found);
        }
    }
    if !converged {
        report::warn(format!("polarizable CASCI: not self-consistent with the environment after {iterations} iterations"));
    }
    // With a point group, each level's roots made pure, aligned components (within a level: one Hamiltonian).
    let alignment = match aligning {
        Some(aligning) => {
            for env in &environments {
                if let Some(solve) = &env.solve {
                    for k in env.roots.clone() {
                        ci.found.vectors.col_mut(k).copy_from_slice(solve.vectors.col(k));
                        ci.found.energies[k] = ci_energies[k];
                    }
                }
            }
            // The unpolarized Hamiltonian only binds the engine: the rotation needs the roots, their energies are the
            // solves'.
            let unpolarized = ActiveHamiltonian::new(base.core_energy, &base.h, &base.eri);
            let alignment = align_roots(engine, &unpolarized, &mut ci, aligning)?;
            ci_energies.copy_from_slice(&ci.found.energies[..roots]);
            for env in &environments {
                for k in env.roots.clone() {
                    held[k] = env.core_shift + vector_math::dot(ci.gammas[k].get_data(), env.h_shift.get_data());
                }
            }
            Some(alignment)
        }
        None => None,
    };
    let out = (0..roots)
        .map(|k| {
            let term_energy = environments.iter().find(|env| env.roots.contains(&k)).map(|env| env.term_energy);
            root(energy_of(&environments, &ci_energies, &held, k), ci.s2[k], &ci.gammas[k], term_energy)
        })
        .collect();
    Ok((
        CasciResult {
            roots: out,
            core_energy: base.core_energy,
            converged: converged && ci_converged,
            iterations: ci_iterations,
            dimension: ci.dimension,
            term_iterations: iterations,
        },
        alignment,
    ))
}

#[cfg(test)]
pub(crate) mod tests_support {
    use super::*;
    pub fn csf(space: &CiSpace) -> CsfEngine { CsfEngine::new(space, &Communicator::single()).unwrap() }
}
