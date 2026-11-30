// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The response stage of an SCF reference (TDHF/RPA, `scf_products` and `solver`; `run_scf`) or a single-state CASSCF
// (MC-RPA, `cas_products`; `run_cas`): the lowest excitation energies with their transition moments, and the electric
// dipole polarizability alpha(omega) at the frequencies asked for. The moments go through the one-electron operators
// shared with the state interaction (`properties::operators`): each root's transition density `<0|E_pq|n>` contracted
// with the operator.
//
// alpha_xy(omega) = 2 c^2 V_x . U+_y, with V the dipole's property gradient, U+ the linear equations' solution and c
// the moment factor (sqrt(2) restricted, 1 unrestricted): the sum over states 2 sum_n <0|x|n><n|y|0> omega_n /
// (omega_n^2 - omega^2) without the states.

use aedelsten::arrays::matrix::{Matrix, MatrixMathMut, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math;
use aedelsten::AedelstenContext;
use integrals::EriBackend;
use mcscf::{Key, KeyKind};
use properties::levels::{group_levels, level_transitions, Level, HARTREE_IN_EV};
use properties::{Hermiticity, OneElectronOperator};
use runtime::budget::{Budget, Plan};
use runtime::communicator::Communicator;

use crate::symmetry::{transition_irreps, Block, Configurations};
use crate::{CasProducts, CasReference, Exchange, Excitations, Iteration, LinearEquations, Outcome, PairedProducts, ScfProducts, Settings, Shape, SpinReference, Walks};

/// The subspace (vectors per basis) when `subspace` is not given: this many per root or system, at least
/// `SUBSPACE_MINIMUM`.
const SUBSPACE_PER_VECTOR: usize = 8;
const SUBSPACE_MINIMUM: usize = 30;

/// The leading contributions printed per root, those of at least `LEADING_WEIGHT`.
const LEADING: usize = 2;
const LEADING_WEIGHT: f64 = 0.01;

/// The residual norm the solves converge to when none is given.
const DEFAULT_CONVERGENCE: f64 = 1e-5;

/// After a CASSCF the default convergence is at least this many times its largest orbital-gradient element, about where
/// the residuals stop falling.
const FLOOR_MARGIN: f64 = 10.0;

/// The response stage's parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseParameters {
    /// The lowest excitations wanted (0: none).
    pub roots: usize,
    /// Eh; the polarizability at each (none: no polarizability).
    pub frequencies: Vec<f64>,
    /// The residual norm per root or system below which it is converged; `None`: `DEFAULT_CONVERGENCE`, after a CASSCF
    /// at least `FLOOR_MARGIN` times its largest orbital-gradient element (`after_casscf`).
    pub convergence: Option<f64>,
    /// The iterations allowed.
    pub max_iterations: usize,
    /// Vectors per basis of the subspace; `None`: `SUBSPACE_PER_VECTOR` per root or system.
    pub subspace: Option<usize>,
    /// Eh: roots within this of a level's lowest are one level.
    pub degeneracy: f64,
    /// Whether an SCF reference's static response also returns its first-order densities (`ScfResponseOutput::
    /// first_order_densities`); needs 0 among the `frequencies`. Not a job key: for the callers that partition them.
    pub first_order_densities: bool,
    /// With `loprop-polarizabilities`, the static polarizability divided between the atoms by LoProp, its charge flows
    /// weighted as these settings say (the job's caller partitions `first_order_densities`).
    pub loprop: Option<properties::loprop_polarizability::ChargeFlowSettings>,
}

impl Default for ResponseParameters {
    fn default() -> Self {
        ResponseParameters { roots: 5, frequencies: Vec::new(), convergence: None, max_iterations: 100, subspace: None, degeneracy: 1e-5, first_order_densities: false, loprop: None }
    }
}

impl ResponseParameters {
    /// The response stage's keys, for the job file and `facett help`.
    pub const KEYS: &'static [Key] = &[
        Key { name: "roots", kind: KeyKind::Integer, default: "5", help: "the lowest excitations wanted (0 for none)" },
        Key { name: "frequencies", kind: KeyKind::Text, default: "none", help: "Eh, comma-separated: the dipole polarizability at each" },
        Key { name: "residual", kind: KeyKind::Number, default: "1e-5; after a CASSCF at least 10 x its largest orbital-gradient element", help: "the residual norm below which a root or a polarizability is converged" },
        Key { name: "max-iterations", kind: KeyKind::Integer, default: "100", help: "subspace iterations at most" },
        Key { name: "subspace", kind: KeyKind::Integer, default: "8 per root or frequency component, at least 30", help: "vectors per basis of the subspace before it collapses" },
        Key { name: "degeneracy", kind: KeyKind::Number, default: "1e-5", help: "roots within this energy (Eh) of a level's lowest are one level" },
        Key { name: "loprop-polarizabilities", kind: KeyKind::Switch, default: "off", help: "the static polarizability divided between the atoms by LoProp (needs frequency 0)" },
        Key { name: "charge-flow-radii", kind: KeyKind::Text, default: "bragg-slater", help: "the radii of LoProp's charge-flow weights: bragg-slater or shannon (needs shannon-ions)" },
        Key { name: "charge-flow-exponent", kind: KeyKind::Number, default: "7.1421297", help: "the exponent of LoProp's charge-flow weights" },
        Key { name: "shannon-ions", kind: KeyKind::Text, default: "none", help: "per element its ion for Shannon's radii: 'Mg 2 6, O -2 6' (symbol, charge, coordination, high|low where both)" },
    ];

    /// The residual norm the solves converge to.
    pub fn convergence(&self) -> f64 {
        self.convergence.unwrap_or(DEFAULT_CONVERGENCE)
    }

    /// The parameters for the response of a CASSCF whose largest orbital-gradient element is `gradient`. A CASSCF
    /// response's residuals stop falling at about that element (E2 is the Hessian of a stationary point; away from one
    /// it holds a non-symmetric part of the gradient's size): the default convergence is at least `FLOOR_MARGIN` times
    /// it, and a given convergence below twice it is warned of.
    pub fn after_casscf(&self, gradient: f64) -> ResponseParameters {
        let convergence = match self.convergence {
            Some(given) => {
                if given < 2.0 * gradient {
                    report::warn(format!(
                        "response: residual = {} asked for, but the CASSCF's largest orbital-gradient element is {}: a CASSCF response's residuals stop falling at about that size, so the solve will likely not converge; converge the CASSCF further (max-orbital-gradient) or ask for at least {}",
                        report::short_e(given),
                        report::short_e(gradient),
                        report::short_e(FLOOR_MARGIN * gradient)
                    ));
                }
                given
            }
            None => DEFAULT_CONVERGENCE.max(FLOOR_MARGIN * gradient),
        };
        ResponseParameters { convergence: Some(convergence), ..self.clone() }
    }

    /// The partition's settings, for a key that needs `loprop-polarizabilities = yes` given before it.
    fn loprop_settings(&mut self, key: &str) -> Result<&mut properties::loprop_polarizability::ChargeFlowSettings, String> {
        self.loprop.as_mut().ok_or_else(|| format!("{key}: give loprop-polarizabilities before it"))
    }

    /// Sets one key from its text value. Unknown keys and bad values are errors, never ignored.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let count = |what: &str, least: usize| -> Result<usize, String> {
            match value.trim().parse::<usize>() {
                Ok(k) if k >= least => Ok(k),
                _ => Err(format!("{what}: '{value}' is not a number from {least}")),
            }
        };
        match key {
            "roots" => self.roots = count("roots", 0)?,
            "frequencies" => {
                self.frequencies = value
                    .split(',')
                    .map(|v| match v.trim().parse::<f64>() {
                        Ok(w) if w.is_finite() && w >= 0.0 => Ok(w),
                        _ => Err(format!("frequencies: '{v}' is not a frequency >= 0 (Eh)")),
                    })
                    .collect::<Result<_, _>>()?
            }
            "residual" => match value.trim().parse::<f64>() {
                Ok(x) if x.is_finite() && x > 0.0 => self.convergence = Some(x),
                _ => return Err(format!("residual: '{value}' is not a number > 0")),
            },
            "max-iterations" => self.max_iterations = count("max-iterations", 1)?,
            "degeneracy" => match value.trim().parse::<f64>() {
                Ok(x) if x.is_finite() && x >= 0.0 => self.degeneracy = x,
                _ => return Err(format!("degeneracy: '{value}' is not a number >= 0 (Eh)")),
            },
            "subspace" => self.subspace = Some(count("subspace", 3)?),
            "loprop-polarizabilities" => {
                if runtime::keys::switch(key, value)? {
                    self.loprop.get_or_insert_with(Default::default);
                    self.first_order_densities = true;
                } else {
                    self.loprop = None;
                    self.first_order_densities = false;
                }
            }
            "charge-flow-radii" => {
                let radii = properties::radii::RadiiKind::parse(value.trim()).ok_or_else(|| format!("charge-flow-radii: '{value}' is not bragg-slater or shannon"))?;
                self.loprop_settings(key)?.radii = radii;
            }
            "charge-flow-exponent" => match value.trim().parse::<f64>() {
                Ok(x) if x.is_finite() && x > 0.0 => self.loprop_settings(key)?.exponent = x,
                _ => return Err(format!("charge-flow-exponent: '{value}' is not a number > 0")),
            },
            "shannon-ions" => {
                let ions = properties::loprop_polarizability::ChargeFlowSettings::parse_ions(value)?;
                self.loprop_settings(key)?.ions = ions;
            }
            _ => {
                let known: Vec<&str> = ResponseParameters::KEYS.iter().map(|k| k.name).collect();
                return Err(format!("no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

/// One excitation: its energy (Eh), the electric dipole transition moment `<0|-r|n>` (x, y, z), the oscillator
/// strength, and the residual it converged to.
#[derive(Debug, Clone, PartialEq)]
pub struct Excitation {
    /// The excitation energy (Eh).
    pub omega: f64,
    /// `<0|-r|n>`, x, y, z.
    pub dipole: [f64; 3],
    /// The oscillator strength.
    pub oscillator_strength: f64,
    /// The residual norm it converged to.
    pub residual: f64,
}

/// What the stage found: the excitations (ascending) and the polarizability tensor at each frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfResponseOutput {
    /// The excitations, ascending.
    pub excitations: Vec<Excitation>,
    /// Per frequency, the polarizability tensor.
    pub polarizabilities: Vec<(f64, [[f64; 3]; 3])>,
    /// With a point group, per level of the excitations (ascending; roots within `degeneracy` of a level's lowest) the
    /// irrep of its transitions, `None` where its orbital part is negligible; empty without a group.
    pub irreps: Vec<Option<String>>,
    /// Per excitation the AO transition density `C gamma C^T`, `gamma_pq = <0|E_pq|n>` (spin-summed; n x n each, for
    /// the stage's file).
    pub transition_densities: Vec<Matrix<f64>>,
    /// The roots of each level of `irreps` (from 0, consecutive).
    pub levels: Vec<std::ops::Range<usize>>,
    /// The method, as the report names it ("TDHF/RPA", "TDDFT", "MC-RPA").
    pub method: &'static str,
    /// With `ResponseParameters::first_order_densities`, the AO first-order densities `dD/dF_j` of the static response
    /// (j = x, y, z; spin-summed, n x n each), the field entering as `-mu . F`: `Tr(dD/dF_j P_i) = alpha_ij` with P the
    /// dipole's planes. Empty otherwise.
    pub first_order_densities: Vec<Matrix<f64>>,
}

impl ScfResponseOutput {
    /// Each excitation's irrep (its level's; "-" where the level has none); empty without a point group.
    pub fn root_irreps(&self) -> Vec<String> {
        if self.irreps.is_empty() {
            return Vec::new();
        }
        let mut names = vec!["-".to_string(); self.excitations.len()];
        for (level, irrep) in self.levels.iter().zip(&self.irreps) {
            for name in &mut names[level.clone()] {
                *name = irrep.clone().unwrap_or_else(|| "-".to_string());
            }
        }
        names
    }
}

/// The response of an SCF reference (`spins`: one restricted, two unrestricted; canonical orbitals) with the ERIs of
/// `eris`, the exact exchange `exchange`, for a Kohn-Sham reference the exchange-correlation `kernel` at its ground
/// state, and for a polarizable SCF the context `induction` with its sites (its polarization set with a
/// `response_batch` of at least 1); moments with the electric `dipole`. Planned against `budget` (the kernel, already
/// made, counted as held). Collective under MPI.
pub fn run_scf<'a>(
    params: &ResponseParameters,
    spins: &[SpinReference<'_>],
    eris: EriBackend<'a>,
    exchange: Exchange,
    kernel: Option<xc::XcKernel<'a>>,
    induction: Option<&'a AedelstenContext>,
    dipole: &OneElectronOperator,
    symmetry: Option<Symmetry<'_>>,
    budget: &Budget,
) -> Result<ScfResponseOutput, String> {
    if dipole.len() != 3 || dipole.hermiticity != Hermiticity::Real {
        return Err(format!("{}: the electric dipole's three real components needed", dipole.name));
    }
    let n = spins.first().ok_or("linear response: no reference")?.orbitals.rows();
    let sizes: Vec<(usize, usize)> = spins.iter().map(|s| (s.orbitals.cols(), s.n_occupied)).collect();
    let len: usize = sizes.iter().map(|&(m, occupied)| (m - occupied) * occupied).sum();
    let shape = Shape::replicated(len);
    report::section("Linear response");
    let (method, described) = if kernel.is_some() { ("TDDFT", "TDDFT (RPA, adiabatic kernel)") } else { ("TDHF/RPA", "TDHF/RPA") };
    let spin = if spins.len() == 1 { "restricted (singlet excitations)" } else { "unrestricted (spin-conserving excitations)" };
    report::kv("Method", format!("{described}, {spin}"));
    if induction.is_some() {
        report::kv("Embedding", "polarizable: the induced dipoles respond to the transition density");
    }
    report::kv("Parameters", format!("{len} occupied-virtual rotations"));
    print_settings(params, &eris, "the orbital energy differences", "one per spin and pair of products");
    let roots = params.roots.min(len);
    if roots < params.roots {
        report::warn(format!("linear response: {} excitations asked for, the reference has {len}", params.roots));
    }
    let systems = 3 * params.frequencies.len();
    let capacity = |count: usize| params.subspace.unwrap_or((SUBSPACE_PER_VECTOR * count).max(SUBSPACE_MINIMUM)).min(len);
    let settings = |count: usize| Settings { convergence: params.convergence(), max_iterations: params.max_iterations, capacity: capacity(count) };

    let budget = budget.held_now();
    let mut plan = Plan::new("Linear response");
    plan.persistent("E2 products", ScfProducts::bytes(n, &sizes), "per spin the orbitals, D', J, K and the products' scratch");
    if kernel.is_some() || induction.is_some() {
        plan.persistent(
            "Density terms",
            ScfProducts::density_term_bytes(n, spins.len(), kernel.is_some(), induction.is_some()),
            "D+ per spin, the kernel's operator per spin, the induction's total D+ and operator (the kernel's ground state is held already)",
        );
    }
    if roots > 0 {
        plan.phase(crate::phases::EXCITATIONS, "Subspace", Excitations::bytes(shape, roots, capacity(roots)), format!("{} vectors per basis, the roots' vectors and residuals", capacity(roots)));
    }
    if systems > 0 {
        plan.phase(crate::phases::POLARIZABILITY, "Subspace", LinearEquations::bytes(shape, 3, params.frequencies.len(), capacity(systems)), format!("{} vectors per basis, the solutions and residuals", capacity(systems)));
    }
    report::memory_plan(&plan, &budget);
    if !plan.fits(&budget) {
        return Err(report::memory_overrun(&plan, &budget));
    }

    let (tddft, polarizable) = (kernel.is_some(), induction.is_some());
    let mut products = ScfProducts::new(spins, eris, exchange, kernel, induction)?;
    let mut output = ScfResponseOutput { excitations: Vec::new(), polarizabilities: Vec::new(), irreps: Vec::new(), transition_densities: Vec::new(), levels: Vec::new(), method, first_order_densities: Vec::new() };
    if roots > 0 {
        let _span = instrumentation::span(crate::phases::EXCITATIONS);
        let solver = solve_excitations(&mut products, shape, roots, settings(roots), params.degeneracy)?;
        let roots = solver.roots();
        let mut density = Matrix::<f64>::new(n, n);
        let mut leading = Vec::with_capacity(roots);
        for r in 0..roots {
            let (x_plus, x_minus) = solver.vectors(r);
            products.transition_density(x_plus, x_minus, &mut density);
            let mut moments = [0.0; 3];
            dipole.moments_ao(&density, &mut moments);
            let omega = solver.omega(r);
            output.excitations.push(Excitation { omega, dipole: moments, oscillator_strength: properties::oscillator_strength(omega, &moments), residual: solver.residual(r) });
            output.transition_densities.push(density.clone());
            leading.push(leading_contributions(&sizes, x_plus, x_minus));
        }
        let levels = excitation_levels(&output.excitations, params.degeneracy);
        let labels = match &symmetry {
            Some(symmetry) => {
                let mut offset = 0;
                let blocks: Vec<Block<'_>> = spins
                    .iter()
                    .map(|s| {
                        let (m, occupied) = (s.orbitals.cols(), s.n_occupied);
                        let block = Block { orbitals: s.orbitals, upper: occupied..m, lower: 0..occupied, offset };
                        offset += (m - occupied) * occupied;
                        block
                    })
                    .collect();
                let vectors: Vec<&[f64]> = (0..roots).map(|r| solver.vectors(r).0).collect();
                symmetry.label(&blocks, &levels, &vectors, None)
            }
            None => Vec::new(),
        };
        print_excitations(&output.excitations, &leading, "Leading (i -> a, X+ X-)", &levels, &labels, params.degeneracy);
        output.irreps = labels;
        output.levels = levels.iter().skip(1).map(|l| l.states.start - 1..l.states.end - 1).collect();
    }
    if systems > 0 {
        let _span = instrumentation::span(crate::phases::POLARIZABILITY);
        let gradients: Vec<Vec<f64>> = dipole
            .planes
            .iter()
            .map(|plane| {
                let mut v = vec![0.0; len];
                products.gradient(plane, &mut v);
                v
            })
            .collect();
        let c = products.moment_factor();
        let (polarizabilities, solver) = solve_polarizabilities(&mut products, shape, &params.frequencies, &gradients, c * c, settings(systems))?;
        output.polarizabilities = polarizabilities;
        if params.first_order_densities {
            // At zero frequency X- vanishes and the transition density of (X+_j, 0) has moments c V . X+_j, while
            // alpha_ij = 2 c^2 V_i . X+_j: the first-order density is 2 c times it.
            let f = params.frequencies.iter().position(|&omega| omega == 0.0).ok_or("linear response: first-order densities need the static polarizability (frequency 0)")?;
            let zero = vec![0.0; len];
            for j in 0..3 {
                let mut density = Matrix::<f64>::new(n, n);
                products.transition_density(solver.solution(j, f).0, &zero, &mut density);
                density.scale_in_place(2.0 * c);
                output.first_order_densities.push(density);
            }
        }
    } else if params.first_order_densities {
        return Err("linear response: first-order densities need the static polarizability (frequency 0)".to_string());
    }
    crate::citations::scf_response();
    if tddft {
        crate::citations::tddft();
    }
    if polarizable {
        crate::citations::polarizable_embedding();
    }
    Ok(output)
}

/// The response of a single-state CASSCF reference (`reference`, its vector in `engine`'s basis) with the
/// one-electron Hamiltonian `h1` (a polarizable CASSCF's with its converged dipoles' operator) and the ERIs of `eris`;
/// with `induction` (polarizable sites) the induced dipoles' response in the + products; moments with the electric
/// `dipole`. Planned against `budget`. Collective over `communicator`, the ranks the engine spreads its vectors over.
#[allow(clippy::too_many_arguments)]
pub fn run_cas<'a, E: ci::CiEngine>(
    params: &ResponseParameters,
    reference: &CasReference<'_>,
    engine: &'a mut E,
    h1: &aedelsten::arrays::matrix::Matrix<f64>,
    eris: EriBackend<'a>,
    induction: Option<&'a AedelstenContext>,
    dipole: &OneElectronOperator,
    symmetry: Option<Symmetry<'_>>,
    communicator: &Communicator,
    budget: &Budget,
) -> Result<ScfResponseOutput, String> {
    if dipole.len() != 3 || dipole.hermiticity != Hermiticity::Real {
        return Err(format!("{}: the electric dipole's three real components needed", dipole.name));
    }
    let (n, m) = (reference.orbitals.rows(), reference.orbitals.cols());
    let n_doubly = reference.n_frozen + reference.n_inactive;
    let n_secondary = m - n_doubly - reference.n_active;
    let n_pairs = reference.n_inactive * (reference.n_active + n_secondary) + reference.n_active * n_secondary;
    let mut ci = [reference.vector.len() as f64];
    communicator.sum(&mut ci).map_err(|e| e.to_string())?;
    let total = n_pairs + ci[0] as usize - 1;
    report::section("Linear response");
    let method = "MC-RPA";
    report::kv("Method", "MC-RPA (CASSCF linear response), single state");
    if induction.is_some() {
        report::kv("Embedding", "polarizable: the CASSCF's converged dipoles in h1, the induced dipoles respond to the transition density");
    }
    report::kv("Parameters", format!("{n_pairs} orbital rotations, {} configurations (less the reference)", ci[0] as usize - 1));
    let roots = params.roots.min(total);
    if roots < params.roots {
        report::warn(format!("linear response: {} excitations asked for, the reference has {total}", params.roots));
    }
    let systems = 3 * params.frequencies.len();
    let capacity = |count: usize| params.subspace.unwrap_or((SUBSPACE_PER_VECTOR * count).max(SUBSPACE_MINIMUM)).min(total);
    let settings = |count: usize| Settings { convergence: params.convergence(), max_iterations: params.max_iterations, capacity: capacity(count) };
    let len = if communicator.rank() == 0 { n_pairs } else { 0 } + reference.vector.len();
    let shape = Shape { len, total, ranks: communicator.size() };

    // The pairs of products one walk serves: an iteration adds at most one pair per open root or system.
    let batch = roots.max(systems).max(1);
    print_settings(
        params,
        &eris,
        "the orbital rotations' one-index approximation, H_II - E0 for the configurations",
        &format!("up to {batch} pairs of products a walk, two densities each"),
    );
    let budget = budget.held_now();
    let mut plan = Plan::new("Linear response");
    plan.persistent(
        "E2 products",
        CasProducts::<E>::bytes(n, m, reference.n_active, n_pairs, reference.vector.len(), communicator.size(), batch, induction.is_some()),
        format!("the integrals with two active indices (their active columns; whole, 2 m^2 per active pair on its rank), the reference's matrices, {batch} pairs of products a walk (6 n^2 each)"),
    );
    if roots > 0 {
        plan.phase(crate::phases::EXCITATIONS, "Subspace", Excitations::bytes(shape, roots, capacity(roots)), format!("{} vectors per basis, the roots' vectors and residuals", capacity(roots)));
    }
    if systems > 0 {
        plan.phase(crate::phases::POLARIZABILITY, "Subspace", LinearEquations::bytes(shape, 3, params.frequencies.len(), capacity(systems)), format!("{} vectors per basis, the solutions and residuals", capacity(systems)));
    }
    report::memory_plan(&plan, &budget);
    if !plan.fits(&budget) {
        return Err(report::memory_overrun(&plan, &budget));
    }

    let mut products = CasProducts::new(reference, engine, h1, eris, induction, batch, communicator)?;
    let setup = products.walks();
    report::kv("Reference integrals", format!("{} (the integrals with two active indices, F^I and F^A)", describe_walks(setup)));
    let mut gradients = vec![vec![0.0; len]; 3];
    for (plane, v) in dipole.planes.iter().zip(&mut gradients) {
        products.gradient(plane, v)?;
    }
    let mut output = ScfResponseOutput { excitations: Vec::new(), polarizabilities: Vec::new(), irreps: Vec::new(), transition_densities: Vec::new(), levels: Vec::new(), method, first_order_densities: Vec::new() };
    if params.first_order_densities {
        return Err("linear response: first-order densities are made for an SCF reference only".to_string());
    }
    if roots > 0 {
        let _span = instrumentation::span(crate::phases::EXCITATIONS);
        let solver = solve_excitations(&mut products, shape, roots, settings(roots), params.degeneracy)?;
        let roots = solver.roots();
        let n_orb = len - reference.vector.len();
        let mut leading = Vec::with_capacity(roots);
        let mut s_minus = vec![0.0; len];
        for r in 0..roots {
            let (x_plus, x_minus) = solver.vectors(r);
            let mut moments = [0.0; 3];
            for (moment, v) in moments.iter_mut().zip(&gradients) {
                *moment = vector_math::dot(v, x_plus);
            }
            products.sum_over_ranks(&mut moments);
            let omega = solver.omega(r);
            output.excitations.push(Excitation { omega, dipole: moments, oscillator_strength: properties::oscillator_strength(omega, &moments), residual: solver.residual(r) });
            let mut density = Matrix::<f64>::new(n, n);
            products.transition_density(x_plus, x_minus, &mut density)?;
            output.transition_densities.push(density);
            // The weights X+ * (S X-), summing to the normalization X+ . S X- = 1: the orbital share and the leading
            // rotations and configurations.
            products.metric(x_minus, &mut s_minus);
            for (w, x) in s_minus.iter_mut().zip(x_plus) {
                *w *= x;
            }
            let mut share = [s_minus[..n_orb].iter().sum::<f64>()];
            products.sum_over_ranks(&mut share);
            let (rotations, configurations) = products.leading(&s_minus, LEADING)?;
            let rotations: Vec<String> = rotations.iter().filter(|r| r.0.abs() >= LEADING_WEIGHT).map(|&(w, (p, q))| format!("{} -> {} ({w:.3})", q + 1, p + 1)).collect();
            let configurations: Vec<String> = configurations.iter().filter(|c| c.coefficient.abs() >= LEADING_WEIGHT).map(|c| format!("{} ({:.3})", c.label, c.coefficient)).collect();
            let listed = |items: &[String]| if items.is_empty() { String::new() } else { format!(": {}", items.join(", ")) };
            leading.push(format!("orbitals {:.3}{}; configurations {:.3}{}", share[0], listed(&rotations), 1.0 - share[0], listed(&configurations)));
        }
        let levels = excitation_levels(&output.excitations, params.degeneracy);
        // The configuration parts gathered (collective), the labels made on rank 0, which holds the orbital parts and
        // prints.
        let gathered = match &symmetry {
            Some(_) => {
                let parts: Vec<&[f64]> = (0..roots).map(|r| &solver.vectors(r).0[n_orb..]).collect();
                Some(products.gather_configurations(&parts)?)
            }
            None => None,
        };
        let labels = match (&symmetry, gathered, communicator.rank()) {
            (Some(symmetry), Some(gathered), 0) => {
                let (n_frozen, n_active) = (reference.n_frozen, reference.n_active);
                let blocks = [
                    Block { orbitals: reference.orbitals, upper: n_doubly..m, lower: n_frozen..n_doubly, offset: 0 },
                    Block { orbitals: reference.orbitals, upper: n_doubly + n_active..m, lower: n_doubly..n_doubly + n_active, offset: reference.n_inactive * (m - n_doubly) },
                ];
                let vectors: Vec<&[f64]> = (0..roots).map(|r| &solver.vectors(r).0[..n_orb]).collect();
                let active = Matrix::new_from_vec(n, n_active, reference.orbitals.view_columns(n_doubly..n_doubly + n_active).get_data().to_vec().into_boxed_slice());
                let configurations = symmetry.configurations(&active, &gathered);
                symmetry.label(&blocks, &levels, &vectors, configurations.as_ref())
            }
            _ => Vec::new(),
        };
        print_excitations(&output.excitations, &leading, "Weights X+ S X- (orbitals q -> p; configurations)", &levels, &labels, params.degeneracy);
        output.irreps = labels;
        output.levels = levels.iter().skip(1).map(|l| l.states.start - 1..l.states.end - 1).collect();
    }
    if systems > 0 {
        let _span = instrumentation::span(crate::phases::POLARIZABILITY);
        output.polarizabilities = solve_polarizabilities(&mut products, shape, &params.frequencies, &gradients, 1.0, settings(systems))?.0;
    }
    crate::citations::cas_response();
    if induction.is_some() {
        crate::citations::polarizable_embedding();
    }
    Ok(output)
}

/// The lowest `roots` excitations of `products` (vectors of `shape`), more where they would cut a degenerate level
/// (roots within `degeneracy` Eh: `Excitations::complete_levels`), converged or an error.
fn solve_excitations<P: PairedProducts>(products: &mut P, shape: Shape, roots: usize, settings: Settings, degeneracy: f64) -> Result<Excitations, String> {
    let mut solver = Excitations::new(shape, roots, settings)?;
    solver.complete_levels(degeneracy);
    report::say!("\n  Excitations: {roots} roots, a subspace of {} vectors per basis", settings.capacity);
    let before = products.walks();
    let outcome = solver.solve(products, print_iteration(true))?;
    if !outcome.converged {
        let largest = (0..roots).map(|r| solver.residual(r)).fold(0.0, f64::max);
        return Err(format!("linear response: the excitations did not converge in {} iterations (largest residual {largest:.2e})", outcome.iterations));
    }
    print_outcome("Excitations", &outcome, products.walks().since(before));
    if solver.roots() > roots {
        report::kv("Roots", format!("{} solved for, {roots} asked: the next within {} Eh of the last, a level kept whole", solver.roots(), report::short_e(degeneracy)));
    }
    Ok(solver)
}

/// The dipole polarizability `alpha_xy(omega) = 2 c^2 V_x . U+_y` at each frequency, from the dipole's property
/// gradients (x, y, z) and the moment factor's square `c2`, converged or an error; printed.
fn solve_polarizabilities<P: PairedProducts>(products: &mut P, shape: Shape, frequencies: &[f64], gradients: &[Vec<f64>], c2: f64, settings: Settings) -> Result<(Vec<(f64, [[f64; 3]; 3])>, LinearEquations), String> {
    let zero = vec![0.0; shape.len];
    let rhs: Vec<(&[f64], &[f64])> = gradients.iter().map(|v| (&v[..], &zero[..])).collect();
    let mut solver = LinearEquations::new(shape, 3, frequencies.len(), settings)?;
    report::say!("\n  Polarizability: {} frequencies, a subspace of {} vectors per basis", frequencies.len(), settings.capacity);
    let before = products.walks();
    let outcome = solver.solve(products, &rhs, frequencies, print_iteration(false))?;
    if !outcome.converged {
        return Err(format!("linear response: the polarizability did not converge in {} iterations", outcome.iterations));
    }
    print_outcome("Polarizability", &outcome, products.walks().since(before));
    let mut out = Vec::with_capacity(frequencies.len());
    let mut residuals = Vec::with_capacity(frequencies.len());
    for (f, &omega) in frequencies.iter().enumerate() {
        residuals.push((0..gradients.len()).map(|j| solver.residual(j, f)).fold(0.0, f64::max));
        let mut alpha = [[0.0; 3]; 3];
        for (x, row) in alpha.iter_mut().enumerate() {
            for (y, value) in row.iter_mut().enumerate() {
                let mut dot = [vector_math::dot(&gradients[x], solver.solution(y, f).0)];
                products.sum_over_ranks(&mut dot);
                *value = 2.0 * c2 * dot[0];
            }
        }
        out.push((omega, alpha));
    }
    print_polarizabilities(&out, &residuals);
    Ok((out, solver))
}

/// A report of each iteration: the products so far, the largest residual, the systems still open, and for the
/// excitations the lowest omega.
fn print_iteration(excitations: bool) -> impl FnMut(&Iteration<'_>) {
    let mut first = true;
    move |iteration: &Iteration<'_>| {
        let largest = iteration.residuals.iter().copied().fold(0.0, f64::max);
        if excitations {
            if first {
                report::say!("  {:>5}  {:>8}  {:>16}  {:>6}  {:>16}", "Iter", "Products", "Largest residual", "Open", "Lowest omega");
            }
            let lowest = iteration.values.iter().copied().fold(f64::INFINITY, f64::min);
            report::say!("  {:>5}  {:>8}  {:>16.3e}  {:>6}  {:>16.10}", iteration.iteration, iteration.products, largest, iteration.open, lowest);
        } else {
            if first {
                report::say!("  {:>5}  {:>8}  {:>16}  {:>6}", "Iter", "Products", "Largest residual", "Open");
            }
            report::say!("  {:>5}  {:>8}  {:>16.3e}  {:>6}", iteration.iteration, iteration.products, largest, iteration.open);
        }
        first = false;
    }
}

/// A root's largest contributions `X+_k X-_k` (= Z^2 - Y^2 of the rotation), as "i -> a (weight)" with 1-based orbital
/// numbers, the spin as a/b for an unrestricted reference. One-shot.
fn leading_contributions(sizes: &[(usize, usize)], x_plus: &[f64], x_minus: &[f64]) -> String {
    let mut weights: Vec<(f64, usize)> = x_plus.iter().zip(x_minus).map(|(p, m)| p * m).zip(0..).collect();
    weights.sort_unstable_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    weights
        .iter()
        .take(LEADING)
        .filter(|&&(weight, _)| weight.abs() >= LEADING_WEIGHT)
        .map(|&(weight, k)| {
            let (mut offset, mut spin) = (0, 0);
            while k >= offset + (sizes[spin].0 - sizes[spin].1) * sizes[spin].1 {
                offset += (sizes[spin].0 - sizes[spin].1) * sizes[spin].1;
                spin += 1;
            }
            let (m, occupied) = sizes[spin];
            let n_vir = m - occupied;
            let (a, i) = ((k - offset) % n_vir, (k - offset) / n_vir);
            let label = if sizes.len() == 2 { ["a", "b"][spin] } else { "" };
            format!("{}{label} -> {}{label} ({weight:.3})", i + 1, occupied + a + 1)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The solvers' settings, the screening of the ERI walks (`eris`), what the preconditioner's diagonal `e` is
/// (`diagonal`) and how the products' densities go into walks (`walks`).
fn print_settings(params: &ResponseParameters, eris: &EriBackend<'_>, diagonal: &str, walks: &str) {
    report::kv("Convergence", format!("residual norm below {} per root or frequency component, at most {} iterations", report::short_e(params.convergence()), params.max_iterations));
    report::kv("Start", "unit vectors on the lowest ratios e/s of E's and S's diagonals, degenerate sets whole");
    report::kv("Preconditioner", format!("the inverse of [e, -omega s; -omega s, e]; e {diagonal}"));
    let range = if eris.is_range_separated() { ", full and long range" } else { "" };
    let screening = match (eris, eris.pairwise_threshold()) {
        (EriBackend::Stored(_), _) => "stored".to_string(),
        (EriBackend::Direct(_), Some(level)) => format!("direct, Schwarz {}", report::short_e(level)),
        (EriBackend::Direct(_), None) => "direct, unscreened".to_string(),
    };
    report::kv("ERI walks", format!("{screening}{range}; {walks}"));
}

/// "k walks of d densities".
fn describe_walks(walks: Walks) -> String {
    format!("{} walk{} of {} densit{}", walks.walks, if walks.walks == 1 { "" } else { "s" }, walks.densities, if walks.densities == 1 { "y" } else { "ies" })
}

/// A converged solve's iterations, products, ERI walks, start and collapses.
fn print_outcome(what: &str, outcome: &Outcome, walks: Walks) {
    report::kv(&format!("{what} converged"), format!("{} iterations, {} pairs of products, {}", outcome.iterations, outcome.products, describe_walks(walks)));
    let collapses = match outcome.collapses {
        0 => "no collapse".to_string(),
        1 => "1 collapse".to_string(),
        k => format!("{k} collapses"),
    };
    report::kv("Subspace", format!("started from {} vectors per basis, {collapses}", outcome.start));
}

/// The point group of a symmetric reference and the AO overlap: the response's levels are labelled by the irreps of
/// their transitions (`symmetry.rs`).
pub struct Symmetry<'g> {
    /// The reference's point group.
    pub group: orbitals::PointGroup<'g>,
    /// The AO overlap.
    pub overlap: &'g Matrix<f64>,
}

impl Symmetry<'_> {
    /// Each excited level's label (`levels` as `excitation_levels` makes them, the reference's first; `vectors` the
    /// roots' orbital parts laid out as `blocks`), or a warning and none.
    fn label(&self, blocks: &[Block<'_>], levels: &[Level], vectors: &[&[f64]], configurations: Option<&Configurations>) -> Vec<Option<String>> {
        let ranges: Vec<std::ops::Range<usize>> = levels.iter().skip(1).map(|l| l.states.start - 1..l.states.end - 1).collect();
        match transition_irreps(&self.group, self.overlap, blocks, &ranges, vectors, configurations) {
            Ok(labels) => labels,
            Err(e) => {
                report::warn(format!("linear response: no irrep labels: {e}"));
                Vec::new()
            }
        }
    }
}

impl Symmetry<'_> {
    /// The configuration parts' share of the representation (`Configurations`) from `gathered` (root 0 the reference,
    /// root k + 1 root k's configuration part) over the active orbitals `active` (AO x active); none, said so, when the
    /// operations cannot be had or the reference is not one component of a one-dimensional irrep.
    fn configurations(&self, active: &Matrix<f64>, gathered: &mcscf::CiVectorsOnFile) -> Option<Configurations> {
        let all = match mcscf::components::operation_matrices(&self.group, self.overlap, active, gathered) {
            Ok(all) => all,
            Err(e) => {
                report::warn(format!("linear response: irrep labels from the orbital rotations alone: {e}"));
                return None;
            }
        };
        let k = gathered.roots - 1;
        // The inner products of the gathered vectors (CSFs and determinants alike: the expansion keeps them).
        let mut gram = Matrix::<f64>::new(k, k);
        for (j, column) in gram.iter_mut().enumerate() {
            for (i, value) in column.iter_mut().enumerate() {
                *value = vector_math::dot(gathered.root(i + 1), gathered.root(j + 1));
            }
        }
        let norm = vector_math::dot(gathered.root(0), gathered.root(0));
        let mut operations = Vec::with_capacity(all.len());
        for m in &all {
            // The reference's character: +-1 for a one-dimensional irrep.
            let chi = m[(0, 0)] / norm;
            if (chi.abs() - 1.0).abs() > 1e-6 {
                report::warn(format!("linear response: irrep labels from the orbital rotations alone: the reference is not of a one-dimensional irrep (<0|R|0> = {chi:.3})"));
                return None;
            }
            let mut block = Matrix::<f64>::new(k, k);
            for (j, column) in block.iter_mut().enumerate() {
                for (i, value) in column.iter_mut().enumerate() {
                    *value = chi * m[(i + 1, j + 1)];
                }
            }
            operations.push(block);
        }
        Some(Configurations { gram, operations })
    }
}

/// The reference at 0 and the excitation energies, grouped into levels (roots within `degeneracy` Eh of a level's
/// lowest): the reference's level first.
fn excitation_levels(excitations: &[Excitation], degeneracy: f64) -> Vec<Level> {
    let energies: Vec<f64> = std::iter::once(0.0).chain(excitations.iter().map(|e| e.omega)).collect();
    group_levels(&energies, degeneracy)
}

/// The excitations by level (`levels` from `excitation_levels` with `degeneracy`): per level its roots, with a point
/// group the irrep of its transitions (`labels`, one per excited level, empty without), mean omega, the oscillator
/// strength summed over its roots (total and by polarization, invariant to how the roots mix within the level), the
/// largest residual, and `leading` of its first root under `heading`. The transition moments of each root are not
/// printed: within a degenerate level they depend on the mixture the solver found.
fn print_excitations(excitations: &[Excitation], leading: &[String], heading: &str, levels: &[Level], labels: &[Option<String>], degeneracy: f64) {
    let energies: Vec<f64> = std::iter::once(0.0).chain(excitations.iter().map(|e| e.omega)).collect();
    let squared = |_: usize, j: usize| -> [f64; 3] { excitations[j - 1].dipole.map(|mu| mu * mu) };
    let symmetry = !labels.is_empty();
    report::say!("\n  Levels: roots within {} Eh of a level's lowest; f summed over a level's roots", report::short_e(degeneracy));
    let sym_header = if symmetry { format!("  {:>8}", "Irrep") } else { String::new() };
    report::say!(
        "  {:>5}  {:>7}{sym_header}  {:>16}  {:>10}  {:>11}  {:>11}  {:>11}  {:>11}  {:>9}  {}",
        "Level", "Roots", "omega (Eh)", "(eV)", "f", "f_x", "f_y", "f_z", "Residual", heading
    );
    for (k, level) in levels.iter().enumerate().skip(1) {
        let transition = &level_transitions(&energies, &[levels[0].clone(), level.clone()], squared)[0];
        let Level { energy, states } = level;
        let roots = if states.len() == 1 { format!("{}", states.start) } else { format!("{}-{}", states.start, states.end - 1) };
        let residual = excitations[states.start - 1..states.end - 1].iter().map(|e| e.residual).fold(0.0, f64::max);
        let irrep = if symmetry { format!("  {:>8}", labels[k - 1].as_deref().unwrap_or("-")) } else { String::new() };
        report::say!(
            "  {:>5}  {:>7}{irrep}  {:>16.10}  {:>10.5}  {:>11.4e}  {:>11.4e}  {:>11.4e}  {:>11.4e}  {:>9.2e}  {}",
            k,
            roots,
            energy,
            energy * HARTREE_IN_EV,
            transition.f,
            transition.f_xyz[0],
            transition.f_xyz[1],
            transition.f_xyz[2],
            residual,
            leading[states.start - 1]
        );
    }
    report::say!("  f = 2/3 omega |<0|-r|n>|^2 (length form); the highest level is complete only if the next root lies above its window.");
    if symmetry {
        report::say!("  Irrep: of the transition (the excited state's times the reference's), from the roots' orbital rotations; - where they are negligible.");
    }
}

fn print_polarizabilities(polarizabilities: &[(f64, [[f64; 3]; 3])], residuals: &[f64]) {
    for ((omega, alpha), residual) in polarizabilities.iter().zip(residuals) {
        report::say!("\n  Dipole polarizability (a.u.) at omega = {omega:.6} Eh");
        report::say!("  {:>4}  {:>14}  {:>14}  {:>14}", "", "x", "y", "z");
        for (x, row) in ["x", "y", "z"].iter().zip(alpha) {
            report::say!("  {x:>4}  {:>14.6}  {:>14.6}  {:>14.6}", row[0], row[1], row[2]);
        }
        report::kv("Isotropic", format!("{:.6}", (alpha[0][0] + alpha[1][1] + alpha[2][2]) / 3.0));
        report::kv("Largest residual", format!("{residual:.2e} (of x, y, z)"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After a CASSCF the default convergence follows the gradient's floor; a given one stays as given.
    #[test]
    fn the_convergence_after_a_casscf_follows_its_gradient() {
        let default = ResponseParameters::default();
        assert_eq!(default.convergence(), DEFAULT_CONVERGENCE);
        assert_eq!(default.after_casscf(1e-8).convergence(), DEFAULT_CONVERGENCE);
        assert_eq!(default.after_casscf(4e-6).convergence(), FLOOR_MARGIN * 4e-6);
        let given = ResponseParameters { convergence: Some(1e-7), ..ResponseParameters::default() };
        assert_eq!(given.after_casscf(4e-6).convergence(), 1e-7);
    }

    /// The LoProp keys: the switch asks for the first-order densities and Bragg-Slater's radii by default; the
    /// others need it first; Shannon's ions are read per element; bad values are errors.
    #[test]
    fn the_loprop_keys_set_the_partition() {
        use properties::loprop_polarizability::{ChargeFlowSettings, IonSpec};
        use properties::radii::{RadiiKind, Spin};
        let mut p = ResponseParameters::default();
        assert!(p.set("charge-flow-radii", "shannon").unwrap_err().contains("loprop-polarizabilities before it"));
        p.set("loprop-polarizabilities", "true").unwrap();
        assert!(p.first_order_densities);
        assert_eq!(p.loprop, Some(ChargeFlowSettings::default()));
        assert_eq!(p.loprop.as_ref().unwrap().radii, RadiiKind::BraggSlater);
        p.set("charge-flow-radii", "Shannon").unwrap();
        p.set("charge-flow-exponent", "2").unwrap();
        p.set("shannon-ions", "Mg 2 6, O -2 6, Fe +2 6 high").unwrap();
        let settings = p.loprop.as_ref().unwrap();
        assert_eq!((settings.radii, settings.exponent), (RadiiKind::Shannon, 2.0));
        assert_eq!(settings.ions[2], IonSpec { z: 26, charge: 2, coordination: 6, spin: Some(Spin::High) });
        for (key, value) in [("charge-flow-radii", "covalent"), ("charge-flow-exponent", "-1"), ("shannon-ions", "Mg 2"), ("shannon-ions", "Xx 1 6"), ("loprop-polarizabilities", "maybe")] {
            assert!(p.set(key, value).is_err(), "{key} = {value}");
        }
        p.set("loprop-polarizabilities", "false").unwrap();
        assert!(p.loprop.is_none() && !p.first_order_densities);
    }
}
