// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// MCSCF orbital optimization, state-specific or state-averaged, for any active-space solver (`ActiveSpaceSolver`: the
// CI makes it CASSCF). One macro-iteration in orbitals C:
//
//   1. the active-space integrals in C (one walk: F^I, (pu|vw), the solver's Hamiltonian);
//   2. the active-space solve and its weighted average 1- and 2-RDMs;
//   3. F^A from a J/K build of D_A = C_A gamma C_A^T (after the solve, so the gradient is exact);
//   4. the generalized Fock matrix and the gradient on the allowed rotations (`OrbitalGradient`);
//   5. the step: quasi-Newton (`orbitals::QuasiNewton`, L-BFGS) with the perturbative super-CI (super_ci_pt.rs: the
//      first-order amplitudes of the singly excited configurations with Dyall's H0) as its initial inverse Hessian,
//      which alone makes the first step and the first after a reset; when the energy rose, a line search back along
//      the last step instead (the cubic through the two energies and slopes); capped at `max_rotation`;
//   6. C <- C exp(kappa(x)), Löwdin re-orthonormalization.
//
// With a density-dependent term (polarizable embedding, `Environment`) the functional is the states' averaged <H0> plus
// the term's E(D) of the averaged AO density D, and each macro-iteration is also its self-consistency step: the CI is
// solved in h1 + V of the last density; from its density D come V(D) and E(D), the energy of the current wave
// function `E_CI - tr(D V_last) + E(D)` (exact: E_CI holds <H0> + tr(D V_last)), and F^I with V(D) in place of V_last,
// so the gradient is the functional's (dE/dD = V). The orbitals and the CI are converged only once D changes by less
// than the environment's threshold, when the CI is solved in V of its own density.
//
// State-specific (`Environments`): the roots fall into environments, with a point group the degenerate levels (a
// level's components share the one its averaged density polarizes, which is totally symmetric), else one per root. With
// W_e the weight of environment e, `Dbar_e` its roots' weighted average AO density and `V_e = V(Dbar_e)`, the
// functional is `sum_k w_k <H0>_k + sum_e W_e E(Dbar_e)`, the orbitals shared. With `Vbar = sum_e W_e V_e`, F^I holds
// Vbar (the inactive density is every state's, and the `V_e - Vbar` average to zero); environment e's roots are those
// of its range, by energy order, of h1 + Vbar plus its active-space shift by `V_e - Vbar` (`ActiveSpaceSolver::
// solve_specific`); the generalized Fock matrix's active rows gain `sum_e C^T (V_e - Vbar) C_A gamma_e` with
// `gamma_e = sum_(k in e) w_k gamma_k`, the part of `sum_e V_e gamma_e` the averaged `F^I gamma` misses. Equal
// operators for every environment give the state-averaged MCSCF. Roots of one environment are orthogonal, of different
// ones not.
//
// Converged when the energy change, the largest gradient element and the solver are all converged. Frozen orbitals are
// never rotated, deleted ones are not among the orbitals at all; with supersymmetry labels, orbitals of different
// labels are never mixed (no rotation between them is a parameter, and the re-orthonormalization stays within a label).
// With a point group (implicit symmetry) the labels are the orbitals' irreps, assigned at the start, F^I and F^A are
// averaged over the group, the active density is checked, and the orbitals are projected back onto their irreps after
// every step (only rounding drift to remove). The model and the quasi-Newton history change the number of iterations,
// not the converged result: the gradient decides it.

use std::time::Instant;

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::Array4D;
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math;
use aedelsten::OrbitalLabel;
use ci::csf::CsfEngine;
use ci::determinant::DeterminantEngine;
use ci::{ActiveHamiltonian, CiBasis};
use integrals::transform::TwoElectronOperator;
use integrals::{EriBackend, IntegralInput};
use orbitals::{PointGroup, CONVERGED_ASYMMETRY_TOLERANCE, ITERATION_ASYMMETRY_TOLERANCE, ORBITAL_PROJECTION_TOLERANCE};
use runtime::budget::{Budget, Plan};
use runtime::communicator::Communicator;

use crate::active_integrals::ActiveIntegralBuilder;
use crate::active_space_solver::{Accuracy, ActiveSpaceSolver, CiSolver};
use crate::casci::{choose_spaces, CasciParameters, CasciRoot, Polarization, StartingOrbitals};
use crate::density_terms::DensityTerm;
use crate::orbital_gradient::OrbitalGradient;
use crate::spaces::OrbitalSpaces;
use crate::{Key, KeyKind};

/// How the orbitals are optimized, whatever the solver.
#[derive(Debug, Clone)]
pub struct OrbitalOptimization {
    /// The cap on the macro-iterations.
    pub max_iterations: usize,
    /// Converged when the (averaged) energy changes by less than this between macro-iterations ...
    pub energy_threshold: f64,
    /// ... the largest orbital-gradient element is below this, and the solver converged.
    pub gradient_threshold: f64,
    /// The largest element of a step (radians); larger steps are scaled down.
    pub max_rotation: f64,
    /// The CI loose in the macro-iterations after the first (`early_ci`): its residual threshold sqrt(1e-3 |dE|) from
    /// the last energy change dE, between the solver's own and `LOOSEST_CI`, and at most 12 n Davidson iterations in
    /// macro-iteration n; converged only after a solve to the solver's own settings.
    pub loose_ci: bool,
    /// With a point group, each degenerate level's final roots rotated onto pure, aligned components
    /// (`components::align`); the CASCI key `pure-components`.
    pub pure_components: bool,
    /// Macro-iterations between checkpoints (`OrbitalCheckpoint`; 0: none).
    pub checkpoint: usize,
}

/// What a macro-iteration hands its checkpoint: the orbitals the CI was just solved in (frozen | inactive | active |
/// secondary, before the step), their type indices (F, I, 2, S) and labels, the active orbitals' occupations (the
/// averaged 1-RDM's diagonal), and the energy. Enough to start a CASSCF from (`start`); the CI is solved anew there.
pub struct OrbitalCheckpoint<'a> {
    /// The macro-iteration.
    pub iteration: usize,
    /// Its energy.
    pub energy: f64,
    /// The orbitals, n x n_mo.
    pub orbitals: &'a Matrix<f64>,
    /// Their type indices.
    pub type_indices: &'a [char],
    /// Their supersymmetry labels, if any.
    pub labels: Option<&'a [i32]>,
    /// The active orbitals' occupations.
    pub active_occupations: &'a [f64],
}

/// The loosest residual threshold of an early CI solve (`OrbitalOptimization::loose_ci`).
const LOOSEST_CI: f64 = 1e-3;

impl OrbitalOptimization {
    /// The CI's accuracy in macro-iteration `iteration` after the energy change `change` of the last one (`None` in the
    /// first): `None`, the solver's own, in the first, when `tight` is asked for, or without `loose_ci`.
    pub(crate) fn ci_accuracy(&self, iteration: usize, change: Option<f64>, tight: bool) -> Option<Accuracy> {
        if !self.loose_ci || iteration == 1 || tight {
            return None;
        }
        let residual_threshold = change.map_or(LOOSEST_CI, |d| (1e-3 * d.abs()).sqrt().min(LOOSEST_CI));
        Some(Accuracy { residual_threshold, max_iterations: 12 * iteration })
    }
}

impl Default for OrbitalOptimization {
    fn default() -> Self {
        OrbitalOptimization { max_iterations: 100, energy_threshold: 1e-9, gradient_threshold: 1e-5, max_rotation: 0.5, loose_ci: true, pure_components: true, checkpoint: 1 }
    }
}

/// An MCSCF with the CI as its solver (CASSCF): the CASCI's parameters (orbitals, spaces, roots, weights, CI) and the
/// orbital optimization's.
#[derive(Debug, Clone, Default)]
pub struct McscfParameters {
    /// The CASCI's parameters.
    pub ci: CasciParameters,
    /// The orbital optimization's.
    pub optimization: OrbitalOptimization,
    /// `labels file`: keep the supersymmetry labels of the orbital file when the run has no point group (they restrict
    /// the rotations to those of the group the file was made in). By default (`none`) a run without a group drops
    /// them; a run with one relabels by its own irreps either way.
    pub file_labels: bool,
}

fn parse<T: std::str::FromStr>(key: &str, value: &str, what: &str) -> Result<T, String> {
    value.trim().parse::<T>().map_err(|_| format!("{key}: '{value}' is not {what}"))
}

/// With polarizable sites, the CASSCF's density criterion is this many times its gradient threshold unless given: near
/// convergence the AO density changes by about ten times the largest gradient element per macro-iteration, so the
/// criterion holds the environment to what the orbitals are converged to, not tighter.
const DENSITY_PER_GRADIENT: f64 = 10.0;

impl McscfParameters {
    /// With polarizable sites, the AO density change (Frobenius) between macro-iterations at or below which the
    /// environment counts as self-consistent: `polarization-density-change`, else `DENSITY_PER_GRADIENT` times the
    /// gradient threshold.
    pub fn polarization_threshold(&self) -> f64 {
        self.ci.polarization_threshold.unwrap_or(DENSITY_PER_GRADIENT * self.optimization.gradient_threshold)
    }

    /// The orbital optimization's own keys; every CASCI key (`CasciParameters::KEYS`) is one too.
    pub const KEYS: &'static [Key] = &[
        Key { name: "max-iterations", kind: KeyKind::Integer, default: "100", help: "macro-iterations of the orbital optimization" },
        Key { name: "energy-change", kind: KeyKind::Number, default: "1e-9", help: "energy change at convergence" },
        Key { name: "max-orbital-gradient", kind: KeyKind::Number, default: "1e-5", help: "largest orbital-gradient element at convergence" },
        Key { name: "max-rotation", kind: KeyKind::Number, default: "0.5", help: "largest element of an orbital step (radians)" },
        Key { name: "ci-early", kind: KeyKind::Text, default: "loose", help: "the CI after the first macro-iteration: tight (always to ci-residual) or loose (sqrt(1e-3 |dE|), at most 12 n Davidson iterations; tight before convergence)" },
        Key { name: "labels", kind: KeyKind::Text, default: "none", help: "without --symmetry: none, or file (keep the orbital file's symmetry labels)" },
        Key { name: "checkpoint", kind: KeyKind::Integer, default: "1", help: "macro-iterations between writes of the restart file next to the input (the orbitals, to start from; 0: none)" },
    ];

    /// Sets one key: the optimization's own, else the CASCI's. Unknown keys and bad values are errors.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let positive = |x: f64| if x > 0.0 { Ok(x) } else { Err(format!("{key}: must be > 0")) };
        let o = &mut self.optimization;
        match key {
            "max-iterations" => o.max_iterations = parse(key, value, "a positive integer")?,
            "energy-change" => o.energy_threshold = positive(parse(key, value, "a number")?)?,
            "max-orbital-gradient" => o.gradient_threshold = positive(parse(key, value, "a number")?)?,
            "max-rotation" => o.max_rotation = positive(parse(key, value, "a number")?)?,
            "checkpoint" => o.checkpoint = parse(key, value, "a count of macro-iterations (0: no restart file)")?,
            "ci-early" => {
                o.loose_ci = match value.trim().to_lowercase().as_str() {
                    "tight" => false,
                    "loose" => true,
                    other => return Err(format!("ci-early: '{other}' is not tight or loose")),
                }
            }
            "labels" => {
                self.file_labels = match value.trim().to_lowercase().as_str() {
                    "none" => false,
                    "file" => true,
                    other => return Err(format!("labels: '{other}' is not none or file")),
                }
            }
            _ if CasciParameters::KEYS.iter().any(|k| k.name == key) => self.ci.set(key, value)?,
            _ => {
                let known: Vec<&str> = McscfParameters::KEYS.iter().chain(CasciParameters::KEYS).map(|k| k.name).collect();
                return Err(format!("casscf has no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

/// What an MCSCF found.
#[derive(Debug, Clone)]
pub struct McscfResult {
    /// The weighted average energy (the one optimized; the state's own for one state).
    pub energy: f64,
    /// The states in the final orbitals.
    pub states: Vec<CasciRoot>,
    /// Whether it converged.
    pub converged: bool,
    /// Macro-iterations taken.
    pub iterations: usize,
    /// The largest orbital-gradient element at the end.
    pub gradient: f64,
    /// The optimized orbitals, sorted frozen | inactive | active | secondary (deleted ones left out), n x n_mo.
    pub orbitals: Matrix<f64>,
    /// Their supersymmetry labels, in the same order, if the start had them or the point group gave them.
    pub symmetry_labels: Option<Vec<i32>>,
    /// With a point group: what symmetry did (the orbitals' irreps, when the group assigned the labels).
    pub point_group: Option<McscfSymmetry>,
    /// The final orbitals' energies (frozen, inactive and secondary: canonical, the eigenvalues of F^I + F^A in their
    /// space; active: its diagonal in the natural orbitals), occupations (2, the averaged natural occupations, 0) and
    /// type indices (F, I, 2, S), in the order of `orbitals`.
    pub orbital_energies: Vec<f64>,
    /// The final orbitals' occupations.
    pub occupations: Vec<f64>,
    /// The final orbitals' type indices.
    pub type_indices: Vec<char>,
    /// The normalized state-averaging weights.
    pub weights: Vec<f64>,
    /// Every state in the final orbitals: its densities and leading CSFs or determinants.
    pub analyses: Vec<crate::StateAnalysis>,
    /// The CI vectors in the final orbitals, for the orbital file (`None` for a solver without them).
    pub ci: Option<crate::CiVectorsOnFile>,
    /// An upper bound on the energy of the first root above `states` in the final orbitals (Davidson's lowest extra
    /// root, not converged), `None` without extra roots: whether the highest level of `states` is complete.
    pub next_root_energy: Option<f64>,
    /// With a density-dependent term: its operator and energy E(D) of the final averaged density, held fixed for the
    /// stages after that keep it (E(D) is included in `energy` and in each state's, as `CasciRoot::term_energy`); the
    /// operator averaged over the point group as F^I and F^A are (the term does it for a totally symmetric density,
    /// which a CASSCF with a group has). `None` without one.
    pub environment: Option<integrals::FrozenEnvironment>,
    /// State-specific polarization: the roots of each environment (with a point group the degenerate levels, else one
    /// root each); roots of different environments are eigenstates of different Hamiltonians. `None` otherwise.
    pub environments: Option<Vec<std::ops::Range<usize>>>,
}

/// A density-dependent term of the MCSCF's functional (polarizable embedding), state-averaged: its operator from the
/// states' averaged AO density, self-consistent when that density changes by less than `threshold` (Frobenius) between
/// macro-iterations.
pub struct Environment<'t> {
    /// The term.
    pub term: &'t mut dyn DensityTerm,
    /// The self-consistency threshold on the density change.
    pub threshold: f64,
    /// Each state in its own environment (`PerState`) rather than all in the averaged density's.
    pub specific: bool,
}

/// The state-specific environments of a CASSCF (this module's comment): per environment its operator `V_e` (the one
/// its CI is solved in, then the next), its averaged AO density and the previous one, its active-space shift by
/// `V_e - Vbar` and `E(Dbar_e)`; per root `tr(D_k V_e)`; the gradient's extra active rows and the scratch. Allocated
/// once, after the first solve decides the environments: 4 n^2 + n_act^2 per environment, 2 n^2 + n n_act + 2 n_mo
/// n_act + n_act^2 besides.
struct Environments {
    ranges: Vec<std::ops::Range<usize>>,
    /// The roots' normalized weights, and each environment's sum of them.
    weights: Vec<f64>,
    totals: Vec<f64>,
    operators: Array3D<f64>,
    next: Array3D<f64>,
    densities: Array3D<f64>,
    previous: Array3D<f64>,
    h_shifts: Array3D<f64>,
    core_shifts: Vec<f64>,
    /// Per root, `tr(D_k V_e)` of the operator its CI was solved in.
    held: Vec<f64>,
    term_energies: Vec<f64>,
    started: bool,
    gamma: Matrix<f64>,
    delta: Matrix<f64>,
    d: Matrix<f64>,
    h_shift: Matrix<f64>,
    half: Matrix<f64>,
    w_mo: Matrix<f64>,
    /// `sum_e C^T (V_e - Vbar) C_A gamma_e`, n_mo x n_act: `OrbitalGradient::add_active_rows`.
    extra: Matrix<f64>,
}

impl Environments {
    fn new(ranges: &[std::ops::Range<usize>], weights: &[f64], n: usize, n_mo: usize, n_a: usize) -> Environments {
        let count = ranges.len();
        let cube = || Array3D::<f64>::new(n, n, count);
        Environments {
            ranges: ranges.to_vec(),
            weights: weights.to_vec(),
            totals: ranges.iter().map(|r| weights[r.clone()].iter().sum()).collect(),
            operators: cube(),
            next: cube(),
            densities: cube(),
            previous: cube(),
            h_shifts: Array3D::new(n_a, n_a, count),
            core_shifts: vec![0.0; count],
            held: vec![0.0; weights.len()],
            term_energies: vec![0.0; count],
            started: false,
            gamma: Matrix::new(n_a, n_a),
            delta: Matrix::new(n, n),
            d: Matrix::new(n, n),
            h_shift: Matrix::new(n_a, n_a),
            half: Matrix::new(n, n_a),
            w_mo: Matrix::new(n_mo, n_a),
            extra: Matrix::new(n_mo, n_a),
        }
    }

    /// `delta = V_e - vbar` for the operator slab `v_e`.
    fn difference(delta: &mut Matrix<f64>, v_e: &[f64], vbar: &Matrix<f64>) {
        delta.get_data_mut().copy_from_slice(v_e);
        delta.add_scaled_in_place(vbar, -1.0);
    }

    /// `gamma = scale sum_(k in range) w_k gamma_k`.
    fn weighted(gamma: &mut Matrix<f64>, gammas: &[Matrix<f64>], weights: &[f64], range: &std::ops::Range<usize>, scale: f64) {
        gamma.get_data_mut().fill(0.0);
        for k in range.clone() {
            gamma.add_scaled_in_place(&gammas[k], scale * weights[k]);
        }
    }

    /// Each environment's shift of the builder's Hamiltonian (which holds `vbar`) by `V_e - vbar`, in orbitals `c`.
    fn shifts(&mut self, builder: &ActiveIntegralBuilder, c: &Matrix<f64>, vbar: &Matrix<f64>) {
        let per_environment = self.operators.iter().zip(self.h_shifts.iter_mut()).zip(self.core_shifts.iter_mut());
        for ((v_e, mut h_e), core) in per_environment {
            Self::difference(&mut self.delta, v_e.get_data(), vbar);
            *core = builder.one_electron_shift(c, &self.delta, &mut self.half, &mut self.h_shift);
            h_e.get_data_mut().copy_from_slice(self.h_shift.get_data());
        }
    }

    /// From the roots' 1-RDMs `gammas` (in the builder's orbitals `c`): each root's `tr(D_k V_e)` of the operator its
    /// CI was solved in, each environment's averaged density and the term of it, the next operators (swapped in), their
    /// average into `vbar`. Returns `sum_e W_e E(Dbar_e) - sum_k w_k tr(D_k V_e)`, what the CI energies' average lacks
    /// of the functional, and the largest change of an environment's density since the last call (infinite on the
    /// first).
    fn evaluate(&mut self, builder: &ActiveIntegralBuilder, c: &Matrix<f64>, gammas: &[Matrix<f64>], term: &mut dyn DensityTerm, vbar: &mut Matrix<f64>) -> Result<(f64, f64), String> {
        let per_environment = self.densities.iter_mut().zip(self.operators.iter()).zip(self.ranges.iter().zip(&self.totals));
        for ((mut d_e, v_e), (range, &total)) in per_environment {
            for k in range.clone() {
                builder.total_density(c, &gammas[k], &mut self.half, &mut self.d);
                self.held[k] = vector_math::dot(self.d.get_data(), v_e.get_data());
            }
            Self::weighted(&mut self.gamma, gammas, &self.weights, range, 1.0 / total);
            builder.total_density(c, &self.gamma, &mut self.half, &mut self.d);
            d_e.get_data_mut().copy_from_slice(self.d.get_data());
        }
        term.evaluate_states(&self.densities, &mut self.next, &mut self.term_energies)?;
        std::mem::swap(&mut self.operators, &mut self.next);
        vbar.get_data_mut().fill(0.0);
        for (v_e, &total) in self.operators.iter().zip(&self.totals) {
            vector_math::add_scaled_in_place(vbar.get_data_mut(), v_e.get_data(), total);
        }
        let correction = self.term_energy() - vector_math::dot(&self.held, &self.weights);
        let change = if self.started {
            vector_math::subtract_in_place(self.previous.get_data_mut(), self.densities.get_data());
            self.previous.iter().map(|slab| vector_math::norm(slab.get_data())).fold(0.0, f64::max)
        } else {
            f64::INFINITY
        };
        self.previous.get_data_mut().copy_from_slice(self.densities.get_data());
        self.started = true;
        Ok((correction, change))
    }

    /// `sum_e W_e E(Dbar_e)`.
    fn term_energy(&self) -> f64 {
        vector_math::dot(&self.term_energies, &self.totals)
    }

    /// Per root, what its CI energy lacks of its energy, `E(Dbar_e) - tr(D_k V_e)`, and `E(Dbar_e)`.
    fn root_shifts(&self) -> Vec<(f64, f64)> {
        let mut out = vec![(0.0, 0.0); self.held.len()];
        for (range, &e) in self.ranges.iter().zip(&self.term_energies) {
            for k in range.clone() {
                out[k] = (e - self.held[k], e);
            }
        }
        out
    }

    /// `extra = sum_e C^T (V_e - vbar) C_A gamma_e` for the current operators (the gradient's), orbitals `c`, the
    /// active ones `active`.
    fn gradient_rows(&mut self, c: &Matrix<f64>, active: std::ops::Range<usize>, gammas: &[Matrix<f64>], vbar: &Matrix<f64>) -> &Matrix<f64> {
        self.extra.get_data_mut().fill(0.0);
        let c_active = c.view_columns(active);
        for (v_e, range) in self.operators.iter().zip(&self.ranges) {
            Self::difference(&mut self.delta, v_e.get_data(), vbar);
            Self::weighted(&mut self.gamma, gammas, &self.weights, range, 1.0);
            self.delta.matmul_prealloc(&c_active, &mut self.half);
            c.view_transposed().matmul_prealloc(&self.half, &mut self.w_mo);
            self.w_mo.matmul_scaled_prealloc(&self.gamma, &mut self.extra, 1.0, 1.0);
        }
        &self.extra
    }
}

/// How many of a state's largest coefficients the analysis keeps (the report prints those above
/// `CONTRIBUTION_PRINT_THRESHOLD`).
const LEADING_COUNT: usize = 40;

/// What the point group did over an MCSCF.
#[derive(Debug, Clone)]
pub struct McscfSymmetry {
    /// The irrep (and component) of every optimized orbital, in their order.
    pub orbital_labels: Vec<OrbitalLabel>,
    /// The largest element change averaging made to F^I or F^A, over every macro-iteration.
    pub largest_fock_change: f64,
    /// The last active density's non-totally-symmetric part, relative to its largest element.
    pub active_density_asymmetry: f64,
    /// Each state's irrep (`PointGroup::state_irreps` over the CI roots, "?" for a level the roots cut); empty when the
    /// CI vectors were not kept or the operations could not be had (warned of).
    pub state_irreps: Vec<String>,
}

/// CASSCF: the MCSCF with the CI as its solver, from `start`'s orbitals for `n_electrons` electrons, with the
/// context's point group if it has one (`symmetry`; implicit symmetry), and with a density-dependent `term`
/// (polarizable embedding) in its functional (`params.polarization_threshold()`): state-averaged, or state-specific
/// (`Environments`: with the point group one environment per degenerate level, else one per root). Collective under MPI
/// (every rank calls it with the same input).
#[allow(clippy::too_many_arguments)]
pub fn run_mcscf(
    params: &McscfParameters,
    start: &StartingOrbitals<'_>,
    n_electrons: usize,
    integrals: &IntegralInput,
    backend: &mut EriBackend<'_>,
    comm: &Communicator,
    term: Option<&mut dyn DensityTerm>,
    symmetry: Option<PointGroup<'_>>,
    budget: &Budget,
    checkpoint: Option<&mut dyn FnMut(&OrbitalCheckpoint<'_>)>,
) -> Result<McscfResult, String> {
    let specific = term.is_some() && params.ci.polarization == Polarization::StateSpecific;
    let (spaces, space) = choose_spaces(&params.ci, start, n_electrons, "CASSCF")?;
    if let Some(term) = &term {
        let how = match (specific, symmetry.is_some()) {
            (true, true) => "state-specific by degenerate level (each level in the environment its components' averaged density polarizes, the orbitals shared)",
            (true, false) => "state-specific (each root in the environment its own density polarizes, the orbitals shared)",
            (false, _) => "state-averaged (the states' weighted average density)",
        };
        report::kv("Environment", format!("{}, {how}, self-consistent in the macro-iterations once the density changes by less than {:.1e}", term.name(), params.polarization_threshold()));
        report::kv("Induced dipoles", integrals::dipole_threshold_rule(integrals::DIPOLES_PER_ERROR));
    }
    let polarized = term.is_some();
    let environment = term.map(|term| Environment { term, threshold: params.polarization_threshold(), specific });
    let mut orbitals = spaces.sorted(start.orbitals);
    // The labels, before anything is built in the orbitals. With a point group its irreps decide, whatever labels the
    // start brings: symmetry is implicit, so orbitals made in another subgroup of the molecule (C2v, then D2h, or the
    // reverse) are just orbitals, labelled by this run's group, and refused only if they are not adapted to it.
    // Without one, the start's labels (supersymmetry, any integers) are kept as given.
    let (labels, orbital_labels): (Option<Vec<i32>>, Option<Vec<OrbitalLabel>>) = match (symmetry, start.symmetry_labels) {
        (Some(group), given) => {
            if given.is_some() {
                report::kv("Orbital labels", format!("the start's replaced by the irreps of {}", group.name()));
            }
            let sizes = [("frozen", spaces.frozen.len()), ("inactive", spaces.inactive.len()), ("active", spaces.active.len()), ("secondary", spaces.secondary.len())];
            let order = spaces.order();
            let (occupations, energies): (Vec<f64>, Vec<f64>) = order.iter().map(|&j| (start.occupations[j], start.energies[j])).unzip();
            let assigned = assign_labels(group, &sizes, spaces.frozen.len(), &mut orbitals, &integrals.overlap, &occupations, &energies)?;
            (Some(assigned.iter().map(|&label| PointGroup::label_id(label)).collect()), Some(assigned))
        }
        (None, Some(given)) => (Some(spaces.order().iter().map(|&j| given[j]).collect()), None),
        (None, None) => (None, None),
    };
    let (n, n_mo, n_a) = (orbitals.rows(), orbitals.cols(), spaces.active.len());
    let mut builder = ActiveIntegralBuilder::new(backend, n, n_mo, spaces.frozen.len() + spaces.inactive.len(), n_a, TwoElectronOperator::FullRange)?;
    let started = Instant::now();
    report::timed(crate::phases::ACTIVE_INTEGRALS, || builder.build(integrals, backend, &orbitals, None, symmetry).map(|_| ()))?;
    let labelling = Labelling { labels, symmetry, orbital_labels };
    let optimization = OrbitalOptimization { pure_components: params.ci.pure_components, ..params.optimization.clone() };
    let sizes = [spaces.frozen.len(), spaces.inactive.len(), n_a, spaces.secondary.len()];
    let result = match params.ci.basis {
        CiBasis::Csfs => {
            let mut solver = ci_solver(CsfEngine::with_vectors_per_pass(&space, comm, 1)?, &params.ci, n_a, &builder, budget, orbital_step_bytes(n, sizes), specific.then_some(symmetry.is_some()))?;
            seed(&mut solver, &builder, start.ci)?;
            optimize_orbitals(&mut solver, &optimization, &spaces, labelling, builder, orbitals, integrals, backend, environment, started, checkpoint)
        }
        CiBasis::Determinants => {
            let mut solver = ci_solver(DeterminantEngine::with_vectors_per_pass(&space, CiBasis::Determinants, comm, 1)?, &params.ci, n_a, &builder, budget, orbital_step_bytes(n, sizes), specific.then_some(symmetry.is_some()))?;
            seed(&mut solver, &builder, start.ci)?;
            optimize_orbitals(&mut solver, &optimization, &spaces, labelling, builder, orbitals, integrals, backend, environment, started, checkpoint)
        }
    }?;
    print_result(&result);
    crate::citations::casscf(matches!(backend, EriBackend::Direct(_)) && result.iterations > 1);
    if polarized {
        crate::citations::polarizable_casscf(specific);
    }
    Ok(result)
}

/// Coefficients from this size up are printed in a state's composition (as Molcas's default).
const CONTRIBUTION_PRINT_THRESHOLD: f64 = 0.05;
const HARTREE_IN_EV: f64 = 27.211386245988;

/// The report of a finished MCSCF: the result (the optimized energy, which for several states is their average, not
/// a state's), the states side by side, then each state on its own with its natural occupations and its composition in
/// the final orbitals.
fn print_result(result: &McscfResult) {
    let several = result.states.len() > 1;
    report::section("CASSCF result");
    let converged = if result.converged { format!("yes, after {} macro-iterations", result.iterations) } else { "NO".to_string() };
    report::kv("Converged", format!("{converged} (largest gradient element {})", report::short_e(result.gradient)));
    if several {
        let equal = result.weights.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-12);
        let weights = if equal { format!("equal weights, {} states", result.weights.len()) } else { "weights in the table below".to_string() };
        report::kv("State-averaged energy", format!("{:.10} Eh ({weights}; what was optimized, not a state's energy)", result.energy));
    } else {
        report::kv("Energy", format!("{:.10} Eh", result.energy));
    }
    if let Some(environment) = &result.environment {
        let what = if result.environments.is_some() {
            "the environments' energies E(Dbar_e) weighted, included above; each state's that of its own environment"
        } else {
            "the environment's energy of the averaged density, included above and in each state's"
        };
        report::kv("E_env", format!("{:.10} Eh ({what})", environment.energy));
    }
    if let Some(symmetry) = &result.point_group {
        report::kv("Fock symmetrization", format!("largest change {} (F^I and F^A, averaged)", report::short_e(symmetry.largest_fock_change)));
        report::kv("Active density asymmetry", format!("{} of the largest element", report::short_e(symmetry.active_density_asymmetry)));
    }
    let active: Vec<String> = result.type_indices.iter().zip(&result.occupations).filter(|(t, _)| **t == '2').map(|(_, o)| format!("{o:.4}")).collect();
    report::kv("Natural occupations", format!("{} (averaged density; the active orbitals below are these, in this order)", active.join(" ")));

    let irreps = result.point_group.as_ref().map_or(&[][..], |symmetry| &symmetry.state_irreps[..]);
    if several {
        report::section("CASSCF states");
        let irrep_header = if irreps.is_empty() { String::new() } else { format!("  {:>8}", "Irrep") };
        report::say!("  {:>5}{irrep_header}  {:>20}  {:>14}  {:>10}  {:>8}", "State", "Energy (Eh)", "E - E(1) (eV)", "<S^2>", "Weight");
        let lowest = result.states[0].energy;
        for (k, (state, weight)) in result.states.iter().zip(&result.weights).enumerate() {
            let irrep = irreps.get(k).map_or(String::new(), |name| format!("  {name:>8}"));
            report::say!("  {:>5}{irrep}  {:>20.10}  {:>14.6}  {:>10.6}  {:>8.4}", k + 1, state.energy, (state.energy - lowest) * HARTREE_IN_EV, if state.s2.abs() < 5e-7 { 0.0 } else { state.s2 }, weight);
        }
        if irreps.iter().any(|name| name == "?") {
            report::say!("  Irrep ?: a degenerate level cut by the roots solved for; add roots to make it whole.");
        }
    }

    // Determinant labels carry a or b for an open shell, CSF labels u or d (all-closed-shell labels are the same in
    // both).
    let determinants = result.analyses.iter().flat_map(|a| &a.leading).any(|c| c.label.contains(['a', 'b']));
    let basis = if determinants { "determinants" } else { "CSFs" };
    let tidy = |x: f64| if x.abs() < 5e-7 { 0.0 } else { x };
    for (k, (state, analysis)) in result.states.iter().zip(&result.analyses).enumerate() {
        report::section(&format!("State {}", k + 1));
        report::kv("Energy", format!("{:.10} Eh", state.energy));
        if let Some(irrep) = irreps.get(k) {
            report::kv("Irrep", irrep);
        }
        report::kv("<S^2>", format!("{:.6}", tidy(state.s2)));
        if several {
            report::kv("Weight", format!("{:.4}", result.weights[k]));
        }
        let occupations: Vec<String> = state.natural_occupations.iter().map(|o| format!("{o:.4}")).collect();
        report::kv("Natural occupations", occupations.join(" "));
        let shown: Vec<&ci::Contribution> = analysis.leading.iter().filter(|c| c.coefficient.abs() >= CONTRIBUTION_PRINT_THRESHOLD).collect();
        let shown = if shown.is_empty() { analysis.leading.iter().take(1).collect() } else { shown };
        report::say!("\n  {basis} with |c| >= {CONTRIBUTION_PRINT_THRESHOLD} in the final active orbitals (1 to {}, as above)", state.natural_occupations.len());
        report::say!("  {:<w$}  {:>12}  {:>10}", "Occupation", "Coefficient", "Weight", w = state.natural_occupations.len().max(10));
        for c in shown {
            report::say!("  {:<w$}  {:>12.6}  {:>10.6}", c.label, c.coefficient, c.coefficient * c.coefficient, w = state.natural_occupations.len().max(10));
        }
        let total: f64 = analysis.leading.iter().map(|c| c.coefficient * c.coefficient).sum();
        if total < 1.0 - 1e-6 {
            report::say!("  ({} largest shown or kept: {:.6} of the norm)", analysis.leading.len(), total);
        }
    }
    let legend = if basis == "CSFs" {
        "2 doubly occupied, 0 empty, u/d an open shell coupled up/down (genealogical, in orbital order)"
    } else {
        "2 doubly occupied, 0 empty, a/b an alpha/beta electron"
    };
    report::say!("\n  Occupation strings: {legend}.");
}

/// The labels the orbital optimization keeps: integers (`labels`), and with a point group the irreps they stand for.
pub struct Labelling<'a> {
    /// Orbitals of different labels never mix (`None`: no restriction).
    pub labels: Option<Vec<i32>>,
    /// The point group: F^I and F^A averaged, the active density checked.
    pub symmetry: Option<PointGroup<'a>>,
    /// The irreps the group assigned (`labels` are their ids): the orbitals are projected back onto them after every
    /// step. `None` without a point group.
    pub orbital_labels: Option<Vec<OrbitalLabel>>,
}

/// The point group's labels for the starting orbitals, whose columns are the `spaces` (name, size) in order, the first
/// `fixed` (frozen) held: each degenerate set (equal in occupation and energy, `occupations` and `energies` in the
/// columns' order, within one space) adapted within itself, each orbital projected onto its irrep and the set
/// re-orthonormalized within the labels.
/// Refused when the orbitals are not symmetry-adapted, or when a space holds an incomplete set of a degenerate irrep:
/// the active density could then not be totally symmetric. The CASCI's too, with its secondary orbitals left out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assign_labels(group: PointGroup<'_>, spaces: &[(&str, usize)], fixed: usize, orbitals: &mut Matrix<f64>, overlap: &Matrix<f64>, occupations: &[f64], energies: &[f64]) -> Result<Vec<OrbitalLabel>, String> {
    // The space of each column, so a degenerate set is never mixed across spaces.
    let space: Vec<f64> = spaces.iter().enumerate().flat_map(|(k, &(_, size))| std::iter::repeat_n(k as f64, size)).collect();
    let labels = group.adapt(orbitals, overlap, fixed, &[&space, occupations, energies]).map_err(|e| {
        format!(
            "starting orbitals: {e}. Orbitals from a run in this group or a larger one are adapted; a degenerate pair of a \
             more symmetric molecule mixed across this group's irreps is not: another orientation (--symmetry-axis), \
             or C1"
        )
    })?;
    report::kv("Point group", format!("{}: orbitals labelled by irrep", group.name()));
    let mut first = 0;
    let mut cut = Vec::new();
    for &(space, size) in spaces {
        let in_space = &labels[first..first + size];
        if size > 0 {
            report::kv(&format!("  {space}"), group.count(in_space));
        }
        cut.extend(group.incomplete_sets(in_space).into_iter().map(|set| format!("{space}: {set}")));
        first += size;
    }
    if !cut.is_empty() {
        return Err(format!(
            "the orbital spaces cut through degenerate sets of {} ({}): the active density could not be totally \
             symmetric. Put every partner in the same space (--cas, or the type indices), or run in an Abelian subgroup \
             (--symmetry <name>, see `facett symmetry`), which has no degenerate sets",
            group.name(),
            cut.join("; ")
        ));
    }
    Ok(labels)
}

/// Why an active density that is not totally symmetric cannot be optimized in `group`.
fn active_density_error(group: PointGroup<'_>, asymmetry: f64, converged: bool) -> String {
    let cause = if group.is_abelian() {
        "the orbitals left their irreps"
    } else {
        "the state is one component of a degenerate state, whose density no averaged Fock matrix describes. Average it \
         over all its components with equal weights (--roots, --weights), or run in an Abelian subgroup"
    };
    format!(
        "the {}active density is not totally symmetric under {} (largest asymmetric element {asymmetry:.1e} of the \
         largest): {cause}",
        if converged { "converged " } else { "" },
        group.name()
    )
}

/// Seeds the solver with the start's stored CI vectors, if any, and says whether they were taken (and why not). A guess
/// only: the CI is solved again, so a poor fit (orbitals changed since) costs iterations, not accuracy.
fn seed(solver: &mut dyn ActiveSpaceSolver, builder: &ActiveIntegralBuilder, stored: Option<&crate::CiVectorsOnFile>) -> Result<(), String> {
    let Some(stored) = stored else { return Ok(()) };
    let ham = builder.integrals();
    match solver.seed(&ActiveHamiltonian::new(ham.core_energy, &ham.h, &ham.eri), stored)? {
        None => report::kv("CI guess", format!("the {} root(s) stored with the orbitals", stored.roots)),
        Some(reason) => report::kv("CI guess", format!("not the stored CI: {reason}")),
    }
    Ok(())
}

/// The CI solver on `engine`, sized from the builder's last Hamiltonian; reports the weights when given. Before it is
/// made, the stage's memory plan against `budget` less what is held then (measured: the system, the engine, the
/// integral builder): the orbital step's buffers (`orbital_step` bytes) and the CI's knobs (`plan_ci`). Printed, and
/// refused if even the least does not fit.
#[allow(clippy::too_many_arguments)]
/// `specific`: state-specific solves, `Some(by_level)` (one environment per degenerate level, with a point group).
fn ci_solver<E: ci::CiEngine>(mut engine: E, params: &CasciParameters, n_active: usize, builder: &ActiveIntegralBuilder, budget: &Budget, orbital_step: usize, specific: Option<bool>) -> Result<CiSolver<E>, String> {
    let ham = builder.integrals();
    let hamiltonian = ActiveHamiltonian::new(ham.core_energy, &ham.h, &ham.eri);
    let mut plan = Plan::new("CASSCF stage");
    plan.persistent("Orbital step", orbital_step, "gradient, perturbative model, quasi-Newton, rotation, at most");
    let params = crate::active_space_solver::plan_ci(&mut engine, params, n_active, &hamiltonian, plan, budget)?;
    let mut solver = CiSolver::new(engine, &params, n_active, &hamiltonian)?;
    if let Some(by_level) = specific {
        let bytes = solver.enable_specific(&params, &hamiltonian, by_level)?;
        report::kv("State-specific solves", format!("{} (an environment's roots as the lowest of its Hamiltonian up to its last)", report::bytes(bytes)));
    }
    if params.weights.is_some() {
        report::kv("State weights", solver.weights().iter().map(|w| format!("{w:.4}")).collect::<Vec<_>>().join(" "));
    }
    Ok(solver)
}

/// The rotations that are parameters, `(p, q)` with p > q in the sorted orbitals (`OrbitalGradient::rotates`).
/// What `optimize_orbitals` allocates before its first macro-iteration, in bytes, at most (memory plans): its own
/// matrices, the gradient, the perturbative model, the quasi-Newton history, the rotation and the orthonormalizer, for
/// `n` basis functions and the spaces' sizes (`[frozen, inactive, active, secondary]`); the rotations counted without
/// labels (labels only remove some).
pub fn orbital_step_bytes(n: usize, [n_frozen, n_inactive, n_active, n_secondary]: [usize; 4]) -> usize {
    let n_mo = n_frozen + n_inactive + n_active + n_secondary;
    let pairs = n_inactive * (n_active + n_secondary) + n_active * n_secondary;
    let own = n * n_active + 5 * n * n + 3 * n_mo * n_mo + n * n_mo + 4 * pairs;
    8 * own
        + pairs * size_of::<(usize, usize)>()
        + OrbitalGradient::bytes(n, n_mo, n_active)
        + crate::super_ci_pt::PerturbativeModel::bytes(n_mo, [n_frozen, n_inactive, n_active], pairs)
        + orbitals::QuasiNewton::bytes(pairs, orbitals::DEFAULT_QUASI_NEWTON_PAIRS)
        + orbitals::OrbitalRotation::bytes(n_mo)
        + orbitals::Orthonormalizer::bytes(n, n_mo, n_frozen)
}

/// The least a CASSCF (`casscf`) or a CASCI takes beyond what it starts with, estimated before any integral for the
/// job's check: Davidson at its least (3 vectors per root solved for, the extra roots included) over the determinants
/// of `n_active_electrons` in `n_active` orbitals at `multiplicity` (more than the CSFs), this rank's share of them,
/// with the solver's own vectors and densities (`CiSolver::memory`) and one vector per pass (two determinant
/// vectors), and for a CASSCF the orbital step over `n` basis functions and the spaces `[doubly occupied, active,
/// secondary]`. Each stage plans exactly when it runs; this only keeps room for it.
pub fn minimum_bytes(n: usize, [n_doubly, n_active, n_secondary]: [usize; 3], n_active_electrons: usize, multiplicity: usize, roots: usize, casscf: bool) -> usize {
    let two_s = multiplicity.saturating_sub(1).min(n_active_electrons);
    let n_alpha = (n_active_electrons + two_s) / 2;
    let choose = |n: usize, k: usize| -> u128 { (0..k.min(n) as u128).fold(1, |c, i| c * (n as u128 - i) / (i + 1)) };
    let dimension = (choose(n_active, n_alpha) * choose(n_active, n_active_electrons - n_alpha)).min(usize::MAX as u128) as usize;
    let local = dimension.div_ceil(runtime::communicator::world().size().max(1));
    let roots = roots.clamp(1, dimension.max(1));
    let settings = ci::davidson::DavidsonSettings { max_subspace: 0, ..ci::davidson::DavidsonSettings::new(roots) };
    let solved = (roots + settings.extra_roots).min(dimension);
    // Davidson's scratch, the solver's result and warm-start vectors and its densities, the pass's two vectors.
    let kept = (roots + solved + 2) * local + 2 * n_active.pow(4) + (roots + 1) * n_active * n_active + 4 * roots;
    let davidson = ci::davidson::DavidsonVectors::bytes(dimension, local, runtime::communicator::world().size().max(1), &settings) + kept * size_of::<f64>();
    let orbital_step = if casscf { orbital_step_bytes(n, [0, n_doubly, n_active, n_secondary]) } else { 0 };
    davidson + orbital_step
}

fn rotation_pairs(gradient: &OrbitalGradient) -> Vec<(usize, usize)> {
    let n = gradient.n_orbitals();
    (0..n).flat_map(|q| (q + 1..n).map(move |p| (p, q))).filter(|&(p, q)| gradient.rotates(p, q)).collect()
}

/// Where along the last step the energy is lowest, as a fraction of it: the minimum of the cubic E(a) through E(0) = 0,
/// E(1) = `rise`, E'(0) = `slope_before` and E'(1) = `slope_after` (the energy rose, so the minimum lies before 1),
/// kept within [0.1, 0.9].
fn cubic_minimum(rise: f64, slope_before: f64, slope_after: f64) -> f64 {
    // E(a) = d0 a + b a^2 + c a^3.
    let (d0, d1) = (slope_before, slope_after);
    let b = 3.0 * rise - 2.0 * d0 - d1;
    let c = d0 + d1 - 2.0 * rise;
    let alpha = if c.abs() < 1e-14 {
        if b > 0.0 { -d0 / (2.0 * b) } else { 0.5 }
    } else {
        let discriminant = b * b - 3.0 * c * d0;
        if discriminant < 0.0 { 0.5 } else { (-b + discriminant.sqrt()) / (3.0 * c) }
    };
    if alpha.is_finite() { alpha.clamp(0.1, 0.9) } else { 0.5 }
}

/// An energy rise counts (the line search goes back) only above this many units of rounding of the energy: a smaller
/// one is the energy's own noise, not a step too long.
const RISE_NOISE_ULPS: f64 = 64.0;

/// A Schwarz level is probed once the largest gradient element is below this many times the gradient threshold: a walk
/// at the final level with the same orbitals and CI measures the screening's error in the gradient, `delta` (its
/// largest element), and the levels step at `k` times the level, `k = SCREENING_MARGIN delta / level`. The screening's
/// error in the gradient is about proportional to the level, and its ratio differs by two orders of magnitude between
/// molecules (C16H18 4e2, the Ni:MgO cluster 1e3, a Mn complex in X2C-SVPall 5e4), so it is measured, not assumed.
const SCREENING_PROBE: f64 = 100.0;
const SCREENING_MARGIN: f64 = 10.0;

/// A probe whose `delta` is at least this fraction of the largest gradient element ends at the final level.
const SCREENING_NOISE: f64 = 0.1;

/// A largest gradient element this many times the one before a level's step: the quasi-Newton history, made with the
/// coarser level's gradients, is cleared.
const SCREENING_JUMP: f64 = 3.0;

/// The Schwarz level `backend`'s walks move to after a largest gradient element `measure`, the gradient threshold
/// `convergence` (`integrals::next_screening_level` with `k`), decided on rank 0 and broadcast: `Some((from, to))` when
/// it moved.
fn screening_step(backend: &mut EriBackend<'_>, measure: f64, convergence: f64, k: f64) -> Option<(f64, f64)> {
    let (current, last) = backend.screening_levels()?;
    let mut next = [integrals::next_screening_level(current, last, measure, k, convergence)];
    runtime::communicator::world().broadcast(&mut next, 0).expect("the Schwarz level from rank 0");
    (next[0] < current).then(|| {
        backend.set_screening_level(next[0]);
        (current, next[0])
    })
}

/// The macro-iterations (this module's comment), for any active-space solver, from the orbitals `c` (sorted as
/// `spaces`, with `builder` built in them, and their `labelling` in that order), with `environment`'s term in the
/// functional if given. Every buffer is allocated before the first. `started`: when the first macro-iteration began,
/// before `builder` was built, which its time in the table includes.
#[allow(clippy::too_many_arguments)]
pub fn optimize_orbitals(
    solver: &mut dyn ActiveSpaceSolver,
    params: &OrbitalOptimization,
    spaces: &OrbitalSpaces,
    labelling: Labelling<'_>,
    mut builder: ActiveIntegralBuilder,
    mut c: Matrix<f64>,
    integrals: &IntegralInput,
    backend: &mut EriBackend<'_>,
    mut environment: Option<Environment<'_>>,
    mut started: Instant,
    mut checkpoint: Option<&mut dyn FnMut(&OrbitalCheckpoint<'_>)>,
) -> Result<McscfResult, String> {
    let Labelling { labels, symmetry, orbital_labels } = labelling;
    let (n, n_mo) = (c.rows(), c.cols());
    let (n_frozen, n_inactive, n_a) = (spaces.frozen.len(), spaces.inactive.len(), spaces.active.len());
    let n_doubly = n_frozen + n_inactive;
    let mut gradient = OrbitalGradient::new(n, n_mo, n_frozen, n_inactive, n_a);
    if let Some(labels) = &labels {
        gradient = gradient.with_labels(labels.clone());
        let mut distinct = labels.clone();
        distinct.sort_unstable();
        distinct.dedup();
        report::kv("Supersymmetry", format!("{} labels: rotations only between orbitals of the same label", distinct.len()));
    }
    let pairs = rotation_pairs(&gradient);
    // A checkpoint's type indices and active occupations, made once.
    let (checkpoint_types, mut active_occupations) = match checkpoint {
        Some(_) => {
            let mut types = vec!['F'; n_frozen];
            types.extend(std::iter::repeat_n('I', n_inactive));
            types.extend(std::iter::repeat_n('2', n_a));
            types.extend(std::iter::repeat_n('S', n_mo - n_doubly - n_a));
            (types, vec![0.0; n_a])
        }
        None => (Vec::new(), Vec::new()),
    };
    report::kv("Active-space solver", solver.describe());
    report::kv("Rotations", format!("{} (frozen orbitals, rotations within a space and between labels excluded)", pairs.len()));

    // Direct ERIs: from the second macro-iteration on, the walk also builds J and K of the last solve's active density
    // in the new orbitals, D~_A = C_A gamma_old C_A^T (the integrals are computed there anyway), and after the solve
    // F^A = (J - 1/2 K)[D~_A] + (J - 1/2 K)[D_A - D~_A]: the second build is of the change of gamma alone, which the
    // density screening thins as the CI settles (J. Almlöf, K. Faegri, K. Korsell, J. Comput. Chem. 3, 385 (1982)).
    // Exact like a full build, and nothing adds up between macro-iterations. A stored tensor costs the same for any
    // density: one full build after the solve.
    let incremental_fa = matches!(backend, EriBackend::Direct(_));
    let mut walk_has_active = false;

    // Allocated once for every macro-iteration.
    let (mut half, mut d_active, mut d_change) = (Matrix::<f64>::new(n, n_a), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    let (mut fa, mut k, mut jk_scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    let mut g_full = Matrix::<f64>::new(n_mo, n_mo);
    let (mut g, mut x) = (vec![0.0; pairs.len()], vec![0.0; pairs.len()]);
    let mut model = crate::super_ci_pt::PerturbativeModel::new(&gradient, &pairs);
    let mut quasi_newton = orbitals::QuasiNewton::new(pairs.len(), orbitals::DEFAULT_QUASI_NEWTON_PAIRS);
    // The previous step and the slope g.x along it where it started, for the line search.
    let (mut last_step, mut last_slope) = (vec![0.0; pairs.len()], 0.0);
    // The screening steps: k once a probe has measured it, the gradient before the last step, the gradient a probe
    // left, and whether this iteration's walk ends at the final level by a probe.
    let (mut screening_k, mut before_step): (Option<f64>, Option<f64>) = (None, None);
    let mut g_probe = vec![0.0; pairs.len()];
    let (mut kappa, mut u, mut rotated) = (Matrix::<f64>::new(n_mo, n_mo), Matrix::<f64>::new(n_mo, n_mo), Matrix::<f64>::new(n, n_mo));
    let mut rotation = orbitals::OrbitalRotation::new(n_mo);
    // Frozen orbitals held exactly: C exp(kappa) leaves them unchanged, and so does the re-orthonormalization.
    let mut orthonormalizer = orbitals::Orthonormalizer::new(n, n_mo, n_frozen, labels.as_deref());
    // The irreps after each step's projection, compared with the assigned ones.
    let mut projected_labels = orbital_labels.clone().unwrap_or_default();
    let (mut largest_fock_change, mut active_density_asymmetry) = (0.0f64, 0.0f64);
    // With an environment: V of the last density (in the builder's F^I; zero before the first solve) and the next one,
    // the averaged AO density and the previous one (n x n each), E(D) and the density's change.
    let polarized = environment.is_some();
    let square = || Matrix::<f64>::new(if polarized { n } else { 0 }, if polarized { n } else { 0 });
    let (mut v, mut v_next, mut d_total, mut d_previous) = (square(), square(), square(), square());
    let (mut term_energy, mut density_change) = (0.0, f64::INFINITY);
    // State-specific: the environments (`v` is then their average, Vbar), made once the first solve has decided them.
    let specific = environment.as_ref().is_some_and(|e| e.specific);
    let mut per_state: Option<Environments> = None;
    let no_shifts = Array3D::<f64>::new(0, 0, 0);
    let active_range = n_doubly..n_doubly + n_a;

    let mut previous: Option<f64> = None;
    let (mut energy, mut largest_gradient, mut converged, mut iterations) = (0.0, 0.0, false, 0);
    // The last energy change, which sets an early CI's accuracy, and whether the next CI must be tight: the orbitals
    // converged on a loose one.
    let (mut last_change, mut tight_next) = (None, false);
    // `solver`: the solve's iterations, * when it stopped unconverged (at its cap); `CI`: the residual threshold it was
    // run to (loose in the early macro-iterations, `OrbitalOptimization::loose_ci`); `step`: PT (the perturbative
    // model's step, no history), QN (quasi-Newton) or LS (line search); `QN`: the pairs in the history; `time`: wall
    // seconds on this rank since the previous row.
    // With an environment also `E_env`, E(D) of this solve's density, `|dD|`, its change since the last, and the
    // threshold the dipoles were solved to.
    let env_header = if polarized { format!("  {:>15}  {:>10}  {:>11}", "E_env", "|dD|", "dipoles to") } else { String::new() };
    report::say!("  {:>4}  {:>18}  {:>11}  {:>10}  {:>10}  {:>6}  {:>7}  {:>4}  {:>3}  {:>9}{env_header}", "iter", "E", "dE", "max|g|", "max step", "solver", "CI", "step", "QN", "time (s)");
    for iteration in 1..=params.max_iterations {
        iterations = iteration;
        if iteration > 1 {
            // The solver still holds the last solve's gamma.
            let gamma_old = incremental_fa.then(|| solver.gamma());
            report::timed(crate::phases::ACTIVE_INTEGRALS, || builder.build(integrals, backend, &c, gamma_old, symmetry).map(|_| ()))?;
            walk_has_active = incremental_fa;
            if polarized {
                builder.add_one_electron(&c, &v, 1.0);
            }
        }
        let accuracy = params.ci_accuracy(iteration, last_change, tight_next);
        let step = {
            let ham = builder.integrals();
            let hamiltonian = ActiveHamiltonian::new(ham.core_energy, &ham.h, &ham.eri);
            match per_state.as_mut() {
                Some(states) => {
                    states.shifts(&builder, &c, &v);
                    let (core_shifts, h_shifts) = (&states.core_shifts, &states.h_shifts);
                    report::timed(crate::phases::CI, || runtime::threads::threaded(|| solver.solve_specific(&hamiltonian, core_shifts, h_shifts, accuracy)))?
                }
                None if specific => report::timed(crate::phases::CI, || runtime::threads::threaded(|| solver.solve_specific(&hamiltonian, &[], &no_shifts, accuracy)))?,
                None => report::timed(crate::phases::CI, || runtime::threads::threaded(|| solver.solve(&hamiltonian, accuracy)))?,
            }
        };
        if specific && per_state.is_none() {
            let ranges = solver.environments();
            if ranges.iter().any(|r| r.len() > 1) {
                report::kv("Environments", ranges.iter().map(|r| if r.len() > 1 { format!("roots {}-{}", r.start + 1, r.end) } else { format!("root {}", r.start + 1) }).collect::<Vec<_>>().join(", "));
            }
            per_state = Some(Environments::new(ranges, solver.state_weights(), n, n_mo, n_a));
        }
        energy = step.energy;
        let (gamma, big_gamma): (&Matrix<f64>, &Array4D<f64>) = (solver.gamma(), solver.big_gamma());

        // F^A from this solve's averaged density, then the gradient.
        let c_active = c.view_columns(n_doubly..n_doubly + n_a);
        c_active.matmul_prealloc(gamma, &mut half);
        half.matmul_prealloc(&c_active.view_transposed(), &mut d_active);
        // The environment of this density: the energy of the current wave function, and F^I with V(D) for the gradient.
        if let (Some(environment), Some(states)) = (environment.as_mut(), per_state.as_mut()) {
            // Each state's: the next operators, their average in place of the last in F^I.
            let (correction, change) = states.evaluate(&builder, &c, solver.root_gammas(), environment.term, &mut v_next)?;
            term_energy = states.term_energy();
            energy = step.energy + correction;
            builder.add_one_electron(&c, &v, -1.0);
            builder.add_one_electron(&c, &v_next, 1.0);
            std::mem::swap(&mut v, &mut v_next);
            density_change = change;
        } else if let Some(environment) = environment.as_mut() {
            d_total.get_data_mut().copy_from_slice(d_active.get_data());
            d_total.add_scaled_in_place(builder.inactive_density(), 2.0);
            let held = vector_math::dot(d_total.get_data(), v.get_data());
            term_energy = environment.term.evaluate(&d_total, &mut v_next)?;
            energy = step.energy - held + term_energy;
            builder.add_one_electron(&c, &v, -1.0);
            builder.add_one_electron(&c, &v_next, 1.0);
            std::mem::swap(&mut v, &mut v_next);
            vector_math::subtract_in_place(d_previous.get_data_mut(), d_total.get_data());
            density_change = vector_math::norm(d_previous.get_data());
            d_previous.get_data_mut().copy_from_slice(d_total.get_data());
        }
        if walk_has_active {
            let walk = builder.transform();
            d_change.get_data_mut().copy_from_slice(d_active.get_data());
            d_change.add_scaled_in_place(&walk.d_active, -1.0);
            report::timed(crate::phases::ACTIVE_FOCK_CHANGE, || backend.build_j_and_k(&d_change, &mut fa, &mut k, &mut jk_scratch, -0.5, -0.5));
            fa.add_in_place(&k);
            fa.add_in_place(&walk.j_active);
            fa.add_scaled_in_place(&walk.k_active, -0.5);
        } else {
            report::timed(crate::phases::ACTIVE_FOCK, || backend.build_j_and_k(&d_active, &mut fa, &mut k, &mut jk_scratch, -0.5, -0.5));
            fa.add_in_place(&k);
        }
        // With a point group: F^A (complete) and F^I (in the build) averaged, and the active density checked first,
        // since the averaged F^A belongs to it only if it is totally symmetric.
        if let Some(group) = symmetry {
            active_density_asymmetry = group.asymmetry(&d_active)?;
            if active_density_asymmetry > ITERATION_ASYMMETRY_TOLERANCE {
                return Err(active_density_error(group, active_density_asymmetry, false));
            }
            largest_fock_change = largest_fock_change.max(group.average(&mut fa)?).max(builder.inactive_fock_change());
        }
        report::timed(crate::phases::ORBITAL_GRADIENT, || {
            gradient.compute(&builder, &c, &fa, gamma, big_gamma);
            if let Some(states) = per_state.as_mut() {
                gradient.add_active_rows(states.gradient_rows(&c, active_range.clone(), solver.root_gammas(), &v));
            }
            gradient.gradient_into(&mut g_full);
        });
        for (gk, &(p, q)) in g.iter_mut().zip(&pairs) {
            *gk = g_full[(p, q)];
        }
        largest_gradient = g.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        if let Some(before) = before_step.take() {
            if largest_gradient > SCREENING_JUMP * before {
                quasi_newton.reset();
                report::say!("  max|g| {largest_gradient:.3e} after the step against {before:.3e} before: quasi-Newton history cleared");
            }
        }
        // The probe: this walk again at the final level, the same orbitals and CI (its gamma for F^A, exact), and the
        // gradient there.
        let mut probe_walk = false;
        if let Some((current, last)) = backend.screening_levels().filter(|_| screening_k.is_none() && largest_gradient < SCREENING_PROBE * params.gradient_threshold) {
            let largest_at = largest_gradient;
            g_probe.copy_from_slice(&g);
            backend.set_screening_level(last);
            report::timed(crate::phases::ACTIVE_INTEGRALS, || builder.build(integrals, backend, &c, Some(gamma), symmetry).map(|_| ()))?;
            if polarized {
                builder.add_one_electron(&c, &v, 1.0);
            }
            let walk = builder.transform();
            fa.get_data_mut().copy_from_slice(walk.j_active.get_data());
            fa.add_scaled_in_place(&walk.k_active, -0.5);
            if let Some(group) = symmetry {
                largest_fock_change = largest_fock_change.max(group.average(&mut fa)?).max(builder.inactive_fock_change());
            }
            report::timed(crate::phases::ORBITAL_GRADIENT, || {
                gradient.compute(&builder, &c, &fa, gamma, big_gamma);
                if let Some(states) = per_state.as_mut() {
                    gradient.add_active_rows(states.gradient_rows(&c, active_range.clone(), solver.root_gammas(), &v));
                }
                gradient.gradient_into(&mut g_full);
            });
            for (gk, &(p, q)) in g.iter_mut().zip(&pairs) {
                *gk = g_full[(p, q)];
            }
            largest_gradient = g.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            let mut delta = [g.iter().zip(&g_probe).fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()))];
            runtime::communicator::world().broadcast(&mut delta, 0).expect("the probe's delta from rank 0");
            let k = SCREENING_MARGIN * delta[0] / current;
            screening_k = Some(k);
            let stay = delta[0] >= SCREENING_NOISE * largest_at;
            report::say!(
                "  Schwarz screening probed at {}: the gradient at the final level differs by up to {:.2e} (max|g| {largest_gradient:.3e}), k = {k:.1e}; {}",
                report::short_e(current),
                delta[0],
                if stay { "the final level from here" } else { "back to the first" }
            );
            if stay {
                probe_walk = true;
                if largest_gradient > SCREENING_JUMP * largest_at {
                    quasi_newton.reset();
                    report::say!("  max|g| {largest_gradient:.3e} at the final level against {largest_at:.3e}: quasi-Newton history cleared");
                }
            } else {
                backend.set_screening_level(current);
            }
        }
        let change = previous.map(|e| energy - e);
        let orbitals_converged = !probe_walk
            && backend.at_final_screening()
            && largest_gradient < params.gradient_threshold
            && change.is_some_and(|d| d.abs() < params.energy_threshold)
            && environment.as_ref().is_none_or(|e| density_change < e.threshold);
        // The induced dipoles of this iteration solved to the final threshold (scf's induction: they follow the
        // largest gradient element until the orbitals are converged).
        let dipoles_exact = environment.as_ref().is_none_or(|e| e.term.last_exact());
        converged = step.converged && accuracy.is_none() && orbitals_converged && dipoles_exact;
        tight_next = orbitals_converged && (accuracy.is_some() || !dipoles_exact);
        if let Some(environment) = environment.as_mut() {
            environment.term.guide((!tight_next).then_some(largest_gradient));
        }
        // The first walk at a new Schwarz level has no change of its own: the CI keeps the accuracy of the last one.
        last_change = change.or(last_change);

        // The step (also when converged, only to report its size). The energy rose above its rounding noise
        // (`RISE_NOISE_ULPS`): the line search goes back along the last step to the minimum of the cubic through the
        // two energies and the slopes along it, and the quasi-Newton history, which misled that step, is forgotten.
        // Otherwise the quasi-Newton step from the history with the perturbative model's inverse Hessian (`PT` while
        // the history is empty: the model's step alone).
        let noise = RISE_NOISE_ULPS * f64::EPSILON * energy.abs();
        let kind = if let (Some(rise), true) = (change, change.is_some_and(|d| d > noise)) {
            let slope_after = vector_math::dot(&g, &last_step);
            let alpha = cubic_minimum(rise, last_slope, slope_after);
            for (xk, &sk) in x.iter_mut().zip(&last_step) {
                *xk = (alpha - 1.0) * sk;
            }
            quasi_newton.reset();
            "LS"
        } else {
            report::timed(crate::phases::ORBITAL_STEP, || {
                report::timed(crate::phases::PERTURBATIVE_MODEL, || model.load(&gradient, gamma, big_gamma, &builder.integrals().eri));
                report::timed(crate::phases::QUASI_NEWTON, || quasi_newton.step(&g, |q, out| model.inverse_hessian(q, out), &mut x));
            });
            if quasi_newton.pairs() > 0 { "QN" } else { "PT" }
        };
        let used = quasi_newton.pairs();
        let largest_step = x.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        if largest_step > params.max_rotation {
            vector_math::scale_in_place(&mut x, params.max_rotation / largest_step);
            quasi_newton.reset();
        }
        if kind != "LS" {
            quasi_newton.taken(&g, &x);
        }
        last_step.copy_from_slice(&x);
        last_slope = vector_math::dot(&g, &x);
        // Formatted in place, no string per iteration.
        let (ci_iterations, capped, ci) = (step.iterations, if step.converged { ' ' } else { '*' }, step.residual_threshold);
        let seconds = started.elapsed().as_secs_f64();
        started = Instant::now();
        let env = EnvironmentColumns(polarized.then(|| (term_energy, density_change, environment.as_ref().and_then(|e| e.term.last_accuracy()))));
        match change {
            Some(d) => report::say!("  {iteration:>4}  {energy:>18.10}  {d:>+11.3e}  {largest_gradient:>10.3e}  {largest_step:>10.3e}  {ci_iterations:>5}{capped}  {ci:>7.1e}  {kind:>4}  {used:>3}  {seconds:>9.2}{env}"),
            None => report::say!("  {iteration:>4}  {energy:>18.10}  {:>11}  {largest_gradient:>10.3e}  {largest_step:>10.3e}  {ci_iterations:>5}{capped}  {ci:>7.1e}  {kind:>4}  {used:>3}  {seconds:>9.2}{env}", "-"),
        }
        // The orbitals the CI was solved in, before the step.
        if let Some(write) = checkpoint.as_mut().filter(|_| params.checkpoint > 0 && iteration % params.checkpoint == 0) {
            let gamma = solver.gamma();
            for (k, occupation) in active_occupations.iter_mut().enumerate() {
                *occupation = gamma[(k, k)];
            }
            write(&OrbitalCheckpoint { iteration, energy, orbitals: &c, type_indices: &checkpoint_types, labels: labels.as_deref(), active_occupations: &active_occupations });
        }
        previous = Some(energy);
        if converged || iteration == params.max_iterations {
            break;
        }
        // A tighter Schwarz level once the gradient no longer resolves the current one: the next walk at it, its
        // energy compared with none before it (no rise, no convergence across levels), the quasi-Newton history kept.
        if probe_walk {
            // This iteration's energy is the first level's: the next is compared with none.
            previous = None;
        }
        if let Some((from, to)) = screening_k.and_then(|k| screening_step(backend, largest_gradient, params.gradient_threshold, k)) {
            report::say!("  Schwarz screening from {} to {} from the next walk on", report::short_e(from), report::short_e(to));
            before_step = Some(largest_gradient);
            previous = None;
        }

        // C <- C exp(kappa), re-orthonormalized.
        let _rotation = instrumentation::span(crate::phases::ORBITAL_ROTATION);
        kappa.get_data_mut().fill(0.0);
        for (&xk, &(p, q)) in x.iter().zip(&pairs) {
            kappa[(p, q)] = xk;
            kappa[(q, p)] = -xk;
        }
        rotation.exp_into(&kappa, &mut u)?;
        c.matmul_prealloc(&u, &mut rotated);
        c.get_data_mut().copy_from_slice(rotated.get_data());
        // Rotations and Löwdin stay within the labels, so projecting the orbitals back onto their irreps only removes
        // rounding drift; an orbital that changed irrep, or lost more than drift, is a broken invariant.
        if let (Some(group), Some(assigned)) = (symmetry, &orbital_labels) {
            let dropped = group.symmetrise_orbitals(&mut c, &mut projected_labels)?;
            if dropped > ORBITAL_PROJECTION_TOLERANCE || projected_labels != *assigned {
                let moved = projected_labels.iter().zip(assigned).position(|(now, then)| now != then);
                return Err(format!(
                    "macro-iteration {iteration}: the orbitals left their irreps ({}largest projection {dropped:.1e})",
                    moved.map(|k| format!("orbital {} is now {}, was {}; ", k + 1, group.describe(projected_labels[k]), group.describe(assigned[k]))).unwrap_or_default()
                ));
            }
        }
        orthonormalizer.apply(&integrals.overlap, &mut c)?;
    }
    if !converged {
        report::warn(format!("MCSCF did not converge in {iterations} macro-iterations (largest gradient element {largest_gradient:.3e})"));
    }
    if let Some(group) = symmetry {
        if converged && active_density_asymmetry > CONVERGED_ASYMMETRY_TOLERANCE {
            return Err(active_density_error(group, active_density_asymmetry, true));
        }
    }

    // The final orbitals: frozen ones as they are, inactive and secondary canonical in F = F^I + F^A, active natural
    // (the averaged 1-RDM diagonal), each within its (space, label) block. Rotations within a space leave the energy
    // unchanged and change the CI, so it is solved again in them: the states' CSFs then refer to these orbitals, as
    // the report and the file need. One-shot; it allocates.
    let mut fock = builder.inactive_fock().clone();
    fock.add_in_place(&fa);
    let last = FinalRotation::of(&c, &fock, solver.gamma(), [n_frozen, n_inactive, n_a], labels.as_deref());
    let c = c.matmul(&last.rotation);
    let labels = labels.map(|l| last.order.iter().map(|&j| l[j]).collect::<Vec<i32>>());
    let orbital_labels = orbital_labels.map(|l| last.order.iter().map(|&j| l[j]).collect::<Vec<OrbitalLabel>>());
    report::timed(crate::phases::ACTIVE_INTEGRALS, || builder.build(integrals, backend, &c, None, symmetry).map(|_| ()))?;
    if polarized {
        builder.add_one_electron(&c, &v, 1.0);
    }
    let ham = builder.integrals();
    let hamiltonian = ActiveHamiltonian::new(ham.core_energy, &ham.h, &ham.eri);
    let mut again = match per_state.as_mut() {
        Some(states) => {
            states.shifts(&builder, &c, &v);
            let (core_shifts, h_shifts) = (&states.core_shifts, &states.h_shifts);
            report::timed(crate::phases::CI, || runtime::threads::threaded(|| solver.solve_specific(&hamiltonian, core_shifts, h_shifts, None)))?
        }
        None => report::timed(crate::phases::CI, || runtime::threads::threaded(|| solver.solve(&hamiltonian, None)))?,
    };
    // With an environment, every CI energy less what it holds of V, plus E(D), of the final density (the optimized one
    // in rotated orbitals); state-specific, each state's of its own.
    let mut shift = 0.0;
    let mut state_shifts: Option<Vec<(f64, f64)>> = None;
    // The final orbitals' environment at the final threshold.
    if let Some(environment) = environment.as_mut() {
        environment.term.guide(None);
    }
    let frozen = match environment.as_mut() {
        Some(environment) if per_state.is_some() => {
            let states = per_state.as_mut().expect("checked");
            let (correction, _) = states.evaluate(&builder, &c, solver.root_gammas(), environment.term, &mut v_next)?;
            again.energy += correction;
            state_shifts = Some(states.root_shifts());
            report::warn("state-specific polarizable CASSCF: a later stage sees the states' average environment, not each state's own");
            Some(integrals::FrozenEnvironment { operator: v_next.clone(), energy: states.term_energy() })
        }
        Some(environment) => {
            let c_active = c.view_columns(n_doubly..n_doubly + n_a);
            c_active.matmul_prealloc(solver.gamma(), &mut half);
            half.matmul_prealloc(&c_active.view_transposed(), &mut d_total);
            d_total.add_scaled_in_place(builder.inactive_density(), 2.0);
            let held = vector_math::dot(d_total.get_data(), v.get_data());
            let term_energy = environment.term.evaluate(&d_total, &mut v_next)?;
            shift = term_energy - held;
            again.energy += shift;
            Some(integrals::FrozenEnvironment { operator: v_next.clone(), energy: term_energy })
        }
        None => None,
    };
    if (again.energy - energy).abs() > 1e-7 {
        report::warn(format!("the CI in the final orbitals gives {:.10} Eh, {:+.2e} from the optimized energy", again.energy, again.energy - energy));
    }
    let mut ci = solver.export(&hamiltonian)?;
    let mut type_indices = vec!['F'; n_frozen];
    type_indices.extend(std::iter::repeat_n('I', n_inactive));
    type_indices.extend(std::iter::repeat_n('2', n_a));
    type_indices.extend(std::iter::repeat_n('S', n_mo - n_doubly - n_a));
    // With a point group, each degenerate level's roots made pure, aligned components of their irrep (the state
    // average, so the orbitals and energies, unchanged), in the solver too: the analyses and the states are the
    // rotated roots'.
    if let (Some(group), Some(stored), true) = (symmetry, ci.as_mut(), params.pure_components) {
        let energies: Vec<f64> = solver.states().iter().map(|state| state.energy).collect();
        let active = crate::spaces::OrbitalSpaces::columns(&c, &(n_doubly..n_doubly + n_a).collect::<Vec<_>>());
        let alignment = crate::components::align(group, &integrals.overlap, &active, &energies, solver.state_weights(), stored)?;
        alignment.report();
        alignment.rotate(&mut stored.coefficients, stored.dimension);
        solver.rotate_roots(&hamiltonian, &alignment)?;
    }
    let analyses = solver.analyse(&hamiltonian, LEADING_COUNT)?;
    // With a point group, each state's irrep from the operations' matrices over the roots.
    let state_irreps = match (symmetry, ci.as_ref()) {
        (Some(group), Some(stored)) => {
            let active = crate::spaces::OrbitalSpaces::columns(&c, &(n_doubly..n_doubly + n_a).collect::<Vec<_>>());
            let operations = crate::components::operation_matrices(&group, &integrals.overlap, &active, stored);
            let operations = operations.map(|mut ops| {
                if let Some(states) = per_state.as_ref() {
                    crate::components::within_environments(&mut ops, &states.ranges);
                }
                ops
            });
            match operations.and_then(|operations| group.state_irreps(&operations)) {
                Ok(irreps) => irreps,
                Err(e) => {
                    report::warn(format!("CASSCF: the states' irreps: {e}"));
                    Vec::new()
                }
            }
        }
        _ => Vec::new(),
    };

    let point_group = symmetry.map(|_| McscfSymmetry { orbital_labels: orbital_labels.unwrap_or_default(), largest_fock_change, active_density_asymmetry, state_irreps });
    let mut states = solver.states();
    match &state_shifts {
        Some(own) => {
            for (state, &(own_shift, term)) in states.iter_mut().zip(own) {
                state.energy += own_shift;
                state.term_energy = Some(term);
            }
        }
        None => {
            for state in &mut states {
                state.energy += shift;
                state.term_energy = frozen.as_ref().map(|f| f.energy);
            }
        }
    }
    Ok(McscfResult {
        energy: again.energy,
        states,
        converged,
        iterations,
        gradient: largest_gradient,
        orbitals: c,
        symmetry_labels: labels,
        point_group,
        orbital_energies: last.energies,
        occupations: last.occupations,
        type_indices,
        weights: solver.state_weights().to_vec(),
        analyses,
        ci,
        next_root_energy: solver.next_root_energy().map(|e| e + shift),
        environment: frozen,
        environments: per_state.map(|states| states.ranges),
    })
}

/// The environment's columns of a macro-iteration's row, `E_env`, `|dD|` and the dipoles' threshold, or nothing
/// (formatted in place).
struct EnvironmentColumns(Option<(f64, f64, Option<f64>)>);

impl std::fmt::Display for EnvironmentColumns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some((energy, change, Some(threshold))) => write!(f, "  {energy:>15.10}  {change:>10.3e}  {threshold:>11.0e}"),
            Some((energy, change, None)) => write!(f, "  {energy:>15.10}  {change:>10.3e}  {:>11}", "-"),
            None => Ok(()),
        }
    }
}

/// The rotation from the optimized orbitals to the final ones (see the end of `optimize_orbitals`), as the orbitals'
/// new columns: within each space and label, the eigenvectors of F (inactive, secondary; ascending energy) or of the
/// averaged 1-RDM (active; descending occupation, a degenerate set pseudo-canonical by F), each space sorted that way.
/// `order[k]` is the optimized orbital whose label the k-th final orbital carries.
struct FinalRotation {
    rotation: Matrix<f64>,
    energies: Vec<f64>,
    occupations: Vec<f64>,
    order: Vec<usize>,
}

impl FinalRotation {
    /// For orbitals `c` (frozen | inactive | active | secondary; the first three sizes in `spaces`), the AO Fock matrix
    /// F^I + F^A, the averaged active 1-RDM `gamma`, and the labels if any.
    fn of(c: &Matrix<f64>, fock: &Matrix<f64>, gamma: &Matrix<f64>, spaces: [usize; 3], labels: Option<&[i32]>) -> FinalRotation {
        let n_mo = c.cols();
        let [n_frozen, n_inactive, n_active] = spaces;
        let f_mo = c.view_transposed().matmul(&fock.matmul(c));
        let mut rotation = Matrix::<f64>::new(n_mo, n_mo);
        let (mut energies, mut occupations, mut order) = (vec![0.0; n_mo], vec![0.0; n_mo], vec![0; n_mo]);
        for j in 0..n_frozen {
            rotation[(j, j)] = 1.0;
            (energies[j], occupations[j], order[j]) = (f_mo[(j, j)], 2.0, j);
        }
        let first_active = n_frozen + n_inactive;
        let blocks = [
            (n_frozen..first_active, false, 2.0),
            (first_active..first_active + n_active, true, 0.0),
            (first_active + n_active..n_mo, false, 0.0),
        ];
        for (range, natural, occupation) in blocks {
            // The orbitals of each label in this space, then per eigenvector: (sort key, the orbital its label comes
            // from, its column in the optimized orbitals, energy, occupation).
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for j in range.clone() {
                let label = labels.map_or(0, |l| l[j]);
                match groups.iter_mut().find(|g| labels.map_or(0, |l| l[g[0]]) == label) {
                    Some(group) => group.push(j),
                    None => groups.push(vec![j]),
                }
            }
            let mut found: Vec<(f64, usize, Vec<f64>, f64, f64)> = Vec::new();
            for group in groups {
                let m = group.len();
                let mut block = Matrix::<f64>::new(m, m);
                for (b, &q) in group.iter().enumerate() {
                    for (a, &p) in group.iter().enumerate() {
                        block[(a, b)] = if natural { gamma[(p - first_active, q - first_active)] } else { f_mo[(p, q)] };
                    }
                }
                let (values, mut vectors) = block.eigenvectors();
                if natural {
                    // A degenerate set of natural occupations (an average over a whole multiplet: d^8 over its 10
                    // triplets gives 1.6 in every d orbital) is fixed by F, so the field that splits the orbitals (t2g
                    // against eg) picks them, and each state's composition reads in those orbitals.
                    let mut f_group = Matrix::<f64>::new(m, m);
                    for (b, &q) in group.iter().enumerate() {
                        for (a, &p) in group.iter().enumerate() {
                            f_group[(a, b)] = f_mo[(p, q)];
                        }
                    }
                    orbitals::pseudo_canonical_within_degenerate(&values, &mut vectors, &f_group);
                }
                for k in 0..m {
                    let mut column = vec![0.0; n_mo];
                    for (a, &p) in group.iter().enumerate() {
                        column[p] = vectors[(a, k)];
                    }
                    let mut energy = 0.0;
                    for (b, &q) in group.iter().enumerate() {
                        for (a, &p) in group.iter().enumerate() {
                            energy += vectors[(a, k)] * f_mo[(p, q)] * vectors[(b, k)];
                        }
                    }
                    let (key, occ) = if natural { (-values[k], values[k]) } else { (values[k], occupation) };
                    found.push((key, group[0], column, energy, occ));
                }
            }
            // By the key (energy, or occupation descending); equal occupations by energy.
            found.sort_by(|a, b| if natural && (a.4 - b.4).abs() < orbitals::DEGENERATE_EIGENVALUES { a.3.total_cmp(&b.3) } else { a.0.total_cmp(&b.0) });
            for (slot, (_, origin, column, energy, occ)) in range.zip(found) {
                rotation.get_col_mut(slot).copy_from_slice(&column);
                (energies[slot], occupations[slot], order[slot]) = (energy, occ, origin);
            }
        }
        FinalRotation { rotation, energies, occupations, order }
    }
}

#[cfg(test)]
mod line_search_tests {
    use super::{cubic_minimum, McscfParameters};

    /// With polarizable sites the CASSCF's density criterion is ten times its gradient threshold unless
    /// `polarization-density-change` is given, which is kept whatever `max-orbital-gradient`.
    #[test]
    fn the_polarization_threshold_follows_the_gradient_threshold_unless_given() {
        let mut params = McscfParameters::default();
        params.set("max-orbital-gradient", "1e-7").unwrap();
        assert!((params.polarization_threshold() - 1e-6).abs() < 1e-20);
        params.set("polarization-density-change", "1e-9").unwrap();
        params.set("max-orbital-gradient", "1e-4").unwrap();
        assert_eq!(params.polarization_threshold(), 1e-9);
    }

    /// A quadratic E(a) = (a - 0.3)^2 - 0.09 (E(0) = 0, E(1) = 0.4, E'(0) = -0.6, E'(1) = 1.4) has its minimum at 0.3,
    /// which the cubic reproduces exactly; a cubic with a minimum at 0.7 too; results outside [0.1, 0.9] are clamped,
    /// and a cubic with no real minimum falls back to halfway.
    #[test]
    fn the_cubic_finds_the_minimum_along_the_step() {
        assert!((cubic_minimum(0.4, -0.6, 1.4) - 0.3).abs() < 1e-12);
        // E(a) = a^3 - 1.47 a: E'(a) = 3 a^2 - 1.47 = 0 at a = 0.7; E(1) = -0.47 is no rise, but the formula holds.
        assert!((cubic_minimum(1.0 - 1.47, -1.47, 3.0 - 1.47) - 0.7).abs() < 1e-12);
        // Minimum at 0.02: clamped to 0.1.
        assert!((cubic_minimum(1.0 - 0.04, -0.04, 1.96) - 0.1).abs() < 1e-12);
        // A rise along an ascending direction with no turning point: halfway.
        assert_eq!(cubic_minimum(1.0, 1.0, 1.0), 0.5);
    }
}
