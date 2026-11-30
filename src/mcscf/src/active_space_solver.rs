// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// What an MCSCF needs from the method that solves the active-space problem, and nothing more: for an active-space
// Hamiltonian `H = core + sum h_tu E_tu + 1/2 sum (tu|vw) (E_tu E_vw - delta_uv E_tw)`, the states' energies and
// their weighted average 1- and 2-RDMs. The orbital optimization (`orbital_optimization.rs`) is written against this
// trait only, so the solver can be the CI of this crate's engines (`CiSolver`, which makes the method CASSCF) or
// another, such as DMRG or a selected CI, without touching the optimization.

use std::ops::Range;

use aedelsten::arrays::array3d::{Array3D, Array3DTrait};
use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut, Array4DView};
use aedelsten::arrays::matrix::{Matrix, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;
use ci::davidson::{davidson_into, DavidsonResult, DavidsonSettings, DavidsonVectors};
use ci::{ActiveHamiltonian, CiEngine, CiHamiltonian, CiVectors};

use runtime::budget::{Budget, Plan};

use crate::casci::{root, settings, CasciParameters, CasciRoot};

/// One solve: the weighted average energy, whether the solver converged, and its iterations (for the report).
#[derive(Debug, Clone, Copy)]
pub struct SolverStep {
    /// The weighted average energy.
    pub energy: f64,
    /// Converged to the accuracy asked for (`Accuracy`, else the solver's own).
    pub converged: bool,
    /// Iterations taken.
    pub iterations: usize,
    /// The residual threshold the solve was run to.
    pub residual_threshold: f64,
}

/// How far one solve goes when that is less than the solver's own settings: a residual threshold and an iteration cap
/// (the early macro-iterations of an orbital optimization, whose step needs no more).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Accuracy {
    /// The residual threshold.
    pub residual_threshold: f64,
    /// The iteration cap.
    pub max_iterations: usize,
}

/// What one state of a solve is, for the final report, the properties and the orbital file: its 1-RDM, its spin density
/// (alpha minus beta, both n_act x n_act in the solve's active orbitals) and its largest basis-function coefficients.
#[derive(Debug, Clone)]
pub struct StateAnalysis {
    /// The 1-RDM.
    pub gamma: Matrix<f64>,
    /// The spin density, alpha minus beta.
    pub spin_gamma: Matrix<f64>,
    /// The largest basis-function coefficients, largest first.
    pub leading: Vec<ci::Contribution>,
}

/// A solve's CI vectors over the whole space, for the orbital file and to seed a later solve: every root's coefficients
/// (`coefficients`, root after root, `dimension` each) and what each basis function is (`keys`, three integers per
/// function: `CiHamiltonian::basis_keys`), in the order gathered from the ranks; a reader matches by key, so that order
/// does not matter.
#[derive(Debug, Clone, PartialEq)]
pub struct CiVectorsOnFile {
    /// CSFs (true) or determinants.
    pub csfs: bool,
    /// The spin, `2S`.
    pub two_s: usize,
    /// The determinant sector, `2 M_s`.
    pub two_ms: i64,
    /// The active electrons.
    pub n_electrons: usize,
    /// The active orbitals.
    pub n_orbitals: usize,
    /// The roots stored.
    pub roots: usize,
    /// The space's dimension, the length of each root.
    pub dimension: usize,
    /// The basis functions, three integers each.
    pub keys: Vec<u64>,
    /// The roots' coefficients, root after root.
    pub coefficients: Vec<f64>,
}

impl CiVectorsOnFile {
    /// Root `k`'s coefficients, in the stored order.
    pub fn root(&self, k: usize) -> &[f64] {
        &self.coefficients[k * self.dimension..(k + 1) * self.dimension]
    }
}

/// How stored vectors map onto an engine's space (`fit_stored`).
pub enum StoredFit {
    /// For each of this rank's basis functions, in local order, its position in the stored vectors.
    Positions(Vec<usize>),
    /// Why they do not fit: another basis, spin, M_s or active space, or a function missing.
    Mismatch(String),
}

/// Matches `stored` to the space of `bound` by key, so a vector can be read into this rank's part in the engine's
/// order. CSF vectors fit a space of any M_s: a CSF's coefficient and key (configuration and coupling path) do not
/// depend on M_s, only its expansion in determinants does; determinant vectors need the same sector. Every rank gets
/// the same verdict (the missing functions are summed over the ranks first). One-shot; it allocates. Collective.
pub fn fit_stored<H: CiHamiltonian>(bound: &H, stored: &CiVectorsOnFile) -> Result<StoredFit, String> {
    let space = bound.space();
    let csfs = bound.basis() == ci::CiBasis::Csfs;
    // CSFs: M_s is free (compared as the space's own).
    let stored_ms = if csfs && stored.csfs { space.two_ms() } else { stored.two_ms };
    let here = (csfs, space.two_s(), space.two_ms(), space.n_electrons(), space.n_orbitals(), bound.dimension());
    let there = (stored.csfs, stored.two_s, stored_ms, stored.n_electrons, stored.n_orbitals, stored.dimension);
    if here != there {
        let describe = |(c, s, m, e, o, d): (bool, usize, i64, usize, usize, usize)| format!("{} of 2S = {s}, 2M_s = {m}, CAS({e},{o}), dimension {d}", if c { "CSFs" } else { "determinants" });
        return Ok(StoredFit::Mismatch(format!("it holds {}; this space needs {}", describe(there), describe(here))));
    }
    let position: std::collections::HashMap<[u64; 3], usize> = stored.keys.chunks_exact(3).enumerate().map(|(i, k)| ([k[0], k[1], k[2]], i)).collect();
    let mut keys = vec![0u64; 3 * bound.local_dimension()];
    bound.basis_keys(&mut keys)?;
    let where_stored: Vec<Option<usize>> = keys.chunks_exact(3).map(|key| position.get(&[key[0], key[1], key[2]]).copied()).collect();
    let mut missing = [where_stored.iter().filter(|i| i.is_none()).count() as f64];
    bound.sum_over_ranks(&mut missing)?;
    if missing[0] > 0.0 {
        return Ok(StoredFit::Mismatch(format!("{} basis functions of this space are not on file", missing[0])));
    }
    Ok(StoredFit::Positions(where_stored.into_iter().map(|i| i.expect("checked above")).collect()))
}

/// What an MCSCF needs from the method that solves its active-space problem (module comment).
pub trait ActiveSpaceSolver {
    /// Solves the active-space problem in `hamiltonian` (warm-started from the previous solve where the solver can),
    /// keeping the states and their weighted average RDMs until the next call: to `accuracy` where given and looser
    /// than the solver's own settings, else to those. Collective under MPI.
    fn solve(&mut self, hamiltonian: &ActiveHamiltonian<'_>, accuracy: Option<Accuracy>) -> Result<SolverStep, String>;
    /// The weighted average 1-RDM `gamma_tu = <E_tu>` (n_act x n_act) of the last solve.
    fn gamma(&self) -> &Matrix<f64>;
    /// The weighted average 2-RDM `Gamma_tuvw = <E_tu E_vw - delta_uv E_tw>` (n_act^4) of the last solve.
    fn big_gamma(&self) -> &Array4D<f64>;
    /// The states of the last solve, for the report and the result: energy, <S^2>, natural occupations.
    fn states(&self) -> Vec<CasciRoot>;
    /// What it is, for the report ("CI, CSFs", ...).
    fn describe(&self) -> String;
    /// An upper bound on the energy of the first root above the last solve's states (an extra root's Ritz value),
    /// `None` when the solver has none.
    fn next_root_energy(&self) -> Option<f64> {
        None
    }
    /// The normalized state-averaging weights, one per state.
    fn state_weights(&self) -> &[f64];
    /// The last solve's vectors over the whole space with their keys (`CiVectorsOnFile`), gathered from the ranks;
    /// `None` for a solver without CI vectors. Once, at the end; it allocates (about the space's dimension per root on
    /// every rank). Collective.
    fn export(&mut self, hamiltonian: &ActiveHamiltonian<'_>) -> Result<Option<CiVectorsOnFile>, String>;
    /// Takes stored vectors as the next solve's warm start, matched by key. `Ok(None)` when taken; `Ok(Some(reason))`
    /// when they do not fit this space (another basis, spin, M_s or active space, or a function missing). Collective.
    fn seed(&mut self, hamiltonian: &ActiveHamiltonian<'_>, stored: &CiVectorsOnFile) -> Result<Option<String>, String>;
    /// Every state of the last solve, analysed in `hamiltonian` (the one it was solved in): its densities and its
    /// `count` largest coefficients. Once, at the end of a run; it may allocate. Collective under MPI.
    fn analyse(&mut self, hamiltonian: &ActiveHamiltonian<'_>, count: usize) -> Result<Vec<StateAnalysis>, String>;
    /// The last solve's roots rotated within `alignment`'s levels (`components::align`; every rank the same), their
    /// energies, <S^2> and 1-RDMs with them; the weighted averages are unchanged (rotations within levels of equal
    /// weight). Once, at the end, before `analyse` and `export`. Collective under MPI.
    fn rotate_roots(&mut self, hamiltonian: &ActiveHamiltonian<'_>, alignment: &crate::components::Alignment) -> Result<(), String>;
    /// Each environment's roots in their own Hamiltonian: the environments are `environments()`, ranges of roots (with
    /// a point group the degenerate levels, else one root each); environment e's roots are those of its range, by
    /// energy order, of `hamiltonian` plus its one-electron shift (`core_shifts[e]` on the core energy, slab e of
    /// `h_shifts`, n_act x n_act x environments, on h; empty: no shift). The states, the weighted average RDMs and the
    /// energy (each root's eigenvalue in its environment's Hamiltonian) as `solve` keeps them. The first call starts
    /// from a plain `solve` in `hamiltonian`, whose roots decide the environments. Needs `enable_specific` first.
    /// Collective under MPI.
    fn solve_specific(&mut self, hamiltonian: &ActiveHamiltonian<'_>, core_shifts: &[f64], h_shifts: &Array3D<f64>, accuracy: Option<Accuracy>) -> Result<SolverStep, String>;
    /// Every root's 1-RDM of the last solve.
    fn root_gammas(&self) -> &[Matrix<f64>];
    /// The environments of `solve_specific`, ranges of roots (empty before its first call).
    fn environments(&self) -> &[Range<usize>];
}

/// The state-specific solves of a `CiSolver` (`solve_specific`): the roots of an environment ending at root k are
/// solved as the lowest k + 1 roots of its Hamiltonian, so per root k a Davidson vectors and result for k + 1 roots and
/// its warm start, of which those that end an environment are used; an n_act^2 Hamiltonian. Allocated once
/// (`enable_specific`): about roots^2 / 2 times the plain solver's vectors.
struct SpecificSolves {
    /// One environment per degenerate level (with a point group) rather than per root.
    by_level: bool,
    environments: Vec<Range<usize>>,
    settings: Vec<DavidsonSettings>,
    davidson_by_slot: Vec<DavidsonVectors>,
    found: Vec<DavidsonResult>,
    warm: Vec<CiVectors>,
    h: Matrix<f64>,
}

/// `settings` to `accuracy` where that is looser.
fn with_accuracy(settings: &DavidsonSettings, accuracy: Option<Accuracy>) -> DavidsonSettings {
    match accuracy {
        Some(a) => DavidsonSettings {
            residual_threshold: a.residual_threshold.max(settings.residual_threshold),
            max_iterations: a.max_iterations.min(settings.max_iterations),
            ..settings.clone()
        },
        None => settings.clone(),
    }
}

/// The CI of this crate's engines as the active-space solver: Davidson on the engine (CSFs or determinants), `roots`
/// roots with their state-averaging weights, warm-started from the previous solve's Ritz vectors (the extra roots'
/// too, so the warm start is complete and needs no explicit subspace). Every buffer is allocated in `new`: a solve
/// allocates nothing (tested: `macro_iterations_allocate_nothing`).
pub struct CiSolver<E: CiEngine> {
    engine: E,
    settings: DavidsonSettings,
    weights: Vec<f64>,
    dimension: usize,
    davidson: DavidsonVectors,
    found: DavidsonResult,
    /// The previous solve's Ritz vectors, wanted and extra roots, for the warm start (empty before the first).
    warm: CiVectors,
    energies: Vec<f64>,
    gammas: Vec<Matrix<f64>>,
    s2: Vec<f64>,
    gamma: Matrix<f64>,
    big_gamma: Array4D<f64>,
    big_scratch: Array4D<f64>,
    specific: Option<SpecificSolves>,
}

impl<E: CiEngine> CiSolver<E> {
    /// For the roots and weights of `params` (the roots capped at the CI space's dimension, with a warning), the CI
    /// space of `engine`, `n_active` active orbitals; `hamiltonian` (any active-space Hamiltonian of these sizes) only
    /// to learn the dimension.
    pub fn new(mut engine: E, params: &CasciParameters, n_active: usize, hamiltonian: &ActiveHamiltonian<'_>) -> Result<CiSolver<E>, String> {
        let (dimension, local) = {
            let bound = engine.bind(hamiltonian)?;
            (bound.dimension(), bound.local_dimension())
        };
        let roots = params.roots.min(dimension);
        if roots < params.roots {
            report::warn(format!("asked for {} roots of a CI space of dimension {dimension}; computing {roots}", params.roots));
        }
        let weights = params.state_weights(roots)?;
        let settings = settings(params, roots);
        let davidson = DavidsonVectors::new(&engine.bind(hamiltonian)?, &settings)?;
        let warm = CiVectors::with_capacity(local, davidson.roots_solved());
        let square = || Matrix::<f64>::new(n_active, n_active);
        Ok(CiSolver {
            engine,
            settings,
            weights,
            dimension,
            davidson,
            found: DavidsonResult::with_capacity(local, roots),
            warm,
            energies: vec![0.0; roots],
            gammas: (0..roots).map(|_| square()).collect(),
            s2: vec![0.0; roots],
            gamma: square(),
            big_gamma: Array4D::new(n_active, n_active, n_active, n_active),
            big_scratch: Array4D::new(n_active, n_active, n_active, n_active),
            specific: None,
        })
    }

    /// Makes room for `solve_specific` (`SpecificSolves`), for the roots and settings of `params`, one environment per
    /// degenerate level if `by_level` (with a point group), else per root; `hamiltonian` (any of these sizes) only
    /// binds the engine. Once, before the first solve. Returns the bytes allocated.
    pub fn enable_specific(&mut self, params: &CasciParameters, hamiltonian: &ActiveHamiltonian<'_>, by_level: bool) -> Result<usize, String> {
        let roots = self.energies.len();
        let n_active = self.gamma.rows();
        let bound = self.engine.bind(hamiltonian)?;
        let local = bound.local_dimension();
        let settings: Vec<DavidsonSettings> = (1..=roots).map(|k| settings(params, k)).collect();
        let davidson_by_slot = settings.iter().map(|s| DavidsonVectors::new(&bound, s)).collect::<Result<Vec<_>, _>>()?;
        let found: Vec<DavidsonResult> = (1..=roots).map(|k| DavidsonResult::with_capacity(local, k)).collect();
        let warm: Vec<CiVectors> = davidson_by_slot.iter().map(|w| CiVectors::with_capacity(local, w.roots_solved())).collect();
        let vectors = found.iter().map(|f| f.vectors.capacity()).sum::<usize>() + warm.iter().map(|w| w.capacity()).sum::<usize>();
        let bytes = davidson_by_slot.iter().map(|w| w.memory_bytes()).sum::<usize>() + (vectors + n_active * n_active) * size_of::<f64>();
        self.specific = Some(SpecificSolves { by_level, environments: Vec::with_capacity(roots), settings, davidson_by_slot, found, warm, h: Matrix::new(n_active, n_active) });
        Ok(bytes)
    }

    /// The normalized state-averaging weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// What `new` allocates for `params` (its Davidson subspace per root a knob, from 3 up to `params`'), for memory
    /// plans before it is made: `[least, chosen, preferred]` bytes, the chosen the largest subspace whose solver fits
    /// `available` bytes (the least if none does), and that subspace per root.
    pub fn memory(engine: &mut E, params: &CasciParameters, n_active: usize, hamiltonian: &ActiveHamiltonian<'_>, available: usize) -> Result<([usize; 3], usize), String> {
        let (dimension, local, ranks) = {
            let bound = engine.bind(hamiltonian)?;
            (bound.dimension(), bound.local_dimension(), bound.ranks())
        };
        let roots = params.roots.min(dimension);
        let bytes = |per_root: usize| -> usize {
            let settings = settings(&CasciParameters { subspace_per_root: per_root, ..params.clone() }, roots);
            let solved = (roots + settings.extra_roots).min(dimension);
            let f64s = (roots + solved) * local + 4 * roots + (roots + 1) * n_active * n_active + 2 * n_active.pow(4);
            DavidsonVectors::bytes(dimension, local, ranks, &settings) + f64s * size_of::<f64>()
        };
        let preferred = params.subspace_per_root.max(3);
        let chosen = (3..=preferred).rev().find(|&k| bytes(k) <= available).unwrap_or(3);
        Ok(([bytes(3), bytes(chosen), bytes(preferred)], chosen))
    }

    /// Bytes held: the Davidson vectors, the result and warm-start vectors, the densities.
    pub fn memory_bytes(&self) -> usize {
        let f64s = self.found.vectors.capacity() + self.warm.capacity() + self.found.energies.capacity() + self.found.residual_norms.capacity() + self.energies.capacity() + self.s2.capacity();
        let matrices = self.gammas.iter().chain([&self.gamma]).map(|g| g.get_data().len()).sum::<usize>() + self.big_gamma.get_data().len() + self.big_scratch.get_data().len();
        self.davidson.memory_bytes() + (f64s + matrices) * size_of::<f64>()
    }
}

/// The CI's knobs added to `plan` (which holds the stage's other items), against `budget` less what is held now: the
/// solver with its Davidson subspace per root (`CiSolver::memory`: as many as fit, 3 at least, `params`' at most) and
/// the engine's vectors per pass (`engine` built with one, the scratch beyond it; the engine's preferred at most).
/// Davidson gives way first, the passes only if its least does not fit. Printed, refused if even the least does not
/// fit; else `engine` is grown to the passes chosen and `params` come back with the subspace chosen. Shared by the
/// CASSCF's solver and the CASCI.
pub fn plan_ci<E: CiEngine>(engine: &mut E, params: &CasciParameters, n_active: usize, hamiltonian: &ActiveHamiltonian<'_>, mut plan: Plan, budget: &Budget) -> Result<CasciParameters, String> {
    let budget = budget.held_now();
    let available = budget.available().saturating_sub(plan.persistent_bytes());
    let (one, preferred_passes) = (engine.pass_bytes(1), engine.preferred_vectors_per_pass());
    let extras: Vec<usize> = (0..=preferred_passes).map(|k| engine.pass_bytes(k).saturating_sub(one)).collect();
    let extra = |k: usize| extras[k];
    let (least, _) = CiSolver::memory(engine, params, n_active, hamiltonian, 0)?;
    let passes = if extra(preferred_passes) + least[0] <= available {
        preferred_passes
    } else {
        (1..preferred_passes).rev().find(|&k| extra(k) + least[0] <= available).unwrap_or(1)
    };
    let (sizes, per_root) = CiSolver::memory(engine, params, n_active, hamiltonian, available.saturating_sub(extra(passes)))?;
    let note = if per_root < params.subspace_per_root { format!("Davidson {per_root} vectors per root: {} would need {}", params.subspace_per_root, report::bytes(sizes[2])) } else { format!("Davidson {per_root} vectors per root") };
    plan.persistent_knob("CI solver", sizes, note);
    let vectors = if passes == 1 { "vector" } else { "vectors" };
    let note = if passes < preferred_passes { format!("{passes} {vectors} per pass: {preferred_passes} would need {}", report::bytes(extra(preferred_passes))) } else { format!("{passes} {vectors} per pass") };
    plan.persistent_knob("CI passes", [0, extra(passes), extra(preferred_passes)], note);
    report::memory_plan(&plan, &budget);
    if !plan.fits(&budget) {
        return Err(report::memory_overrun(&plan, &budget));
    }
    engine.set_vectors_per_pass(passes)?;
    Ok(CasciParameters { subspace_per_root: per_root, ..params.clone() })
}

impl<E: CiEngine> ActiveSpaceSolver for CiSolver<E> {
    fn solve(&mut self, hamiltonian: &ActiveHamiltonian<'_>, accuracy: Option<Accuracy>) -> Result<SolverStep, String> {
        let bound = self.engine.bind(hamiltonian)?;
        let guess = (!self.warm.is_empty()).then_some(&self.warm);
        let settings = with_accuracy(&self.settings, accuracy);
        davidson_into(&bound, &settings, guess, &mut self.davidson, &mut self.found)?;
        // The warm start of the next solve: every root solved for.
        self.warm.truncate(0);
        for k in 0..self.davidson.roots_solved() {
            self.warm.push(self.davidson.ritz_vector(k));
        }
        let found = &self.found;
        self.gamma.get_data_mut().fill(0.0);
        self.big_gamma.get_data_mut().fill(0.0);
        let per_root = self.gammas.iter_mut().zip(self.s2.iter_mut()).zip(&self.weights).zip(self.energies.iter_mut());
        for (k, (((root_gamma, s2), &w), energy)) in per_root.enumerate() {
            let x = found.vectors.col(k);
            *energy = found.energies[k];
            *s2 = bound.s2(x)?;
            let (n, m) = (root_gamma.rows(), root_gamma.cols());
            bound.rdm12(x, x, &mut MatrixViewMut::new(n, m, root_gamma.get_data_mut()), Some(&mut self.big_scratch.view_mut()))?;
            self.gamma.add_scaled_in_place(root_gamma, w);
            vector_math::add_scaled_in_place(self.big_gamma.get_data_mut(), self.big_scratch.get_data(), w);
        }
        Ok(SolverStep {
            energy: vector_math::dot(&self.energies, &self.weights),
            converged: found.converged,
            iterations: found.iterations,
            residual_threshold: settings.residual_threshold,
        })
    }

    fn gamma(&self) -> &Matrix<f64> {
        &self.gamma
    }

    fn big_gamma(&self) -> &Array4D<f64> {
        &self.big_gamma
    }

    fn states(&self) -> Vec<CasciRoot> {
        self.energies.iter().zip(&self.s2).zip(&self.gammas).map(|((&e, &s2), gamma)| root(e, s2, gamma, None)).collect()
    }

    fn next_root_energy(&self) -> Option<f64> {
        self.found.next_energy
    }

    fn describe(&self) -> String {
        let basis = if self.engine.basis() == ci::CiBasis::Csfs { "CSFs" } else { "determinants" };
        format!("CI ({basis}), dimension {}, {} root(s)", self.dimension, self.energies.len())
    }

    fn state_weights(&self) -> &[f64] {
        &self.weights
    }

    fn export(&mut self, hamiltonian: &ActiveHamiltonian<'_>) -> Result<Option<CiVectorsOnFile>, String> {
        if self.warm.is_empty() {
            return Err("no CI solve to export".to_string());
        }
        let bound = self.engine.bind(hamiltonian)?;
        gather_vectors(&bound, &self.found.vectors, self.found.vectors.len(), self.dimension).map(Some)
    }

    fn seed(&mut self, hamiltonian: &ActiveHamiltonian<'_>, stored: &CiVectorsOnFile) -> Result<Option<String>, String> {
        let bound = self.engine.bind(hamiltonian)?;
        // Every rank takes them, or none.
        let positions = match fit_stored(&bound, stored)? {
            StoredFit::Positions(positions) => positions,
            StoredFit::Mismatch(reason) => return Ok(Some(reason)),
        };
        self.warm.truncate(0);
        let mut vector = vec![0.0; positions.len()];
        for k in 0..stored.roots.min(self.davidson.roots_solved()) {
            let root = stored.root(k);
            for (v, &i) in vector.iter_mut().zip(&positions) {
                *v = root[i];
            }
            self.warm.push(&vector);
        }
        Ok(None)
    }

    fn analyse(&mut self, hamiltonian: &ActiveHamiltonian<'_>, count: usize) -> Result<Vec<StateAnalysis>, String> {
        if self.warm.is_empty() {
            return Err("no CI solve to analyse".to_string());
        }
        let vectors = &self.found.vectors;
        let bound = self.engine.bind(hamiltonian)?;
        let n = self.gamma.rows();
        let mut states = Vec::with_capacity(self.gammas.len());
        for (k, gamma) in self.gammas.iter().enumerate() {
            let x = vectors.col(k);
            let mut spin_gamma = Matrix::<f64>::new(n, n);
            bound.spin_density(x, x, &mut spin_gamma.view_mut())?;
            states.push(StateAnalysis { gamma: gamma.clone(), spin_gamma, leading: bound.leading(x, count)? });
        }
        Ok(states)
    }

    fn rotate_roots(&mut self, hamiltonian: &ActiveHamiltonian<'_>, alignment: &crate::components::Alignment) -> Result<(), String> {
        if !alignment.rotates() {
            return Ok(());
        }
        let roots = self.energies.len();
        let local = self.found.vectors.local_len();
        alignment.rotate(self.found.vectors.cols_mut(0..roots), local);
        alignment.rotate_energies(&mut self.energies);
        let bound = self.engine.bind(hamiltonian)?;
        for k in alignment.rotated_roots() {
            let x = self.found.vectors.col(k);
            self.s2[k] = bound.s2(x)?;
            let gamma = &mut self.gammas[k];
            let (n, m) = (gamma.rows(), gamma.cols());
            bound.rdm12(x, x, &mut MatrixViewMut::new(n, m, gamma.get_data_mut()), None)?;
        }
        Ok(())
    }

    fn solve_specific(&mut self, hamiltonian: &ActiveHamiltonian<'_>, core_shifts: &[f64], h_shifts: &Array3D<f64>, accuracy: Option<Accuracy>) -> Result<SolverStep, String> {
        let Some(specific) = self.specific.as_ref() else {
            return Err("state-specific solves were not enabled (enable_specific)".to_string());
        };
        if specific.environments.is_empty() {
            self.solve(hamiltonian, accuracy)?;
            let levels = crate::components::degenerate_levels(&self.energies, &self.weights)?;
            let specific = self.specific.as_mut().expect("checked above");
            if specific.by_level {
                specific.environments = levels;
            } else {
                if let Some(level) = levels.iter().find(|level| level.len() > 1) {
                    report::warn(format!(
                        "state-specific polarization without a point group: roots {}-{} are degenerate, each polarizes its own environment (they may swap and not converge; with symmetry a level shares one)",
                        level.start + 1,
                        level.end
                    ));
                }
                specific.environments = (0..self.energies.len()).map(|k| k..k + 1).collect();
            }
        }
        let CiSolver { engine, weights, found, warm, energies, gammas, s2, gamma, big_gamma, big_scratch, specific, .. } = self;
        let specific = specific.as_mut().expect("checked above");
        gamma.get_data_mut().fill(0.0);
        big_gamma.get_data_mut().fill(0.0);
        let (mut converged, mut iterations, mut residual_threshold) = (true, 0, 0.0f64);
        let n_active = gamma.rows();
        let eri = &hamiltonian.eri;
        let shifted = !core_shifts.is_empty();
        for (e, roots) in specific.environments.iter().enumerate() {
            specific.h.get_data_mut().copy_from_slice(hamiltonian.h.get_data());
            let core = if shifted {
                let h_shift = h_shifts.iter().nth(e).ok_or("solve_specific: fewer shifts than environments")?;
                vector_math::add_scaled_in_place(specific.h.get_data_mut(), h_shift.get_data(), 1.0);
                hamiltonian.core + core_shifts[e]
            } else {
                hamiltonian.core
            };
            let own = ActiveHamiltonian::from_views(core, MatrixView::new(n_active, n_active, specific.h.get_data()), Array4DView::new(eri.dim0(), eri.dim1(), eri.dim2(), eri.dim3(), eri.get_data()));
            let bound = engine.bind(&own)?;
            // The lowest roots up to this environment's last.
            let slot = roots.end - 1;
            let settings = with_accuracy(&specific.settings[slot], accuracy);
            residual_threshold = residual_threshold.max(settings.residual_threshold);
            let guess = if specific.warm[slot].is_empty() { warm as &CiVectors } else { &specific.warm[slot] };
            let result = &mut specific.found[slot];
            davidson_into(&bound, &settings, Some(guess), &mut specific.davidson_by_slot[slot], result)?;
            specific.warm[slot].truncate(0);
            for j in 0..specific.davidson_by_slot[slot].roots_solved() {
                specific.warm[slot].push(specific.davidson_by_slot[slot].ritz_vector(j));
            }
            for k in roots.clone() {
                let x = result.vectors.col(k);
                energies[k] = result.energies[k];
                s2[k] = bound.s2(x)?;
                let root_gamma = &mut gammas[k];
                let (n, m) = (root_gamma.rows(), root_gamma.cols());
                bound.rdm12(x, x, &mut MatrixViewMut::new(n, m, root_gamma.get_data_mut()), Some(&mut big_scratch.view_mut()))?;
                gamma.add_scaled_in_place(root_gamma, weights[k]);
                vector_math::add_scaled_in_place(big_gamma.get_data_mut(), big_scratch.get_data(), weights[k]);
                // The solver's own roots are these (the analysis and the file read them).
                found.vectors.col_mut(k).copy_from_slice(x);
                found.energies[k] = energies[k];
            }
            converged &= result.converged;
            iterations += result.iterations;
        }
        Ok(SolverStep { energy: vector_math::dot(energies, weights), converged, iterations, residual_threshold })
    }

    fn root_gammas(&self) -> &[Matrix<f64>] {
        &self.gammas
    }

    fn environments(&self) -> &[Range<usize>] {
        self.specific.as_ref().map_or(&[], |s| &s.environments)
    }
}

/// The first `roots` of `vectors` (each rank's part, in `bound`'s basis) over the whole space of `dimension` with their
/// keys, gathered onto every rank. It allocates (about the space's dimension per root on every rank). Collective.
pub fn gather_vectors<H: CiHamiltonian>(bound: &H, vectors: &CiVectors, roots: usize, dimension: usize) -> Result<CiVectorsOnFile, String> {
    const EXACT: u64 = 1 << 53;
    let (local, ranks) = (bound.local_dimension(), bound.ranks());
    // Every rank's length, then each part padded to the longest for one gather.
    let mut lengths = vec![0.0; ranks];
    bound.gather_from_ranks(&[local as f64], &mut lengths)?;
    let longest = lengths.iter().fold(0.0f64, |m, &x| m.max(x)) as usize;
    let mut keys = vec![0u64; 3 * local];
    bound.basis_keys(&mut keys)?;
    if keys.iter().any(|&k| k >= EXACT) {
        return Err("a basis function's key does not fit exactly in a double".to_string());
    }
    let gather = |values: &[f64], width: usize| -> Result<Vec<f64>, String> {
        let mut padded = vec![0.0; width * longest];
        padded[..values.len()].copy_from_slice(values);
        let mut all = vec![0.0; width * longest * ranks];
        bound.gather_from_ranks(&padded, &mut all)?;
        Ok(all.chunks_exact(width * longest).zip(&lengths).flat_map(|(part, &n)| part[..width * n as usize].to_vec()).collect())
    };
    let keys: Vec<u64> = gather(&keys.iter().map(|&k| k as f64).collect::<Vec<f64>>(), 3)?.iter().map(|&k| k as u64).collect();
    let mut coefficients = Vec::with_capacity(roots * dimension);
    for k in 0..roots {
        coefficients.extend(gather(vectors.col(k), 1)?);
    }
    let space = bound.space();
    Ok(CiVectorsOnFile {
        csfs: bound.basis() == ci::CiBasis::Csfs,
        two_s: space.two_s(),
        two_ms: space.two_ms(),
        n_electrons: space.n_electrons(),
        n_orbitals: space.n_orbitals(),
        roots,
        dimension,
        keys,
        coefficients,
    })
}
