// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Spin-free transition densities between the states of one CI space. The engine the CASSCF solved them in is gone by
// the time SI runs, and the states may come from a file, so the engine is rebuilt from what is stored with the vectors
// (space, spin, M_s, basis) and the vectors are read into it by key (`mcscf::fit_stored`, as a CASSCF seeds its first
// solve): the same route for states in memory and on file, for any number of ranks.

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::Array4D;
use aedelsten::arrays::matrix::{Matrix, MatrixView};
use ci::csf::CsfEngine;
use ci::determinant::DeterminantEngine;
use ci::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors};
use mcscf::{fit_stored, CiVectorsOnFile, StoredFit};
use runtime::budget::{Budget, Plan};
use runtime::communicator::Communicator;

/// The spin-free 1-particle transition densities `gamma^IJ_tu = <I| E_tu |J>` of every pair `I <= J` of `n_states`
/// states, in the active orbitals the vectors were solved in: slab `pair(I, J) = J (J + 1)/2 + I` of an
/// `n_act x n_act x n_pairs` array. The diagonal slabs are the states' own 1-RDMs; `gamma^JI` is the transpose of
/// `gamma^IJ`. With `spin`, the same for the spin transition densities `<I| E^alpha_tu - E^beta_tu |J>` at M_s = S
/// (what Molcas's RASSI writes as `SFS_TRANSITION_SPIN_DENSITIES`): for states of spin S > 0. Persistent,
/// `n_act^2 n_states (n_states + 1)/2` values each.
pub struct TransitionDensities {
    /// How many states.
    pub n_states: usize,
    /// The spin-free densities, slab `pair(I, J)`.
    pub gamma: Array3D<f64>,
    /// The spin densities at M_s = S, for states of spin S > 0.
    pub spin: Option<Array3D<f64>>,
}

impl TransitionDensities {
    /// The bytes `new` allocates, for memory plans.
    pub fn bytes(n_active: usize, n_states: usize, with_spin: bool) -> usize {
        let n_pairs = n_states * (n_states + 1) / 2;
        (1 + usize::from(with_spin)) * n_active * n_active * n_pairs * size_of::<f64>()
    }

    /// Zeroed, for `n_states` states over `n_active` orbitals, with spin densities if `with_spin`.
    pub fn new(n_active: usize, n_states: usize, with_spin: bool) -> TransitionDensities {
        let n_pairs = n_states * (n_states + 1) / 2;
        TransitionDensities { n_states, gamma: Array3D::new(n_active, n_active, n_pairs), spin: with_spin.then(|| Array3D::new(n_active, n_active, n_pairs)) }
    }

    /// The slab of the pair `i <= j`.
    pub fn pair(i: usize, j: usize) -> usize {
        assert!(i <= j, "pairs are stored with i <= j");
        j * (j + 1) / 2 + i
    }

    /// `gamma^ij` for `i <= j`.
    pub fn of(&self, i: usize, j: usize) -> MatrixView<'_, f64> {
        self.gamma.view_sub_matrix(TransitionDensities::pair(i, j))
    }
}

/// The transition densities between every pair of the stored roots, and for S > 0 the spin transition densities at
/// M_s = S. CSF vectors are read into an engine at M_s = S whatever M_s they were solved at (their coefficients do not
/// depend on it); determinant vectors are read in their own sector, checked to be of the run's spin (`check_spin`), and
/// carried to M_s = S by S+ or S- (`DeterminantEngine::into_ms`). One-shot setup (the engine, the vectors read by key),
/// then the pair loop (`fill`). Collective under MPI.
pub fn transition_densities(stored: &CiVectorsOnFile, comm: &Communicator, budget: &Budget) -> Result<TransitionDensities, String> {
    let n = stored.n_orbitals;
    let with_spin = stored.two_s > 0;
    let space = CiSpace::cas(stored.n_electrons, n, stored.two_s + 1)?;
    // The densities do not depend on the integrals; binding needs a Hamiltonian of the space's size, so a zero one.
    let (h, eri) = (Matrix::<f64>::new(n, n), Array4D::<f64>::new(n, n, n, n));
    let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);
    if stored.csfs {
        let mut engine = CsfEngine::new(&space, comm)?;
        let bound = engine.bind(&hamiltonian)?;
        plan_densities(stored, bound.local_dimension(), 0, with_spin, budget)?;
        let vectors = read_vectors(&bound, stored)?;
        return densities(&bound, &vectors, with_spin);
    }
    let mut engine = DeterminantEngine::new(&space.with_ms(stored.two_ms)?, CiBasis::Determinants, comm)?;
    let vectors = {
        let bound = engine.bind(&hamiltonian)?;
        let carrying = carrying_bytes(&space, stored.two_ms, space.two_ms(), stored.roots, comm)?;
        plan_densities(stored, DeterminantEngine::local_len_of(&space, comm)?, carrying, with_spin, budget)?;
        let vectors = read_vectors(&bound, stored)?;
        if with_spin {
            check_spin(&bound, &vectors, stored)?;
        }
        vectors
    };
    let (mut engine, vectors) = engine.into_ms(vectors, space.two_ms())?;
    let bound = engine.bind(&hamiltonian)?;
    densities(&bound, &vectors, with_spin)
}

/// The memory plan of `transition_densities` against `budget` less what is held (measured: the engine among it): the
/// vectors (`local` coefficients each on this rank, in the sector the densities are taken in) and the densities, and
/// `carrying` bytes while determinant vectors are carried there (`carrying_bytes`).
fn plan_densities(stored: &CiVectorsOnFile, local: usize, carrying: usize, with_spin: bool, budget: &Budget) -> Result<(), String> {
    let mut plan = Plan::new("state interaction");
    plan.persistent("CI vectors", stored.roots * local * size_of::<f64>(), format!("{} state(s)", stored.roots))
        .persistent("Transition densities", TransitionDensities::bytes(stored.n_orbitals, stored.roots, with_spin), if with_spin { "and spin densities" } else { "" });
    if carrying > 0 {
        plan.phase("change of M_s", "the vectors in two sectors", carrying, "the widest step");
    }
    let budget = budget.held_now();
    report::memory_plan(&plan, &budget);
    if !plan.fits(&budget) {
        return Err(report::memory_overrun(&plan, &budget));
    }
    Ok(())
}

/// The bytes on this rank `DeterminantEngine::into_ms` holds at its widest step when it carries `roots` vectors of
/// `space` (any M_s) from the sector `2M_s = from` to `to`: two sets of vectors, the step's two sectors. Zero when
/// there is nothing to carry. One-shot (the sectors' strings).
pub(crate) fn carrying_bytes(space: &CiSpace, from: i64, to: i64, roots: usize, comm: &Communicator) -> Result<usize, String> {
    let step = if to > from { 2 } else { -2 };
    let mut widest = 0;
    let mut two_m = from;
    while two_m != to {
        let pair = DeterminantEngine::local_len_of(&space.with_ms(two_m)?, comm)? + DeterminantEngine::local_len_of(&space.with_ms(two_m + step)?, comm)?;
        widest = widest.max(pair);
        two_m += step;
    }
    Ok(widest * roots * size_of::<f64>())
}

/// Every pair's densities of `vectors` in `bound`'s space.
fn densities<H: CiHamiltonian>(bound: &H, vectors: &CiVectors, with_spin: bool) -> Result<TransitionDensities, String> {
    let mut out = TransitionDensities::new(bound.space().n_orbitals(), vectors.len(), with_spin);
    fill(bound, vectors, &mut out)?;
    Ok(out)
}

/// Refuses `vectors` (`stored`'s roots, read into `bound`) unless each has `<S^2> = S(S+1)` for the run's S, to within
/// `1e-6`: a determinant sector holds every spin of at least |M_s|, so a run solved in determinants may have roots of
/// another spin, and the spin densities and S+ and S- assume the run's. One-shot. Collective.
pub(crate) fn check_spin<H: CiHamiltonian>(bound: &H, vectors: &CiVectors, stored: &CiVectorsOnFile) -> Result<(), String> {
    let s = stored.two_s as f64 / 2.0;
    for k in 0..vectors.len() {
        let mut norm2 = [aedelsten::arrays::vector_math::dot(vectors.col(k), vectors.col(k))];
        bound.sum_over_ranks(&mut norm2)?;
        let s2 = bound.s2(vectors.col(k))? / norm2[0];
        if (s2 - s * (s + 1.0)).abs() > 1e-6 {
            return Err(format!(
                "state interaction: root {} has <S^2> = {s2:.8}, not {} for 2S+1 = {}: the run's determinants (at 2M_s = {}) hold other spins too; solve it in CSFs",
                k + 1,
                s * (s + 1.0),
                stored.two_s + 1,
                stored.two_ms
            ));
        }
    }
    Ok(())
}

/// Every stored root as this rank's part of a vector of `bound`'s space, in its order. One-shot.
pub(crate) fn read_vectors<H: CiHamiltonian>(bound: &H, stored: &CiVectorsOnFile) -> Result<CiVectors, String> {
    let positions = match fit_stored(bound, stored)? {
        StoredFit::Positions(positions) => positions,
        StoredFit::Mismatch(reason) => return Err(format!("the CI vectors do not fit the space they name: {reason}")),
    };
    let mut vectors = CiVectors::with_capacity(positions.len(), stored.roots);
    let mut local = vec![0.0; positions.len()];
    for k in 0..stored.roots {
        let root = stored.root(k);
        for (v, &i) in local.iter_mut().zip(&positions) {
            *v = root[i];
        }
        vectors.push(&local);
    }
    Ok(vectors)
}

/// The pair loop: every slab of `out` (and of its spin densities, if it has them) from `vectors` (`out.n_states` of
/// them), in place, in storage order. A hot path (once per pair of states): it allocates nothing (tested:
/// `the_pair_loop_allocates_nothing`).
pub(crate) fn fill<H: CiHamiltonian>(bound: &H, vectors: &CiVectors, out: &mut TransitionDensities) -> Result<(), String> {
    let n_states = out.n_states;
    let mut slabs = out.gamma.iter_mut();
    let mut spin_slabs = out.spin.as_mut().map(|spin| spin.iter_mut());
    for j in 0..n_states {
        for i in 0..=j {
            let mut slab = slabs.next().expect("one slab per pair");
            match spin_slabs.as_mut() {
                Some(spin) => bound.rdm1_spin(vectors.col(i), vectors.col(j), &mut slab, &mut spin.next().expect("one spin slab per pair"))?,
                None => bound.rdm12(vectors.col(i), vectors.col(j), &mut slab, None)?,
            }
        }
    }
    Ok(())
}
