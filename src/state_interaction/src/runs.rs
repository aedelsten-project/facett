// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// States of several runs: CASSCF runs of the same molecule and electron count, each with
// its own orbitals: one per spin (an SA-CASSCF reaches one multiplicity), or several of one spin. Each run's states are
// orthonormal eigenstates of its own CI; states of different runs are not orthogonal to each other. Every pair of runs
// is biorthonormalized (biorth.rs) and its CI vectors counter-transformed; then
//
// - runs of the same spin: the overlap, the Hamiltonian and the one-particle transition densities between their states
//   (between.rs), and for S > 0 the reduced triplet densities;
// - runs whose spins differ by one: the reduced triplet densities (ci::spin_coupling) only (the spin-free H, S and
//   dipole vanish between different spins).
//
// The spin-free states of each spin are the solutions of `H c = S c E` over all runs' states of that spin, with near-
// linear dependencies dropped; with SOC, the SO states those of `(H_sf + H_SO) c = S c E` over all runs' states times
// their M_s components, so the SO problem needs no intermediate change of basis. Properties go through the same
// non-orthogonal basis (`C^dagger M C` with `C^dagger S C = 1`).

use std::collections::HashMap;

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::Array4D;
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixViewMut, SplitComplexMatrix};
use ci::csf::CsfEngine;
use ci::determinant::DeterminantEngine;
use ci::spin_coupling::{reduced_triplet_density, reduced_triplet_density_of_determinants};
use ci::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors};
use runtime::communicator::Communicator;

use crate::between::{between_runs, BetweenRuns, PairIntegrals};
use crate::environment::{pair_response, EnvironmentResponse, InductionCouplings, PairBasis};
use crate::biorth::{biorthonormalize, counter_transform, Biorthonormal};
use crate::soc::{generalized_real, so_dipoles, so_offsets, so_spin_free, so_triplet_coupling, SpinFreeState, SpinOrbitStates};
use crate::transition::{carrying_bytes, check_spin, read_vectors};
use crate::{run_one, DipoleIntegrals, Energies, OneRun, StateInteractionParameters, StateInteractionResult, TransitionDensities};
use properties::OneElectronOperator;

/// What runs of the same spin need besides their states: the AO one-electron Hamiltonian, the scalar energy (nuclear
/// repulsion and the like), and the two-electron integrals between two runs' orbitals.
pub struct SameSpinIntegrals<'a> {
    /// The AO one-electron Hamiltonian.
    pub h1: &'a Matrix<f64>,
    /// The scalar energy (nuclear repulsion and the like).
    pub scalar_energy: f64,
    /// The two-electron integrals between two runs' orbitals.
    pub integrals: &'a mut dyn PairIntegrals,
}

/// The spin-free states of one spin over several runs (`H c = S c E`): their energies, how many directions were
/// dropped.
pub struct SpinFreeOfSpin {
    /// The spin, `2S`.
    pub two_s: usize,
    /// The states' energies, ascending.
    pub energies: Vec<f64>,
    /// How many directions were dropped as near-linear dependencies.
    pub dropped: usize,
}

/// What the SI of several runs found: each run's own SI, the spin-free states of each spin over all runs, with a
/// polarizable environment its response to the spin-free transitions of the ground state's spin, and with SOC the SO
/// states of all of them (their environment response among them).
pub struct SeveralRunsResult {
    /// Each run's own SI.
    pub runs: Vec<StateInteractionResult>,
    /// The spin-free states of each spin over all runs.
    pub spin_free: Vec<SpinFreeOfSpin>,
    /// With a polarizable environment, its response to the spin-free transitions of the ground state's spin.
    pub environment: Option<EnvironmentResponse>,
    /// With SOC, the SO states of all runs.
    pub spin_orbit: Option<SpinOrbitStates>,
}

/// The doubly occupied and active orbital counts of a run (frozen and inactive are both doubly occupied here).
fn spaces(type_indices: &[char]) -> (usize, usize) {
    (type_indices.iter().filter(|&&t| t == 'F' || t == 'I').count(), type_indices.iter().filter(|&&t| t == '2').count())
}

/// What two runs' states give each other in their biorthonormal orbitals: for one spin the overlap, Hamiltonian and
/// densities (`between`), for spins the spin-orbit coupling connects the reduced triplet densities (`triplet`, slab
/// `i + n_a j` between state i of the first run, the bra, and state j of the second).
struct Coupling {
    between: Option<BetweenRuns>,
    triplet: Option<Array3D<f64>>,
}

/// The reduced triplet densities between every state of one run and every state of another, both engines at one M_s,
/// in either basis (`ci::spin_coupling`).
trait TripletDensities: CiEngine + Sized {
    /// Into `out` (slab `i + n_a j`, n_act x n_act): the density between `vectors_a`'s state i and `vectors_b`'s state
    /// j.
    fn triplet_densities(a: &mut Self, vectors_a: &CiVectors, b: &mut Self, vectors_b: &CiVectors, out: &mut Array3D<f64>) -> Result<(), String>;
}

/// A zero Hamiltonian over `n` active orbitals: binding an engine needs one, densities do not use it.
fn zero_integrals(n: usize) -> (Matrix<f64>, Array4D<f64>) {
    (Matrix::<f64>::new(n, n), Array4D::<f64>::new(n, n, n, n))
}

impl TripletDensities for CsfEngine {
    fn triplet_densities(a: &mut Self, vectors_a: &CiVectors, b: &mut Self, vectors_b: &CiVectors, out: &mut Array3D<f64>) -> Result<(), String> {
        let (h, eri) = zero_integrals(a.space().n_orbitals());
        let zero = ActiveHamiltonian::new(0.0, &h, &eri);
        let (bound_a, bound_b) = (a.bind(&zero)?, b.bind(&zero)?);
        let local = bound_a.determinants().local_dimension();
        let (mut det_a, mut det_b) = (vec![0.0; local], vec![0.0; local]);
        let mut slabs = out.iter_mut();
        for j in 0..vectors_b.len() {
            for i in 0..vectors_a.len() {
                let mut slab = slabs.next().expect("one slab per pair");
                reduced_triplet_density(&bound_a, vectors_a.col(i), &bound_b, vectors_b.col(j), &mut det_a, &mut det_b, &mut slab)?;
            }
        }
        Ok(())
    }
}

impl TripletDensities for DeterminantEngine {
    fn triplet_densities(a: &mut Self, vectors_a: &CiVectors, b: &mut Self, vectors_b: &CiVectors, out: &mut Array3D<f64>) -> Result<(), String> {
        let (h, eri) = zero_integrals(a.space().n_orbitals());
        let zero = ActiveHamiltonian::new(0.0, &h, &eri);
        let (bound_a, bound_b) = (a.bind(&zero)?, b.bind(&zero)?);
        let mut slabs = out.iter_mut();
        for j in 0..vectors_b.len() {
            for i in 0..vectors_a.len() {
                let mut slab = slabs.next().expect("one slab per pair");
                reduced_triplet_density_of_determinants(&bound_a, vectors_a.col(i), &bound_b, vectors_b.col(j), &mut slab)?;
            }
        }
        Ok(())
    }
}

/// The coupling of two runs (`runs`: each one's engine and CI vectors, at one M_s) in the biorthonormal orbitals `bi`:
/// the vectors counter-transformed, then with `same_spin` the matrix elements between runs of one spin, and with
/// `triplet` the reduced triplet densities. One-shot. Collective.
fn couple<E: TripletDensities>(runs: [(E, CiVectors); 2], bi: &Biorthonormal, n_doubly: usize, same_spin: Option<&mut SameSpinIntegrals<'_>>, triplet: bool) -> Result<Coupling, String> {
    let [(mut engine_a, mut vectors_a), (mut engine_b, mut vectors_b)] = runs;
    counter_transform(&mut engine_a, &bi.bra_active, &mut vectors_a)?;
    counter_transform(&mut engine_b, &bi.ket_active, &mut vectors_b)?;
    let between = match same_spin {
        Some(integrals) => Some(between_runs(&mut engine_a, bi, &vectors_a, &vectors_b, n_doubly, integrals.h1, integrals.scalar_energy, &mut *integrals.integrals)?),
        None => None,
    };
    let triplet = if triplet {
        let n_active = engine_a.space().n_orbitals();
        let mut out = Array3D::<f64>::new(n_active, n_active, vectors_a.len() * vectors_b.len());
        E::triplet_densities(&mut engine_a, &vectors_a, &mut engine_b, &vectors_b, &mut out)?;
        Some(out)
    } else {
        None
    };
    Ok(Coupling { between, triplet })
}

/// The memory plan of a pair of runs (`counts` states each, `locals` coefficients per vector on this rank at the common
/// M_s) against `budget` less what is held: both runs' vectors, the counter-transformation's two sets of the larger
/// run, with determinant vectors the change of M_s (`carrying`, `transition::carrying_bytes`), with CSF vectors the
/// spin-orbit pass's two determinant expansions (`expansion` coefficients each), and for runs of one spin the
/// integrals between them (`integrals` bytes, `PairIntegrals::peak_bytes`). One-shot.
fn plan_pair(label: &str, counts: [usize; 2], locals: [usize; 2], carrying: usize, expansion: usize, integrals: usize, budget: &runtime::budget::Budget) -> Result<(), String> {
    let [count_a, count_b] = counts;
    let [local_a, local_b] = locals;
    let mut plan = runtime::budget::Plan::new(label);
    plan.persistent("CI vectors", (count_a * local_a + count_b * local_b) * size_of::<f64>(), format!("{count_a} and {count_b} state(s)"))
        .phase("counter-transformation", "two sets of vectors", 2 * (count_a * local_a).max(count_b * local_b) * size_of::<f64>(), "");
    if carrying > 0 {
        plan.phase("change of M_s", "the vectors in two sectors", carrying, "the widest step");
    }
    if expansion > 0 {
        plan.phase("spin-orbit densities", "two determinant vectors", 2 * expansion * size_of::<f64>(), "");
    }
    if integrals > 0 {
        plan.phase("integrals between the runs", "J/K and the active integrals", integrals, "");
    }
    let budget = budget.held_now();
    report::memory_plan(&plan, &budget);
    if !plan.fits(&budget) {
        return Err(report::memory_overrun(&plan, &budget));
    }
    Ok(())
}

/// The SI of `runs` (each sorted frozen | inactive | active | secondary; the same numbers of doubly occupied and active
/// orbitals and the same electron count in every run): each run's own SI, the spin-free states of each spin over all
/// runs (`same_spin` needed when two runs share a spin), and with `spin_orbit` the SO states of all their states, their
/// spectrum and g-tensor (pseudospin: the lowest spin-free state's S). `overlap`: the AO overlap. With `environment`
/// (a polarizable embedding's couplings) also its response to the transitions from the ground level: the spin-free
/// states of the ground state's spin, and the SO states (`environment::pair_response`, over the pair densities of all
/// runs' states of one spin). One-shot. Collective.
#[allow(clippy::too_many_arguments)]
pub fn several_runs(
    params: &StateInteractionParameters,
    runs: &[OneRun<'_>],
    overlap: &Matrix<f64>,
    dipoles: &DipoleIntegrals<'_>,
    spin_orbit: Option<&[Matrix<f64>; 3]>,
    angular_momentum: Option<&OneElectronOperator>,
    environment: Option<&dyn InductionCouplings>,
    mut same_spin: Option<SameSpinIntegrals<'_>>,
    x2c: bool,
    comm: &Communicator,
    budget: &runtime::budget::Budget,
) -> Result<SeveralRunsResult, String> {
    let first = runs.first().ok_or("state interaction: no runs")?;
    let (n_doubly, n_active) = spaces(first.type_indices);
    for (r, run) in runs.iter().enumerate() {
        if spaces(run.type_indices) != (n_doubly, n_active) || run.ci.n_electrons != first.ci.n_electrons {
            let (d, a) = spaces(run.type_indices);
            return Err(format!(
                "state interaction: run {} has {d} doubly occupied and {a} active orbitals with {} active electrons; run 1 {n_doubly}, {n_active}, {} (the same spaces in every run, for now)",
                r + 1, run.ci.n_electrons, first.ci.n_electrons
            ));
        }
        if run.ci.csfs != first.ci.csfs {
            return Err("state interaction: the runs' CI vectors are in different bases (CSFs and determinants)".to_string());
        }
    }

    report::section("State interaction of several runs");
    for (r, run) in runs.iter().enumerate() {
        report::kv(&format!("Run {}", r + 1), format!("2S+1 = {}, {} state(s)", run.ci.two_s + 1, run.energies.len()));
    }
    report::kv("Between runs", "biorthonormal orbitals: same spin H, S and transition densities; spin-orbit coupling between spins differing by one");
    if params.energies.perturbative() {
        report::kv("Energies", format!("{} (EJOB or HEFF, per run): same spin H_ij = S_ij (H_ii + H_jj) / 2; couplings and moments from CASSCF", params.energies.name()));
    }
    let per_run: Vec<StateInteractionResult> = runs.iter().map(|run| run_one(params, run, dipoles, None, None, None, x2c, comm, budget)).collect::<Result<_, _>>()?;

    // The basis: every run's states in turn.
    let mut states = Vec::new();
    let mut owner = Vec::new();
    for (r, run) in runs.iter().enumerate() {
        for (k, &energy) in run.energies.iter().enumerate() {
            states.push(SpinFreeState { energy, two_s: run.ci.two_s });
            owner.push((r, k));
        }
    }
    let count = states.len();
    let mut offsets = Vec::with_capacity(runs.len());
    let mut at = 0;
    for run in runs {
        offsets.push(at);
        at += run.energies.len();
    }
    // Spin-free H and S, the AO transition densities of states of the same spin from different runs (for properties),
    // and the triplet couplings (SO; the dipole's spin part).
    let (mut h, mut s) = (Matrix::<f64>::new(count, count), Matrix::<f64>::new(count, count));
    for (k, state) in states.iter().enumerate() {
        h[(k, k)] = state.energy;
        s[(k, k)] = 1.0;
    }
    // For a pair of states of one spin from different runs: which `BetweenRuns` holds their density, and its slab.
    let mut betweens = Vec::new();
    let mut cross_densities: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut so: HashMap<(usize, usize), [f64; 3]> = HashMap::new();
    let mut dipole: [HashMap<(usize, usize), [f64; 3]>; 3] = Default::default();

    // Within a run: the spin densities at M_s = S times sqrt((S+1)/S) (`soc::one_run`).
    if let Some(planes) = spin_orbit {
        for (r, run) in runs.iter().enumerate() {
            let (two_s, Some(spin)) = (run.ci.two_s, per_run[r].densities.spin.as_ref()) else { continue };
            let factor = ((two_s as f64 / 2.0 + 1.0) / (two_s as f64 / 2.0)).sqrt();
            let c = run.orbitals.view_columns(n_doubly..n_doubly + n_active);
            let a = planes.each_ref().map(|p| p.congruence_transform(&c));
            let b = dipoles.spin.map(|spin_planes| spin_planes.each_ref().map(|component| component.each_ref().map(|p| p.congruence_transform(&c))));
            for j in 0..run.energies.len() {
                for i in 0..=j {
                    let slab = spin.view_sub_matrix(TransitionDensities::pair(i, j));
                    let key = (offsets[r] + i, offsets[r] + j);
                    so.insert(key, a.each_ref().map(|p| factor * p.frobenius_inner(&slab)));
                    if let Some(b) = &b {
                        for x in 0..3 {
                            dipole[x].insert(key, b[x].each_ref().map(|p| -factor * p.frobenius_inner(&slab)));
                        }
                    }
                }
            }
        }
    }

    // Between runs.
    let (h0, eri0) = (Matrix::<f64>::new(n_active, n_active), Array4D::<f64>::new(n_active, n_active, n_active, n_active));
    let zero = ActiveHamiltonian::new(0.0, &h0, &eri0);
    for (a, run_a) in runs.iter().enumerate() {
        for (b, run_b) in runs.iter().enumerate().skip(a + 1) {
            let (two_s_a, two_s_b) = (run_a.ci.two_s, run_b.ci.two_s);
            let same = two_s_a == two_s_b;
            let soc_pair = spin_orbit.is_some() && two_s_a.abs_diff(two_s_b) <= 2 && two_s_a + two_s_b > 0;
            if !same && !soc_pair {
                continue;
            }
            let bi = biorthonormalize(&run_a.orbitals.view_columns(0..n_doubly + n_active), &run_b.orbitals.view_columns(0..n_doubly + n_active), overlap, n_doubly)?;
            // Both runs' states at M = min(S_a, S_b), where the triplet operator's T_0 component couples them.
            let two_m = two_s_a.min(two_s_b) as i64;
            let space = |two_s: usize| CiSpace::cas(first.ci.n_electrons, n_active, two_s + 1);
            let label = format!("state interaction, runs {} and {}", a + 1, b + 1);
            let integrals = if same { Some(same_spin.as_mut().ok_or("state interaction: runs of one spin need the integrals between them")?) } else { None };
            let integral_bytes = integrals.as_ref().map_or(0, |same_spin| same_spin.integrals.peak_bytes(overlap.rows(), n_active));
            let coupling = if first.ci.csfs {
                let (mut engine_a, mut engine_b) = (CsfEngine::new(&space(two_s_a)?.with_ms(two_m)?, comm)?, CsfEngine::new(&space(two_s_b)?.with_ms(two_m)?, comm)?);
                let (local_a, local_b) = (engine_a.bind(&zero)?.local_dimension(), engine_b.bind(&zero)?.local_dimension());
                let expansion = if soc_pair { engine_a.bind(&zero)?.determinants().local_dimension() } else { 0 };
                plan_pair(&label, [run_a.energies.len(), run_b.energies.len()], [local_a, local_b], 0, expansion, integral_bytes, budget)?;
                let vectors_a = read_vectors(&engine_a.bind(&zero)?, run_a.ci)?;
                let vectors_b = read_vectors(&engine_b.bind(&zero)?, run_b.ci)?;
                couple([(engine_a, vectors_a), (engine_b, vectors_b)], &bi, n_doubly, integrals, soc_pair)?
            } else {
                // Determinant vectors: read in the sector each run was solved in, checked to be of the run's spin, and
                // carried to M by S+ or S-.
                let (space_a, space_b) = (space(two_s_a)?, space(two_s_b)?);
                let carrying = carrying_bytes(&space_a, run_a.ci.two_ms, two_m, run_a.energies.len(), comm)?.max(carrying_bytes(&space_b, run_b.ci.two_ms, two_m, run_b.energies.len(), comm)?);
                let locals = [DeterminantEngine::local_len_of(&space_a.with_ms(two_m)?, comm)?, DeterminantEngine::local_len_of(&space_b.with_ms(two_m)?, comm)?];
                plan_pair(&label, [run_a.energies.len(), run_b.energies.len()], locals, carrying, 0, integral_bytes, budget)?;
                let at_m = |space: &CiSpace, run: &OneRun<'_>| -> Result<(DeterminantEngine, CiVectors), String> {
                    let mut engine = DeterminantEngine::new(&space.with_ms(run.ci.two_ms)?, CiBasis::Determinants, comm)?;
                    let vectors = {
                        let bound = engine.bind(&zero)?;
                        let vectors = read_vectors(&bound, run.ci)?;
                        if run.ci.two_s > 0 {
                            check_spin(&bound, &vectors, run.ci)?;
                        }
                        vectors
                    };
                    engine.into_ms(vectors, two_m)
                };
                couple([at_m(&space_a, run_a)?, at_m(&space_b, run_b)?], &bi, n_doubly, integrals, soc_pair)?
            };

            if let Some(between) = coupling.between {
                for j in 0..run_b.energies.len() {
                    for i in 0..run_a.energies.len() {
                        let (gi, gj) = (offsets[a] + i, offsets[b] + j);
                        let coupling = match params.energies {
                            Energies::Casscf => between.hamiltonian[(i, j)],
                            Energies::Caspt2 | Energies::PcNevpt2 | Energies::ScNevpt2 => 0.5 * between.overlap[(i, j)] * (states[gi].energy + states[gj].energy),
                        };
                        h[(gi, gj)] = coupling;
                        h[(gj, gi)] = coupling;
                        s[(gi, gj)] = between.overlap[(i, j)];
                        s[(gj, gi)] = between.overlap[(i, j)];
                        cross_densities.insert((gi, gj), (betweens.len(), i + run_a.energies.len() * j));
                    }
                }
                betweens.push(between);
            }
            if let Some(triplet) = coupling.triplet {
                let planes = spin_orbit.expect("soc_pair");
                let (c_a, c_b) = (bi.bra_orbitals.view_columns(n_doubly..n_doubly + n_active), bi.ket_orbitals.view_columns(n_doubly..n_doubly + n_active));
                let mixed = |p: &Matrix<f64>| c_a.view_transposed().matmul(&p.matmul(&c_b));
                let pa = planes.each_ref().map(mixed);
                let pb = dipoles.spin.map(|spin_planes| spin_planes.each_ref().map(|component| component.each_ref().map(mixed)));
                for j in 0..run_b.energies.len() {
                    for i in 0..run_a.energies.len() {
                        let r = triplet.view_sub_matrix(i + run_a.energies.len() * j);
                        let key = (offsets[a] + i, offsets[b] + j);
                        so.insert(key, pa.each_ref().map(|p| bi.doubly_factor * p.frobenius_inner(&r)));
                        if let Some(pb) = &pb {
                            for x in 0..3 {
                                dipole[x].insert(key, pb[x].each_ref().map(|p| -bi.doubly_factor * p.frobenius_inner(&r)));
                            }
                        }
                    }
                }
            }
        }
    }

    // Dipoles of whole states: within a run its own (active part) plus, on a state's own, the run's doubly occupied
    // part; between runs of one spin from their AO transition density (doubly occupied part included). Constants every
    // state carries alike cancel between SO states through C^dagger S C = 1.
    let inactive: Vec<[f64; 3]> = runs
        .iter()
        .map(|run| {
            if n_doubly == 0 {
                return [0.0; 3];
            }
            let c = run.orbitals.view_columns(0..n_doubly);
            std::array::from_fn(|x| {
                let in_doubly = dipoles.electric.planes[x].congruence_transform(&c);
                2.0 * (0..n_doubly).map(|i| in_doubly[(i, i)]).sum::<f64>()
            })
        })
        .collect();
    let mu = |i: usize, j: usize| -> [f64; 3] {
        let ((ri, ki), (rj, kj)) = (owner[i], owner[j]);
        if ri == rj {
            let d = &per_run[ri].spectrum.dipoles;
            let row = TransitionDensities::pair(ki, kj);
            return std::array::from_fn(|x| d[(row, x)] + if ki == kj { inactive[ri][x] } else { 0.0 });
        }
        match cross_densities.get(&(i, j)) {
            Some(&(pair, slab)) => {
                let density = betweens[pair].densities_ao.view_sub_matrix(slab);
                let mut moments = [0.0; 3];
                dipoles.electric.moments_ao(&density, &mut moments);
                moments
            }
            None => [0.0; 3],
        }
    };
    // The AO density between basis states i <= j of one spin (`<i| rho |j>`, bra index first): within a run its
    // active part, and on a state's own the run's doubly occupied density; between runs the biorthonormal one.
    let n_ao = overlap.rows();
    let doubly: Vec<Matrix<f64>> = runs
        .iter()
        .map(|run| {
            let c = run.orbitals.view_columns(0..n_doubly);
            let mut d = c.matmul(&c.view_transposed());
            d.get_data_mut().iter_mut().for_each(|v| *v *= 2.0);
            d
        })
        .collect();
    let mut half = Matrix::<f64>::new(n_ao, n_active);
    let mut density_ao = |i: usize, j: usize, block: &mut [f64]| {
        let ((ri, ki), (rj, kj)) = (owner[i], owner[j]);
        if ri == rj {
            let c = runs[ri].orbitals.view_columns(n_doubly..n_doubly + n_active);
            c.matmul_prealloc(&per_run[ri].densities.of(ki, kj), &mut half);
            half.matmul_prealloc(&c.view_transposed(), &mut MatrixViewMut::new(n_ao, n_ao, block));
            if ki == kj {
                block.iter_mut().zip(doubly[ri].get_data()).for_each(|(b, d)| *b += d);
            }
        } else {
            match cross_densities.get(&(i, j)) {
                Some(&(pair, slab)) => block.copy_from_slice(betweens[pair].densities_ao.view_sub_matrix(slab).get_data()),
                None => block.fill(0.0),
            }
        }
    };

    // The spin-free states of each spin over all runs.
    let mut spin_free = Vec::new();
    let mut spin_free_vectors = Vec::new();
    let mut spins: Vec<usize> = states.iter().map(|s| s.two_s).collect();
    spins.sort_unstable();
    spins.dedup();
    report::section("Spin-free states of several runs");
    report::kv("Linear dependence", format!("overlap eigenvalues below {} dropped", report::short_e(params.linear_dependence)));
    for &two_s in &spins {
        let members: Vec<usize> = (0..count).filter(|&k| states[k].two_s == two_s).collect();
        let pick = |m: &Matrix<f64>| {
            let mut out = Matrix::<f64>::new(members.len(), members.len());
            for (c, &j) in members.iter().enumerate() {
                for (r, &i) in members.iter().enumerate() {
                    out[(r, c)] = m[(i, j)];
                }
            }
            out
        };
        let (energies, vectors, dropped) = generalized_real(&pick(&h), &pick(&s), params.linear_dependence);
        report::say!("\n  2S+1 = {}: {} state(s) from {} run state(s), {dropped} dropped", two_s + 1, energies.len(), members.len());
        for (k, e) in energies.iter().enumerate() {
            report::say!("  {:>5}  {:>20.10}", k + 1, e);
        }
        spin_free.push(SpinFreeOfSpin { two_s, energies, dropped });
        spin_free_vectors.push((members, vectors));
    }

    // The environment's response to the spin-free transitions of the ground state's spin, over its runs' states.
    let environment_spin_free = match environment {
        Some(couplings) => {
            let lowest = (0..spin_free.len()).min_by(|&a, &b| spin_free[a].energies[0].total_cmp(&spin_free[b].energies[0])).ok_or("state interaction: no states")?;
            let (members, vectors) = &spin_free_vectors[lowest];
            let energies = &spin_free[lowest].energies;
            let pairs: Vec<(usize, usize)> = (0..members.len()).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
            let offsets: Vec<usize> = (0..members.len()).collect();
            let widths = vec![1; members.len()];
            let mut complex = SplitComplexMatrix::new(vectors.rows(), vectors.cols());
            complex.re_mut().get_data_mut().copy_from_slice(vectors.get_data());
            let moments: [SplitComplexMatrix; 3] = std::array::from_fn(|x| {
                let mut m = Matrix::<f64>::new(members.len(), members.len());
                for (c, &j) in members.iter().enumerate() {
                    for (r, &i) in members.iter().enumerate() {
                        m[(r, c)] = mu(i.min(j), i.max(j))[x];
                    }
                }
                let in_states = vectors.view_transposed().matmul(&m.matmul(vectors));
                let mut out = SplitComplexMatrix::new(in_states.rows(), in_states.cols());
                out.re_mut().get_data_mut().copy_from_slice(in_states.get_data());
                out
            });
            let levels = properties::levels::group_levels(energies, params.degeneracy);
            let mut fill = |p: usize, block: &mut [f64]| {
                let (i, j) = pairs[p];
                density_ao(members[i], members[j], block);
            };
            let basis = PairBasis { pairs: &pairs, offsets: &offsets, widths: &widths };
            let response = report::timed(crate::phases::ENVIRONMENT_RESPONSE, || {
                pair_response(couplings, n_ao, &basis, &mut fill, &complex, energies, &levels, &moments, params.degeneracy, false, budget)
            })?;
            if let Some(response) = &response {
                report::kv("Environment's response", format!("the spin-free states of 2S+1 = {}, the ground state's spin", spin_free[lowest].two_s + 1));
                response.print(&levels);
                crate::citations::environment_response();
            }
            response
        }
        None => None,
    };
    let Some(_) = spin_orbit else {
        return Ok(SeveralRunsResult { runs: per_run, spin_free, environment: environment_spin_free, spin_orbit: None });
    };

    // The SO problem in the basis of all runs' states times their components.
    let mut h_so = so_spin_free(&states, |i, j| (h[(i, j)], 0.0));
    let triplet = so_triplet_coupling(&states, |i, j| so.get(&(i, j)).copied());
    {
        let (re, im) = h_so.parts_mut();
        re.add_in_place(triplet.re());
        im.add_in_place(triplet.im());
    }
    let s_so = so_spin_free(&states, |i, j| (s[(i, j)], 0.0)).re().clone();
    let dipole_spin = dipoles.spin.map(|_| std::array::from_fn(|x| so_triplet_coupling(&states, |i, j| dipole[x].get(&(i, j)).copied())));
    let (mut result, dropped) = SpinOrbitStates::from_generalized(states, &h_so, &s_so, params.linear_dependence, dipole_spin);
    if dropped > 0 {
        report::kv("SO basis", format!("{dropped} near-linearly dependent direction(s) dropped"));
    }

    result.spectrum(&mu, params.degeneracy);
    let picture_change = match (x2c, dipoles.spin.is_some()) {
        (false, _) => None,
        (true, true) => Some("X2C-transformed dipoles (scalar and spin-dependent parts)"),
        (true, false) => Some("none: the dipole integrals are the plain operator's, not X2C-transformed"),
    };
    result.print(params.f_threshold, picture_change);

    // The environment's response to the SO transitions, over the pairs of all runs' states of one spin.
    if let Some(couplings) = environment {
        let pairs: Vec<(usize, usize)> = (0..count).flat_map(|j| (0..=j).map(move |i| (i, j))).filter(|&(i, j)| result.states[i].two_s == result.states[j].two_s).collect();
        let (_, offsets) = so_offsets(&result.states);
        let widths: Vec<usize> = result.states.iter().map(|state| state.two_s + 1).collect();
        let so_mu = so_dipoles(&result.states, &result.vectors, &mu, result.dipole_spin.as_ref());
        let mut fill = |p: usize, block: &mut [f64]| {
            let (i, j) = pairs[p];
            density_ao(i, j, block);
        };
        let basis = PairBasis { pairs: &pairs, offsets: &offsets, widths: &widths };
        let response = report::timed(crate::phases::ENVIRONMENT_RESPONSE, || {
            pair_response(couplings, n_ao, &basis, &mut fill, &result.vectors, &result.energies, &result.levels, &so_mu, params.degeneracy, true, budget)
        })?;
        if let Some(response) = &response {
            response.print(&result.levels);
            crate::citations::environment_response();
        }
        result.environment = response;
    }

    if let Some(l) = angular_momentum {
        let l_active: Vec<properties::OperatorInBasis> = runs.iter().map(|run| { let c = run.orbitals.view_columns(n_doubly..n_doubly + n_active); l.in_basis(&c, &c) }).collect();
        let angular = |i: usize, j: usize| -> [f64; 3] {
            let ((ri, ki), (rj, kj)) = (owner[i], owner[j]);
            if ri == rj {
                let gamma = per_run[ri].densities.gamma.view_sub_matrix(TransitionDensities::pair(ki, kj));
                return std::array::from_fn(|k| l_active[ri].component(k).frobenius_inner(&gamma));
            }
            match cross_densities.get(&(i, j)) {
                Some(&(pair, slab)) => {
                    let density = betweens[pair].densities_ao.view_sub_matrix(slab);
                    let mut moments = [0.0; 3];
                    l.moments_ao(&density, &mut moments);
                    moments
                }
                None => [0.0; 3],
            }
        };
        let lowest = result.states.iter().enumerate().min_by(|a, b| a.1.energy.total_cmp(&b.1.energy)).map_or(0, |(i, _)| i);
        let two_pseudospin = result.states[lowest].two_s;
        if two_pseudospin > 0 {
            let g = result.g_tensor(angular, |i, j| s[(i, j)], two_pseudospin, 0, l.origin)?;
            g.print(&result.energies, x2c.then_some("none: L and S are the plain operators (no picture-changed Zeeman integrals yet)"));
            result.g_tensor = Some(g);
        }
    }
    Ok(SeveralRunsResult { runs: per_run, spin_free, environment: environment_spin_free, spin_orbit: Some(result) })
}
