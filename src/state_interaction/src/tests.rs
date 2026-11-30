// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

use aedelsten::arrays::array3d::Array3DTrait;
use aedelsten::arrays::array4d::Array4D;
use aedelsten::arrays::matrix::{Matrix, MatrixTraitMut};
use ci::csf::CsfEngine;
use ci::determinant::DeterminantEngine;
use ci::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors};
use mcscf::CiVectorsOnFile;
use runtime::communicator::Communicator;

use properties::levels::group_levels;
use crate::transition::{fill, transition_densities, TransitionDensities};
use crate::Spectrum;

/// `count` fixed, non-trivial vectors of this rank's length (not eigenvectors: the densities do not care).
fn vectors(local: usize, count: usize) -> CiVectors {
    let mut v = CiVectors::with_capacity(local, count);
    for k in 0..count {
        let column: Vec<f64> = (0..local).map(|i| (((i + 13 * k) * 7919) % 101) as f64 / 101.0 - 0.5).collect();
        v.push(&column);
    }
    v
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// The space's vectors as a file holds them: whole, keyed, here with the basis functions in reverse order, so reading
/// them back has to go by key.
fn stored_reversed<H: CiHamiltonian>(bound: &H, v: &CiVectors) -> CiVectorsOnFile {
    let d = bound.local_dimension();
    let mut keys = vec![0u64; 3 * d];
    bound.basis_keys(&mut keys).unwrap();
    let keys: Vec<u64> = keys.chunks_exact(3).rev().flatten().copied().collect();
    let coefficients: Vec<f64> = (0..v.len()).flat_map(|k| v.col(k).iter().rev().copied().collect::<Vec<f64>>()).collect();
    let space = bound.space();
    CiVectorsOnFile {
        csfs: bound.basis() == CiBasis::Csfs,
        two_s: space.two_s(),
        two_ms: space.two_ms(),
        n_electrons: space.n_electrons(),
        n_orbitals: space.n_orbitals(),
        roots: v.len(),
        dimension: d,
        keys,
        coefficients,
    }
}

#[test]
fn roots_group_into_levels_by_energy() {
    let levels = group_levels(&[-1.0, -0.5, -0.5 + 4e-6, -0.5 + 8e-6, -0.2, -0.2 + 2e-5], 1e-5);
    let ranges: Vec<_> = levels.iter().map(|l| l.states.clone()).collect();
    assert_eq!(ranges, vec![0..1, 1..4, 4..5, 5..6]);
    assert!((levels[1].energy - (-0.5 + 4e-6)).abs() < 1e-15);
    assert!(group_levels(&[], 1e-5).is_empty());
}

/// Vectors read back by key from a file in another order (`stored_reversed`) give the densities the original
/// vectors give, in both engines; the diagonal slabs are each vector's own 1-RDM (trace: electrons times norm^2) and
/// an off-diagonal slab is the transpose of the swapped pair's.
#[test]
fn densities_from_stored_vectors_are_the_engines_own() {
    let space = CiSpace::cas(4, 4, 1).unwrap();
    let check = |mut engine: Box<dyn FnMut() -> Result<TransitionDensities, String>>, direct: TransitionDensities, v: &CiVectors| {
        let from_file = engine().unwrap();
        assert!(largest_difference(from_file.gamma.get_data(), direct.gamma.get_data()) < 1e-14);
        for k in 0..v.len() {
            let norm2: f64 = v.col(k).iter().map(|x| x * x).sum();
            let trace: f64 = (0..4).map(|t| direct.of(k, k)[(t, t)]).sum();
            assert!((trace - 4.0 * norm2).abs() < 1e-12, "trace {trace} vs {}", 4.0 * norm2);
        }
    };
    let (h, eri) = (Matrix::<f64>::new(4, 4), Array4D::<f64>::new(4, 4, 4, 4));
    let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);

    let mut csf = CsfEngine::new(&space, &Communicator::single()).unwrap();
    let bound = csf.bind(&hamiltonian).unwrap();
    let v = vectors(bound.local_dimension(), 3);
    let mut direct = TransitionDensities::new(4, 3, false);
    fill(&bound, &v, &mut direct).unwrap();
    // gamma^JI = (gamma^IJ)^T, from the engine with the pair swapped.
    let mut swapped = Matrix::<f64>::new(4, 4);
    bound.rdm12(v.col(2), v.col(0), &mut swapped.view_mut(), None).unwrap();
    let forward = direct.of(0, 2);
    for t in 0..4 {
        for u in 0..4 {
            assert!((swapped[(t, u)] - forward[(u, t)]).abs() < 1e-14);
        }
    }
    let stored = stored_reversed(&bound, &v);
    check(Box::new(move || transition_densities(&stored, &Communicator::single(), &runtime::budget::Budget::default())), direct, &v);

    let mut det = DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap();
    let bound = det.bind(&hamiltonian).unwrap();
    let v = vectors(bound.local_dimension(), 3);
    let mut direct = TransitionDensities::new(4, 3, false);
    fill(&bound, &v, &mut direct).unwrap();
    let stored = stored_reversed(&bound, &v);
    check(Box::new(move || transition_densities(&stored, &Communicator::single(), &runtime::budget::Budget::default())), direct, &v);
}

/// Per level, the oscillator strength does not depend on how the CI mixed a degenerate level's components: rotating
/// the two roots of the upper level into each other leaves every level's f unchanged, while the roots' own change.
#[test]
fn level_oscillator_strengths_do_not_depend_on_the_mixture_of_components() {
    let space = CiSpace::cas(4, 4, 1).unwrap();
    let (h, eri) = (Matrix::<f64>::new(4, 4), Array4D::<f64>::new(4, 4, 4, 4));
    let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);
    let mut csf = CsfEngine::new(&space, &Communicator::single()).unwrap();
    let bound = csf.bind(&hamiltonian).unwrap();
    let v = vectors(bound.local_dimension(), 3);
    let (c, s) = (0.6f64, 0.8f64);
    let mut rotated = CiVectors::with_capacity(v.local_len(), 3);
    rotated.push(v.col(0));
    rotated.push(&v.col(1).iter().zip(v.col(2)).map(|(a, b)| c * a + s * b).collect::<Vec<f64>>());
    rotated.push(&v.col(1).iter().zip(v.col(2)).map(|(a, b)| -s * a + c * b).collect::<Vec<f64>>());

    // Some active orbitals in a 6-function basis, and three different symmetric "moment" matrices.
    let (n, n_act) = (6, 4);
    let mut c_active = Matrix::<f64>::new(n, n_act);
    c_active.get_data_mut().iter_mut().enumerate().for_each(|(i, x)| *x = ((i * 31) % 17) as f64 / 17.0 - 0.4);
    let moments: Vec<Matrix<f64>> = (0..3)
        .map(|k| {
            let mut m = Matrix::<f64>::new(n, n);
            for i in 0..n {
                for j in 0..n {
                    m[(i, j)] = (((i + j + k) * 7) % 11) as f64 / 11.0 + if i == j { k as f64 } else { 0.0 };
                }
            }
            m
        })
        .collect();
    let energies = [0.0, 0.3, 0.3];
    let spectrum_with = |w: &CiVectors, next: Option<f64>| {
        let mut densities = TransitionDensities::new(n_act, 3, false);
        fill(&bound, w, &mut densities).unwrap();
        Spectrum::new(&densities, &energies, next, &c_active, &properties::OneElectronOperator::electric_dipole_of(&moments), 1e-6).unwrap()
    };
    let spectrum = |w: &CiVectors| spectrum_with(w, Some(0.9));
    let (a, b) = (spectrum(&v), spectrum(&rotated));
    assert_eq!(a.levels.len(), 2);
    assert_eq!(a.transitions.len(), 1);
    let (fa, fb) = (&a.transitions[0], &b.transitions[0]);
    assert!(fa.f > 1e-3, "a visible transition: {}", fa.f);
    assert!((fa.f - fb.f).abs() < 1e-12 * fa.f, "{} vs {}", fa.f, fb.f);
    assert!(largest_difference(&fa.f_xyz, &fb.f_xyz) < 1e-12 * fa.f);
    let root = |s: &Spectrum| s.dipoles[(TransitionDensities::pair(0, 1), 0)];
    assert!((root(&a) - root(&b)).abs() > 1e-6, "the roots' own dipoles change with the mixture");

    // The highest level (roots 2-3 at 0.3) is complete when the next root lies above its window, incomplete when an
    // upper bound on it lies inside (a third component the run left out), unchecked without a bound.
    assert_eq!(a.highest_complete, Some(true));
    assert_eq!(spectrum_with(&v, Some(0.3 + 1e-7)).highest_complete, Some(false));
    assert_eq!(spectrum_with(&v, None).highest_complete, None);
}

/// Spin transition densities of a triplet solved at M_s = 0, as the CASSCF may store it: CSF vectors are read at
/// M_s = S, where their spin-free densities are those at M_s = 0 (they do not depend on M_s) and their spin densities
/// exist, with trace `2 M_s <I|J> = 2 <I|J>` (N_alpha - N_beta; the vectors here are not orthogonal). Determinant
/// vectors of the same states at M_s = 0 are carried to M_s = S (S+) and give the same densities; determinant vectors
/// that are not of the run's spin are refused.
#[test]
fn spin_densities_are_taken_at_ms_equal_s() {
    let triplet = CiSpace::cas(4, 4, 3).unwrap();
    let at_zero = triplet.with_ms(0).unwrap();
    let (h, eri) = (Matrix::<f64>::new(4, 4), Array4D::<f64>::new(4, 4, 4, 4));
    let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);

    let mut csf = CsfEngine::new(&at_zero, &Communicator::single()).unwrap();
    let bound = csf.bind(&hamiltonian).unwrap();
    let v = vectors(bound.local_dimension(), 3);
    let mut at_zero_densities = TransitionDensities::new(4, 3, false);
    fill(&bound, &v, &mut at_zero_densities).unwrap();
    let stored = stored_reversed(&bound, &v);
    assert_eq!(stored.two_ms, 0);
    let read = transition_densities(&stored, &Communicator::single(), &runtime::budget::Budget::default()).unwrap();
    assert!(largest_difference(read.gamma.get_data(), at_zero_densities.gamma.get_data()) < 1e-13, "spin-free densities depend on M_s");
    let spin = read.spin.as_ref().expect("a triplet has spin densities");
    for j in 0..3 {
        for i in 0..=j {
            let slab = spin.view_sub_matrix(TransitionDensities::pair(i, j));
            let trace: f64 = (0..4).map(|t| slab[(t, t)]).sum();
            // N_alpha - N_beta = 2 S_z = 2 M_s = 2 on every vector of the sector: the trace is 2 <I|J>.
            let expected = 2.0 * v.col(i).iter().zip(v.col(j)).map(|(a, b)| a * b).sum::<f64>();
            assert!((trace - expected).abs() < 1e-12, "({i}, {j}): trace {trace}, expected {expected}");
        }
    }

    // The CSF vectors' expansion at M_s = 0: the same states as determinant vectors there.
    let mut expanded = CiVectors::zeros(bound.determinants().local_dimension(), v.len());
    for k in 0..v.len() {
        bound.expand(v.col(k), expanded.col_mut(k)).unwrap();
    }
    let mut det = DeterminantEngine::new(&at_zero, CiBasis::Determinants, &Communicator::single()).unwrap();
    let bound = det.bind(&hamiltonian).unwrap();
    let carried = transition_densities(&stored_reversed(&bound, &expanded), &Communicator::single(), &runtime::budget::Budget::default()).unwrap();
    assert!(largest_difference(carried.gamma.get_data(), read.gamma.get_data()) < 1e-13, "determinant and CSF spin-free densities differ");
    let carried_spin = carried.spin.as_ref().expect("determinants of a triplet have spin densities");
    assert!(largest_difference(carried_spin.get_data(), spin.get_data()) < 1e-13, "determinant and CSF spin densities differ");

    // Random vectors of the sector mix the triplet with the singlets and quintet.
    let mixed = vectors(bound.local_dimension(), 2);
    let refused = transition_densities(&stored_reversed(&bound, &mixed), &Communicator::single(), &runtime::budget::Budget::default()).err().expect("mixed spins refused");
    assert!(refused.contains("<S^2>"), "{refused}");
}

/// The pair loop allocates nothing: refilling the densities of four states costs no allocation in either engine.
#[test]
fn the_pair_loop_allocates_nothing() {
    let space = CiSpace::cas(6, 6, 3).unwrap();
    let (h, eri) = (Matrix::<f64>::new(6, 6), Array4D::<f64>::new(6, 6, 6, 6));
    let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);
    let count = |bound: &dyn Fn(&CiVectors, &mut TransitionDensities) -> Result<(), String>, local: usize| {
        let v = vectors(local, 4);
        // With spin densities (the space is a quartet): the larger loop.
        let mut out = TransitionDensities::new(6, 4, true);
        bound(&v, &mut out).unwrap();
        let before = instrumentation::memory::thread_allocations();
        bound(&v, &mut out).unwrap();
        instrumentation::memory::thread_allocations() - before
    };
    let mut csf = CsfEngine::new(&space, &Communicator::single()).unwrap();
    let b = csf.bind(&hamiltonian).unwrap();
    let csf_count = count(&|v, out| fill(&b, v, out), b.local_dimension());
    drop(b);
    let mut det = DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap();
    let b = det.bind(&hamiltonian).unwrap();
    let det_count = count(&|v, out| fill(&b, v, out), b.local_dimension());
    assert_eq!((csf_count, det_count), (0, 0), "allocations in the pair loop (CSF, determinants)");
}

/// Spin-orbit coupling between runs, exactly: CAS(2,3) with random integrals and spin-orbit planes; run A the triplets
/// in orbitals phi, run B the singlets in orbitals phi U (U orthogonal, with an exact permutation, so the overlap's
/// leading pivot is zero), B's Hamiltonian transformed to its orbitals. Together the two runs span the full CI, so
/// their SO states (`several_runs`: biorthonormalization, counter-transformed CI, reduced triplet densities between
/// runs in the biorthonormal orbitals) are the spin-orbital full CI of H + H_SO in phi, to rounding. The same states as
/// determinant vectors (the triplets at M_s = -1, the singlets at 0) give the same numbers.
#[test]
fn spin_orbit_coupling_between_runs_equals_the_spin_orbital_full_ci() {
    use crate::test_support::{integrals, spin_orbital_fci};
    use crate::{several_runs, DipoleIntegrals, OneRun, StateInteractionParameters};
    use aedelsten::arrays::matrix::{ColumnFactor, Factor};
    use ci::davidson::{davidson, DavidsonSettings};
    let n = 3;
    let (core, h, eri, a) = integrals(n, 9);
    // U = (swap 0, 1) (rotation of 0 and 2 by 0.4): U[(0, 0)] = 0.
    let (c, s) = (0.4f64.cos(), 0.4f64.sin());
    let mut u = Matrix::<f64>::new(n, n);
    for (i, j, v) in [(1, 0, c), (1, 2, -s), (0, 1, 1.0), (2, 0, s), (2, 2, c)] {
        u[(i, j)] = v;
    }
    assert_eq!(u[(0, 0)], 0.0);
    let h_b = u.view_transposed().matmul(&h.matmul(&u));
    let mut eri_b = Array4D::<f64>::new(n, n, n, n);
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for t in 0..n {
                    let mut sum = 0.0;
                    for (i, j, k, l) in (0..n * n * n * n).map(|x| (x % n, x / n % n, x / (n * n) % n, x / (n * n * n))) {
                        sum += u[(i, p)] * u[(j, q)] * u[(k, r)] * u[(l, t)] * eri[(i, j, k, l)];
                    }
                    eri_b[(p, q, r, t)] = sum;
                }
            }
        }
    }
    // The roots as CSF vectors, or (`as_determinants`, 2M_s) as determinant vectors of that sector.
    let solve = |multiplicity: usize, h: &Matrix<f64>, eri: &Array4D<f64>, as_determinants: Option<i64>| -> (Vec<f64>, CiVectorsOnFile) {
        let hamiltonian = ActiveHamiltonian::new(core, h, eri);
        let space = CiSpace::cas(2, n, multiplicity).unwrap();
        let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
        let bound = engine.bind(&hamiltonian).unwrap();
        let d = bound.dimension();
        let found = davidson(&bound, &DavidsonSettings { residual_threshold: 1e-12, ..DavidsonSettings::new(d) }, None).unwrap();
        assert!(found.converged);
        let Some(two_ms) = as_determinants else { return (found.energies.clone(), stored_reversed(&bound, &found.vectors)) };
        let sector = space.with_ms(two_ms).unwrap();
        let mut at = CsfEngine::new(&sector, &Communicator::single()).unwrap();
        let expansion = at.bind(&hamiltonian).unwrap();
        let mut determinants = CiVectors::zeros(expansion.determinants().local_dimension(), found.vectors.len());
        for k in 0..found.vectors.len() {
            expansion.expand(found.vectors.col(k), determinants.col_mut(k)).unwrap();
        }
        let mut det = DeterminantEngine::new(&sector, CiBasis::Determinants, &Communicator::single()).unwrap();
        (found.energies.clone(), stored_reversed(&det.bind(&hamiltonian).unwrap(), &determinants))
    };
    for (label, sectors) in [("CSFs", [None, None]), ("determinants", [Some(-2), Some(0)])] {
        let ((e_a, ci_a), (e_b, ci_b)) = (solve(3, &h, &eri, sectors[0]), solve(1, &h_b, &eri_b, sectors[1]));
        let mut identity = Matrix::<f64>::new(n, n);
        for k in 0..n {
            identity[(k, k)] = 1.0;
        }
        let types = ['2'; 3];
        let runs = [
            OneRun { orbitals: &identity, type_indices: &types, energies: &e_a, ci: &ci_a, next_energy: None },
            OneRun { orbitals: &u, type_indices: &types, energies: &e_b, ci: &ci_b, next_energy: None },
        ];
        let position = vec![Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n)];
        let electric = properties::OneElectronOperator::electric_dipole_of(&position);
        let dipoles = DipoleIntegrals { electric: &electric, spin: None };
        let result = several_runs(&StateInteractionParameters::default(), &runs, &identity, &dipoles, Some(&a), None, None, None, false, &Communicator::single(), &runtime::budget::Budget::default()).unwrap();
        let so = result.spin_orbit.expect("SO states");
        let fci = spin_orbital_fci(n, 2, core, &h, &eri, &a);
        assert_eq!(so.energies.len(), fci.len());
        for (k, (x, y)) in so.energies.iter().zip(&fci).enumerate() {
            assert!((x - y).abs() < 1e-10, "{label}, SO state {k}: two runs {x} vs full CI {y}");
        }
        let mut spin_free: Vec<f64> = e_a.iter().flat_map(|&e| [e; 3]).chain(e_b.iter().copied()).collect();
        spin_free.sort_by(f64::total_cmp);
        assert!(so.energies.iter().zip(&spin_free).any(|(x, y)| (x - y).abs() > 1e-4), "{label}: the runs couple");
    }
}

/// Runs of one spin, exactly: CAS(2,3) as above, run A the triplets in phi, run B singlets 1-4 in phi U, run C singlets
/// 3-6 in phi V (V another rotation). B and C share two states, which the overlap between runs finds as exact linear
/// dependencies (dropped). The spin-free singlets of the three runs are the six singlet roots, and the SO states the
/// spin-orbital full CI, to rounding: the overlap, Hamiltonian (dense integrals) and triplet coupling between runs of
/// one spin, and the generalized SO problem. The same states as determinant vectors (the triplets at M_s = -1, the
/// singlets at 0: carried to M_s = S and to the common M_s by S+) give the same numbers.
#[test]
fn runs_of_one_spin_together_give_the_full_ci() {
    use crate::between::DenseIntegrals;
    use crate::test_support::{integrals, spin_orbital_fci};
    use crate::{several_runs, DipoleIntegrals, OneRun, SameSpinIntegrals, StateInteractionParameters};
    use aedelsten::arrays::array4d::Array4DTrait;
    use aedelsten::arrays::matrix::{ColumnFactor, Factor};
    use ci::davidson::{davidson, DavidsonSettings};
    let n = 3;
    let (core, h, eri, a) = integrals(n, 31);
    let rotation = |i: usize, j: usize, angle: f64, swap: bool| -> Matrix<f64> {
        let mut u = Matrix::<f64>::new(n, n);
        for k in 0..n {
            u[(k, k)] = 1.0;
        }
        let (c, s) = (angle.cos(), angle.sin());
        u[(i, i)] = c;
        u[(j, j)] = c;
        u[(i, j)] = -s;
        u[(j, i)] = s;
        if swap {
            let mut p = Matrix::<f64>::new(n, n);
            p[(1, 0)] = 1.0;
            p[(0, 1)] = 1.0;
            p[(2, 2)] = 1.0;
            u = p.matmul(&u);
        }
        u
    };
    let transform = |u: &Matrix<f64>| -> (Matrix<f64>, Array4D<f64>) {
        let hu = u.view_transposed().matmul(&h.matmul(u));
        let mut eu = Array4D::<f64>::new(n, n, n, n);
        for w in 0..n {
            for v in 0..n {
                for q in 0..n {
                    for p in 0..n {
                        let mut sum = 0.0;
                        for x in 0..n * n * n * n {
                            let (i, j, k, l) = (x % n, x / n % n, x / (n * n) % n, x / (n * n * n));
                            sum += u[(i, p)] * u[(j, q)] * u[(k, v)] * u[(l, w)] * eri[(i, j, k, l)];
                        }
                        eu[(p, q, v, w)] = sum;
                    }
                }
            }
        }
        (hu, eu)
    };
    // The roots as CSF vectors, or (`as_determinants`, 2M_s) as determinant vectors of that sector.
    let solve = |multiplicity: usize, h: &Matrix<f64>, eri: &Array4D<f64>, roots: std::ops::Range<usize>, as_determinants: Option<i64>| -> (Vec<f64>, CiVectorsOnFile) {
        let hamiltonian = ActiveHamiltonian::new(core, h, eri);
        let space = CiSpace::cas(2, n, multiplicity).unwrap();
        let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
        let bound = engine.bind(&hamiltonian).unwrap();
        let d = bound.dimension();
        let found = davidson(&bound, &DavidsonSettings { residual_threshold: 1e-12, ..DavidsonSettings::new(d) }, None).unwrap();
        let mut kept = CiVectors::with_capacity(bound.local_dimension(), roots.len());
        for k in roots.clone() {
            kept.push(found.vectors.col(k));
        }
        let Some(two_ms) = as_determinants else { return (found.energies[roots].to_vec(), stored_reversed(&bound, &kept)) };
        let sector = space.with_ms(two_ms).unwrap();
        let mut at = CsfEngine::new(&sector, &Communicator::single()).unwrap();
        let expansion = at.bind(&hamiltonian).unwrap();
        let mut determinants = CiVectors::zeros(expansion.determinants().local_dimension(), kept.len());
        for k in 0..kept.len() {
            expansion.expand(kept.col(k), determinants.col_mut(k)).unwrap();
        }
        let mut det = DeterminantEngine::new(&sector, CiBasis::Determinants, &Communicator::single()).unwrap();
        (found.energies[roots].to_vec(), stored_reversed(&det.bind(&hamiltonian).unwrap(), &determinants))
    };
    let (u, v) = (rotation(0, 2, 0.4, true), rotation(1, 2, -0.7, false));
    let ((h_u, e_u), (h_v, e_v)) = (transform(&u), transform(&v));
    let mut identity = Matrix::<f64>::new(n, n);
    for k in 0..n {
        identity[(k, k)] = 1.0;
    }
    let mut so_energies: Vec<Vec<f64>> = Vec::new();
    for (label, sectors) in [("CSFs", [None, None, None]), ("determinants", [Some(-2), Some(0), Some(0)])] {
        let (ea, ca) = solve(3, &h, &eri, 0..3, sectors[0]);
        let (eb, cb) = solve(1, &h_u, &e_u, 0..4, sectors[1]);
        let (ec, cc) = solve(1, &h_v, &e_v, 2..6, sectors[2]);
        let types = ['2'; 3];
        let runs = [
            OneRun { orbitals: &identity, type_indices: &types, energies: &ea, ci: &ca, next_energy: None },
            OneRun { orbitals: &u, type_indices: &types, energies: &eb, ci: &cb, next_energy: None },
            OneRun { orbitals: &v, type_indices: &types, energies: &ec, ci: &cc, next_energy: None },
        ];
        let position = vec![Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n)];
        let electric = properties::OneElectronOperator::electric_dipole_of(&position);
    let dipoles = DipoleIntegrals { electric: &electric, spin: None };
        let mut dense = DenseIntegrals { eri: eri.view() };
        let same_spin = SameSpinIntegrals { h1: &h, scalar_energy: core, integrals: &mut dense };
        let result = several_runs(&StateInteractionParameters::default(), &runs, &identity, &dipoles, Some(&a), None, None, Some(same_spin), false, &Communicator::single(), &runtime::budget::Budget::default()).unwrap();

        let (singlets_all, _) = solve(1, &h, &eri, 0..6, None);
        let singlets = result.spin_free.iter().find(|s| s.two_s == 0).expect("the singlets");
        assert_eq!((singlets.energies.len(), singlets.dropped), (6, 2), "{label}: six singlets from eight run states, two dependencies");
        for (k, (x, y)) in singlets.energies.iter().zip(&singlets_all).enumerate() {
            assert!((x - y).abs() < 1e-10, "{label}: singlet {k}: several runs {x} vs the CI {y}");
        }
        let so = result.spin_orbit.expect("SO states");
        for doi in ["10.1016/0009-2614(89)85347-3", "10.1002/qua.560300404", "10.1016/S0009-2614(02)00498-0"] {
            assert!(crate::citations::is_cited(doi), "{doi} not cited");
        }
        so_energies.push(so.energies.clone());
        let fci = spin_orbital_fci(n, 2, core, &h, &eri, &a);
        assert_eq!(so.energies.len(), fci.len());
        for (k, (x, y)) in so.energies.iter().zip(&fci).enumerate() {
            assert!((x - y).abs() < 1e-9, "{label}: SO state {k}: three runs {x} vs full CI {y}");
        }

        // EJOB (energies of another level, overlap coupling): run C's energies raised by delta, run B's kept. Singlets
        // 1-2 (B only) stay, 5-6 (C only) rise by delta, and 3-4, in both runs, by delta / 2: the overlap coupling
        // 1/2 S (E_B + E_C) makes the shared state's energy the two runs' mean. (The computed coupling would give
        // delta / 4, a coupling without the 1/2 3 delta / 4.)
        let delta = 0.01;
        let raised: Vec<f64> = ec.iter().map(|e| e + delta).collect();
        let runs = [
            OneRun { orbitals: &u, type_indices: &types, energies: &eb, ci: &cb, next_energy: None },
            OneRun { orbitals: &v, type_indices: &types, energies: &raised, ci: &cc, next_energy: None },
        ];
        let mut dense = DenseIntegrals { eri: eri.view() };
        let same_spin = SameSpinIntegrals { h1: &h, scalar_energy: core, integrals: &mut dense };
        let params = StateInteractionParameters { energies: crate::Energies::Caspt2, ..StateInteractionParameters::default() };
        let result = several_runs(&params, &runs, &identity, &dipoles, None, None, None, Some(same_spin), false, &Communicator::single(), &runtime::budget::Budget::default()).unwrap();
        let singlets = &result.spin_free[0];
        assert_eq!((singlets.energies.len(), singlets.dropped), (6, 2));
        for (k, (x, y)) in singlets.energies.iter().zip(&singlets_all).enumerate() {
            let expected = y + delta * [0.0, 0.0, 0.5, 0.5, 1.0, 1.0][k];
            assert!((x - expected).abs() < 1e-10, "{label}: EJOB singlet {k}: {x} vs {expected}");
        }
    }
    let difference = so_energies[0].iter().zip(&so_energies[1]).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    assert!(difference < 1e-11, "SO states from CSF and determinant vectors differ by {difference}");
}
