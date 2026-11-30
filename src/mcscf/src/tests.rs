// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Tests on a real molecule (water, STO-3G: 7 orbitals, 10 electrons) with real integrals, without
// an SCF: any orthonormal orbitals serve, since what is tested is the active-space Hamiltonian and
// the CASCI built on it.

use aedelsten::arrays::matrix::{Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait};
use ci::CiBasis;
use integrals::{EriStorage, IntegralInput, Screening};
use runtime::communicator::Communicator;

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::matrix::MatrixTraitMut;

use crate::casci::{run_casci, CasciParameters, Polarization, StartingOrbitals};
use crate::density_terms::DensityTerm;
use integrals::transform::TwoElectronOperator;
use crate::active_integrals;

const WATER: &str = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                     Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";

// Ammonia, C3v (C3 along z), STO-3G: 8 orbitals, 10 electrons; occupied 1a1 2a1 1e 3a1, virtual 4a1 2e.
const AMMONIA: &str = "Basis set\n    N.STO-3G\n    N1 0.0 0.0 0.0\nEnd of Basis\n\
                       Basis set\n    H.STO-3G\n    H1 1.7720 0.0 -0.7220\n    H2 -0.8860 1.5345970155 -0.7220\n    \
                       H3 -0.8860 -1.5345970155 -0.7220\nEnd of Basis\n";

fn context_of(tag: &str, input: &str) -> aedelsten::AedelstenContext {
    let path = std::env::temp_dir().join(format!("mcscf_test_{}_{}.inp", std::process::id(), tag));
    std::fs::write(&path, input).unwrap();
    let ctx = aedelsten::AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
    std::fs::remove_file(&path).ok();
    ctx
}

/// The context set up for `storage`, and its integrals.
fn setup(tag: &str, storage: EriStorage) -> (aedelsten::AedelstenContext, IntegralInput) {
    setup_of(tag, WATER, storage, false)
}

/// The context of `input` set up for `storage`, with its full point group if `symmetric` (set before the integrals,
/// so aedelsten cleans them), and its integrals.
fn setup_of(tag: &str, input: &str, storage: EriStorage, symmetric: bool) -> (aedelsten::AedelstenContext, IntegralInput) {
    let mut ctx = context_of(tag, input);
    if symmetric {
        ctx.set_symmetry(aedelsten::PointGroupRequest::Highest, aedelsten::SymmetryOptions::default()).unwrap();
    }
    let screening = Screening::from_thresholds(1e-14, 1e-14);
    ctx.set_shell_pairs(screening.overlap).unwrap();
    // Far more than STO-3G needs (a few KB); real runs measure it from the basis (the driver's integral scratch).
    ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
    if storage == EriStorage::Direct {
        ctx.set_eri_data(screening.schwarz).unwrap();
    }
    let integrals = IntegralInput::set_integrals(&mut ctx, None, storage, false, 0.0, screening).unwrap();
    (ctx, integrals)
}

/// Orthonormal orbitals: the symmetric orthonormalization of the AO basis, times `rotation`.
fn orbitals(integrals: &IntegralInput, rotation: Option<&Matrix<f64>>) -> Matrix<f64> {
    let x = orbitals::form_orthonormal_basis(&integrals.overlap, 1e-10).unwrap();
    match rotation {
        Some(u) => x.matmul(u),
        None => x,
    }
}

/// An orthogonal matrix: the eigenvectors of a fixed pseudo-random symmetric one.
fn orthogonal(n: usize, seed: u64) -> Matrix<f64> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let mut m = Matrix::<f64>::new(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v = next();
            m[(i, j)] = v;
            m[(j, i)] = v;
        }
    }
    m.eigenvectors().1
}

/// Energies rising with the orbitals' order: equal occupations are taken in that order.
fn in_order(n: usize) -> Vec<f64> {
    (0..n).map(|j| j as f64).collect()
}

fn casci_energy(integrals: &IntegralInput, ctx: &aedelsten::AedelstenContext, c: &Matrix<f64>, types: &[char], params: &CasciParameters) -> Vec<f64> {
    let occupations = vec![0.0; c.cols()];
    let energies = in_order(c.cols());
    let start = StartingOrbitals { orbitals: c, occupations: &occupations, energies: &energies, type_indices: types, symmetry_labels: None, ci: None, description: "test".into() };
    let mut backend = integrals.eri_backend(ctx, None).unwrap();
    let result = run_casci(params, &start, 10, integrals, &mut backend, &Communicator::single(), None, None, &runtime::budget::Budget::default()).unwrap();
    assert!(result.converged);
    result.roots.iter().map(|r| r.energy).collect()
}

/// `casci_energy` with a density-dependent term.
fn polarized_casci(integrals: &IntegralInput, ctx: &aedelsten::AedelstenContext, c: &Matrix<f64>, types: &[char], params: &CasciParameters, term: &mut dyn DensityTerm) -> crate::CasciResult {
    let occupations = vec![0.0; c.cols()];
    let energies = in_order(c.cols());
    let start = StartingOrbitals { orbitals: c, occupations: &occupations, energies: &energies, type_indices: types, symmetry_labels: None, ci: None, description: "test".into() };
    let mut backend = integrals.eri_backend(ctx, None).unwrap();
    let result = run_casci(params, &start, 10, integrals, &mut backend, &Communicator::single(), Some(term), None, &runtime::budget::Budget::default()).unwrap();
    assert!(result.converged);
    result
}

/// A model term with a fixed symmetric matrix M: `E(D) = tr(D V0)` with `V = V0 = M` (linear), or
/// `E(D) = 1/2 a tr(D M)^2` with `V = a tr(D M) M` (quadratic). Keeps the last trace `tr(D M)` per state.
struct ModelTerm {
    m: Matrix<f64>,
    quadratic: Option<f64>,
    traces: Vec<f64>,
}

impl ModelTerm {
    fn one(&mut self, density: &[f64], operator: &mut [f64]) -> (f64, f64) {
        let t = density.iter().zip(self.m.get_data()).map(|(d, m)| d * m).sum::<f64>();
        let (scale, energy) = match self.quadratic {
            None => (1.0, t),
            Some(a) => (a * t, 0.5 * a * t * t),
        };
        for (o, m) in operator.iter_mut().zip(self.m.get_data()) {
            *o = scale * m;
        }
        (t, energy)
    }
}

impl DensityTerm for ModelTerm {
    fn evaluate(&mut self, density: &Matrix<f64>, operator: &mut Matrix<f64>) -> Result<f64, String> {
        let (t, energy) = self.one(density.get_data(), operator.get_data_mut());
        self.traces = vec![t];
        Ok(energy)
    }

    fn evaluate_states(&mut self, densities: &Array3D<f64>, operators: &mut Array3D<f64>, energies: &mut [f64]) -> Result<(), String> {
        let block = densities.dim0() * densities.dim1();
        self.traces.clear();
        for ((d, o), e) in densities.get_data().chunks_exact(block).zip(operators.get_data_mut().chunks_exact_mut(block)).zip(energies.iter_mut()) {
            let (t, energy) = self.one(d, o);
            self.traces.push(t);
            *e = energy;
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "model term"
    }
}

/// A fixed, symmetric, pseudo-random AO matrix of entries in (-scale/2, scale/2).
fn symmetric(n: usize, seed: u64, scale: f64) -> Matrix<f64> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let mut m = Matrix::<f64>::new(n, n);
    for j in 0..n {
        for i in 0..=j {
            let v = scale * next();
            m[(i, j)] = v;
            m[(j, i)] = v;
        }
    }
    m
}

/// A term linear in the density is just a one-electron operator: polarizable CASCI with `E(D) = tr(D V0)` gives
/// the plain CASCI in h1 + V0, root by root, state-averaged and state-specific. Checks the shift of the core energy
/// and h_eff, the AO density, and the energy correction (here `-tr(D V0) + tr(D V0)`).
#[test]
fn a_linear_term_is_a_one_electron_operator() {
    let (ctx, mut integrals) = setup("linear_term", EriStorage::Stored);
    let c = orbitals(&integrals, Some(&orthogonal(7, 5)));
    let types = ['I', 'I', 'I', '2', '2', '2', '2'];
    let v0 = symmetric(7, 17, 0.1);
    let mut polarized = Vec::new();
    for polarization in [Polarization::StateAveraged, Polarization::StateSpecific] {
        let params = CasciParameters { roots: 3, polarization, residual_threshold: 1e-9, ..CasciParameters::default() };
        let mut term = ModelTerm { m: v0.clone(), quadratic: None, traces: Vec::new() };
        polarized.push((polarization, polarized_casci(&integrals, &ctx, &c, &types, &params, &mut term)));
    }
    integrals.h1.add_in_place(&v0);
    let params = CasciParameters { roots: 3, residual_threshold: 1e-9, ..CasciParameters::default() };
    let plain = casci_energy(&integrals, &ctx, &c, &types, &params);
    for (polarization, result) in polarized {
        for (k, (root, reference)) in result.roots.iter().zip(&plain).enumerate() {
            assert!((root.energy - reference).abs() < 1e-9, "{polarization:?} root {k}: {} vs {reference}", root.energy);
        }
    }
}

/// At self-consistency with a term that is not linear, `E(D) = 1/2 a tr(D M)^2`, root k is the plain CASCI root
/// in h1 + V(D*) for its converged density D* (the average one for state-averaged, its own for state-specific), and
/// its energy is that root's minus `tr(D* V) - E(D*) = 1/2 a t*^2`, with `t* = tr(D* M)`; with unequal weights the
/// average density is the weighted one. One root: the two polarizations solve the same equations.
#[test]
fn a_quadratic_term_converges_to_its_fixed_point_with_the_corrected_energy() {
    let (ctx, mut integrals) = setup("quadratic_term", EriStorage::Stored);
    let c = orbitals(&integrals, Some(&orthogonal(7, 5)));
    let types = ['I', 'I', 'I', '2', '2', '2', '2'];
    let (m, a) = (symmetric(7, 23, 0.2), 0.5);
    let h1 = integrals.h1.clone();
    let mut one_root = Vec::new();
    let cases = [
        (Polarization::StateAveraged, 1, None),
        (Polarization::StateSpecific, 1, None),
        (Polarization::StateAveraged, 3, None),
        (Polarization::StateAveraged, 3, Some(vec![2.0, 1.0, 1.0])),
        (Polarization::StateSpecific, 3, None),
    ];
    for (polarization, roots, weights) in cases {
        let params = CasciParameters { roots, polarization, weights, residual_threshold: 1e-9, polarization_threshold: Some(1e-9), ..CasciParameters::default() };
        let mut term = ModelTerm { m: m.clone(), quadratic: Some(a), traces: Vec::new() };
        let result = polarized_casci(&integrals, &ctx, &c, &types, &params, &mut term);
        if roots == 1 {
            one_root.push(result.roots[0].energy);
        }
        for k in 0..roots {
            let t = term.traces[if polarization == Polarization::StateAveraged { 0 } else { k }];
            assert!((result.roots[k].term_energy.unwrap() - 0.5 * a * t * t).abs() < 1e-12);
            integrals.h1.get_data_mut().copy_from_slice(h1.get_data());
            integrals.h1.add_scaled_in_place(&m, a * t);
            let plain = casci_energy(&integrals, &ctx, &c, &types, &CasciParameters { residual_threshold: 1e-9, ..params.clone() })[k];
            let expected = plain - 0.5 * a * t * t;
            assert!((result.roots[k].energy - expected).abs() < 1e-8, "{polarization:?}, {roots} roots, root {k}: {} vs {expected}", result.roots[k].energy);
        }
        integrals.h1.get_data_mut().copy_from_slice(h1.get_data());
    }
    assert!((one_root[0] - one_root[1]).abs() < 1e-9, "one root: averaged {} vs specific {}", one_root[0], one_root[1]);
}

/// A term invariant under rotations within a degenerate pair that stabilizes either component in its own environment:
/// `E(D) = 1/2 a (t1^2 + t2^2)`, `V = a (t1 M1 + t2 M2)`, with `t_i = tr(D M_i)` and, for the pair's orbitals u and
/// w, `M1 = S (u u^T - w w^T) S`, `M2 = S (u w^T + w u^T) S` (the pair's E-like density differences); a < 0.
struct PairTerm {
    m: [Matrix<f64>; 2],
    a: f64,
}

impl PairTerm {
    fn one(&self, density: &[f64], operator: &mut [f64]) -> f64 {
        let t: Vec<f64> = self.m.iter().map(|m| density.iter().zip(m.get_data()).map(|(d, m)| d * m).sum()).collect();
        for (k, o) in operator.iter_mut().enumerate() {
            *o = self.a * (t[0] * self.m[0].get_data()[k] + t[1] * self.m[1].get_data()[k]);
        }
        0.5 * self.a * (t[0] * t[0] + t[1] * t[1])
    }
}

impl DensityTerm for PairTerm {
    fn evaluate(&mut self, density: &Matrix<f64>, operator: &mut Matrix<f64>) -> Result<f64, String> {
        Ok(self.one(density.get_data(), operator.get_data_mut()))
    }

    fn evaluate_states(&mut self, densities: &Array3D<f64>, operators: &mut Array3D<f64>, energies: &mut [f64]) -> Result<(), String> {
        let block = densities.dim0() * densities.dim1();
        for ((d, o), e) in densities.get_data().chunks_exact(block).zip(operators.get_data_mut().chunks_exact_mut(block)).zip(energies.iter_mut()) {
            *e = self.one(d, o);
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "pair term"
    }
}

/// State-specific polarization of a degenerate pair: NH3^3+, CAS(3,2) over the occupied e pair, a 2E doublet, with a
/// term (`PairTerm`) that lowers either component in the environment its own density polarizes. With the point group
/// the pair is one level and shares the environment of its averaged density, which has no E-like part: converged, the
/// plain pair (as state-averaged), degenerate. Without one each component polarizes its own environment, is lowered
/// below its partner in its own Hamiltonian, and the roots, taken by energy order, swap: not converged.
#[test]
fn state_specific_polarization_of_a_degenerate_pair() {
    for symmetric in [true, false] {
        let (ctx, integrals) = setup_of(&format!("ss_degenerate_pair_{symmetric}"), AMMONIA, EriStorage::Stored, symmetric);
        let group = orbitals::PointGroup::of(&ctx);
        let (c, occupations) = rhf_orbitals(&ctx, &integrals);
        let sc = integrals.overlap.matmul(&c);
        let n = c.rows();
        let (u, w) = (sc.get_col(2), sc.get_col(3));
        let (mut m1, mut m2) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
        for (q, (m1_col, m2_col)) in m1.iter_mut().zip(m2.iter_mut()).enumerate() {
            for (p, (m1_pq, m2_pq)) in m1_col.iter_mut().zip(m2_col.iter_mut()).enumerate() {
                *m1_pq = u[p] * u[q] - w[p] * w[q];
                *m2_pq = u[p] * w[q] + w[p] * u[q];
            }
        }
        let a = -0.05;
        let types = vec!['S'; c.cols()];
        let energies = in_order(c.cols());
        let run = |polarization| {
            let params = CasciParameters { cas: Some((3, 2)), roots: 2, polarization, residual_threshold: 1e-10, polarization_threshold: Some(1e-9), ..CasciParameters::default() };
            let start = StartingOrbitals { orbitals: &c, occupations: &occupations, energies: &energies, type_indices: &types, symmetry_labels: None, ci: None, description: "test".into() };
            let mut backend = integrals.eri_backend(&ctx, None).unwrap();
            let mut term = PairTerm { m: [m1.clone(), m2.clone()], a };
            run_casci(&params, &start, 7, &integrals, &mut backend, &Communicator::single(), Some(&mut term), group, &runtime::budget::Budget::default()).unwrap()
        };
        let averaged = run(Polarization::StateAveraged);
        assert!(averaged.converged);
        let e0 = averaged.roots[0].energy;
        assert!((averaged.roots[1].energy - e0).abs() < 1e-8, "the 2E pair is degenerate: {} vs {e0}", averaged.roots[1].energy);
        assert!(averaged.roots[0].term_energy.unwrap().abs() < 1e-10);
        let specific = run(Polarization::StateSpecific);
        if symmetric {
            assert!(specific.converged, "one level: not converged after {} iterations", specific.term_iterations);
            for (k, root) in specific.roots.iter().enumerate() {
                assert!(root.term_energy.unwrap().abs() < 1e-10, "root {k}: E(D) {}", root.term_energy.unwrap());
                assert!((root.energy - e0).abs() < 1e-8, "root {k}: {} vs {e0}", root.energy);
            }
        } else {
            assert!(!specific.converged, "each component in its own environment: the roots swap");
        }
    }
}

/// State-specific polarization in a CASSCF is the state-averaged one when every environment's operator is the same: a
/// term linear in the density (water, two roots, each its own environment) gives the same states, energies and
/// orbitals' energy; and with the point group a degenerate level (NH3^3+'s 2E pair, `PairTerm`) is one environment,
/// its averaged density's, which gives the state-averaged CASSCF and keeps the pair degenerate.
#[test]
fn state_specific_casscf_with_equal_environments_is_state_averaged() {
    let casscf_with = |integrals: &IntegralInput, ctx: &aedelsten::AedelstenContext, n_electrons, cas, polarization, term: &mut dyn DensityTerm, group| {
        let (c, occupations) = rhf_orbitals(ctx, integrals);
        let params = crate::McscfParameters {
            ci: CasciParameters { cas: Some(cas), roots: 2, polarization, residual_threshold: 1e-11, polarization_threshold: Some(1e-10), ..CasciParameters::default() },
            optimization: crate::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-8, max_iterations: 300, ..Default::default() },
            file_labels: false,
        };
        let types = vec!['S'; c.cols()];
        let energies = in_order(c.cols());
        let start = StartingOrbitals { orbitals: &c, occupations: &occupations, energies: &energies, type_indices: &types, symmetry_labels: None, ci: None, description: "test".into() };
        let mut backend = integrals.eri_backend(ctx, None).unwrap();
        let result = crate::run_mcscf(&params, &start, n_electrons, integrals, &mut backend, &Communicator::single(), Some(term), group, &runtime::budget::Budget::default(), None).unwrap();
        assert!(result.converged, "{polarization:?}");
        result
    };
    let compare = |what: &str, averaged: &crate::McscfResult, specific: &crate::McscfResult| {
        assert!((averaged.energy - specific.energy).abs() < 1e-9, "{what}: averaged {} vs specific {}", averaged.energy, specific.energy);
        for (k, (a, b)) in averaged.states.iter().zip(&specific.states).enumerate() {
            assert!((a.energy - b.energy).abs() < 1e-8, "{what}, state {k}: averaged {} vs specific {}", a.energy, b.energy);
        }
    };

    let (ctx, integrals) = setup("ss_linear", EriStorage::Stored);
    let v0 = symmetric(7, 37, 0.1);
    let run = |polarization| {
        let mut term = ModelTerm { m: v0.clone(), quadratic: None, traces: Vec::new() };
        casscf_with(&integrals, &ctx, 10, (4, 3), polarization, &mut term, None)
    };
    let (averaged, specific) = (run(Polarization::StateAveraged), run(Polarization::StateSpecific));
    compare("linear term", &averaged, &specific);

    let (ctx, integrals) = setup_of("ss_level", AMMONIA, EriStorage::Stored, true);
    let group = orbitals::PointGroup::of(&ctx);
    let (c, _) = rhf_orbitals(&ctx, &integrals);
    let sc = integrals.overlap.matmul(&c);
    let n = c.rows();
    let (u, w) = (sc.get_col(2), sc.get_col(3));
    let (mut m1, mut m2) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    for (q, (m1_col, m2_col)) in m1.iter_mut().zip(m2.iter_mut()).enumerate() {
        for (p, (m1_pq, m2_pq)) in m1_col.iter_mut().zip(m2_col.iter_mut()).enumerate() {
            *m1_pq = u[p] * u[q] - w[p] * w[q];
            *m2_pq = u[p] * w[q] + w[p] * u[q];
        }
    }
    let run = |polarization| {
        let mut term = PairTerm { m: [m1.clone(), m2.clone()], a: -0.05 };
        casscf_with(&integrals, &ctx, 7, (3, 2), polarization, &mut term, group)
    };
    let (averaged, specific) = (run(Polarization::StateAveraged), run(Polarization::StateSpecific));
    compare("degenerate level", &averaged, &specific);
    assert!((specific.states[0].energy - specific.states[1].energy).abs() < 1e-8, "the 2E pair stays degenerate");
}

/// State-specific polarizable CASSCF: its functional, `sum_k w_k (<H0>_k + E(D_k))` with each state self-consistent in
/// its own environment, is what the state-specific polarizable CASCI gives in fixed orbitals. At convergence the CASCI
/// in the converged orbitals reproduces the energy and the states, and changes only to second order along a rotation
/// of them (the gradient is the functional's: without the states' own active rows it is not stationary there).
#[test]
fn state_specific_polarizable_casscf_is_stationary() {
    let (ctx, integrals) = setup("ss_casscf", EriStorage::Stored);
    let (c, occupations) = rhf_orbitals(&ctx, &integrals);
    let (m, a) = (symmetric(7, 29, 0.3), -0.5);
    let ci = CasciParameters { cas: Some((4, 3)), roots: 2, polarization: Polarization::StateSpecific, residual_threshold: 1e-11, polarization_threshold: Some(1e-11), ..CasciParameters::default() };
    let params = crate::McscfParameters {
        ci: ci.clone(),
        optimization: crate::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-9, max_iterations: 300, ..Default::default() },
        file_labels: false,
    };
    let types = vec!['S'; c.cols()];
    let energies = in_order(c.cols());
    let start = StartingOrbitals { orbitals: &c, occupations: &occupations, energies: &energies, type_indices: &types, symmetry_labels: None, ci: None, description: "test".into() };
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let mut term = ModelTerm { m: m.clone(), quadratic: Some(a), traces: Vec::new() };
    let result = crate::run_mcscf(&params, &start, 10, &integrals, &mut backend, &Communicator::single(), Some(&mut term), None, &runtime::budget::Budget::default(), None).unwrap();
    assert!(result.converged);
    assert!(crate::citations::state_specific_environments_cited(), "the state-specific environments' entry is cited");
    drop(backend);

    let casci = |orbitals: &Matrix<f64>| {
        let mut term = ModelTerm { m: m.clone(), quadratic: Some(a), traces: Vec::new() };
        polarized_casci(&integrals, &ctx, orbitals, &result.type_indices, &ci, &mut term)
    };
    let average = |r: &crate::CasciResult| 0.5 * (r.roots[0].energy + r.roots[1].energy);
    let at = casci(&result.orbitals);
    assert!((average(&at) - result.energy).abs() < 1e-9, "CASCI {} vs CASSCF {}", average(&at), result.energy);
    for (k, (root, state)) in at.roots.iter().zip(&result.states).enumerate() {
        assert!((root.energy - state.energy).abs() < 1e-8, "state {k}: CASCI {} vs CASSCF {}", root.energy, state.energy);
    }
    // A rotation between the spaces (3 inactive, 3 active, 1 virtual), both ways.
    let n = c.cols();
    let random = orthogonal(n, 31);
    let space = |p: usize| if p < 3 { 0 } else if p < 6 { 1 } else { 2 };
    let mut kappa = Matrix::<f64>::new(n, n);
    for q in 0..n {
        for p in 0..q {
            if space(p) != space(q) {
                kappa[(p, q)] = random[(p, q)];
                kappa[(q, p)] = -random[(p, q)];
            }
        }
    }
    let rotated = |step: f64| {
        let mut scaled = kappa.clone();
        aedelsten::arrays::vector_math::scale_in_place(scaled.get_data_mut(), step);
        let mut u = Matrix::<f64>::new(n, n);
        orbitals::OrbitalRotation::new(n).exp_into(&scaled, &mut u).unwrap();
        result.orbitals.matmul(&u)
    };
    // Central differences at two steps, Richardson-extrapolated: their error, delta^2 E'''/6, cancels.
    let central = |delta: f64| (average(&casci(&rotated(delta))) - average(&casci(&rotated(-delta)))) / (2.0 * delta);
    let (coarse, fine) = (central(2e-3), central(1e-3));
    let slope = (4.0 * fine - coarse) / 3.0;
    assert!(slope.abs() < 1e-8, "slope {slope:.3e} along a rotation of the converged orbitals (central differences {coarse:.3e}, {fine:.3e})");
}

/// A CAS(2,1) holds one closed-shell determinant: its energy must be that determinant's, computed
/// directly from the AO density, `E_nuc + tr(D h) + 1/2 tr(D (J[D] - 1/2 K[D]))`. Checks the core
/// energy, h_eff and the active integrals together.
#[test]
fn a_one_determinant_cas_reproduces_the_determinant_energy() {
    let (ctx, integrals) = setup("one_det", EriStorage::Stored);
    let c = orbitals(&integrals, Some(&orthogonal(7, 3)));
    // Orbitals 0..4 occupied (4 inactive + 1 active), the rest secondary.
    let types = ['I', 'I', '2', 'I', 'I', 'S', 'S'];
    let energy = casci_energy(&integrals, &ctx, &c, &types, &CasciParameters::default())[0];

    let n = 7;
    let mut d = Matrix::<f64>::new(n, n);
    for k in [0, 1, 2, 3, 4] {
        for j in 0..n {
            for i in 0..n {
                d[(i, j)] += 2.0 * c[(i, k)] * c[(j, k)];
            }
        }
    }
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let (mut j, mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    backend.build_j_and_k(&d, &mut j, &mut k, &mut scratch, -0.5, 0.0);
    j.add_in_place(&k);
    let dot = |a: &Matrix<f64>, b: &Matrix<f64>| a.get_data().iter().zip(b.get_data()).map(|(x, y)| x * y).sum::<f64>();
    let reference = integrals.scalar_energy + dot(&d, &integrals.h1) + 0.5 * dot(&d, &j);
    assert!((energy - reference).abs() < 1e-10, "CASCI {energy} vs determinant {reference}");
}

/// Full CI (every orbital active) does not depend on the orbitals: two unrelated orthonormal sets
/// give the same roots, in CSFs and in determinants.
#[test]
fn full_ci_is_invariant_to_the_orbitals_and_the_basis() {
    let (ctx, integrals) = setup("fci", EriStorage::Stored);
    let types = ['2'; 7];
    let params = CasciParameters { roots: 3, ..CasciParameters::default() };
    let a = casci_energy(&integrals, &ctx, &orbitals(&integrals, None), &types, &params);
    let b = casci_energy(&integrals, &ctx, &orbitals(&integrals, Some(&orthogonal(7, 11))), &types, &params);
    let determinants = CasciParameters { basis: CiBasis::Determinants, multiplicity: Some(1), ..params.clone() };
    let c = casci_energy(&integrals, &ctx, &orbitals(&integrals, None), &types, &determinants);
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() < 1e-9, "root {k}: {} vs {}", a[k], b[k]);
    }
    // Determinants at M_s = S = 0 hold the triplets too: the singlet ground state is still root 0.
    assert!((a[0] - c[0]).abs() < 1e-9, "CSFs {} vs determinants {}", a[0], c[0]);
}

/// Stored and direct integrals give the same active-space Hamiltonian.
#[test]
fn stored_and_direct_active_integrals_agree() {
    let (ctx_s, stored) = setup("stored", EriStorage::Stored);
    let (ctx_d, direct) = setup("direct", EriStorage::Direct);
    let c = orbitals(&stored, Some(&orthogonal(7, 5)));
    let a = active_integrals(&stored, &mut stored.eri_backend(&ctx_s, None).unwrap(), &c, 2, 4).unwrap();
    let b = active_integrals(&direct, &mut direct.eri_backend(&ctx_d, None).unwrap(), &c, 2, 4).unwrap();
    assert!((a.core_energy - b.core_energy).abs() < 1e-10, "{} vs {}", a.core_energy, b.core_energy);
    for (x, y) in a.h.get_data().iter().zip(b.h.get_data()) {
        assert!((x - y).abs() < 1e-10);
    }
    use aedelsten::arrays::array4d::Array4DTrait;
    for (x, y) in a.eri.get_data().iter().zip(b.eri.get_data()) {
        assert!((x - y).abs() < 1e-10);
    }
}

#[test]
fn parameters_take_their_keys_and_refuse_anything_else() {
    let mut p = CasciParameters::default();
    p.set("cas", "6,6").unwrap();
    p.set("roots", "3").unwrap();
    p.set("ms", "-0.5").unwrap();
    p.set("ci-basis", "determinants").unwrap();
    assert_eq!((p.cas, p.roots, p.two_ms, p.basis), (Some((6, 6)), 3, Some(-1), CiBasis::Determinants));
    assert!(p.set("ms", "0.3").is_err());
    assert!(p.set("cas", "6").is_err());
    assert!(p.set("roots", "0").is_err());
    assert!(p.set("no-such-key", "1").unwrap_err().contains("known:"));
    p.set("weights", "2, 1,1").unwrap();
    assert_eq!(p.state_weights(3).unwrap(), vec![0.5, 0.25, 0.25]);
    assert!(p.state_weights(2).unwrap_err().contains("one per root"));
    assert_eq!(CasciParameters::default().state_weights(4).unwrap(), vec![0.25; 4]);
    assert!(p.set("weights", "1,-1").is_err());
    assert!(p.set("weights", "0,0").is_err());
    p.set("start", "Model").unwrap();
    assert_eq!(p.start, Some(orbitals::StartFrom::Guess(orbitals::GuessFock::Model)));
    p.set("start", "x.scf.h5").unwrap();
    assert_eq!(p.start, Some(orbitals::StartFrom::File("x.scf.h5".to_string())));
    p.set("ci-print", "Iterations").unwrap();
    assert!(p.print_iterations);
    assert!(p.set("ci-print", "all").is_err());
    p.set("ci-guess-perturbation", "0.01").unwrap();
    assert_eq!(p.guess_perturbation, 0.01);
    assert!(p.set("ci-guess-perturbation", "-1").is_err());
    // Every key in the table is one `set` knows.
    for key in CasciParameters::KEYS {
        let probe = match key.name {
            "cas" => "2,2",
            "ci-basis" => "csf",
            "start" => "x.scf.h5",
            "polarization" => "ss",
            "polarization-density-change" => "1e-8",
            "ci-residual" | "ms" => "0.5",
            "ci-subspace" => "8",
            "ci-guess-size" | "ci-extra-roots" => "2",
            "ci-print" => "iterations",
            "no-pure-components" => "true",
            "ci-guess-perturbation" => "0.01",
            _ => "1",
        };
        CasciParameters::default().set(key.name, probe).unwrap_or_else(|e| panic!("{}: {e}", key.name));
    }
}

/// The lowest roots Davidson finds must be the lowest of the exact spectrum. Unit-vector guesses on
/// the lowest diagonal elements miss one here: the third singlet, -74.4716, is skipped for -74.4146
/// at subspace 24 and 60 and reported converged, because no guess vector carries its direction. Two
/// defences together find it at every subspace size, also with explicit subspaces far smaller than
/// the space (where real CAS calculations are): the explicit-subspace guess (H exactly among the
/// lowest configurations) and two extra roots solved for alongside the wanted ones (the default for
/// more than one root). Neither alone suffices here: an explicit subspace below about 60 of the 196
/// CSFs still skips the root at some subspace sizes.
#[test]
fn davidson_finds_the_lowest_roots_of_the_exact_spectrum() {
    use ci::davidson::{davidson, DavidsonSettings};
    use ci::{ActiveHamiltonian, CiEngine, CiHamiltonian, CiSpace, CiVectors};
    let (ctx, integrals) = setup("exact", EriStorage::Stored);
    let c = orbitals(&integrals, None);
    let ham = active_integrals(&integrals, &mut integrals.eri_backend(&ctx, None).unwrap(), &c, 0, 7).unwrap();
    let space = CiSpace::cas(10, 7, 1).unwrap();
    let h = ActiveHamiltonian::new(ham.core_energy, &ham.h, &ham.eri);
    let mut engine = crate::casci::tests_support::csf(&space);
    let b = engine.bind(&h).unwrap();
    let d = b.dimension();
    let mut units = CiVectors::zeros(d, d);
    for i in 0..d {
        units.col_mut(i)[i] = 1.0;
    }
    let mut cols = CiVectors::zeros(d, d);
    b.sigma(&units, 0..d, &mut cols).unwrap();
    let mut dense = Matrix::<f64>::new(d, d);
    for j in 0..d {
        for i in 0..d {
            dense[(i, j)] = cols.col(j)[i];
        }
    }
    let (exact, _) = dense.eigenvectors();
    for explicit_subspace in [0, 10, 20, 40, 400] {
        for subspace in [12, 24, 60] {
            let settings = DavidsonSettings { residual_threshold: 1e-7, max_iterations: 400, max_subspace: subspace, explicit_subspace, ..DavidsonSettings::new(3) };
            let found = davidson(&b, &settings, None).unwrap();
            assert!(found.converged);
            for k in 0..3 {
                assert!(
                    (found.energies[k] - exact[k]).abs() < 1e-8,
                    "explicit {explicit_subspace}, subspace {subspace}, root {k}: {} vs exact {}",
                    found.energies[k],
                    exact[k]
                );
            }
        }
    }
}

/// A builder, once made, rebuilds without allocating anything, stored or direct (the direct walk included).
#[test]
fn a_builder_rebuilds_without_allocating() {
    for (storage, symmetric) in [(EriStorage::Stored, false), (EriStorage::Direct, false), (EriStorage::Stored, true), (EriStorage::Direct, true)] {
        let tag = format!("alloc_{storage:?}_{symmetric}");
        let (ctx, integrals) = setup_of(&tag, WATER, storage, symmetric);
        let group = orbitals::PointGroup::of(&ctx);
        assert_eq!(group.is_some(), symmetric);
        let c = orbitals(&integrals, None);
        let mut backend = integrals.eri_backend(&ctx, None).unwrap();
        let mut builder = crate::ActiveIntegralBuilder::new(&backend, 7, 7, 2, 4, TwoElectronOperator::FullRange).unwrap();
        let first = builder.build(&integrals, &mut backend, &c, None, group).unwrap().core_energy;
        let before = instrumentation::memory::thread_allocations();
        let second = builder.build(&integrals, &mut backend, &c, None, group).unwrap().core_energy;
        let allocations = instrumentation::memory::thread_allocations() - before;
        assert_eq!(allocations, 0, "{tag}: a rebuild allocated {allocations} times");
        assert_eq!(first, second);
    }
}

/// The active-space Hamiltonian by pair densities, without the transform: one J/K build for the inactive
/// density, one J build per active pair, `(tu|vw) = (C_A^T J[D_tu] C_A)[vw]` with
/// `D_tu = 1/2 (c_t c_u^T + c_u c_t^T)`. Kept as an independent reference for the builder.
fn pair_density_reference(integrals: &IntegralInput, backend: &mut integrals::EriBackend<'_>, c: &Matrix<f64>, n_inactive: usize, n_active: usize) -> crate::ActiveIntegrals {
    use aedelsten::arrays::array4d::Array4D;
    use aedelsten::arrays::matrix::{ColumnFactor, MatrixTraitMut};
    let n = c.rows();
    let (inactive, active) = (c.view_columns(0..n_inactive), c.view_columns(n_inactive..n_inactive + n_active));
    let (mut j, mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    let d = inactive.matmul(&inactive.view_transposed());
    let mut d2 = d.clone();
    d2.scale_in_place(2.0);
    backend.build_j_and_k(&d2, &mut j, &mut k, &mut scratch, -0.5, 0.0);
    let mut fock = integrals.h1.clone();
    fock.add_in_place(&j);
    fock.add_in_place(&k);
    let dot = |a: &Matrix<f64>, b: &Matrix<f64>| a.get_data().iter().zip(b.get_data()).map(|(x, y)| x * y).sum::<f64>();
    let core_energy = integrals.scalar_energy + dot(&d, &integrals.h1) + dot(&d, &fock);
    let h = active.view_transposed().matmul(&fock).matmul(&active);
    let mut eri = Array4D::<f64>::new(n_active, n_active, n_active, n_active);
    let mut d_tu = Matrix::<f64>::new(n, n);
    for t in 0..n_active {
        for u in 0..n_active {
            for (column, (&ct_b, &cu_b)) in d_tu.iter_mut().zip(active.get_col(t).iter().zip(active.get_col(u))) {
                for (x, (&ct_a, &cu_a)) in column.iter_mut().zip(active.get_col(t).iter().zip(active.get_col(u))) {
                    *x = 0.5 * (ct_a * cu_b + cu_a * ct_b);
                }
            }
            backend.build_j_and_k(&d_tu, &mut j, &mut k, &mut scratch, 0.0, 0.0);
            let vw = active.view_transposed().matmul(&j).matmul(&active);
            for w in 0..n_active {
                for v in 0..n_active {
                    eri[(t, u, v, w)] = vw[(v, w)];
                }
            }
        }
    }
    crate::ActiveIntegrals { core_energy, h, eri }
}

/// The builder against the pair-density reference, stored and direct, with inactive orbitals and the secondary ones
/// included in the orbital set (as a CASSCF passes them).
#[test]
fn the_builder_matches_the_pair_density_reference() {
    use aedelsten::arrays::array4d::Array4DTrait;
    for storage in [EriStorage::Stored, EriStorage::Direct] {
        let (ctx, integrals) = setup(if storage == EriStorage::Stored { "reference_s" } else { "reference_d" }, storage);
        let c = orbitals(&integrals, Some(&orthogonal(7, 13)));
        let mut backend = integrals.eri_backend(&ctx, None).unwrap();
        let reference = pair_density_reference(&integrals, &mut backend, &c, 2, 4);
        let built = active_integrals(&integrals, &mut backend, &c, 2, 4).unwrap();
        assert!((built.core_energy - reference.core_energy).abs() < 1e-10, "{storage:?}: core {} vs {}", built.core_energy, reference.core_energy);
        assert_all_close(&format!("{storage:?} h"), built.h.get_data(), reference.h.get_data(), 1e-10);
        assert_all_close(&format!("{storage:?} (tu|vw)"), built.eri.get_data(), reference.eri.get_data(), 1e-10);
    }
}


/// A symmetric, positive active 1-RDM-like matrix (occupations 2..0 with some coupling).
fn active_density(n_act: usize) -> Matrix<f64> {
    let mut gamma = Matrix::<f64>::new(n_act, n_act);
    for v in 0..n_act {
        for w in 0..n_act {
            gamma[(v, w)] = if v == w { 2.0 * (n_act - v) as f64 / n_act as f64 } else { 0.05 / (1.0 + (v + w) as f64) };
        }
    }
    gamma
}

fn transformed(integrals: &IntegralInput, ctx: &aedelsten::AedelstenContext, c: &Matrix<f64>, n_inactive: usize, n_active: usize, gamma: Option<&Matrix<f64>>) -> integrals::transform::ActiveSpaceTransform {
    let n = integrals.h1.rows();
    let mut backend = integrals.eri_backend(ctx, None).unwrap();
    let mut transform = integrals::transform::ActiveSpaceTransform::new(n, c.cols(), n_inactive, n_active, None, TwoElectronOperator::FullRange);
    let mut scratch = aedelsten::arrays::scratch::Scratch::new(transform.scratch_bytes(&backend).div_ceil(1024), aedelsten::arrays::scratch::ByteUnit::KiB).unwrap();
    transform.compute(&mut backend, c, gamma, &mut scratch.get_arena()).unwrap();
    transform
}

fn assert_all_close(label: &str, x: &[f64], y: &[f64], tolerance: f64) {
    assert_eq!(x.len(), y.len(), "{label}");
    assert!(y.iter().any(|v| v.abs() > 1e-3), "{label}: vacuous comparison");
    let difference = x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(difference < tolerance, "{label}: largest difference {difference:e}");
}

/// The active-space transform against independent routes: J/K of D_I and D_A from the backend's own
/// builds, and (pu|vw) for every MO p from one pair-density J build per pair,
/// `(pu|vw) = (C^T J[D_vw] C_A)[p, u]`; stored and direct agree with each other and with these.
#[test]
fn the_active_space_transform_matches_pair_density_builds_stored_and_direct() {
    use aedelsten::arrays::array3d::Array3DTrait;
    use aedelsten::arrays::matrix::{ColumnFactor, MatrixTraitMut};
    let (ctx_s, stored) = setup("transform_s", EriStorage::Stored);
    let (ctx_d, direct) = setup("transform_d", EriStorage::Direct);
    let c = orbitals(&stored, Some(&orthogonal(7, 5)));
    let (n, n_i, n_a) = (7, 2, 4);
    let gamma = active_density(n_a);
    let a = transformed(&stored, &ctx_s, &c, n_i, n_a, Some(&gamma));
    let b = transformed(&direct, &ctx_d, &c, n_i, n_a, Some(&gamma));

    for (label, x, y) in [
        ("J_I", &a.j_inactive, &b.j_inactive),
        ("K_I", &a.k_inactive, &b.k_inactive),
        ("J_A", &a.j_active, &b.j_active),
        ("K_A", &a.k_active, &b.k_active),
    ] {
        assert_all_close(&format!("{label} stored vs direct"), x.get_data(), y.get_data(), 1e-11);
    }
    assert_all_close("(pu|vw) stored vs direct", a.puvw.get_data(), b.puvw.get_data(), 1e-11);

    let mut backend = stored.eri_backend(&ctx_s, None).unwrap();
    let (mut j, mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    for (label, d, j_ref, k_ref) in [("inactive", &a.d_inactive, &a.j_inactive, &a.k_inactive), ("active", &a.d_active, &a.j_active, &a.k_active)] {
        backend.build_j_and_k(d, &mut j, &mut k, &mut scratch, 1.0, 0.0);
        assert_all_close(&format!("J {label}"), j_ref.get_data(), j.get_data(), 1e-12);
        assert_all_close(&format!("K {label}"), k_ref.get_data(), k.get_data(), 1e-12);
    }

    let active = crate::spaces::OrbitalSpaces::columns(&c, &[2, 3, 4, 5]);
    let mut reference = vec![0.0; a.puvw.get_data().len()];
    let mut d_vw = Matrix::<f64>::new(n, n);
    for v in 0..n_a {
        for w in 0..=v {
            let (cv, cw) = (active.get_col(v), active.get_col(w));
            for (column, (&cv_b, &cw_b)) in d_vw.iter_mut().zip(cv.iter().zip(cw)) {
                for (x, (&cv_a, &cw_a)) in column.iter_mut().zip(cv.iter().zip(cw)) {
                    *x = 0.5 * (cv_a * cw_b + cw_a * cv_b);
                }
            }
            backend.build_j_and_k(&d_vw, &mut j, &mut k, &mut scratch, 0.0, 0.0);
            let pu = c.view_transposed().matmul(&j).matmul(&active);
            let vw = v * (v + 1) / 2 + w;
            for p in 0..n {
                for u in 0..n_a {
                    reference[u + n_a * (vw + a.n_pairs() * p)] = pu[(p, u)];
                }
            }
        }
    }
    assert_all_close("(pu|vw) vs pair-density builds", a.puvw.get_data(), &reference, 1e-12);
}

/// No inactive orbitals and no active density (a CASCI over every orbital): those J/K are zero, (pu|vw) is not.
#[test]
fn the_active_space_transform_handles_empty_inactive_space_and_no_active_density() {
    let (ctx, integrals) = setup("transform_empty", EriStorage::Direct);
    let c = orbitals(&integrals, None);
    let t = transformed(&integrals, &ctx, &c, 0, 7, None);
    for m in [&t.d_inactive, &t.d_active, &t.j_inactive, &t.k_inactive, &t.j_active, &t.k_active] {
        assert!(m.get_data().iter().all(|x| *x == 0.0));
    }
    use aedelsten::arrays::array3d::Array3DTrait;
    assert!(t.puvw.get_data().iter().any(|x| x.abs() > 1e-3));
}

/// Long range (MC-srDFT) is a parameter but not implemented: refused, naming the missing pieces, for both
/// backends.
#[test]
fn long_range_active_space_integrals_are_refused_naming_what_is_missing() {
    for storage in [EriStorage::Stored, EriStorage::Direct] {
        let (ctx, integrals) = setup("long_range", storage);
        let c = orbitals(&integrals, None);
        let mut backend = integrals.eri_backend(&ctx, None).unwrap();
        let mut builder = crate::ActiveIntegralBuilder::new(&backend, 7, 7, 2, 4, TwoElectronOperator::LongRange { omega: 0.4 }).unwrap();
        let error = builder.build(&integrals, &mut backend, &c, None, None).err().expect("refused");
        assert!(error.contains("MC-srDFT") && error.contains("compute_fock_direct_active_space"), "{storage:?}: {error}");
    }
}

/// A second `compute` allocates nothing, stored or direct (the direct walk itself included).
#[test]
fn the_active_space_transform_recomputes_without_allocating() {
    for storage in [EriStorage::Stored, EriStorage::Direct] {
        let (ctx, integrals) = setup(if storage == EriStorage::Stored { "transform_alloc_s" } else { "transform_alloc_d" }, storage);
        let c = orbitals(&integrals, Some(&orthogonal(7, 2)));
        let gamma = active_density(4);
        let mut backend = integrals.eri_backend(&ctx, None).unwrap();
        let mut transform = integrals::transform::ActiveSpaceTransform::new(7, 7, 2, 4, None, TwoElectronOperator::FullRange);
        let mut scratch = aedelsten::arrays::scratch::Scratch::new(1, aedelsten::arrays::scratch::ByteUnit::MiB).unwrap();
        let mut arena = scratch.get_arena();
        transform.compute(&mut backend, &c, Some(&gamma), &mut arena).unwrap();
        let before = instrumentation::memory::thread_allocations();
        transform.compute(&mut backend, &c, Some(&gamma), &mut arena).unwrap();
        let allocations = instrumentation::memory::thread_allocations() - before;
        assert_eq!(allocations, 0, "{storage:?}: a recompute allocated {allocations} times");
    }
}

/// The dense four-index transformation (`integrals::transform::eri_ao_to_mo`, shared with MP2) against a plain
/// quarter-by-quarter reference, with four different orbital sets of different sizes, in every layout.
#[test]
fn the_dense_eri_transformation_matches_a_reference_in_every_layout() {
    use aedelsten::arrays::array4d::{Array4D, Array4DTrait};
    use integrals::transform::{eri_ao_to_mo, eri_ao_to_mo_scratch_bytes, MoLayout};
    let (_ctx, integrals) = setup("dense_transform", EriStorage::Stored);
    let g = integrals.dense_eris().unwrap();
    let n = 7;
    let c = orbitals(&integrals, Some(&orthogonal(n, 9)));
    let sets = [0..3, 2..7, 5..7, 0..7];
    let m = sets.clone().map(|r| r.len());
    let view = |k: usize| c.view_columns(sets[k].clone());

    // reference[(p, q, r, s)] = (pq|rs), one index at a time.
    let mut current = g.get_data().to_vec();
    let mut dims = [n, n, n, n];
    for k in 0..4 {
        let mut next_dims = dims;
        next_dims[k] = m[k];
        let mut next = vec![0.0; next_dims.iter().product()];
        let ck = view(k);
        for flat in 0..next.len() {
            let mut idx = [0; 4];
            let mut rest = flat;
            for (slot, d) in idx.iter_mut().zip(next_dims) {
                *slot = rest % d;
                rest /= d;
            }
            let mut sum = 0.0;
            for mu in 0..n {
                let mut src = idx;
                src[k] = mu;
                sum += ck[(mu, idx[k])] * current[src[0] + dims[0] * (src[1] + dims[1] * (src[2] + dims[2] * src[3]))];
            }
            next[flat] = sum;
        }
        current = next;
        dims = next_dims;
    }
    let reference = |p: usize, q: usize, r: usize, s: usize| current[p + m[0] * (q + m[1] * (r + m[2] * s))];

    for layout in [MoLayout::Pqrs, MoLayout::Rpqs, MoLayout::Qrps] {
        let d = match layout {
            MoLayout::Pqrs => m,
            MoLayout::Rpqs => [m[2], m[0], m[1], m[3]],
            MoLayout::Qrps => [m[1], m[2], m[0], m[3]],
        };
        let mut out = Array4D::<f64>::new(d[0], d[1], d[2], d[3]);
        let mut scratch = aedelsten::arrays::scratch::Scratch::new(eri_ao_to_mo_scratch_bytes(n, m, layout).div_ceil(1024), aedelsten::arrays::scratch::ByteUnit::KiB).unwrap();
        eri_ao_to_mo(&mut out, &g, [view(0), view(1), view(2), view(3)], layout, &mut scratch.get_arena()).unwrap();
        let mut largest = 0.0_f64;
        for s in 0..m[3] {
            for r in 0..m[2] {
                for q in 0..m[1] {
                    for p in 0..m[0] {
                        let value = match layout {
                            MoLayout::Pqrs => out[(p, q, r, s)],
                            MoLayout::Rpqs => out[(r, p, q, s)],
                            MoLayout::Qrps => out[(q, r, p, s)],
                        };
                        assert!((value - reference(p, q, r, s)).abs() < 1e-12, "{layout:?} ({p}{q}|{r}{s}): {value} vs {}", reference(p, q, r, s));
                        largest = largest.max(value.abs());
                    }
                }
            }
        }
        assert!(largest > 1e-2, "{layout:?}: vacuous comparison");
    }
}

/// The active 1- and 2-RDM of the lowest root of the CAS of `builder`'s last build (CSFs, singlet).
fn ground_state_rdms(builder: &crate::ActiveIntegralBuilder, n_active_electrons: usize) -> (f64, Matrix<f64>, aedelsten::arrays::array4d::Array4D<f64>) {
    use ci::davidson::{davidson, DavidsonSettings};
    use ci::{ActiveHamiltonian, CiEngine, CiHamiltonian, CiSpace};
    let ham = builder.integrals();
    let n_a = ham.h.rows();
    let space = CiSpace::cas(n_active_electrons, n_a, 1).unwrap();
    let mut engine = ci::csf::CsfEngine::new(&space, &Communicator::single()).unwrap();
    let hamiltonian = ActiveHamiltonian::new(ham.core_energy, &ham.h, &ham.eri);
    let bound = engine.bind(&hamiltonian).unwrap();
    let found = davidson(&bound, &DavidsonSettings { residual_threshold: 1e-10, ..DavidsonSettings::new(1) }, None).unwrap();
    let mut gamma = Matrix::<f64>::new(n_a, n_a);
    let mut big_gamma = aedelsten::arrays::array4d::Array4D::<f64>::new(n_a, n_a, n_a, n_a);
    {
        use aedelsten::arrays::array4d::Array4DTraitMut;
        let mut g = aedelsten::arrays::matrix::MatrixViewMut::new(n_a, n_a, gamma.get_data_mut());
        let mut gg = big_gamma.view_mut();
        bound.rdm12(found.vectors.col(0), found.vectors.col(0), &mut g, Some(&mut gg)).unwrap();
    }
    (found.energies[0], gamma, big_gamma)
}

/// The CAS energy of fixed RDMs in the builder's last orbitals: `E_core + sum h gamma + 1/2 sum (tu|vw) Gamma`.
fn rdm_energy(builder: &crate::ActiveIntegralBuilder, gamma: &Matrix<f64>, big_gamma: &aedelsten::arrays::array4d::Array4D<f64>) -> f64 {
    use aedelsten::arrays::array4d::Array4DTrait;
    let ham = builder.integrals();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    ham.core_energy + dot(ham.h.get_data(), gamma.get_data()) + 0.5 * dot(ham.eri.get_data(), big_gamma.get_data())
}

/// The orbital gradient is the derivative of the CAS energy at fixed RDMs along C <- C exp(kappa), for a pair in each
/// block (inactive-active, inactive-virtual, active-virtual), stored and direct; pairs within a space, and pairs with a
/// frozen orbital (orbital 0 here), give zero, and freezing changes no other element. And the energy follows from the
/// generalized Fock matrix, E_nuc + 1/2 (sum D h + sum F_pp), equal to the CI energy.
#[test]
fn the_orbital_gradient_is_the_derivative_of_the_energy() {
    use aedelsten::arrays::matrix::{ColumnFactor, MatrixTraitMut};
    // Water STO-3G, CAS(4,3): 3 inactive, 3 active, 1 virtual.
    let (n_i, n_a, n_mo) = (3, 3, 7);
    for storage in [EriStorage::Stored, EriStorage::Direct] {
        let (ctx, integrals) = setup("orbital_gradient", storage);
        let c = orbitals(&integrals, Some(&orthogonal(7, 13)));
        let mut backend = integrals.eri_backend(&ctx, None).unwrap();
        let mut builder = crate::ActiveIntegralBuilder::new(&backend, 7, n_mo, n_i, n_a, TwoElectronOperator::FullRange).unwrap();
        builder.build(&integrals, &mut backend, &c, None, None).unwrap();
        let (ci_energy, gamma, big_gamma) = ground_state_rdms(&builder, 4);
        // F^A two ways: from the transform's J/K of the active density, and from a plain J/K build of D_A after the CI
        // (what the CASSCF does); they agree, and the gradient uses the second.
        builder.build(&integrals, &mut backend, &c, Some(&gamma), None).unwrap();
        let mut fa_transform = builder.transform().j_active.clone();
        fa_transform.add_scaled_in_place(&builder.transform().k_active, -0.5);
        let c_active = c.view_columns(n_i..n_i + n_a);
        let d_active = c_active.matmul(&gamma).matmul(&c_active.view_transposed());
        let (mut fa, mut k, mut scratch) = (Matrix::<f64>::new(7, 7), Matrix::<f64>::new(7, 7), Matrix::<f64>::new(7, 7));
        backend.build_j_and_k(&d_active, &mut fa, &mut k, &mut scratch, -0.5, 0.0);
        fa.add_in_place(&k);
        assert_all_close("F^A", fa.get_data(), fa_transform.get_data(), 1e-11);
        let mut gradient = crate::OrbitalGradient::new(7, n_mo, 0, n_i, n_a);
        gradient.compute(&builder, &c, &fa, &gamma, &big_gamma);
        let mut g = Matrix::<f64>::new(n_mo, n_mo);
        gradient.gradient_into(&mut g);
        let mut frozen = crate::OrbitalGradient::new(7, n_mo, 1, n_i - 1, n_a);
        frozen.compute(&builder, &c, &fa, &gamma, &big_gamma);
        let mut g_frozen = Matrix::<f64>::new(n_mo, n_mo);
        frozen.gradient_into(&mut g_frozen);
        for q in 0..n_mo {
            for p in 0..n_mo {
                let expected = if p == 0 || q == 0 { 0.0 } else { g[(p, q)] };
                assert_eq!(g_frozen[(p, q)], expected, "frozen orbital 0: ({p}, {q})");
            }
        }

        // E from the generalized Fock matrix.
        let h_mo = c.view_transposed().matmul(&integrals.h1.matmul(&c));
        let mut dh = 0.0;
        for p in 0..n_mo {
            for q in 0..n_mo {
                let d = match (gradient.space(p), gradient.space(q)) {
                    (crate::Space::Inactive, crate::Space::Inactive) if p == q => 2.0,
                    (crate::Space::Active, crate::Space::Active) => gamma[(p - n_i, q - n_i)],
                    _ => 0.0,
                };
                dh += d * h_mo[(p, q)];
            }
        }
        let trace: f64 = (0..n_mo).map(|p| gradient.generalized(p, p)).sum();
        let from_fock = integrals.scalar_energy + 0.5 * (dh + trace);
        assert!((from_fock - ci_energy).abs() < 1e-9, "{storage:?}: E from F {from_fock} vs CI {ci_energy}");
        assert!((rdm_energy(&builder, &gamma, &big_gamma) - ci_energy).abs() < 1e-9);

        // Central differences along single pairs.
        let mut rotation = orbitals::OrbitalRotation::new(n_mo);
        let (mut kappa, mut u) = (Matrix::<f64>::new(n_mo, n_mo), Matrix::<f64>::new(n_mo, n_mo));
        let step = 1e-3;
        for (p, q) in [(4, 1), (6, 0), (6, 4), (5, 2), (1, 0), (5, 4)] {
            let mut energy_at = |x: f64| {
                kappa.get_data_mut().fill(0.0);
                kappa[(p, q)] = x;
                kappa[(q, p)] = -x;
                rotation.exp_into(&kappa, &mut u).unwrap();
                let rotated = c.matmul(&u);
                builder.build(&integrals, &mut backend, &rotated, None, None).unwrap();
                rdm_energy(&builder, &gamma, &big_gamma)
            };
            // Central differences at h and h/2, Richardson-extrapolated: the h^2 error cancels (the gradients here are
            // large, the orbitals being far from optimal, and so is the h^2 term of a plain central difference).
            let mut central = |h: f64| (energy_at(h) - energy_at(-h)) / (2.0 * h);
            let (coarse, fine) = (central(step), central(step / 2.0));
            let numerical = (4.0 * fine - coarse) / 3.0;
            let same_space = gradient.space(p) == gradient.space(q);
            if same_space {
                assert_eq!(g[(p, q)], 0.0, "within a space the gradient is not kept");
            } else {
                assert!((g[(p, q)] - numerical).abs() < 1e-7, "{storage:?} ({p}, {q}): analytic {} vs numerical {numerical}", g[(p, q)]);
                assert!((g[(p, q)] + g[(q, p)]).abs() < 1e-14, "antisymmetric");
            }
        }
    }
}

/// RHF orbitals of the test water (STO-3G), occupied first, and their occupations: plain Roothaan iterations from the
/// core guess to 1e-12 in the density (no SCF crate dependency; this small case converges without acceleration).
fn rhf_orbitals(ctx: &aedelsten::AedelstenContext, integrals: &IntegralInput) -> (Matrix<f64>, Vec<f64>) {
    let n = integrals.h1.rows();
    let x = orbitals::form_orthonormal_basis(&integrals.overlap, 1e-10).unwrap();
    let mut backend = integrals.eri_backend(ctx, None).unwrap();
    let mut fock = integrals.h1.clone();
    let mut density = Matrix::<f64>::new(n, n);
    let (mut j, mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    let mut c = Matrix::<f64>::new(n, n);
    for _ in 0..200 {
        let guess = orbitals::guess_orbitals(&fock, &x, 10).unwrap();
        c = guess.orbitals;
        let mut next = Matrix::<f64>::new(n, n);
        for col in 0..5 {
            for b in 0..n {
                for a in 0..n {
                    next[(a, b)] += 2.0 * c[(a, col)] * c[(b, col)];
                }
            }
        }
        let change = next.get_data().iter().zip(density.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        density = next;
        backend.build_j_and_k(&density, &mut j, &mut k, &mut scratch, -0.5, 0.0);
        fock = integrals.h1.clone();
        fock.add_in_place(&j);
        fock.add_in_place(&k);
        if change < 1e-12 {
            break;
        }
    }
    (c, (0..n).map(|i| if i < 5 { 2.0 } else { 0.0 }).collect())
}

fn casscf(integrals: &IntegralInput, ctx: &aedelsten::AedelstenContext, c: &Matrix<f64>, occupations: &[f64], params: &crate::McscfParameters) -> crate::McscfResult {
    casscf_with_labels(integrals, ctx, c, occupations, None, params)
}

fn casscf_with_labels(integrals: &IntegralInput, ctx: &aedelsten::AedelstenContext, c: &Matrix<f64>, occupations: &[f64], labels: Option<&[i32]>, params: &crate::McscfParameters) -> crate::McscfResult {
    try_casscf(integrals, ctx, c, occupations, labels, params, None).unwrap()
}

/// A CASSCF of 10 electrons from `c`, with `group` if given.
fn try_casscf(
    integrals: &IntegralInput,
    ctx: &aedelsten::AedelstenContext,
    c: &Matrix<f64>,
    occupations: &[f64],
    labels: Option<&[i32]>,
    params: &crate::McscfParameters,
    group: Option<orbitals::PointGroup<'_>>,
) -> Result<crate::McscfResult, String> {
    try_casscf_of(10, integrals, ctx, c, occupations, labels, params, group)
}

#[allow(clippy::too_many_arguments)]
fn try_casscf_of(
    n_electrons: usize,
    integrals: &IntegralInput,
    ctx: &aedelsten::AedelstenContext,
    c: &Matrix<f64>,
    occupations: &[f64],
    labels: Option<&[i32]>,
    params: &crate::McscfParameters,
    group: Option<orbitals::PointGroup<'_>>,
) -> Result<crate::McscfResult, String> {
    let types = vec!['S'; c.cols()];
    let energies = in_order(c.cols());
    let start = StartingOrbitals { orbitals: c, occupations, energies: &energies, type_indices: &types, symmetry_labels: labels, ci: None, description: "test".into() };
    let mut backend = integrals.eri_backend(ctx, None).unwrap();
    crate::run_mcscf(params, &start, n_electrons, integrals, &mut backend, &Communicator::single(), None, group, &runtime::budget::Budget::default(), None)
}

/// CASSCF against PySCF 2.11 (`mcscf.CASSCF`, same geometry and basis; conv_tol 1e-10-1e-12): the RHF energies of the
/// two codes differ by 2.4e-8 (basis data), so agreement is to 1e-7. From the RHF orbitals, which have the molecule's
/// C2v symmetry:
///
/// - CAS(2,2) and CAS(4,3), rotations in every block; their minima keep the symmetry (PySCF gives the same energy
///   with and without it).
/// - The state average of the three lowest singlets with weights 2,1,1 (A1, B1 and A2 here): from a symmetric start
///   the optimizer stays symmetric (the gradient along every symmetry-breaking rotation is exactly zero), so it
///   reaches the symmetric solution, PySCF's `state_average_mix` over those irreps with symmetric orbitals. C1 has a
///   lower, symmetry-broken one (-74.7329202492); which of the two a C1 run reports from a symmetric start is decided
///   by whether rounding noise grows along a direction of negative curvature before convergence.
///
/// Stored and direct ERIs converge to the same energy.
#[test]
fn casscf_reproduces_pyscf() {
    let cases: [((usize, usize), usize, Option<Vec<f64>>, f64); 3] = [
        ((2, 2), 1, None, -74.96428137016484),
        ((4, 3), 1, None, -74.97495052767398),
        ((4, 4), 3, Some(vec![2.0, 1.0, 1.0]), -74.72525890963198),
    ];
    for storage in [EriStorage::Stored, EriStorage::Direct] {
        let (ctx, integrals) = setup("casscf_pyscf", storage);
        let (c, occupations) = rhf_orbitals(&ctx, &integrals);
        for (cas, roots, weights, reference) in cases.clone() {
            let ci = CasciParameters { cas: Some(cas), roots, weights, residual_threshold: 1e-9, ..CasciParameters::default() };
            let optimization = crate::OrbitalOptimization { energy_threshold: 1e-11, gradient_threshold: 1e-6, max_iterations: 300, ..Default::default() };
            let params = crate::McscfParameters { ci, optimization, file_labels: false };
            let result = casscf(&integrals, &ctx, &c, &occupations, &params);
            assert!(result.converged, "{storage:?} CAS{cas:?} {roots} roots: not converged after {} iterations", result.iterations);
            assert!((result.energy - reference).abs() < 1e-7, "{storage:?} CAS{cas:?} {roots} roots: {} vs PySCF {reference}", result.energy);
        }
    }
}

/// The C1 minimum of CAS(4,4) breaks the C2v symmetry (PySCF: -75.0085770951 in C1, -74.9761308053 with symmetry), so
/// it is reached from a deliberately symmetry-broken start, the RHF orbitals rotated by a small fixed inactive-active
/// rotation, rather than left to rounding noise. Single state, and the state average of the singlets A1, B1, A2 with
/// weights 2,1,1 (C1: -74.7329202492).
#[test]
fn casscf_reaches_the_symmetry_broken_minimum_from_a_symmetry_broken_start() {
    let (ctx, integrals) = setup("casscf_broken", EriStorage::Stored);
    let (c, occupations) = rhf_orbitals(&ctx, &integrals);
    let n = 7;
    let mut kappa = Matrix::<f64>::new(n, n);
    let mut seed = 7u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    // Doubly occupied 0..3 with the CAS(4,4) orbitals 3..7, a rotation of about 1e-2.
    for q in 0..3 {
        for p in 3..7 {
            let v = 2e-2 * next();
            kappa[(p, q)] = v;
            kappa[(q, p)] = -v;
        }
    }
    let mut u = Matrix::<f64>::new(n, n);
    orbitals::OrbitalRotation::new(n).exp_into(&kappa, &mut u).unwrap();
    let broken = c.matmul(&u);
    for (roots, weights, reference) in [(1, None, -75.00857709513807), (3, Some(vec![2.0, 1.0, 1.0]), -74.73292024923057)] {
        let ci = CasciParameters { cas: Some((4, 4)), roots, weights, residual_threshold: 1e-9, ..CasciParameters::default() };
        let optimization = crate::OrbitalOptimization { energy_threshold: 1e-11, gradient_threshold: 1e-6, max_iterations: 300, ..Default::default() };
        let result = casscf(&integrals, &ctx, &broken, &occupations, &crate::McscfParameters { ci, optimization, file_labels: false });
        assert!(result.converged, "{roots} roots: not converged after {} iterations", result.iterations);
        assert!((result.energy - reference).abs() < 1e-7, "{roots} roots: {} vs PySCF (C1) {reference}", result.energy);
    }
}

/// For each AO of the test water, its image and sign under the two mirror planes of C2v, x -> -x and y -> -y (the
/// molecule lies in the yz plane, its C2 axis along z; y -> -y swaps H1 and H2, centres 2 and 3). STO-3G has s and p
/// only. `BasisFunctionId`: a spherical p shell (l = 1) has m = -1, 0, 1 for y, z, x; a Cartesian one (l = -1) has
/// pegamoid's m = T(ly + lz) - (lx + ly), i.e. -1, 0, 1 for x, y, z.
fn c2v_mirror_images(ctx: &aedelsten::AedelstenContext) -> [Vec<(usize, f64)>; 2] {
    let n = ctx.get_n_cont();
    let mut ids = vec![aedelsten::BasisFunctionId::default(); n];
    ctx.get_basis_function_ids(&mut ids).unwrap();
    let key = |id: &aedelsten::BasisFunctionId| (id.get_centre(), id.get_shell(), id.get_l(), id.get_m());
    // The p component that changes sign under the mirror, (spherical m, Cartesian m).
    let image = |swap_hydrogens: bool, flipped: (i32, i32)| -> Vec<(usize, f64)> {
        ids.iter()
            .map(|id| {
                assert!(id.get_l().abs() <= 1, "s and p shells only");
                let flips = match id.get_l() {
                    1 => id.get_m() == flipped.0,
                    -1 => id.get_m() == flipped.1,
                    _ => false,
                };
                let centre = match id.get_centre() {
                    2 if swap_hydrogens => 3,
                    3 if swap_hydrogens => 2,
                    other => other,
                };
                let target = (centre, id.get_shell(), id.get_l(), id.get_m());
                let j = ids.iter().position(|other| key(other) == target).expect("the image AO exists");
                (j, if flips { -1.0 } else { 1.0 })
            })
            .collect()
    };
    // x -> -x flips p_x (spherical m = 1, Cartesian m = -1); y -> -y flips p_y (spherical -1, Cartesian 0).
    [image(false, (1, -1)), image(true, (-1, 0))]
}

/// The C2v label of each orbital (0..4, from its signs under the two mirror planes), asserting that every orbital is
/// pure: its mirror image is plus or minus itself, to `tolerance`.
fn c2v_labels(images: &[Vec<(usize, f64)>; 2], c: &Matrix<f64>, tolerance: f64) -> Vec<i32> {
    (0..c.cols())
        .map(|k| {
            let column = c.get_col(k);
            let mut label = 0;
            for (bit, image) in images.iter().enumerate() {
                let mut mirrored = vec![0.0; column.len()];
                for (i, &(j, sign)) in image.iter().enumerate() {
                    mirrored[j] = sign * column[i];
                }
                let even = mirrored.iter().zip(column).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                let odd = mirrored.iter().zip(column).map(|(a, b)| (a + b).abs()).fold(0.0, f64::max);
                assert!(even.min(odd) < tolerance, "orbital {k} is not pure under mirror {bit}: {even:e} / {odd:e}");
                if odd < even {
                    label |= 1 << bit;
                }
            }
            label
        })
        .collect()
}

/// Supersymmetry: with the C2v labels of the RHF orbitals (any integers would do; these happen to be irreps), no
/// rotation between labels is a parameter and the re-orthonormalization stays within a label, so CAS(4,4) converges
/// deterministically to the symmetric solution (PySCF with symmetry: -74.9761308053), where without labels rounding
/// noise can take it to the symmetry-broken C1 minimum (-75.0085771; `casscf_reaches_the_symmetry_broken_minimum...`).
/// It stays there after a kick that respects the labels, the final orbitals are still pure with the same labels, and
/// the state average A1 + B1 + A2 (2,1,1) reaches PySCF's symmetric -74.7252589096.
#[test]
fn supersymmetry_labels_keep_the_symmetric_solution() {
    let (ctx, integrals) = setup("supersymmetry", EriStorage::Stored);
    let (c, occupations) = rhf_orbitals(&ctx, &integrals);
    let images = c2v_mirror_images(&ctx);
    let labels = c2v_labels(&images, &c, 1e-10);
    let mut distinct = labels.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(distinct.len() >= 3, "the water orbitals span several irreps: {labels:?}");

    // A kick within the labels: inactive-active rotations between orbitals of the same label only.
    let n = 7;
    let mut kappa = Matrix::<f64>::new(n, n);
    let mut seed = 11u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    for q in 0..3 {
        for p in 3..7 {
            if labels[p] == labels[q] {
                let v = 5e-2 * next();
                kappa[(p, q)] = v;
                kappa[(q, p)] = -v;
            }
        }
    }
    let mut u = Matrix::<f64>::new(n, n);
    orbitals::OrbitalRotation::new(n).exp_into(&kappa, &mut u).unwrap();
    let kicked = c.matmul(&u);
    assert_eq!(c2v_labels(&images, &kicked, 1e-10), labels, "the kick keeps the labels");

    let optimization = crate::OrbitalOptimization { energy_threshold: 1e-11, gradient_threshold: 1e-6, max_iterations: 300, ..Default::default() };
    let cases = [(&c, 1, None, -74.97613080530782), (&kicked, 1, None, -74.97613080530782), (&c, 3, Some(vec![2.0, 1.0, 1.0]), -74.72525890963198)];
    for (start, roots, weights, reference) in cases {
        let ci = CasciParameters { cas: Some((4, 4)), roots, weights, residual_threshold: 1e-9, ..CasciParameters::default() };
        let params = crate::McscfParameters { ci, optimization: optimization.clone(), file_labels: false };
        let result = casscf_with_labels(&integrals, &ctx, start, &occupations, Some(&labels), &params);
        assert!(result.converged, "{roots} roots: not converged after {} iterations", result.iterations);
        assert!((result.energy - reference).abs() < 1e-7, "{roots} roots: {} vs PySCF (C2v) {reference}", result.energy);
        let final_labels = result.symmetry_labels.clone().unwrap();
        assert_eq!(c2v_labels(&images, &result.orbitals, 1e-9), final_labels, "{roots} roots: the optimized orbitals are pure, with their labels");
    }
}

/// Implicit symmetry with the point group itself: water in C2v, the labels assigned from the group instead of given.
/// The same solutions as with the hand-made labels of `supersymmetry_labels_keep_the_symmetric_solution` (PySCF with
/// symmetry), the optimized orbitals still pure with their irreps, F^I and F^A changed only by rounding, and the
/// active density totally symmetric.
#[test]
fn the_point_group_labels_the_orbitals_and_keeps_the_symmetric_solution() {
    let (ctx, integrals) = setup_of("point_group_water", WATER, EriStorage::Stored, true);
    let group = orbitals::PointGroup::of(&ctx).unwrap();
    assert_eq!(group.name(), "C2v");
    let (c, occupations) = rhf_orbitals(&ctx, &integrals);
    let optimization = crate::OrbitalOptimization { energy_threshold: 1e-11, gradient_threshold: 1e-6, max_iterations: 300, ..Default::default() };
    for (roots, weights, reference) in [(1, None, -74.97613080530782), (3, Some(vec![2.0, 1.0, 1.0]), -74.72525890963198)] {
        let ci = CasciParameters { cas: Some((4, 4)), roots, weights, residual_threshold: 1e-9, ..CasciParameters::default() };
        let params = crate::McscfParameters { ci, optimization: optimization.clone(), file_labels: false };
        let result = try_casscf(&integrals, &ctx, &c, &occupations, None, &params, Some(group)).unwrap();
        assert!(result.converged, "{roots} roots: not converged after {} iterations", result.iterations);
        assert!((result.energy - reference).abs() < 1e-7, "{roots} roots: {} vs PySCF (C2v) {reference}", result.energy);
        let symmetry = result.point_group.clone().expect("a point group");
        assert_eq!(symmetry.orbital_labels.len(), 7);
        assert!(symmetry.orbital_labels.iter().map(|l| l.irrep).collect::<std::collections::HashSet<_>>().len() >= 3, "several irreps");
        assert!(symmetry.largest_fock_change < 1e-10, "{roots} roots: F^I/F^A changed by {}", symmetry.largest_fock_change);
        assert!(symmetry.active_density_asymmetry < 1e-10, "{roots} roots: active density asymmetry {}", symmetry.active_density_asymmetry);
        // Still pure: projecting the optimized orbitals changes nothing and gives the same irreps.
        let mut projected = result.orbitals.clone();
        let mut labels = vec![aedelsten::OrbitalLabel::default(); 7];
        assert!(group.symmetrise_orbitals(&mut projected, &mut labels).unwrap() < 1e-9);
        assert_eq!(labels, symmetry.orbital_labels);
    }
}

/// Ammonia in C3v: a CAS whose boundary cuts the occupied e pair (CAS(4,3): 1a1 2a1 and one 1e inactive, the other
/// active) is refused before anything is computed, naming the spaces; one that keeps the pair together (CAS(6,4):
/// 1e, 3a1 and 4a1 active) runs, keeps the symmetry, and gives the C1 energy from the same start.
#[test]
fn a_space_that_cuts_a_degenerate_pair_is_refused() {
    let (ctx, integrals) = setup_of("point_group_ammonia", AMMONIA, EriStorage::Stored, true);
    let group = orbitals::PointGroup::of(&ctx).unwrap();
    assert_eq!(group.name(), "C3v");
    let (c, occupations) = rhf_orbitals(&ctx, &integrals);
    let optimization = crate::OrbitalOptimization { energy_threshold: 1e-10, gradient_threshold: 1e-6, max_iterations: 300, ..Default::default() };
    let params = |cas| crate::McscfParameters {
        ci: CasciParameters { cas: Some(cas), residual_threshold: 1e-9, ..CasciParameters::default() },
        optimization: optimization.clone(),
        file_labels: false,
    };
    let error = try_casscf(&integrals, &ctx, &c, &occupations, None, &params((4, 3)), Some(group)).err().expect("refused");
    assert!(error.contains("cut through degenerate sets") && error.contains("inactive") && error.contains("active"), "{error}");

    let symmetric = try_casscf(&integrals, &ctx, &c, &occupations, None, &params((6, 4)), Some(group)).unwrap();
    assert!(symmetric.converged);
    let symmetry = symmetric.point_group.clone().unwrap();
    assert!(symmetry.active_density_asymmetry < 1e-10, "{}", symmetry.active_density_asymmetry);
    let plain = try_casscf(&integrals, &ctx, &c, &occupations, None, &params((6, 4)), None).unwrap();
    assert!((symmetric.energy - plain.energy).abs() < 1e-8, "C3v {} vs C1 {}", symmetric.energy, plain.energy);
}

/// A degenerate state in a non-Abelian group: NH3^3+ (7 electrons), CAS(3,2) over the occupied e pair, whose three
/// electrons make a 2E doublet. One component alone has an active density that is not totally symmetric (refused at
/// the first macro-iteration); both with equal weights average to a totally symmetric one, which runs and keeps the
/// symmetry.
#[test]
fn a_degenerate_state_runs_state_averaged_over_its_components() {
    let (ctx, integrals) = setup_of("point_group_ammonia_e", AMMONIA, EriStorage::Stored, true);
    let group = orbitals::PointGroup::of(&ctx).unwrap();
    let (c, occupations) = rhf_orbitals(&ctx, &integrals);
    let params = |roots, weights| crate::McscfParameters {
        ci: CasciParameters { cas: Some((3, 2)), roots, weights, residual_threshold: 1e-9, ..CasciParameters::default() },
        optimization: crate::OrbitalOptimization { energy_threshold: 1e-10, gradient_threshold: 1e-6, max_iterations: 300, ..Default::default() },
        file_labels: false,
    };
    let error = try_casscf_of(7, &integrals, &ctx, &c, &occupations, None, &params(1, None), Some(group)).err().expect("refused");
    assert!(error.contains("one component of a degenerate state") && error.contains("equal weights"), "{error}");

    let averaged = try_casscf_of(7, &integrals, &ctx, &c, &occupations, None, &params(2, Some(vec![1.0, 1.0])), Some(group)).unwrap();
    assert!(averaged.converged);
    assert!((averaged.states[0].energy - averaged.states[1].energy).abs() < 1e-8, "the 2E pair is degenerate");
    assert!(averaged.point_group.unwrap().active_density_asymmetry < 1e-10);
}

/// With a point group, its irreps label the orbitals whatever labels the start brings (implicit symmetry: orbitals
/// made in another subgroup are just orbitals): water's start with every orbital in one label (no restriction) runs
/// in C2v as if it had none.
#[test]
fn the_point_group_replaces_the_start_labels() {
    let (ctx, integrals) = setup_of("point_group_relabel", WATER, EriStorage::Stored, true);
    let group = orbitals::PointGroup::of(&ctx).unwrap();
    let (c, occupations) = rhf_orbitals(&ctx, &integrals);
    let params = crate::McscfParameters {
        ci: CasciParameters { cas: Some((4, 4)), residual_threshold: 1e-9, ..CasciParameters::default() },
        optimization: crate::OrbitalOptimization { energy_threshold: 1e-11, gradient_threshold: 1e-6, max_iterations: 300, ..Default::default() },
        file_labels: false,
    };
    let one_label = vec![0; 7];
    let given = try_casscf(&integrals, &ctx, &c, &occupations, Some(&one_label), &params, Some(group)).unwrap();
    let assigned = try_casscf(&integrals, &ctx, &c, &occupations, None, &params, Some(group)).unwrap();
    assert_eq!(given.symmetry_labels, assigned.symmetry_labels);
    assert!((given.energy - -74.97613080530782).abs() < 1e-7, "{}", given.energy);
}

/// A macro-iteration allocates nothing: runs of 6 and of 12 macro-iterations (thresholds out of reach, so both run
/// to the limit) cost the same number of allocations; the setup and the end (final orbitals, analysis) are the
/// same in both. Not fewer than 6: the CI of an earlier macro-iteration is loose enough that the final orbitals' CI
/// differs from it by more than the end's warning threshold (1e-7), and the warning allocates. State-averaged, so
/// Davidson has extra roots to keep: the warm start carries them, so no solve after the first completes its guess from
/// the explicit subspace. Stored and direct (the active Fock matrix built from the walk's and the change's J/K).
#[test]
fn macro_iterations_allocate_nothing() {
    // A first run pays the process's one-time allocations (stdout's buffer, the first citations). Under `cargo test`
    // the output is captured into a buffer on this thread that grows as it fills, so a print can allocate: grow it
    // once, far past what the runs print, so that how often it grows does not depend on what they print. Likewise the
    // warning list, which every run here adds to (none converges): grown once past what the runs add, so that no run
    // pays for its doubling.
    print!("{}\r", " ".repeat(1 << 22));
    for _ in 0..1 << 9 {
        report::warn("macro_iterations_allocate_nothing: growing the warning list");
    }
    for (tag, storage) in [("alloc_macro", EriStorage::Stored), ("alloc_macro_direct", EriStorage::Direct)] {
        let (ctx, integrals) = setup(tag, storage);
        let (c, occupations) = rhf_orbitals(&ctx, &integrals);
        let count = |iterations: usize| {
            let ci = CasciParameters { cas: Some((4, 4)), roots: 2, residual_threshold: 1e-9, ..CasciParameters::default() };
            let optimization = crate::OrbitalOptimization { energy_threshold: 1e-30, gradient_threshold: 1e-30, max_iterations: iterations, ..Default::default() };
            let params = crate::McscfParameters { ci, optimization, file_labels: false };
            let before = instrumentation::memory::thread_allocations();
            let result = try_casscf(&integrals, &ctx, &c, &occupations, None, &params, None).unwrap();
            assert_eq!(result.iterations, iterations);
            instrumentation::memory::thread_allocations() - before
        };
        count(2);
        let direct = storage == EriStorage::Direct;
        assert!(crate::citations::is_cited(direct), "{storage:?}: a CASSCF cites its references");
        let (six, twelve) = (count(6), count(12));
        assert_eq!(six, twelve, "{storage:?}: 6 macro-iterations cost {six} allocations, 12 cost {twelve}: {} per macro-iteration", (twelve as f64 - six as f64) / 6.0);
    }
}

/// The active Fock matrix of a macro-iteration with direct ERIs: J/K of a lagged active density from the walk plus
/// J/K of the change to the solve's equal a full build of the solve's density.
#[test]
fn the_active_fock_from_the_walk_and_the_change_is_the_full_one() {
    use aedelsten::arrays::matrix::ColumnFactor;
    let (n_i, n_a) = (2, 4);
    let (ctx, integrals) = setup("fa_change", EriStorage::Direct);
    let c = orbitals(&integrals, Some(&orthogonal(7, 21)));
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let mut builder = crate::ActiveIntegralBuilder::new(&backend, 7, 7, n_i, n_a, TwoElectronOperator::FullRange).unwrap();
    builder.build(&integrals, &mut backend, &c, None, None).unwrap();
    let (_, gamma, _) = ground_state_rdms(&builder, 6);
    // A lagged gamma: symmetric, near the solve's, with the same trace.
    let mut gamma_old = gamma.clone();
    for q in 0..n_a {
        for p in 0..n_a {
            gamma_old[(p, q)] += if p == q { 0.02 * (1.5 - q as f64) } else { 0.01 * (p + q) as f64 / 7.0 };
        }
    }
    builder.build(&integrals, &mut backend, &c, Some(&gamma_old), None).unwrap();

    let c_active = c.view_columns(n_i..n_i + n_a);
    let d_active = c_active.matmul(&gamma).matmul(&c_active.view_transposed());
    let (mut full, mut k, mut scratch) = (Matrix::<f64>::new(7, 7), Matrix::<f64>::new(7, 7), Matrix::<f64>::new(7, 7));
    backend.build_j_and_k(&d_active, &mut full, &mut k, &mut scratch, -0.5, 0.0);
    full.add_in_place(&k);

    let walk = builder.transform();
    let mut change = d_active.clone();
    change.add_scaled_in_place(&walk.d_active, -1.0);
    let mut fa = Matrix::<f64>::new(7, 7);
    backend.build_j_and_k(&change, &mut fa, &mut k, &mut scratch, -0.5, 0.0);
    fa.add_in_place(&k);
    fa.add_in_place(&walk.j_active);
    fa.add_scaled_in_place(&walk.k_active, -0.5);
    let largest = fa.get_data().iter().zip(full.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(largest < 1e-12, "walk + change against the full build: {largest:.1e}");
    let lagged = change.get_data().iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(lagged > 1e-3, "the walk's density is the lagged one ({lagged:.1e} apart)");
}

/// The active-space integrals in orbitals `c` with the spaces `[frozen, inactive, active]` (the rest virtual).
fn built_in(integrals: &IntegralInput, backend: &mut integrals::EriBackend<'_>, c: &Matrix<f64>, [n_f, n_i, n_a]: [usize; 3]) -> crate::ActiveIntegralBuilder {
    let mut builder = crate::ActiveIntegralBuilder::new(backend, c.rows(), c.cols(), n_f + n_i, n_a, TwoElectronOperator::FullRange).unwrap();
    builder.build(integrals, backend, c, None, None).unwrap();
    builder
}

/// The orbital gradient of the RDMs `gamma` and `big_gamma` in the builder's orbitals `c`.
fn gradient_in(builder: &crate::ActiveIntegralBuilder, backend: &mut integrals::EriBackend<'_>, c: &Matrix<f64>, [n_f, n_i, n_a]: [usize; 3], gamma: &Matrix<f64>, big_gamma: &aedelsten::arrays::array4d::Array4D<f64>) -> crate::OrbitalGradient {
    use aedelsten::arrays::matrix::ColumnFactor;
    let n = c.rows();
    let c_active = c.view_columns(n_f + n_i..n_f + n_i + n_a);
    let d_active = c_active.matmul(gamma).matmul(&c_active.view_transposed());
    let (mut fa, mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    backend.build_j_and_k(&d_active, &mut fa, &mut k, &mut scratch, -0.5, 0.0);
    fa.add_in_place(&k);
    let mut gradient = crate::OrbitalGradient::new(n, c.cols(), n_f, n_i, n_a);
    gradient.compute(builder, c, &fa, gamma, big_gamma);
    gradient
}

/// The rotation pairs of `gradient` and their gradient elements.
fn pairs_and_gradient(gradient: &crate::OrbitalGradient) -> (Vec<(usize, usize)>, Vec<f64>) {
    let n_mo = gradient.n_orbitals();
    let pairs: Vec<(usize, usize)> = (0..n_mo).flat_map(|q| (q + 1..n_mo).map(move |p| (p, q))).filter(|&(p, q)| gradient.rotates(p, q)).collect();
    let mut g_full = Matrix::<f64>::new(n_mo, n_mo);
    gradient.gradient_into(&mut g_full);
    let g = pairs.iter().map(|&(p, q)| g_full[(p, q)]).collect();
    (pairs, g)
}

/// The perturbative step `-H0^-1 g` in orbitals `c` for fixed RDMs, as the antisymmetric matrix kappa.
fn perturbative_step(integrals: &IntegralInput, backend: &mut integrals::EriBackend<'_>, c: &Matrix<f64>, spaces: [usize; 3], gamma: &Matrix<f64>, big_gamma: &aedelsten::arrays::array4d::Array4D<f64>) -> Matrix<f64> {
    let builder = built_in(integrals, backend, c, spaces);
    let gradient = gradient_in(&builder, backend, c, spaces, gamma, big_gamma);
    let (pairs, g) = pairs_and_gradient(&gradient);
    let mut model = crate::super_ci_pt::PerturbativeModel::new(&gradient, &pairs);
    model.load(&gradient, gamma, big_gamma, &builder.integrals().eri);
    let mut x = vec![0.0; pairs.len()];
    model.inverse_hessian(&g, &mut x);
    let mut kappa = Matrix::<f64>::new(c.cols(), c.cols());
    for (&value, &(p, q)) in x.iter().zip(&pairs) {
        kappa[(p, q)] = -value;
        kappa[(q, p)] = value;
    }
    kappa
}

/// The perturbative super-CI step (super_ci_pt.rs) canonicalizes the inactive and the virtual orbitals itself, so it is
/// covariant under rotations within them: in orbitals C U (U a rotation within the inactive and within the virtual
/// orbitals) the step is U^T kappa U. Ammonia, 2 inactive, 4 active (6 electrons) and 2 virtual orbitals; every class
/// of rotation takes part.
#[test]
fn the_perturbative_step_is_covariant_under_rotations_within_the_inactive_and_virtual_orbitals() {
    use aedelsten::arrays::matrix::ColumnFactor;
    let spaces = [0, 2, 4];
    let (ctx, integrals) = setup_of("pt_covariance", AMMONIA, EriStorage::Stored, false);
    let n = integrals.overlap.rows();
    let c = orbitals(&integrals, Some(&orthogonal(n, 21)));
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let (_, gamma, big_gamma) = ground_state_rdms(&built_in(&integrals, &mut backend, &c, spaces), 6);
    let kappa = perturbative_step(&integrals, &mut backend, &c, spaces, &gamma, &big_gamma);

    let mut u = Matrix::<f64>::new(n, n);
    u[(2, 2)] = 1.0;
    u[(3, 3)] = 1.0;
    u[(4, 4)] = 1.0;
    u[(5, 5)] = 1.0;
    for (first, seed) in [(0, 5), (6, 9)] {
        let block = orthogonal(2, seed);
        for j in 0..2 {
            for i in 0..2 {
                u[(first + i, first + j)] = block[(i, j)];
            }
        }
    }
    let rotated = perturbative_step(&integrals, &mut backend, &c.matmul(&u), spaces, &gamma, &big_gamma);
    let expected = u.view_transposed().matmul(&kappa.matmul(&u));
    for (q, p) in [(0, 2), (0, 6), (2, 6)] {
        assert!(kappa[(p, q)].abs() > 1e-4, "a step in the class of ({p}, {q}): {:.1e}", kappa[(p, q)]);
    }
    let largest = rotated.get_data().iter().zip(expected.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(largest < 1e-10, "the step in the rotated orbitals against U^T kappa U: {largest:.1e}");
}

/// The perturbative step from orbitals near aufbau order (the eigenvectors of F in the MO basis, ascending) descends:
/// g.x < 0, and a tenth of it lowers the CAS energy of fixed RDMs. Its model is made once; `load` and `inverse_hessian`
/// then allocate nothing. Water, with and without a frozen orbital.
#[test]
fn the_perturbative_step_descends_and_allocates_nothing_once_made() {
    for (tag, spaces) in [("pt_descent", [0, 2, 4]), ("pt_descent_frozen", [1, 1, 4])] {
        let (ctx, integrals) = setup(tag, EriStorage::Stored);
        let n = integrals.overlap.rows();
        let start = orbitals(&integrals, Some(&orthogonal(n, 21)));
        let mut backend = integrals.eri_backend(&ctx, None).unwrap();
        let builder = built_in(&integrals, &mut backend, &start, spaces);
        let (_, gamma, big_gamma) = ground_state_rdms(&builder, 6);
        let gradient = gradient_in(&builder, &mut backend, &start, spaces, &gamma, &big_gamma);
        let mut fock = Matrix::<f64>::new(n, n);
        for q in 0..n {
            for p in 0..n {
                fock[(p, q)] = gradient.fock(p, q);
            }
        }
        let c = start.matmul(&fock.eigenvectors().1);

        let builder = built_in(&integrals, &mut backend, &c, spaces);
        let (_, gamma, big_gamma) = ground_state_rdms(&builder, 6);
        let gradient = gradient_in(&builder, &mut backend, &c, spaces, &gamma, &big_gamma);
        let (pairs, g) = pairs_and_gradient(&gradient);
        let mut model = crate::super_ci_pt::PerturbativeModel::new(&gradient, &pairs);
        let mut x = vec![0.0; pairs.len()];
        let before = instrumentation::memory::thread_allocations();
        model.load(&gradient, &gamma, &big_gamma, &builder.integrals().eri);
        model.inverse_hessian(&g, &mut x);
        let allocations = instrumentation::memory::thread_allocations() - before;
        assert_eq!(allocations, 0, "{tag}: the model's load and inverse Hessian allocated {allocations} times");
        let slope = -x.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>();
        assert!(slope < 0.0, "{tag}: g.x = {slope:.2e}");

        let mut kappa = Matrix::<f64>::new(n, n);
        for (&value, &(p, q)) in x.iter().zip(&pairs) {
            kappa[(p, q)] = -0.1 * value;
            kappa[(q, p)] = 0.1 * value;
        }
        let mut u = Matrix::<f64>::new(n, n);
        orbitals::OrbitalRotation::new(n).exp_into(&kappa, &mut u).unwrap();
        let before = rdm_energy(&builder, &gamma, &big_gamma);
        let after = rdm_energy(&built_in(&integrals, &mut backend, &c.matmul(&u), spaces), &gamma, &big_gamma);
        assert!(after < before, "{tag}: a tenth of the step changes the energy by {:+.2e} (g.x / 10 = {:.2e})", after - before, 0.1 * slope);
    }
}

/// CI vectors exported from a solve and seeded into a fresh solver are taken (matched by key) and make the next solve
/// start converged: a few Davidson iterations at most, against more from scratch. Vectors of another spin are refused,
/// with the reason.
#[test]
fn stored_ci_vectors_seed_a_new_solve() {
    use crate::active_space_solver::ActiveSpaceSolver;
    let (ctx, integrals) = setup("ci_seed", EriStorage::Stored);
    let c = orbitals(&integrals, Some(&orthogonal(7, 5)));
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let mut builder = crate::ActiveIntegralBuilder::new(&backend, 7, 7, 2, 4, TwoElectronOperator::FullRange).unwrap();
    builder.build(&integrals, &mut backend, &c, None, None).unwrap();
    let ham = builder.integrals();
    let hamiltonian = ci::ActiveHamiltonian::new(ham.core_energy, &ham.h, &ham.eri);
    let space = ci::CiSpace::cas(6, 4, 1).unwrap();
    // Unit vectors for the cold start: the explicit-subspace guess would hold this whole small space and be exact.
    let params = CasciParameters { roots: 2, residual_threshold: 1e-9, guess_size: 0, ..CasciParameters::default() };
    let make = || crate::CiSolver::new(ci::csf::CsfEngine::new(&space, &Communicator::single()).unwrap(), &params, 4, &hamiltonian).unwrap();

    let mut first = make();
    let cold = first.solve(&hamiltonian, None).unwrap();
    let stored = first.export(&hamiltonian).unwrap().expect("a CI solver has vectors");
    assert!(stored.csfs && stored.roots == 2 && stored.keys.len() == 3 * stored.dimension);

    let mut second = make();
    assert_eq!(second.seed(&hamiltonian, &stored).unwrap(), None, "the stored vectors fit this space");
    let warm = second.solve(&hamiltonian, None).unwrap();
    assert!((warm.energy - cold.energy).abs() < 1e-10);
    assert!(warm.iterations <= 1 && cold.iterations > warm.iterations, "seeded: {} Davidson iterations, from scratch {}", warm.iterations, cold.iterations);

    let triplet = crate::CiVectorsOnFile { two_s: 2, ..stored.clone() };
    let reason = make().seed(&hamiltonian, &triplet).unwrap().expect("refused");
    assert!(reason.contains("2S = 2") && reason.contains("2S = 0"), "{reason}");
}

/// The memory plan's size of a CI solver is the size of the solver then made, in both bases, with the Davidson
/// subspace as chosen; a budget of the least size gives a smaller subspace.
#[test]
fn the_ci_solver_planned_is_the_ci_solver_made() {
    let n = 6;
    let (h, eri) = (Matrix::<f64>::new(n, n), aedelsten::arrays::array4d::Array4D::<f64>::new(n, n, n, n));
    let hamiltonian = ci::ActiveHamiltonian::new(0.0, &h, &eri);
    let space = ci::CiSpace::cas(6, n, 1).unwrap();
    let params = CasciParameters { roots: 3, ..CasciParameters::default() };
    fn check<E: ci::CiEngine>(mut engine: E, params: &CasciParameters, n: usize, hamiltonian: &ci::ActiveHamiltonian<'_>) {
        let (sizes, chosen) = crate::CiSolver::memory(&mut engine, params, n, hamiltonian, usize::MAX).unwrap();
        assert_eq!((chosen, sizes[1], sizes[2]), (params.subspace_per_root, sizes[2], sizes[2]));
        assert!(sizes[0] < sizes[2]);
        // The least budget takes the least size; Davidson keeps 3 vectors per root solved for (extra roots included)
        // whatever the setting, so several subspaces can cost the same, and the largest of them is taken.
        let (least, at_least) = crate::CiSolver::memory(&mut engine, params, n, hamiltonian, sizes[0]).unwrap();
        assert_eq!(least[1], sizes[0]);
        assert!(at_least >= 3 && at_least < params.subspace_per_root);
        let solver = crate::CiSolver::new(engine, params, n, hamiltonian).unwrap();
        assert_eq!(sizes[1], solver.memory_bytes());
    }
    check(ci::csf::CsfEngine::new(&space, &Communicator::single()).unwrap(), &params, n, &hamiltonian);
    check(ci::determinant::DeterminantEngine::new(&space, ci::CiBasis::Determinants, &Communicator::single()).unwrap(), &params, n, &hamiltonian);
}

/// The memory plan's size of the orbital step is what `optimize_orbitals` allocates before its first macro-iteration
/// (the same constructors, in the same sizes, counted by this thread's allocations), up to the slack of collecting
/// the rotation pairs.
#[test]
fn the_orbital_step_planned_is_the_orbital_step_made() {
    let (n, sizes @ [n_frozen, n_inactive, n_active, n_secondary]) = (14, [1, 2, 3, 6]);
    let n_mo = n_frozen + n_inactive + n_active + n_secondary;
    let before = instrumentation::memory::thread_allocated_bytes();
    let gradient = crate::OrbitalGradient::new(n, n_mo, n_frozen, n_inactive, n_active);
    let pairs: Vec<(usize, usize)> = (0..n_mo).flat_map(|q| (q + 1..n_mo).map(move |p| (p, q))).filter(|&(p, q)| gradient.rotates(p, q)).collect();
    let own = (Matrix::<f64>::new(n, n_active), [(); 5].map(|_| Matrix::<f64>::new(n, n)), [(); 3].map(|_| Matrix::<f64>::new(n_mo, n_mo)), Matrix::<f64>::new(n, n_mo), [(); 4].map(|_| vec![0.0; pairs.len()]));
    let model = crate::super_ci_pt::PerturbativeModel::new(&gradient, &pairs);
    let quasi_newton = orbitals::QuasiNewton::new(pairs.len(), orbitals::DEFAULT_QUASI_NEWTON_PAIRS);
    let rotation = orbitals::OrbitalRotation::new(n_mo);
    let orthonormalizer = orbitals::Orthonormalizer::new(n, n_mo, n_frozen, None);
    let made = instrumentation::memory::thread_allocated_bytes() - before;
    let planned = crate::orbital_optimization::orbital_step_bytes(n, sizes);
    assert_eq!(pairs.len(), n_inactive * (n_active + n_secondary) + n_active * n_secondary);
    let slack = pairs.capacity() * size_of::<(usize, usize)>();
    assert!(planned <= made && made <= planned + slack, "planned {planned} bytes, made {made}");
    drop((gradient, own, model, quasi_newton, rotation, orthonormalizer));
}

/// The job's estimate of a CASCI's least (before any integral, over the determinants) is not below what the CI
/// solver's plan takes at its least with one vector per pass, in either basis.
#[test]
fn the_estimated_ci_minimum_covers_the_planned_least() {
    let n = 6;
    let (h, eri) = (Matrix::<f64>::new(n, n), aedelsten::arrays::array4d::Array4D::<f64>::new(n, n, n, n));
    let hamiltonian = ci::ActiveHamiltonian::new(0.0, &h, &eri);
    let space = ci::CiSpace::cas(6, n, 1).unwrap();
    let params = CasciParameters { roots: 3, ..CasciParameters::default() };
    let estimate = crate::orbital_optimization::minimum_bytes(20, [4, n, 10], 6, 1, 3, false);
    fn least<E: ci::CiEngine>(mut engine: E, params: &CasciParameters, n: usize, hamiltonian: &ci::ActiveHamiltonian<'_>) -> usize {
        let (sizes, _) = crate::CiSolver::memory(&mut engine, params, n, hamiltonian, 0).unwrap();
        sizes[0]
    }
    let csf = least(ci::csf::CsfEngine::with_vectors_per_pass(&space, &Communicator::single(), 1).unwrap(), &params, n, &hamiltonian);
    let det = least(ci::determinant::DeterminantEngine::with_vectors_per_pass(&space, ci::CiBasis::Determinants, &Communicator::single(), 1).unwrap(), &params, n, &hamiltonian);
    assert!(estimate >= csf.max(det), "estimated {estimate} bytes, the CSF solver's least {csf}, the determinants' {det}");
}

/// The early CI (`ci-early = loose`, the default): the solver's own accuracy in the first macro-iteration and whenever
/// a tight solve is due; sqrt(1e-3 |dE|) between that and 1e-3 otherwise, at most 12 n Davidson iterations.
#[test]
fn the_early_ci_is_loose_only_after_the_first_macro_iteration() {
    let mut p = crate::McscfParameters::default();
    assert!(p.optimization.loose_ci, "loose by default");
    p.set("ci-early", "tight").unwrap();
    assert_eq!(p.optimization.ci_accuracy(3, Some(-1e-2), false), None, "tight when asked");
    p.set("ci-early", "loose").unwrap();
    assert!(p.set("ci-early", "sloppy").is_err());
    let o = &p.optimization;
    assert_eq!(o.ci_accuracy(1, None, false), None, "the first solve is the cold one");
    assert_eq!(o.ci_accuracy(4, Some(-1e-9), true), None, "a tight solve is due");
    let at = |iteration, change| o.ci_accuracy(iteration, change, false).expect("loose");
    assert_eq!(at(2, None).residual_threshold, 1e-3);
    assert_eq!(at(3, Some(-1e-2)).residual_threshold, 1e-3, "at most 1e-3");
    assert!((at(3, Some(-1e-9)).residual_threshold - 1e-6).abs() < 1e-15);
    assert_eq!(at(3, Some(-1e-9)).max_iterations, 36);
}
