// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The CASSCF products against the oracle (`crate::oracle`: E2 and S2 from their definitions in the full determinant
// space), for a CASSCF of water in STO-3G with every block of rotations, the reference in determinants and in CSFs.

use super::*;
use crate::oracle::{mo_integrals, Oracle, Row, Trial};
use crate::scf_products::tests::{scf, system, system_with_symmetry, vector};
use aedelsten::arrays::array4d::Array4DView;
use aedelsten::arrays::vector_math;
use ci::csf::CsfEngine;
use ci::davidson::{davidson, DavidsonSettings};
use ci::determinant::DeterminantEngine;
use ci::{CiBasis, CiSpace};
use integrals::{EriStorage, IntegralInput};
use runtime::communicator::Communicator;

/// An engine's vector as (coefficient, alpha string, beta string) over determinants of the active space.
trait Determinants: CiEngine {
    fn determinants(&mut self, hamiltonian: &ActiveHamiltonian<'_>, v: &[f64]) -> Vec<(f64, u64, u64)>;
}

impl Determinants for DeterminantEngine {
    fn determinants(&mut self, hamiltonian: &ActiveHamiltonian<'_>, v: &[f64]) -> Vec<(f64, u64, u64)> {
        let bound = self.bind(hamiltonian).unwrap();
        let mut keys = vec![0u64; 3 * v.len()];
        bound.basis_keys(&mut keys).unwrap();
        v.iter().zip(keys.chunks_exact(3)).map(|(&c, k)| (c, k[0], k[1])).collect()
    }
}

impl Determinants for CsfEngine {
    fn determinants(&mut self, hamiltonian: &ActiveHamiltonian<'_>, v: &[f64]) -> Vec<(f64, u64, u64)> {
        let bound = self.bind(hamiltonian).unwrap();
        let dets = bound.determinants();
        let mut expanded = vec![0.0; dets.local_dimension()];
        bound.expand(v, &mut expanded).unwrap();
        let mut keys = vec![0u64; 3 * expanded.len()];
        dets.basis_keys(&mut keys).unwrap();
        expanded.iter().zip(keys.chunks_exact(3)).map(|(&c, k)| (c, k[0], k[1])).collect()
    }
}

/// The products of a CASSCF(`n_electrons`, `n_active`) of water against the oracle on a random trial vector, both
/// signs: every orbital row and every configuration row of sigma and tau.
fn against_the_oracle<E: Determinants>(label: &str, make: impl Fn(&CiSpace) -> E, (n_active_electrons, n_active): (usize, usize)) {
    let (ctx, integrals) = system(&format!("cas_oracle_{label}_{n_active}"), EriStorage::Stored, false);
    let rhf = scf(&ctx, &integrals, false);
    let m = rhf.alpha.orbitals.cols();
    let types = vec!['S'; m];
    let energies: Vec<f64> = rhf.alpha.energies.to_vec();
    let start = mcscf::StartingOrbitals { orbitals: &rhf.alpha.orbitals, occupations: &rhf.alpha.occupations, energies: &energies, type_indices: &types, symmetry_labels: None, ci: None, description: "test".into() };
    let ci = mcscf::CasciParameters { cas: Some((n_active_electrons, n_active)), roots: 1, residual_threshold: 1e-10, ..mcscf::CasciParameters::default() };
    let optimization = mcscf::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-8, max_iterations: 300, ..Default::default() };
    let params = mcscf::McscfParameters { ci, optimization, file_labels: false };
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let cas = mcscf::run_mcscf(&params, &start, 10, &integrals, &mut backend, &Communicator::single(), None, None, &runtime::budget::Budget::default(), None).unwrap();
    assert!(cas.converged, "{label}: CASSCF not converged");
    let n_doubly = cas.type_indices.iter().filter(|&&t| t == 'I' || t == 'F').count();
    assert_eq!(cas.type_indices.iter().filter(|&&t| t == '2').count(), n_active);

    // The reference in the engine's basis, from the CASCI in the CASSCF's orbitals.
    let active = mcscf::active_integrals(&integrals, &mut backend, &cas.orbitals, n_doubly, n_active).unwrap();
    let space = CiSpace::cas(n_active_electrons, n_active, 1).unwrap();
    let mut engine = make(&space);
    let hamiltonian = ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
    let (c0, e_ci) = {
        let bound = engine.bind(&hamiltonian).unwrap();
        let found = davidson(&bound, &DavidsonSettings { residual_threshold: 1e-12, ..DavidsonSettings::new(1) }, None).unwrap();
        (found.vectors.col(0).to_vec(), found.energies[0])
    };
    assert!((e_ci - cas.energy).abs() < 1e-9, "{label}: CASCI {e_ci} against CASSCF {}", cas.energy);

    // The oracle in the full space of all orbitals, the reference embedded with the doubly occupied orbitals filled.
    let eri = integrals.dense_eris().unwrap();
    let (h_mo, g_mo) = mo_integrals(&integrals.h1, &eri, &cas.orbitals);
    let g_view = Array4DView::new(m, m, m, m, g_mo.get_data());
    let closed = (1u64 << n_doubly) - 1;
    let embed_with = |fci: &ci::reference::Fci, dets: &[(f64, u64, u64)]| {
        let mut out = vec![0.0; fci.len()];
        for &(c, a, b) in dets {
            let (a, b) = (closed | (a << n_doubly), closed | (b << n_doubly));
            out[fci.position(a | (b << m)).expect("a determinant of the full space")] += c;
        }
        out
    };
    let zero_dets = engine.determinants(&hamiltonian, &c0);
    let n_electrons_alpha = n_doubly + n_active_electrons / 2;
    let oracle = Oracle::new(&h_mo, &g_view, n_electrons_alpha, n_electrons_alpha, |fci| embed_with(fci, &zero_dets));
    let embed = |engine: &mut E, v: &[f64]| embed_with(&oracle.fci, &engine.determinants(&hamiltonian, v));

    let mut products = CasProducts::new(&CasReference { orbitals: &cas.orbitals, n_frozen: 0, n_inactive: n_doubly, n_active, vector: &c0 }, &mut engine, &integrals.h1, integrals.eri_backend(&ctx, None).unwrap(), None, 2, &Communicator::single()).unwrap();
    let pairs = products.pairs().to_vec();
    let n_orb = pairs.len();
    let len = PairedProducts::len(&products);
    let n_ci = len - n_orb;
    assert!(pairs.iter().any(|&(p, q)| q < n_doubly && p < n_doubly + n_active) && pairs.iter().any(|&(p, q)| q >= n_doubly && p >= n_doubly + n_active), "{label}: every block");

    // Random trials, one per sign (their builds are shared), the configuration parts orthogonal to |0>.
    let trial_of = |seed: f64| {
        let mut y = vector(len, seed);
        let overlap: f64 = y[n_orb..].iter().zip(&c0).map(|(a, b)| a * b).sum();
        for (v, c) in y[n_orb..].iter_mut().zip(&c0) {
            *v -= overlap * c;
        }
        y
    };
    let (y_plus, y_minus) = (trial_of(0.37), trial_of(0.61));
    let (mut plus, mut minus) = (vec![0.0; len], vec![0.0; len]);
    products.products(&y_plus, &y_minus, &mut plus, &mut minus);
    let (mut tau_plus, mut tau_minus) = (vec![0.0; len], vec![0.0; len]);
    products.metric(&y_plus, &mut tau_plus);
    products.metric(&y_minus, &mut tau_minus);
    let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
    let mut gradient = vec![0.0; len];
    products.gradient(&dipole.planes[2], &mut gradient).unwrap();
    drop(products);
    let mu_z = cas.orbitals.view_transposed().matmul(&dipole.planes[2].matmul(&cas.orbitals));

    // The oracle's rows: the pairs, and each configuration projected off |0>.
    let projected: Vec<Vec<f64>> = (0..n_ci)
        .map(|i| {
            let mut unit = vec![0.0; n_ci];
            unit[i] = 1.0;
            for (u, c) in unit.iter_mut().zip(&c0) {
                *u -= c0[i] * c;
            }
            embed(&mut engine, &unit)
        })
        .collect();
    let rows: Vec<Row<'_>> = pairs.iter().map(|&(p, q)| Row::Orbital(p, q)).chain(projected.iter().map(|v| Row::State(v))).collect();
    for (k, (expected, found)) in oracle.gradient(&rows, &mu_z).iter().zip(&gradient).enumerate() {
        assert!((expected - found).abs() < 1e-10, "{label}, row {k}: the dipole's gradient {found} against the oracle's {expected}");
    }
    assert!(gradient.iter().any(|v| v.abs() > 1e-3), "{label}: a gradient that is not zero");
    for (h, y, found, tau) in [(1.0, &y_plus, &plus, &tau_plus), (-1.0, &y_minus, &minus, &tau_minus)] {
        let state = embed(&mut engine, &y[n_orb..]);
        let trial = Trial { pairs: &pairs, orbital: &y[..n_orb], state: &state };
        let expected = oracle.products(&rows, &trial, h);
        for (k, ((sigma, t), (s, tf))) in expected.iter().zip(found.iter().zip(tau)).enumerate() {
            let what = if k < n_orb { format!("pair {:?}", pairs[k]) } else { format!("configuration {}", k - n_orb) };
            assert!((s - sigma).abs() < 1e-7, "{label}, h = {h}, {what}: sigma {s} against the oracle's {sigma}");
            assert!((tf - t).abs() < 1e-10, "{label}, {what}: tau {tf} against the oracle's {t}");
        }
    }
}

#[test]
fn the_products_of_a_determinant_reference_match_the_oracle() {
    for cas in [(2, 2), (4, 3)] {
        against_the_oracle("determinants", |space| DeterminantEngine::new(space, CiBasis::Determinants, &Communicator::single()).unwrap(), cas);
    }
}

#[test]
fn the_products_of_a_csf_reference_match_the_oracle() {
    for cas in [(2, 2), (4, 3)] {
        against_the_oracle("csfs", |space| CsfEngine::new(space, &Communicator::single()).unwrap(), cas);
    }
}

/// With every orbital active the CASSCF is the full CI and has no orbital parameters: its RPA excitation energies,
/// from the paired solver on these products, are the full CI's (the singlets of the CSF engine), to the solver's
/// convergence.
#[test]
fn a_full_ci_reference_gives_the_full_ci_excitation_energies() {
    let (ctx, integrals) = system("cas_full_ci", EriStorage::Stored, false);
    let rhf = scf(&ctx, &integrals, false);
    let m = rhf.alpha.orbitals.cols();
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let active = mcscf::active_integrals(&integrals, &mut backend, &rhf.alpha.orbitals, 0, m).unwrap();
    let space = CiSpace::cas(10, m, 1).unwrap();
    let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
    let hamiltonian = ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
    let roots = 5;
    let (c0, energies) = {
        let bound = engine.bind(&hamiltonian).unwrap();
        let found = davidson(&bound, &DavidsonSettings { residual_threshold: 1e-11, ..DavidsonSettings::new(roots + 1) }, None).unwrap();
        (found.vectors.col(0).to_vec(), found.energies.clone())
    };
    let reference = CasReference { orbitals: &rhf.alpha.orbitals, n_frozen: 0, n_inactive: 0, n_active: m, vector: &c0 };
    let mut products = CasProducts::new(&reference, &mut engine, &integrals.h1, integrals.eri_backend(&ctx, None).unwrap(), None, 2, &Communicator::single()).unwrap();
    assert_eq!(products.n_orbital(), 0);
    let settings = crate::Settings { convergence: 1e-8, max_iterations: 100, capacity: 40 };
    let mut solver = crate::Excitations::new(crate::Shape::replicated(PairedProducts::len(&products)), roots, settings).unwrap();
    assert!(solver.solve(&mut products, |_| {}).unwrap().converged);
    for r in 0..roots {
        let expected = energies[r + 1] - energies[0];
        assert!((solver.omega(r) - expected).abs() < 1e-8, "root {r}: omega {} against the full CI's {expected}", solver.omega(r));
    }
    // The transition dipoles V . X+ against the full CI's, sum_tu mu_tu <0|E_tu|n> (up to the phase of each root).
    let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
    let mut gradients = vec![vec![0.0; PairedProducts::len(&products)]; 3];
    for (plane, v) in dipole.planes.iter().zip(&mut gradients) {
        products.gradient(plane, v).unwrap();
    }
    drop(products);
    let bound = engine.bind(&hamiltonian).unwrap();
    let found = davidson(&bound, &DavidsonSettings { residual_threshold: 1e-11, ..DavidsonSettings::new(roots + 1) }, None).unwrap();
    let mut bright = 0.0f64;
    for r in 0..roots {
        let mut gamma = Matrix::<f64>::new(m, m);
        bound.rdm12(found.vectors.col(0), found.vectors.col(r + 1), &mut gamma.view_mut(), None).unwrap();
        let (x_plus, _) = solver.vectors(r);
        let (mut response, mut ci) = ([0.0; 3], [0.0; 3]);
        for k in 0..3 {
            let mu = rhf.alpha.orbitals.view_transposed().matmul(&dipole.planes[k].matmul(&rhf.alpha.orbitals));
            response[k] = gradients[k].iter().zip(x_plus).map(|(a, b)| a * b).sum();
            ci[k] = mu.get_data().iter().zip(gamma.get_data()).map(|(a, b)| a * b).sum();
        }
        bright = bright.max(ci.iter().fold(0.0f64, |x, y| x.max(y.abs())));
        let sign = if response.iter().zip(&ci).map(|(a, b)| a * b).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
        for k in 0..3 {
            assert!((sign * response[k] - ci[k]).abs() < 1e-7, "root {r}, component {k}: V . X+ {} against the full CI's {}", response[k], ci[k]);
        }
    }
    assert!(bright > 1e-2, "a dipole-allowed transition among the roots ({bright})");
}

/// A product and the metric allocate nothing, in either engine (water/STO-3G, a CAS(4,3) in the RHF orbitals: the
/// products need no converged reference for this).
#[test]
fn the_products_allocate_nothing() {
    fn check<E: CiEngine>(label: &str, mut engine: E) {
        let (ctx, integrals) = system(&format!("cas_allocations_{label}"), EriStorage::Stored, false);
        let rhf = scf(&ctx, &integrals, false);
        let mut backend = integrals.eri_backend(&ctx, None).unwrap();
        let active = mcscf::active_integrals(&integrals, &mut backend, &rhf.alpha.orbitals, 3, 3).unwrap();
        let hamiltonian = ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
        let c0 = {
            let bound = engine.bind(&hamiltonian).unwrap();
            davidson(&bound, &DavidsonSettings::new(1), None).unwrap().vectors.col(0).to_vec()
        };
        let reference = CasReference { orbitals: &rhf.alpha.orbitals, n_frozen: 0, n_inactive: 3, n_active: 3, vector: &c0 };
        let mut products = CasProducts::new(&reference, &mut engine, &integrals.h1, integrals.eri_backend(&ctx, None).unwrap(), None, 2, &Communicator::single()).unwrap();
        let len = PairedProducts::len(&products);
        let (plus, minus) = (vector(len, 0.2), vector(len, 0.9));
        let (mut sigma_plus, mut sigma_minus, mut tau) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
        // A block of three + and two - trials: two walks of the batch of two, a missing partner in the second.
        let block_plus: Vec<f64> = (0..3).flat_map(|k| vector(len, 0.2 + 0.3 * k as f64)).collect();
        let block_minus: Vec<f64> = (0..2).flat_map(|k| vector(len, 0.9 + 0.3 * k as f64)).collect();
        let (mut block_sigma_plus, mut block_sigma_minus) = (vec![0.0; 3 * len], vec![0.0; 2 * len]);
        let (zero, mut spill) = (vec![0.0; len], vec![0.0; len]);
        products.products(&plus, &minus, &mut sigma_plus, &mut sigma_minus);
        products.products_block([3, 2], &block_plus, &block_minus, &mut block_sigma_plus, &mut block_sigma_minus, &zero, &mut spill);
        let before = instrumentation::memory::thread_allocations();
        products.products(&plus, &minus, &mut sigma_plus, &mut sigma_minus);
        products.products_block([3, 2], &block_plus, &block_minus, &mut block_sigma_plus, &mut block_sigma_minus, &zero, &mut spill);
        products.metric(&minus, &mut tau);
        assert_eq!(instrumentation::memory::thread_allocations(), before, "{label}");
    }
    let space = CiSpace::cas(4, 3, 1).unwrap();
    check("determinants", DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap());
    check("csfs", CsfEngine::new(&space, &Communicator::single()).unwrap());
}

/// A block of trials made in walks of `batch` pairs gives each trial's own product: three + and two - trials in two
/// walks of two pairs (the last + trial without a partner) against the pairs made one at a time.
#[test]
fn a_block_of_trials_gives_each_trials_own_product() {
    let (ctx, integrals) = system("cas_block", EriStorage::Stored, false);
    let rhf = scf(&ctx, &integrals, false);
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let active = mcscf::active_integrals(&integrals, &mut backend, &rhf.alpha.orbitals, 3, 3).unwrap();
    let hamiltonian = ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
    let space = CiSpace::cas(4, 3, 1).unwrap();
    let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
    let c0 = {
        let bound = engine.bind(&hamiltonian).unwrap();
        davidson(&bound, &DavidsonSettings::new(1), None).unwrap().vectors.col(0).to_vec()
    };
    let reference = CasReference { orbitals: &rhf.alpha.orbitals, n_frozen: 0, n_inactive: 3, n_active: 3, vector: &c0 };
    let mut products = CasProducts::new(&reference, &mut engine, &integrals.h1, integrals.eri_backend(&ctx, None).unwrap(), None, 2, &Communicator::single()).unwrap();
    let len = PairedProducts::len(&products);
    let plus: Vec<Vec<f64>> = (0..3).map(|k| vector(len, 0.2 + 0.3 * k as f64)).collect();
    let minus: Vec<Vec<f64>> = (0..2).map(|k| vector(len, 0.9 + 0.3 * k as f64)).collect();
    let (block_plus, block_minus): (Vec<f64>, Vec<f64>) = (plus.concat(), minus.concat());
    let (mut sigma_plus, mut sigma_minus) = (vec![0.0; 3 * len], vec![0.0; 2 * len]);
    let (zero, mut spill) = (vec![0.0; len], vec![0.0; len]);
    // The setup: the 6 active pairs' densities in walks of 4, then F^I and F^A one each.
    let setup = products.walks();
    assert_eq!(setup, Walks { walks: 4, densities: 8 }, "the setup's walks");
    products.products_block([3, 2], &block_plus, &block_minus, &mut sigma_plus, &mut sigma_minus, &zero, &mut spill);
    assert_eq!(products.walks().since(setup), Walks { walks: 2, densities: 6 }, "two walks of two and one pair, two densities a pair");
    for (k, plus_k) in plus.iter().enumerate() {
        let (mut one_plus, mut one_minus) = (vec![0.0; len], vec![0.0; len]);
        let minus_k = minus.get(k).unwrap_or(&zero);
        products.products(plus_k, minus_k, &mut one_plus, &mut one_minus);
        for (label, block, one) in [("+", &sigma_plus[k * len..(k + 1) * len], &one_plus[..]), ("-", if k < 2 { &sigma_minus[k * len..(k + 1) * len] } else { &one_minus[..] }, &one_minus[..])] {
            for (i, (a, b)) in block.iter().zip(one).enumerate() {
                assert!((a - b).abs() < 1e-12, "{label} trial {k}, row {i}: the block's {a} against one pair's {b}");
            }
        }
    }
    assert!(sigma_plus.iter().chain(&sigma_minus).any(|v| v.abs() > 1e-3), "products that are not zero");
}

/// A block of trials from the direct walks over several densities (the pair densities' walk and the products') against
/// the stored tensor, one reference for both: the same products to within the screening.
#[test]
fn direct_and_stored_block_products_agree() {
    let (ctx_s, stored) = system("cas_block_stored", EriStorage::Stored, false);
    let (ctx_d, direct) = system("cas_block_direct", EriStorage::Direct, false);
    let rhf = scf(&ctx_s, &stored, false);
    let mut backend = stored.eri_backend(&ctx_s, None).unwrap();
    let active = mcscf::active_integrals(&stored, &mut backend, &rhf.alpha.orbitals, 3, 3).unwrap();
    let hamiltonian = ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
    let space = CiSpace::cas(4, 3, 1).unwrap();
    let c0 = {
        let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
        let bound = engine.bind(&hamiltonian).unwrap();
        davidson(&bound, &DavidsonSettings::new(1), None).unwrap().vectors.col(0).to_vec()
    };
    let reference = CasReference { orbitals: &rhf.alpha.orbitals, n_frozen: 0, n_inactive: 3, n_active: 3, vector: &c0 };
    let block = |ctx: &aedelsten::AedelstenContext, integrals: &IntegralInput| -> Vec<f64> {
        let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
        let mut products = CasProducts::new(&reference, &mut engine, &integrals.h1, integrals.eri_backend(ctx, None).unwrap(), None, 2, &Communicator::single()).unwrap();
        let len = PairedProducts::len(&products);
        let plus: Vec<f64> = (0..3).flat_map(|k| vector(len, 0.2 + 0.3 * k as f64)).collect();
        let minus: Vec<f64> = (0..2).flat_map(|k| vector(len, 0.9 + 0.3 * k as f64)).collect();
        let (mut sigma_plus, mut sigma_minus) = (vec![0.0; 3 * len], vec![0.0; 2 * len]);
        let (zero, mut spill) = (vec![0.0; len], vec![0.0; len]);
        products.products_block([3, 2], &plus, &minus, &mut sigma_plus, &mut sigma_minus, &zero, &mut spill);
        sigma_plus.into_iter().chain(sigma_minus).collect()
    };
    let (from_stored, from_direct) = (block(&ctx_s, &stored), block(&ctx_d, &direct));
    let largest = from_stored.iter().zip(&from_direct).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(largest < 1e-9, "direct against stored: off by {largest:e}");
    assert!(from_stored.iter().any(|v| v.abs() > 1e-3), "products that are not zero");
}

/// The static polarizability `alpha_zz = 2 V_z . U+_z` against the CASSCF energies in finite fields on the electrons
/// (`h1 + f z`, five-point second derivative, field 2e-3), water/STO-3G CASSCF(4,3). The property gradient's orbital
/// and configuration parts enter with their relative sign, which the oracle (built on the same definition) cannot
/// check. Along z only, the field keeps the molecule's C2v symmetry; along x or y it breaks it, and the CASSCF moves to
/// another solution with another active orbital (9 mEh lower), which is no longer a finite difference of this one. In
/// C1 the symmetric solution is a saddle point that rounding may leave even along z (depending on the BLAS), so the
/// CASSCFs run in C2v, where it is a minimum; the field along z, totally symmetric, keeps them there.
#[test]
fn the_static_polarizability_matches_finite_fields() {
    let (ctx, mut integrals) = system_with_symmetry("cas_finite_field", EriStorage::Stored, false, true);
    let group = orbitals::PointGroup::of(&ctx).expect("the water's point group");
    assert_eq!(group.name(), "C2v");
    let rhf = scf(&ctx, &integrals, false);
    let m = rhf.alpha.orbitals.cols();
    let types = vec!['S'; m];
    let energies: Vec<f64> = rhf.alpha.energies.to_vec();
    let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
    let h1 = integrals.h1.clone();
    // From the RHF orbitals without the field, from the field-free CASSCF's in a field (the same minimum).
    let casscf = |integrals: &IntegralInput, from: Option<&mcscf::McscfResult>| {
        let start = match from {
            None => mcscf::StartingOrbitals { orbitals: &rhf.alpha.orbitals, occupations: &rhf.alpha.occupations, energies: &energies, type_indices: &types, symmetry_labels: None, ci: None, description: "test".into() },
            Some(cas) => mcscf::StartingOrbitals { orbitals: &cas.orbitals, occupations: &cas.occupations, energies: &cas.orbital_energies, type_indices: &cas.type_indices, symmetry_labels: None, ci: None, description: "test".into() },
        };
        let ci = mcscf::CasciParameters { cas: from.is_none().then_some((4, 3)), roots: 1, residual_threshold: 1e-11, ..mcscf::CasciParameters::default() };
        let optimization = mcscf::OrbitalOptimization { energy_threshold: 1e-13, gradient_threshold: 1e-9, max_iterations: 400, ..Default::default() };
        let params = mcscf::McscfParameters { ci, optimization, file_labels: false };
        let mut backend = integrals.eri_backend(&ctx, None).unwrap();
        let cas = mcscf::run_mcscf(&params, &start, 10, integrals, &mut backend, &Communicator::single(), None, Some(group), &runtime::budget::Budget::default(), None).unwrap();
        assert!(cas.converged);
        cas
    };
    let cas = casscf(&integrals, None);
    let n_doubly = cas.type_indices.iter().filter(|&&t| t == 'I' || t == 'F').count();
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let active = mcscf::active_integrals(&integrals, &mut backend, &cas.orbitals, n_doubly, 3).unwrap();
    let mut engine = CsfEngine::new(&CiSpace::cas(4, 3, 1).unwrap(), &Communicator::single()).unwrap();
    let c0 = {
        let hamiltonian = ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
        let bound = engine.bind(&hamiltonian).unwrap();
        davidson(&bound, &DavidsonSettings { residual_threshold: 1e-12, ..DavidsonSettings::new(1) }, None).unwrap().vectors.col(0).to_vec()
    };
    let reference = CasReference { orbitals: &cas.orbitals, n_frozen: 0, n_inactive: n_doubly, n_active: 3, vector: &c0 };
    let mut products = CasProducts::new(&reference, &mut engine, &integrals.h1, integrals.eri_backend(&ctx, None).unwrap(), None, 2, &Communicator::single()).unwrap();
    let len = PairedProducts::len(&products);
    let mut alphas = Vec::new();
    for axis in [2] {
        let mut v = vec![0.0; len];
        products.gradient(&dipole.planes[axis], &mut v).unwrap();
        let zero = vec![0.0; len];
        let mut linear = crate::LinearEquations::new(crate::Shape::replicated(len), 1, 1, crate::Settings { convergence: 1e-8, max_iterations: 200, capacity: 60 }).unwrap();
        assert!(linear.solve(&mut products, &[(&v[..], &zero[..])], &[0.0], |_| {}).unwrap().converged);
        alphas.push(2.0 * v.iter().zip(linear.solution(0, 0).0).map(|(a, b)| a * b).sum::<f64>());
    }
    drop(products);
    for (axis, alpha) in [2].into_iter().zip(alphas) {
        let field = 2e-3;
        let e: Vec<f64> = [-2.0, -1.0, 0.0, 1.0, 2.0]
            .iter()
            .map(|k| {
                integrals.h1.get_data_mut().copy_from_slice(h1.get_data());
                integrals.h1.add_scaled_in_place(&dipole.planes[axis], k * field);
                casscf(&integrals, Some(&cas)).energy
            })
            .collect();
        let finite = -(-e[0] + 16.0 * e[1] - 30.0 * e[2] + 16.0 * e[3] - e[4]) / (12.0 * field * field);
        assert!((alpha - finite).abs() < 1e-5 * finite.abs(), "axis {axis}: alpha {alpha:.8} against finite fields {finite:.8}");
    }
}

/// The lowest `roots` excitation energies, the transition dipoles' lengths and alpha_zz(0) of the CASSCF `cas`
/// (`n_doubly` doubly occupied, `n_active_electrons` in `n_active`), with `engine` spreading its vectors over
/// `communicator`.
#[allow(clippy::too_many_arguments)]
fn response_numbers<E: CiEngine>(mut engine: E, ctx: &aedelsten::AedelstenContext, integrals: &IntegralInput, cas: &mcscf::McscfResult, n_doubly: usize, n_active: usize, roots: usize, communicator: &Communicator) -> (Vec<f64>, Vec<f64>, f64) {
    let mut backend = integrals.eri_backend(ctx, None).unwrap();
    let active = mcscf::active_integrals(integrals, &mut backend, &cas.orbitals, n_doubly, n_active).unwrap();
    let c0 = {
        let hamiltonian = ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
        let bound = engine.bind(&hamiltonian).unwrap();
        davidson(&bound, &DavidsonSettings { residual_threshold: 1e-12, ..DavidsonSettings::new(1) }, None).unwrap().vectors.col(0).to_vec()
    };
    let reference = CasReference { orbitals: &cas.orbitals, n_frozen: 0, n_inactive: n_doubly, n_active, vector: &c0 };
    let mut products = CasProducts::new(&reference, &mut engine, &integrals.h1, integrals.eri_backend(ctx, None).unwrap(), None, 2, communicator).unwrap();
    let len = PairedProducts::len(&products);
    let mut total = [len as f64];
    products.sum_over_ranks(&mut total);
    let shape = crate::Shape { len, total: total[0] as usize - 1, ranks: communicator.size() };
    let settings = crate::Settings { convergence: 1e-8, max_iterations: 100, capacity: 30 };
    let dipole = properties::OneElectronOperator::electric_dipole(ctx).unwrap();
    let mut gradients = vec![vec![0.0; len]; 3];
    for (plane, v) in dipole.planes.iter().zip(&mut gradients) {
        products.gradient(plane, v).unwrap();
    }
    let mut solver = crate::Excitations::new(shape, roots, settings).unwrap();
    assert!(solver.solve(&mut products, |_| {}).unwrap().converged);
    let omegas: Vec<f64> = (0..roots).map(|r| solver.omega(r)).collect();
    let moments: Vec<f64> = (0..roots)
        .map(|r| {
            let mut moment: Vec<f64> = gradients.iter().map(|v| vector_math::dot(v, solver.vectors(r).0)).collect();
            products.sum_over_ranks(&mut moment);
            vector_math::dot(&moment, &moment).sqrt()
        })
        .collect();
    let zero = vec![0.0; len];
    let mut linear = crate::LinearEquations::new(shape, 1, 1, settings).unwrap();
    assert!(linear.solve(&mut products, &[(&gradients[2][..], &zero[..])], &[0.0], |_| {}).unwrap().converged);
    let mut alpha = [2.0 * vector_math::dot(&gradients[2], linear.solution(0, 0).0)];
    products.sum_over_ranks(&mut alpha);
    (omegas, moments, alpha[0])
}

/// Over the ranks (the configuration vector spread by the engine, the orbital parameters on rank 0) the excitation
/// energies, the transition dipoles' lengths and alpha_zz(0) equal one rank's, in either engine: water/STO-3G,
/// CASSCF(4,4). One rank under `cargo test`; every rank under `mpirun -n k <test binary> on_all_ranks`
/// (tools/mpi-ci-tests.sh).
#[test]
fn the_response_over_the_ranks_equals_one_ranks_on_all_ranks() {
    let world = runtime::communicator::world_for_tests();
    let (ctx, integrals) = system("cas_over_ranks", EriStorage::Stored, false);
    let rhf = scf(&ctx, &integrals, false);
    let m = rhf.alpha.orbitals.cols();
    let types = vec!['S'; m];
    let energies: Vec<f64> = rhf.alpha.energies.to_vec();
    let start = mcscf::StartingOrbitals { orbitals: &rhf.alpha.orbitals, occupations: &rhf.alpha.occupations, energies: &energies, type_indices: &types, symmetry_labels: None, ci: None, description: "test".into() };
    let ci = mcscf::CasciParameters { cas: Some((4, 4)), roots: 1, residual_threshold: 1e-10, ..mcscf::CasciParameters::default() };
    let optimization = mcscf::OrbitalOptimization { energy_threshold: 1e-12, gradient_threshold: 1e-8, max_iterations: 300, ..Default::default() };
    let params = mcscf::McscfParameters { ci, optimization, file_labels: false };
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let cas = mcscf::run_mcscf(&params, &start, 10, &integrals, &mut backend, &Communicator::single(), None, None, &runtime::budget::Budget::default(), None).unwrap();
    assert!(cas.converged);
    let n_doubly = cas.type_indices.iter().filter(|&&t| t == 'I' || t == 'F').count();
    let space = CiSpace::cas(4, 4, 1).unwrap();
    let roots = 4;
    let single = Communicator::single();
    for label in ["determinants", "csfs"] {
        let numbers = |communicator: &Communicator| match label {
            "determinants" => response_numbers(DeterminantEngine::new(&space, CiBasis::Determinants, communicator).unwrap(), &ctx, &integrals, &cas, n_doubly, 4, roots, communicator),
            _ => response_numbers(CsfEngine::new(&space, communicator).unwrap(), &ctx, &integrals, &cas, n_doubly, 4, roots, communicator),
        };
        let (one, all) = (numbers(&single), numbers(&world));
        let ranks = world.size();
        for (r, ((omega_one, omega_all), (moment_one, moment_all))) in one.0.iter().zip(&all.0).zip(one.1.iter().zip(&all.1)).enumerate() {
            assert!((omega_one - omega_all).abs() < 1e-7, "{label}, {ranks} ranks, root {r}: omega {omega_all} against one rank's {omega_one}");
            assert!((moment_one - moment_all).abs() < 1e-6, "{label}, {ranks} ranks, root {r}: |<0|mu|n>| {moment_all} against one rank's {moment_one}");
        }
        assert!((one.2 - all.2).abs() < 1e-6 * one.2.abs(), "{label}, {ranks} ranks: alpha_zz {} against one rank's {}", all.2, one.2);
    }
}

/// The transition density's moments with real symmetric operators are the gradients' `V . X+`, for any X+ and X- (the
/// dipole's three components; a CSF reference of CAS(4,3)).
#[test]
fn the_transition_density_gives_the_moments_of_the_gradient() {
    let (ctx, integrals) = system("cas_transition_density", EriStorage::Stored, false);
    let rhf = scf(&ctx, &integrals, false);
    let mut backend = integrals.eri_backend(&ctx, None).unwrap();
    let active = mcscf::active_integrals(&integrals, &mut backend, &rhf.alpha.orbitals, 3, 3).unwrap();
    let hamiltonian = ActiveHamiltonian::new(active.core_energy, &active.h, &active.eri);
    let space = CiSpace::cas(4, 3, 1).unwrap();
    let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
    let c0 = {
        let bound = engine.bind(&hamiltonian).unwrap();
        davidson(&bound, &DavidsonSettings::new(1), None).unwrap().vectors.col(0).to_vec()
    };
    let reference = CasReference { orbitals: &rhf.alpha.orbitals, n_frozen: 0, n_inactive: 3, n_active: 3, vector: &c0 };
    let mut products = CasProducts::new(&reference, &mut engine, &integrals.h1, integrals.eri_backend(&ctx, None).unwrap(), None, 1, &Communicator::single()).unwrap();
    let len = PairedProducts::len(&products);
    let (mut x_plus, x_minus) = (vector(len, 0.4), vector(len, 1.3));
    // A configuration part orthogonal to the reference, as the solver's vectors are.
    let n_orb = products.n_orbital();
    let overlap: f64 = x_plus[n_orb..].iter().zip(&c0).map(|(a, b)| a * b).sum();
    for (x, c) in x_plus[n_orb..].iter_mut().zip(&c0) {
        *x -= overlap * c;
    }
    let n = rhf.alpha.orbitals.rows();
    let mut density = Matrix::<f64>::new(n, n);
    products.transition_density(&x_plus, &x_minus, &mut density).unwrap();
    let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
    let mut moments = [0.0; 3];
    dipole.moments_ao(&density, &mut moments);
    for (plane, moment) in dipole.planes.iter().zip(moments) {
        let mut v = vec![0.0; len];
        products.gradient(plane, &mut v).unwrap();
        let expected = vector_math::dot(&v, &x_plus);
        assert!((moment - expected).abs() < 1e-10 * expected.abs().max(1.0), "{moment} against V . X+ {expected}");
    }
}
