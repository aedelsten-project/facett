// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The Hartree-Fock and Kohn-Sham gradients against central differences of the SCF energy: water in STO-3G, distorted,
// restricted and unrestricted, alone, among charged polarizable sites, next to embedding AIMPs (MgO's SCEI Mg2+ and
// O2-, X2C-free use of their library entries), and with a frozen centre and a frozen component; LDA, GGA, meta-GGA, a
// global and a range-separated hybrid on a small grid (the gradient is that of the energy on any grid).

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};
use integrals::{EriStorage, IntegralInput, Screening};
use runtime::communicator::Communicator;
use scf::{call_scf, SCFParameters, SCFResult, StartGuess};

use crate::frozen::FrozenSpec;
use crate::scf::{scf_gradient, KohnSham, ScfReference};

/// Distorted water (bohr): O, H1, H2.
const POSITIONS: [[f64; 3]; 3] = [[0.0, 0.05, 0.2217], [0.0, 1.4309, -0.8867], [0.1, -1.5309, -0.8067]];

/// Three charged, isotropically polarizable sites (bohr; charge, then polarizability).
const SITES: &str = "3 Bohr 0 1\n 6.0 0.0 0.0 0.3 4.0\n -6.0 0.5 0.0 -0.3 4.0\n 0.0 0.0 -6.0 0.2 3.0\n";

/// Two point charges, not polarizable (bohr; charge).
const CHARGES: &str = "2 Bohr 0 0\n 1.84 2.85 -0.16 -0.74\n -3.0 -3.0 1.0 0.37\n";

/// MgO's embedding AIMPs (a self-consistent embedded ion run's library file).
const EMB_AIMP: &str = include_str!("../../../tests/aimps/EMB-AIMP");

/// An Mg2+ AIMP above the oxygen and an O2- AIMP beside the first hydrogen (bohr).
const AIMPS: &str = "Basis set\n    Mg.EMB-AIMP.author.0s.0s.ECP.Mg0.\n    pseudocharge\n    A1 0.0 0.3 4.2\nEnd of Basis\n\
                     Basis set\n    O.EMB-AIMP.author.0s.0s.ECP.O1.\n    pseudocharge\n    A2 0.0 4.0 -3.5\nEnd of Basis\n";

/// What surrounds the water.
#[derive(Clone, Copy, PartialEq)]
enum Environment {
    None,
    Charges,
    PolarizableSites,
    Aimps,
}

/// Central-difference step (bohr) and the agreement asked for (Eh/bohr).
const STEP: f64 = 1e-4;
const TOLERANCE: f64 = 1e-7;

fn input(positions: &[[f64; 3]; 3]) -> String {
    let [o, h1, h2] = positions;
    format!(
        "Basis set\n    O.STO-3G\n    O1 {} {} {}\nEnd of Basis\nBasis set\n    H.STO-3G\n    H1 {} {} {}\n    H2 {} {} {}\nEnd of Basis\n",
        o[0], o[1], o[2], h1[0], h1[1], h1[2], h2[0], h2[1], h2[2]
    )
}

/// The context and integrals at `positions` in `environment`, the input in a directory of its own, with the
/// long-range ERIs of `omega`. The AIMPs' library file is read from the current directory (`with_aimp_library`).
fn system(positions: &[[f64; 3]; 3], environment: Environment, omega: Option<f64>) -> (aedelsten::AedelstenContext, IntegralInput) {
    system_with(positions, environment, omega, None)
}

/// The decoupling transforms U_L, U_S of an X2C Hamiltonian.
type Transforms = (Vec<f64>, Vec<f64>);

/// `system`, with X2C (`options`, Gaussian nuclei) when `x2c` is given: its decoupling derived, or the supplied
/// transforms held.
fn system_with(
    positions: &[[f64; 3]; 3],
    environment: Environment,
    omega: Option<f64>,
    x2c: Option<(integrals::X2COptions, Option<&Transforms>)>,
) -> (aedelsten::AedelstenContext, IntegralInput) {
    system_on(&runtime::communicator::world_for_tests(), positions, environment, omega, x2c)
}

/// `system_with`, the context's work split over the ranks of `comm`.
fn system_on(
    comm: &Communicator,
    positions: &[[f64; 3]; 3],
    environment: Environment,
    omega: Option<f64>,
    x2c: Option<(integrals::X2COptions, Option<&Transforms>)>,
) -> (aedelsten::AedelstenContext, IntegralInput) {
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("facett_gradients_{}_{call}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (inp, sites) = (dir.join("water.inp"), dir.join("water.xfield"));
    let mut text = input(positions);
    if environment == Environment::Aimps {
        text.push_str(AIMPS);
    }
    std::fs::write(&inp, text).unwrap();
    let mut ctx = aedelsten::AedelstenContext::new(inp.to_str().unwrap(), aedelsten::ContractionType::General, comm).unwrap();
    if x2c.is_some() {
        ctx.set_finite_nuclear_model(aedelsten::FiniteModel::VisscherDyall).unwrap();
    }
    let screening = Screening::from_thresholds(1e-14, 1e-14);
    ctx.set_shell_pairs(screening.overlap).unwrap();
    ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
    ctx.set_eri_data(screening.schwarz).unwrap();
    match environment {
        Environment::None => {}
        Environment::Charges => {
            std::fs::write(&sites, CHARGES).unwrap();
            ctx.set_external_multipoles(sites.to_str().unwrap()).unwrap();
        }
        Environment::PolarizableSites => {
            std::fs::write(&sites, SITES).unwrap();
            ctx.set_external_multipoles(sites.to_str().unwrap()).unwrap();
            ctx.set_polarizable_sites(sites.to_str().unwrap()).unwrap();
            ctx.set_polarization(aedelsten::PolarizationOptions::default()).unwrap();
        }
        Environment::Aimps => ctx.set_embedding_aimp_operators().unwrap(),
    }
    std::fs::remove_dir_all(&dir).ok();
    if let Some((_, Some((u_large, u_small)))) = x2c {
        ctx.set_picture_change_transforms(u_large, u_small, None).unwrap();
    }
    let options = x2c.map(|(options, _)| options);
    let integrals = IntegralInput::set_integrals(&mut ctx, options, EriStorage::Direct, omega.is_some(), omega.unwrap_or(0.0), screening).unwrap();
    (ctx, integrals)
}

/// The SCF's parameters: the neutral singlet restricted, the cation doublet unrestricted; Hartree-Fock, or the
/// functional `functional` on a 30,110 grid.
fn parameters(unrestricted: bool, functional: Option<&str>) -> SCFParameters {
    let mut flags: Vec<&str> = if unrestricted { vec!["--charge", "1", "--multiplicity", "2", "--unrestricted"] } else { Vec::new() };
    if let Some(name) = functional {
        flags.extend(["--xc", name, "--grid", "30,110"]);
    }
    let argv: Vec<String> = flags.iter().chain(&["--max-orbital-gradient", "2e-11", "--verbosity", "0"]).map(|s| s.to_string()).collect();
    let params = SCFParameters::from_flags(&argv.iter().map(String::as_str).collect::<Vec<_>>()).expect("valid SCF options");
    params
}

/// The converged SCF.
fn scf(ctx: &aedelsten::AedelstenContext, integrals: &IntegralInput, unrestricted: bool, functional: Option<&str>) -> SCFResult {
    let params = parameters(unrestricted, functional);
    let result = call_scf(ctx, integrals, params, StartGuess::Fock(integrals.h1.clone()), None, &runtime::budget::Budget::default()).unwrap();
    assert!(result.converged);
    result
}

fn omega(functional: Option<&str>) -> Option<f64> {
    parameters(false, functional).range_separation_omega().unwrap()
}

fn energy(positions: &[[f64; 3]; 3], environment: Environment, unrestricted: bool, functional: Option<&str>) -> f64 {
    let (ctx, integrals) = system(positions, environment, omega(functional));
    scf(&ctx, &integrals, unrestricted, functional).energy
}

/// The analytic gradient at `POSITIONS` with `frozen`, and the central differences of every coordinate.
/// The water's three atoms come first; any further gradient centre is an AIMP, which never moves.
fn analytic_and_differences(environment: Environment, unrestricted: bool, frozen: &str) -> (Matrix<f64>, Matrix<f64>) {
    analytic_and_differences_of(environment, unrestricted, None, frozen)
}

/// `analytic_and_differences` of Hartree-Fock or the functional `functional`.
fn analytic_and_differences_of(environment: Environment, unrestricted: bool, functional: Option<&str>, frozen: &str) -> (Matrix<f64>, Matrix<f64>) {
    let (mut ctx, integrals) = system(&POSITIONS, environment, omega(functional));
    let result = scf(&ctx, &integrals, unrestricted, functional);
    let real: Vec<bool> = (0..ctx.get_n_gradient_centres()).map(|centre| centre < 3).collect();
    let frozen = FrozenSpec::parse(frozen).unwrap().resolve(&real).unwrap();
    let reference = ScfReference { alpha: &result.alpha, beta: result.beta.as_ref() };
    let params = parameters(unrestricted, functional);
    let kohn_sham = params.functional().map(|selection| KohnSham { selection, grid: params.grid() });
    let mut all = scf_gradient(&mut ctx, &reference, &frozen, None, kohn_sham.as_ref(), None).unwrap().total;
    frozen.zero_frozen(&mut all).unwrap();
    assert!(all.get_data()[9..].iter().all(|&g| g == 0.0), "an AIMP centre has a gradient");
    let mut gradient = Matrix::<f64>::new(3, 3);
    gradient.get_data_mut().copy_from_slice(&all.get_data()[..9]);

    let mut differences = Matrix::<f64>::new(3, 3);
    for atom in 0..3 {
        for axis in 0..3 {
            if frozen.is_frozen(atom, axis) {
                continue;
            }
            let displaced = |sign: f64| {
                let mut positions = POSITIONS;
                positions[atom][axis] += sign * STEP;
                energy(&positions, environment, unrestricted, functional)
            };
            differences[(axis, atom)] = (displaced(1.0) - displaced(-1.0)) / (2.0 * STEP);
        }
    }
    (gradient, differences)
}

fn assert_close(case: &str, (analytic, differences): (Matrix<f64>, Matrix<f64>)) {
    let largest = analytic.get_data().iter().zip(differences.get_data()).map(|(a, d)| (a - d).abs()).fold(0.0, f64::max);
    assert!(largest < TOLERANCE, "{case}: analytic {:?} against differences {:?}: largest difference {largest:e}", analytic.get_data(), differences.get_data());
}

#[test]
fn restricted_gradient_matches_finite_differences() {
    assert_close("RHF", analytic_and_differences(Environment::None, false, ""));
}

#[test]
fn unrestricted_gradient_matches_finite_differences() {
    assert_close("UHF", analytic_and_differences(Environment::None, true, ""));
}

#[test]
fn gradient_among_point_charges_matches_finite_differences() {
    assert_close("RHF, charges", analytic_and_differences(Environment::Charges, false, ""));
}

#[test]
fn gradient_among_charged_polarizable_sites_matches_finite_differences() {
    assert_close("RHF, embedded", analytic_and_differences(Environment::PolarizableSites, false, ""));
    assert_close("UHF, embedded", analytic_and_differences(Environment::PolarizableSites, true, ""));
}

/// Runs `f` with the current directory a scratch one holding `EMB_AIMP`, where the library looks first. The other
/// tests' basis sets come from the bundled library, which the change does not affect.
/// One test at a time: the current directory is the process's, and the scratch one is removed at the end.
fn with_aimp_library(f: impl FnOnce()) {
    static LIBRARY: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _held = LIBRARY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let original = std::env::current_dir().unwrap();
    let dir = std::env::temp_dir().join(format!("facett_gradients_{}_library", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("EMB-AIMP"), EMB_AIMP).unwrap();
    std::env::set_current_dir(&dir).unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::env::set_current_dir(original).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

#[test]
fn gradient_next_to_embedding_aimps_matches_finite_differences() {
    with_aimp_library(|| {
        assert_close("RHF, AIMPs", analytic_and_differences(Environment::Aimps, false, ""));
        assert_close("UHF, AIMPs", analytic_and_differences(Environment::Aimps, true, ""));
    });
}

#[test]
fn frozen_centres_and_components_are_zero_and_the_rest_unchanged() {
    let (analytic, differences) = analytic_and_differences(Environment::PolarizableSites, false, "1, 2y");
    for (k, &g) in analytic.get_data().iter().enumerate() {
        if (3..6).contains(&k) || k == 7 {
            assert_eq!(g, 0.0, "frozen entry {k} is {g}");
        }
    }
    assert_close("RHF, embedded, frozen", (analytic, differences));
}

#[test]
fn restricted_kohn_sham_gradients_match_finite_differences() {
    for functional in ["lda", "pbe", "tpss", "b3lyp", "hyb_gga_xc_cam_b3lyp"] {
        assert_close(&format!("RKS {functional}"), analytic_and_differences_of(Environment::None, false, Some(functional), ""));
    }
}

#[test]
fn unrestricted_kohn_sham_gradients_match_finite_differences() {
    for functional in ["pbe", "tpss", "hyb_gga_xc_cam_b3lyp"] {
        assert_close(&format!("UKS {functional}"), analytic_and_differences_of(Environment::None, true, Some(functional), ""));
    }
}

#[test]
fn kohn_sham_gradient_among_charged_polarizable_sites_with_a_frozen_centre_matches_finite_differences() {
    let (analytic, differences) = analytic_and_differences_of(Environment::PolarizableSites, false, Some("b3lyp"), "1, 2y");
    for (k, &g) in analytic.get_data().iter().enumerate() {
        if (3..6).contains(&k) || k == 7 {
            assert_eq!(g, 0.0, "frozen entry {k} is {g}");
        }
    }
    assert_close("RKS B3LYP, embedded, frozen", (analytic, differences));
}

/// The X2C gradient (Gaussian nuclei, the decoupling held) against central differences of the SCF energy with the
/// reference geometry's decoupling transforms supplied at every displaced geometry: exact, the transforms' own
/// response being what the gradient leaves out.
/// `in_transformation`: the environment (the multipoles, or the embedding AIMPs' Coulomb part) in the transformation.
fn x2c_analytic_and_differences(environment: Environment, unrestricted: bool, functional: Option<&str>, in_transformation: bool) {
    let multipoles_in_transformation = in_transformation && environment != Environment::Aimps;
    let embedding_aimps_in_transformation = in_transformation && environment == Environment::Aimps;
    let options = integrals::X2COptions {
        include_multipoles: multipoles_in_transformation,
        include_embedding_aimps: embedding_aimps_in_transformation,
        ..integrals::X2COptions::default()
    };
    let (mut ctx, integrals) = system_with(&POSITIONS, environment, omega(functional), Some((options, None)));
    let result = scf(&ctx, &integrals, unrestricted, functional);
    let n = ctx.get_n_prim_unique();
    let mut held: Transforms = (vec![0.0; n * n], vec![0.0; n * n]);
    ctx.get_picture_change_transforms(&mut held.0, &mut held.1).unwrap();
    ctx.set_primitive_shell_pairs(Some(1e-14)).unwrap();
    // The water's three atoms; any further gradient centre is an embedding AIMP, which never moves.
    let real: Vec<bool> = (0..ctx.get_n_gradient_centres()).map(|centre| centre < 3).collect();
    let frozen = FrozenSpec::parse("").unwrap().resolve(&real).unwrap();
    let reference = ScfReference { alpha: &result.alpha, beta: result.beta.as_ref() };
    let params = parameters(unrestricted, functional);
    let kohn_sham = params.functional().map(|selection| KohnSham { selection, grid: params.grid() });
    let x2c = Some(crate::scf::X2cGradient { multipoles_in_transformation, embedding_aimps_in_transformation });
    let mut all = scf_gradient(&mut ctx, &reference, &frozen, None, kohn_sham.as_ref(), x2c).unwrap().total;
    frozen.zero_frozen(&mut all).unwrap();
    let mut analytic = Matrix::<f64>::new(3, 3);
    analytic.get_data_mut().copy_from_slice(&all.get_data()[..9]);

    let mut differences = Matrix::<f64>::new(3, 3);
    for atom in 0..3 {
        for axis in 0..3 {
            let displaced = |sign: f64| {
                let mut positions = POSITIONS;
                positions[atom][axis] += sign * STEP;
                let (ctx, integrals) = system_with(&positions, environment, omega(functional), Some((options, Some(&held))));
                scf(&ctx, &integrals, unrestricted, functional).energy
            };
            differences[(axis, atom)] = (displaced(1.0) - displaced(-1.0)) / (2.0 * STEP);
        }
    }
    let case = format!("X2C, {}, {functional:?}, the environment in the transformation {in_transformation}", if unrestricted { "UHF" } else { "RHF" });
    assert_close(&case, (analytic, differences));
}

#[test]
fn x2c_gradient_with_the_decoupling_held_matches_finite_differences() {
    x2c_analytic_and_differences(Environment::None, false, None, false);
    x2c_analytic_and_differences(Environment::None, true, None, false);
    x2c_analytic_and_differences(Environment::None, false, Some("pbe"), false);
}

#[test]
fn x2c_gradient_among_charges_matches_finite_differences_inside_and_outside_the_transformation() {
    x2c_analytic_and_differences(Environment::Charges, false, None, true);
    x2c_analytic_and_differences(Environment::Charges, false, None, false);
}

/// Next to MgO's embedding AIMPs, their Coulomb part (bare charge and screen) in the transformation and outside it;
/// their exchange outside always.
#[test]
fn x2c_gradient_next_to_embedding_aimps_matches_finite_differences_inside_and_outside_the_transformation() {
    with_aimp_library(|| {
        x2c_analytic_and_differences(Environment::Aimps, false, None, true);
        x2c_analytic_and_differences(Environment::Aimps, true, None, true);
        x2c_analytic_and_differences(Environment::Aimps, false, Some("pbe"), true);
        x2c_analytic_and_differences(Environment::Aimps, false, None, false);
    });
}

/// The gradient with the work split over the ranks of the world (the SCF's and the gradient's direct ERI walks, the
/// one-electron and environment terms, the grid's points) equals the one on one rank: RHF among charged polarizable
/// sites, UKS PBE among point charges, RKS B3LYP next to embedding AIMPs, X2C RHF with the decoupling held. One rank
/// under `cargo test`; every rank under `mpirun -n k <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
#[test]
fn the_gradient_over_the_ranks_equals_one_ranks_on_all_ranks() {
    let world = runtime::communicator::world_for_tests();
    let gradient = |comm: &Communicator, environment: Environment, unrestricted: bool, functional: Option<&str>, x2c: bool| {
        let options = x2c.then(|| (integrals::X2COptions::default(), None));
        let (mut ctx, integrals) = system_on(comm, &POSITIONS, environment, omega(functional), options);
        runtime::communicator::in_group(comm, || {
            let result = scf(&ctx, &integrals, unrestricted, functional);
            if x2c {
                ctx.set_primitive_shell_pairs(Some(1e-14)).unwrap();
            }
            let real: Vec<bool> = (0..ctx.get_n_gradient_centres()).map(|centre| centre < 3).collect();
            let frozen = FrozenSpec::parse("").unwrap().resolve(&real).unwrap();
            let reference = ScfReference { alpha: &result.alpha, beta: result.beta.as_ref() };
            let params = parameters(unrestricted, functional);
            let kohn_sham = params.functional().map(|selection| KohnSham { selection, grid: params.grid() });
            let x2c = x2c.then_some(crate::scf::X2cGradient { multipoles_in_transformation: false, embedding_aimps_in_transformation: false });
            scf_gradient(&mut ctx, &reference, &frozen, None, kohn_sham.as_ref(), x2c).unwrap().total
        })
    };
    let cases = [
        ("RHF, polarizable sites", Environment::PolarizableSites, false, None, false),
        ("UKS PBE, point charges", Environment::Charges, true, Some("pbe"), false),
        ("RKS B3LYP, embedding AIMPs", Environment::Aimps, false, Some("b3lyp"), false),
        ("X2C RHF", Environment::None, false, None, true),
    ];
    for (case, environment, unrestricted, functional, x2c) in cases {
        let run = || {
            let one = gradient(&Communicator::single(), environment, unrestricted, functional, x2c);
            let many = gradient(&world, environment, unrestricted, functional, x2c);
            let largest = one.get_data().iter().zip(many.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(largest < 1e-10, "{case}, {} rank(s): largest difference {largest:e} from one rank's", world.size());
        };
        if environment == Environment::Aimps { with_aimp_library(run) } else { run() }
    }
}
