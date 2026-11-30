// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The SCF E2 products against their definitions: the explicit A + B and A - B in the MO basis, and the energy's
// second derivative along a real rotation (by finite differences), restricted and unrestricted; direct against stored
// ERIs; no allocation in a product.

use super::*;
use aedelsten::arrays::array4d::Array4DView;
use integrals::{EriStorage, IntegralInput, Screening};
use scf::{call_scf, SCFParameters, SCFResult, StartGuess};

const WATER: &str = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                     Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";

const OMEGA: f64 = 0.33;

/// Water in STO-3G with its integrals (stored, or direct), and `range_separated` long- and short-range ERIs.
pub(crate) fn system(tag: &str, storage: EriStorage, range_separated: bool) -> (aedelsten::AedelstenContext, IntegralInput) {
    system_with_symmetry(tag, storage, range_separated, false)
}

/// As `system`, with the molecule's point group (C2v) when `symmetric`.
pub(crate) fn system_with_symmetry(tag: &str, storage: EriStorage, range_separated: bool, symmetric: bool) -> (aedelsten::AedelstenContext, IntegralInput) {
    let path = std::env::temp_dir().join(format!("facett_response_{}_{tag}.inp", std::process::id()));
    std::fs::write(&path, WATER).unwrap();
    let mut ctx = aedelsten::AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
    std::fs::remove_file(&path).ok();
    if symmetric {
        ctx.set_symmetry(aedelsten::PointGroupRequest::Highest, aedelsten::SymmetryOptions::default()).unwrap();
    }
    let screening = Screening::from_thresholds(1e-14, 1e-14);
    ctx.set_shell_pairs(screening.overlap).unwrap();
    ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
    ctx.set_eri_data(screening.schwarz).unwrap();
    let integrals = IntegralInput::set_integrals(&mut ctx, None, storage, range_separated, OMEGA, screening).unwrap();
    (ctx, integrals)
}

/// Three charged, isotropically polarizable sites around the water (bohr; charge, then polarizability).
const SITES: &str = "3 Bohr 0 1\n 6.0 0.0 0.0 0.3 4.0\n -6.0 0.0 0.0 -0.3 4.0\n 0.0 0.0 -6.0 0.2 3.0\n";

/// Water in STO-3G, stored ERIs, with `SITES` as external charges and polarizable sites (one response density per
/// call).
fn polarizable_system(tag: &str) -> (aedelsten::AedelstenContext, IntegralInput) {
    let base = std::env::temp_dir().join(format!("facett_response_{}_{tag}", std::process::id()));
    let (input, sites) = (base.with_extension("inp"), base.with_extension("xfield"));
    std::fs::write(&input, WATER).unwrap();
    std::fs::write(&sites, SITES).unwrap();
    let mut ctx = aedelsten::AedelstenContext::new(input.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
    let screening = Screening::from_thresholds(1e-14, 1e-14);
    ctx.set_shell_pairs(screening.overlap).unwrap();
    ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
    ctx.set_eri_data(screening.schwarz).unwrap();
    ctx.set_external_multipoles(sites.to_str().unwrap()).unwrap();
    ctx.set_polarizable_sites(sites.to_str().unwrap()).unwrap();
    ctx.set_polarization(aedelsten::PolarizationOptions { response_batch: 1, ..aedelsten::PolarizationOptions::default() }).unwrap();
    let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Stored, false, OMEGA, screening).unwrap();
    std::fs::remove_file(&input).ok();
    std::fs::remove_file(&sites).ok();
    (ctx, integrals)
}

/// The converged SCF: the neutral singlet restricted, the cation doublet unrestricted.
pub(crate) fn scf(ctx: &aedelsten::AedelstenContext, integrals: &IntegralInput, unrestricted: bool) -> SCFResult {
    let flags: &[&str] = if unrestricted { &["--charge", "1", "--multiplicity", "2", "--unrestricted"] } else { &[] };
    let argv: Vec<String> = flags.iter().chain(&["--max-orbital-gradient", "2e-11", "--verbosity", "0"]).map(|s| s.to_string()).collect();
    let params = SCFParameters::from_flags(&argv.iter().map(String::as_str).collect::<Vec<_>>()).expect("valid SCF options");
    let result = call_scf(ctx, integrals, params, StartGuess::Fock(integrals.h1.clone()), None, &runtime::budget::Budget::default()).unwrap();
    assert!(result.converged);
    result
}

/// Each orbital's sign fixed, its largest coefficient positive: the sign an eigensolver returns depends on the
/// LAPACK, so that a vector over the rotations means the same rotation under every one.
fn with_fixed_signs(mut result: SCFResult) -> SCFResult {
    let fix = |c: &mut Matrix<f64>| {
        for j in 0..c.cols() {
            let largest = (0..c.rows()).max_by(|&a, &b| c[(a, j)].abs().total_cmp(&c[(b, j)].abs())).unwrap();
            if c[(largest, j)] < 0.0 {
                (0..c.rows()).for_each(|i| c[(i, j)] = -c[(i, j)]);
            }
        }
    };
    fix(&mut result.alpha.orbitals);
    if let Some(beta) = result.beta.as_mut() {
        fix(&mut beta.orbitals);
    }
    result
}

fn occupied(occupations: &[f64]) -> usize {
    occupations.iter().filter(|&&o| o > 0.5).count()
}

pub(crate) fn spins(result: &SCFResult) -> Vec<SpinReference<'_>> {
    let mut spins = vec![SpinReference { orbitals: &result.alpha.orbitals, energies: &result.alpha.energies, n_occupied: occupied(&result.alpha.occupations) }];
    if let Some(beta) = &result.beta {
        spins.push(SpinReference { orbitals: &beta.orbitals, energies: &beta.energies, n_occupied: occupied(&beta.occupations) });
    }
    spins
}

/// A deterministic vector with no structure.
pub(crate) fn vector(len: usize, salt: f64) -> Vec<f64> {
    (0..len).map(|k| ((k as f64 + salt) * 1.37).sin() * 0.3).collect()
}

/// `(pq|rs)` with p, q in the orbitals `c1` and r, s in `c2`, from the dense AO tensor.
fn mo_integrals(eri: &Array4DView<'_, f64>, c1: &Matrix<f64>, c2: &Matrix<f64>) -> Vec<f64> {
    let (n, m1, m2) = (c1.rows(), c1.cols(), c2.cols());
    let mut out = vec![0.0; m1 * m1 * m2 * m2];
    for s in 0..m2 {
        for r in 0..m2 {
            for q in 0..m1 {
                for p in 0..m1 {
                    let mut v = 0.0;
                    for d in 0..n {
                        for c in 0..n {
                            let crs = c2[(c, r)] * c2[(d, s)];
                            for b in 0..n {
                                for a in 0..n {
                                    v += c1[(a, p)] * c1[(b, q)] * crs * eri[(a, b, c, d)];
                                }
                            }
                        }
                    }
                    out[p + m1 * (q + m1 * (r + m2 * s))] = v;
                }
            }
        }
    }
    out
}

/// The explicit `(A + B, A - B)` of the module's comment, `len x len` column-major.
fn explicit(eri: &Array4DView<'_, f64>, spins: &[SpinReference<'_>], c_x: f64) -> (Vec<f64>, Vec<f64>) {
    let restricted = spins.len() == 1;
    let sizes: Vec<(usize, usize)> = spins.iter().map(|s| (s.n_occupied, s.orbitals.cols() - s.n_occupied)).collect();
    let offsets: Vec<usize> = sizes.iter().scan(0, |at, &(o, v)| {
        let start = *at;
        *at += o * v;
        Some(start)
    }).collect();
    let len: usize = sizes.iter().map(|(o, v)| o * v).sum();
    let (mut plus, mut minus) = (vec![0.0; len * len], vec![0.0; len * len]);
    let coulomb = if restricted { 4.0 } else { 2.0 };
    for (s, spin_s) in spins.iter().enumerate() {
        for (t, spin_t) in spins.iter().enumerate() {
            let (m_s, m_t) = (spin_s.orbitals.cols(), spin_t.orbitals.cols());
            // (pq|rs): p, q of spin s; r, s of spin t.
            let g_st = mo_integrals(eri, spin_s.orbitals, spin_t.orbitals);
            let g = |p: usize, q: usize, r: usize, u: usize| g_st[p + m_s * (q + m_s * (r + m_t * u))];
            let ((o_s, v_s), (o_t, v_t)) = (sizes[s], sizes[t]);
            for j in 0..o_t {
                for b in 0..v_t {
                    let column = offsets[t] + b + v_t * j;
                    for i in 0..o_s {
                        for a in 0..v_s {
                            let row = offsets[s] + a + v_s * i;
                            let (pa, pb) = (o_s + a, o_t + b);
                            let mut p = coulomb * g(pa, i, pb, j);
                            let mut m = 0.0;
                            if s == t {
                                // (ab|ij) and (aj|ib), all four orbitals of one spin.
                                let (ab_ij, aj_ib) = (g(pa, pb, i, j), g(pa, j, i, pb));
                                p -= c_x * (ab_ij + aj_ib);
                                m -= c_x * (ab_ij - aj_ib);
                                if row == column {
                                    let delta = spin_s.energies[pa] - spin_s.energies[i];
                                    p += delta;
                                    m += delta;
                                }
                            }
                            plus[row + len * column] = p;
                            minus[row + len * column] = m;
                        }
                    }
                }
            }
        }
    }
    (plus, minus)
}

fn apply(matrix: &[f64], v: &[f64]) -> Vec<f64> {
    let len = v.len();
    (0..len).map(|row| (0..len).map(|column| matrix[row + len * column] * v[column]).sum()).collect()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn products_of(products: &mut ScfProducts<'_>, plus: &[f64], minus: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut sigma_plus, mut sigma_minus) = (vec![0.0; plus.len()], vec![0.0; plus.len()]);
    products.products(plus, minus, &mut sigma_plus, &mut sigma_minus);
    (sigma_plus, sigma_minus)
}

/// The products are `(A + B) b+` and `(A - B) b-` with the explicit matrices, restricted and unrestricted, for full
/// and for a fraction of exact exchange (on the Hartree-Fock orbitals: the algebra does not depend on them).
#[test]
fn the_products_are_the_explicit_a_plus_b_and_a_minus_b() {
    for unrestricted in [false, true] {
        let (ctx, integrals) = system(&format!("explicit_{unrestricted}"), EriStorage::Stored, false);
        let result = scf(&ctx, &integrals, unrestricted);
        let eri = integrals.dense_eris().unwrap();
        for c_x in [1.0, 0.25] {
            let spins = spins(&result);
            let (a_plus_b, a_minus_b) = explicit(&eri, &spins, c_x);
            let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange { coeff: c_x, coeff_short: c_x }, None, None).unwrap();
            let (plus, minus) = (vector(products.len(), 0.4), vector(products.len(), 2.9));
            let (sigma_plus, sigma_minus) = products_of(&mut products, &plus, &minus);
            let (expected_plus, expected_minus) = (apply(&a_plus_b, &plus), apply(&a_minus_b, &minus));
            let label = format!("unrestricted {unrestricted}, c_x {c_x}");
            assert!(largest_difference(&sigma_plus, &expected_plus) < 1e-10, "{label}: (A + B) b+ off by {:e}", largest_difference(&sigma_plus, &expected_plus));
            assert!(largest_difference(&sigma_minus, &expected_minus) < 1e-10, "{label}: (A - B) b- off by {:e}", largest_difference(&sigma_minus, &expected_minus));
            assert!(products.diagonal().iter().all(|&d| d > 0.0), "{label}: the orbital-energy differences are positive");
        }
    }
}

/// `J[D]` and `K[D]` from the dense tensor, `D` any n x n.
fn j_and_k(eri: &Array4DView<'_, f64>, d: &Matrix<f64>) -> (Matrix<f64>, Matrix<f64>) {
    let n = d.rows();
    let (mut j, mut k) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    for b in 0..n {
        for a in 0..n {
            let (mut jv, mut kv) = (0.0, 0.0);
            for s in 0..n {
                for r in 0..n {
                    jv += eri[(a, b, r, s)] * d[(r, s)];
                    kv += eri[(a, r, b, s)] * d[(r, s)];
                }
            }
            j[(a, b)] = jv;
            k[(a, b)] = kv;
        }
    }
    (j, k)
}

fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.get_data().iter().zip(b.get_data()).map(|(x, y)| x * y).sum()
}

/// The Hartree-Fock electronic energy (no nuclear repulsion) of the occupied orbitals of each spin, `weight` electrons
/// each (2 restricted, 1 unrestricted).
fn energy(eri: &Array4DView<'_, f64>, h: &Matrix<f64>, occupied: &[Matrix<f64>], weight: f64) -> f64 {
    let n = h.rows();
    let densities: Vec<Matrix<f64>> = occupied.iter().map(|c| {
        let mut d = c.matmul(&c.view_transposed());
        d.scale_in_place(weight);
        d
    }).collect();
    let mut total = Matrix::<f64>::new(n, n);
    for d in &densities {
        total.add_in_place(d);
    }
    let (j, _) = j_and_k(eri, &total);
    let mut e = trace_product(h, &total) + 0.5 * trace_product(&j, &total);
    for d in &densities {
        let (_, k) = j_and_k(eri, d);
        // Restricted: K of the doubly occupied density counts each spin's exchange once, -1/4 tr(P K[P]).
        e -= 0.5 / weight * trace_product(&k, d);
    }
    e
}

/// The occupied orbitals of `c` after the rotation `exp(t kappa)`, `kappa_ai = b_ai = -kappa_ia` (a Taylor series).
fn rotated_occupied(c: &Matrix<f64>, n_occ: usize, b: &[f64], t: f64) -> Matrix<f64> {
    let m = c.cols();
    let n_vir = m - n_occ;
    let mut kappa = Matrix::<f64>::new(m, m);
    for i in 0..n_occ {
        for a in 0..n_vir {
            kappa[(n_occ + a, i)] = t * b[a + n_vir * i];
            kappa[(i, n_occ + a)] = -t * b[a + n_vir * i];
        }
    }
    let mut u = Matrix::<f64>::new(m, m);
    let mut term = Matrix::<f64>::new(m, m);
    for p in 0..m {
        u[(p, p)] = 1.0;
        term[(p, p)] = 1.0;
    }
    for order in 1..20 {
        term = term.matmul(&kappa);
        term.scale_in_place(1.0 / order as f64);
        u.add_in_place(&term);
    }
    let rotated = c.matmul(&u);
    Matrix::<f64>::new_from_vec(c.rows(), n_occ, rotated.view_columns(0..n_occ).get_data().to_vec().into_boxed_slice())
}

/// At the SCF minimum the energy's second derivative along a real rotation b is `4 b.(A + B) b` restricted (each
/// spatial orbital twice occupied) and `2 b.(A + B) b` unrestricted, by central finite differences.
#[test]
fn the_plus_product_is_the_energy_hessian_along_a_real_rotation() {
    for unrestricted in [false, true] {
        let (ctx, integrals) = system(&format!("hessian_{unrestricted}"), EriStorage::Stored, false);
        let result = scf(&ctx, &integrals, unrestricted);
        let eri = integrals.dense_eris().unwrap();
        let spins = spins(&result);
        let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, None).unwrap();
        let b = vector(products.len(), 1.1);
        let (sigma, _) = products_of(&mut products, &b, &vec![0.0; b.len()]);
        let curvature = (if unrestricted { 2.0 } else { 4.0 }) * vector_math::dot(&b, &sigma);
        let weight = if unrestricted { 1.0 } else { 2.0 };
        // Each spin rotated by its own block of b.
        let at = |t: f64| {
            let mut offset = 0;
            let occupied: Vec<Matrix<f64>> = spins.iter().map(|s| {
                let len = s.n_occupied * (s.orbitals.cols() - s.n_occupied);
                let block = &b[offset..offset + len];
                offset += len;
                rotated_occupied(s.orbitals, s.n_occupied, block, t)
            }).collect();
            energy(&eri, &integrals.h1, &occupied, weight)
        };
        let step = 1e-3;
        let finite = (at(step) - 2.0 * at(0.0) + at(-step)) / (step * step);
        let relative = (finite - curvature).abs() / curvature.abs();
        assert!(relative < 1e-5, "unrestricted {unrestricted}: finite difference {finite:.10} against {curvature:.10} ({relative:e})");
    }
}

/// The converged Kohn-Sham SCF with `functional` (restricted, or the cation unrestricted), on the default grid.
fn kohn_sham(ctx: &aedelsten::AedelstenContext, integrals: &IntegralInput, functional: &str, unrestricted: bool) -> SCFResult {
    let charge: &[&str] = if unrestricted { &["--charge", "1", "--multiplicity", "2", "--unrestricted"] } else { &[] };
    let argv: Vec<String> = charge.iter().chain(&["--xc", functional, "--max-orbital-gradient", "2e-11", "--verbosity", "0"]).map(|s| s.to_string()).collect();
    let params = SCFParameters::from_flags(&argv.iter().map(String::as_str).collect::<Vec<_>>()).expect("valid SCF options");
    let result = call_scf(ctx, integrals, params, StartGuess::Fock(integrals.h1.clone()), None, &runtime::budget::Budget::default()).unwrap();
    assert!(result.converged);
    result
}

/// `C C^T` times `weight` of the occupied columns `c`.
fn occupied_density(c: &Matrix<f64>, weight: f64) -> Matrix<f64> {
    let mut d = c.matmul(&c.view_transposed());
    d.scale_in_place(weight);
    d
}

/// The Kohn-Sham + product is the energy's second derivative along a real rotation (as for Hartree-Fock), with the
/// exchange-correlation kernel: PBE and the hybrid B3LYP, restricted and unrestricted. The energy is the Hartree-Fock
/// expression with the exact exchange scaled by the functional's fraction plus E_xc from the SCF's own builder.
#[test]
fn the_kohn_sham_plus_product_is_the_energy_hessian() {
    use xc::{ExchangeMixing, RestrictedXc, UnrestrictedXc, XcKernel, XcSelection};
    for functional in ["pbe", "b3lyp"] {
        for unrestricted in [false, true] {
            let (ctx, integrals) = system(&format!("ks_hessian_{functional}_{unrestricted}"), EriStorage::Stored, false);
            let result = kohn_sham(&ctx, &integrals, functional, unrestricted);
            let eri = integrals.dense_eris().unwrap();
            let spins = spins(&result);
            let selection = XcSelection::parse(functional).unwrap();
            let weight = if unrestricted { 1.0 } else { 2.0 };
            let ground: Vec<Matrix<f64>> = spins
                .iter()
                .map(|s| occupied_density(&Matrix::new_from_vec(s.orbitals.rows(), s.n_occupied, s.orbitals.view_columns(0..s.n_occupied).get_data().to_vec().into_boxed_slice()), weight))
                .collect();
            let ground_refs: Vec<&Matrix<f64>> = ground.iter().collect();
            let kernel = XcKernel::new(&ctx, &selection, xc::GridSpec::default(), usize::MAX, &ground_refs).unwrap();
            let mut restricted_xc = (!unrestricted).then(|| RestrictedXc::new(&ctx, &selection, xc::GridSpec::default(), usize::MAX).unwrap());
            let mut unrestricted_xc = unrestricted.then(|| UnrestrictedXc::new(&ctx, &selection, xc::GridSpec::default(), usize::MAX).unwrap());
            let c_x = match restricted_xc.as_ref().map(|x| x.exchange_mixing()).or(unrestricted_xc.as_ref().map(|x| x.exchange_mixing())).unwrap() {
                ExchangeMixing::Global(f) => f,
                other => panic!("{other:?}"),
            };
            let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange { coeff: c_x, coeff_short: c_x }, Some(kernel), None).unwrap();
            let b = vector(products.len(), 1.1);
            let (sigma, _) = products_of(&mut products, &b, &vec![0.0; b.len()]);
            let curvature = (if unrestricted { 2.0 } else { 4.0 }) * vector_math::dot(&b, &sigma);
            let n = integrals.h1.rows();
            let mut at = |t: f64| {
                let mut offset = 0;
                let occupied: Vec<Matrix<f64>> = spins
                    .iter()
                    .map(|s| {
                        let len = s.n_occupied * (s.orbitals.cols() - s.n_occupied);
                        let block = &b[offset..offset + len];
                        offset += len;
                        rotated_occupied(s.orbitals, s.n_occupied, block, t)
                    })
                    .collect();
                let densities: Vec<Matrix<f64>> = occupied.iter().map(|c| occupied_density(c, weight)).collect();
                let mut total = Matrix::<f64>::new(n, n);
                densities.iter().for_each(|d| total.add_in_place(d));
                let (j, _) = j_and_k(&eri, &total);
                let mut e = trace_product(&integrals.h1, &total) + 0.5 * trace_product(&j, &total);
                for d in &densities {
                    let (_, k) = j_and_k(&eri, d);
                    e -= c_x * 0.5 / weight * trace_product(&k, d);
                }
                let mut scratch = Matrix::<f64>::new(n, n);
                e + match (restricted_xc.as_mut(), unrestricted_xc.as_mut()) {
                    (Some(xc), _) => xc.accumulate(&densities[0], &mut scratch),
                    (_, Some(xc)) => {
                        let mut scratch_b = Matrix::<f64>::new(n, n);
                        xc.accumulate(&densities[0], &densities[1], &mut scratch, &mut scratch_b)
                    }
                    _ => unreachable!(),
                }
            };
            let step = 1e-3;
            let (plus, zero, minus) = (at(step), at(0.0), at(-step));
            let finite = (plus - 2.0 * zero + minus) / (step * step);
            let relative = (finite - curvature).abs() / curvature.abs();
            assert!(relative < 1e-5, "{functional}, unrestricted {unrestricted}: finite difference {finite:.10} against {curvature:.10} ({relative:e})");
        }
    }
}

/// The products from direct ERIs equal those from the stored tensor, restricted and unrestricted, with plain and with
/// range-separated exchange.
#[test]
fn direct_and_stored_products_agree() {
    for unrestricted in [false, true] {
        for range_separated in [false, true] {
            let exchange = if range_separated { Exchange { coeff: 0.65, coeff_short: 0.19 } } else { Exchange { coeff: 0.4, coeff_short: 0.4 } };
            let tag = format!("agree_{unrestricted}_{range_separated}");
            let (ctx_s, stored) = system(&format!("{tag}_s"), EriStorage::Stored, range_separated);
            let result = scf(&ctx_s, &stored, unrestricted);
            let (ctx_d, direct) = system(&format!("{tag}_d"), EriStorage::Direct, range_separated);
            let omega = range_separated.then_some(OMEGA);
            let spins = spins(&result);
            let mut from_stored = ScfProducts::new(&spins, stored.eri_backend(&ctx_s, omega).unwrap(), exchange, None, None).unwrap();
            let mut from_direct = ScfProducts::new(&spins, direct.eri_backend(&ctx_d, omega).unwrap(), exchange, None, None).unwrap();
            let (plus, minus) = (vector(from_stored.len(), 0.7), vector(from_stored.len(), 5.3));
            let (s_plus, s_minus) = products_of(&mut from_stored, &plus, &minus);
            let (d_plus, d_minus) = products_of(&mut from_direct, &plus, &minus);
            let label = format!("unrestricted {unrestricted}, range separated {range_separated}");
            assert!(largest_difference(&s_plus, &d_plus) < 1e-10, "{label}: + off by {:e}", largest_difference(&s_plus, &d_plus));
            assert!(largest_difference(&s_minus, &d_minus) < 1e-10, "{label}: - off by {:e}", largest_difference(&s_minus, &d_minus));
        }
    }
}

/// A product allocates nothing.
#[test]
fn the_products_allocate_nothing() {
    let (ctx, integrals) = system("allocations", EriStorage::Stored, false);
    let result = scf(&ctx, &integrals, true);
    let spins = spins(&result);
    let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, None).unwrap();
    let (plus, minus) = (vector(products.len(), 0.2), vector(products.len(), 0.9));
    let (mut sigma_plus, mut sigma_minus) = (vec![0.0; plus.len()], vec![0.0; plus.len()]);
    products.products(&plus, &minus, &mut sigma_plus, &mut sigma_minus);
    let before = instrumentation::memory::thread_allocations();
    products.products(&plus, &minus, &mut sigma_plus, &mut sigma_minus);
    assert_eq!(instrumentation::memory::thread_allocations(), before);
}

/// TDHF (RPA) excitation energies of water and of its cation (unrestricted, spin-conserving) in STO-3G, with the paired
/// solver on these products, against PySCF 2.11 (`tdscf.TDHF`, the SCF to 1e-12, the roots to 1e-10) given this
/// library's STO-3G exponents and coefficients (PySCF's own STO-3G differs in the last digits: 2.4e-8 Eh in the SCF):
/// its SCF energies and its six lowest roots.
#[test]
fn rpa_excitation_energies_match_pyscf() {
    let cases: [(bool, f64, [f64; 6]); 2] = [
        (false, -74.96302777726264, [0.483082110169, 0.555983941883, 0.612252931025, 0.702179608624, 0.806999761377, 1.046526324388]),
        (true, -74.6559058029993, [0.086378088523, 0.298546037914, 0.587825776193, 0.634391084995, 0.678504886054, 0.698805978293]),
    ];
    for (unrestricted, energy, roots) in cases {
        let (ctx, integrals) = system(&format!("pyscf_{unrestricted}"), EriStorage::Stored, false);
        let result = scf(&ctx, &integrals, unrestricted);
        assert!((result.energy - energy).abs() < 1e-9, "unrestricted {unrestricted}: SCF {:.12} against {energy:.12}", result.energy);
        let spins = spins(&result);
        let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, None).unwrap();
        let settings = crate::Settings { convergence: 1e-8, max_iterations: 100, capacity: 40 };
        let mut solver = crate::Excitations::new(crate::Shape::replicated(products.len()), roots.len(), settings).unwrap();
        let outcome = solver.solve(&mut products, |_| {}).unwrap();
        assert!(outcome.converged, "unrestricted {unrestricted}: {outcome:?}");
        for (r, &expected) in roots.iter().enumerate() {
            assert!((solver.omega(r) - expected).abs() < 1e-8, "unrestricted {unrestricted}, root {r}: {:.12} against {expected:.12}", solver.omega(r));
        }
    }
}

/// The six lowest roots of water and its cation (`rpa_excitation_energies_match_pyscf`), solved whole.
fn rpa_roots(unrestricted: bool, roots: usize) -> (aedelsten::AedelstenContext, IntegralInput, SCFResult) {
    let (ctx, integrals) = system(&format!("properties_{unrestricted}_{roots}"), EriStorage::Stored, false);
    let result = scf(&ctx, &integrals, unrestricted);
    (ctx, integrals, result)
}

/// Oscillator strengths from the transition densities and the shared electric dipole, against PySCF 2.11's `TDHF`
/// (`oscillator_strength()`, length gauge; the library's STO-3G as in `rpa_excitation_energies_match_pyscf`); and the
/// transition density's moments equal `c V . X+`.
#[test]
fn oscillator_strengths_match_pyscf() {
    let cases: [(bool, [f64; 6]); 2] = [
        (false, [0.0032599037, 0.0, 0.0664665209, 0.0556057647, 1.0519124232, 0.5546593876]),
        (true, [0.0020138832, 0.0, 0.0009650805, 0.006152187, 0.0055952842, 0.0410281204]),
    ];
    for (unrestricted, expected) in cases {
        let (ctx, integrals, result) = rpa_roots(unrestricted, 6);
        let spins = spins(&result);
        let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, None).unwrap();
        let mut solver = crate::Excitations::new(crate::Shape::replicated(products.len()), 6, crate::Settings { convergence: 1e-9, max_iterations: 100, capacity: 40 }).unwrap();
        assert!(solver.solve(&mut products, |_| {}).unwrap().converged);
        let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
        let n = integrals.overlap.rows();
        let mut density = Matrix::<f64>::new(n, n);
        let mut gradient = vec![0.0; products.len()];
        for (r, &f_expected) in expected.iter().enumerate() {
            let (x_plus, x_minus) = solver.vectors(r);
            products.transition_density(x_plus, x_minus, &mut density);
            let mut moments = [0.0; 3];
            dipole.moments_ao(&density, &mut moments);
            for (k, plane) in dipole.planes.iter().enumerate() {
                products.gradient(plane, &mut gradient);
                let direct = products.moment_factor() * vector_math::dot(&gradient, x_plus);
                assert!((moments[k] - direct).abs() < 1e-12, "unrestricted {unrestricted}, root {r}, {k}: {} against {direct}", moments[k]);
            }
            let f = properties::oscillator_strength(solver.omega(r), &moments);
            assert!((f - f_expected).abs() < 1e-8, "unrestricted {unrestricted}, root {r}: f {f:.10} against {f_expected:.10}");
        }
    }
}

/// The static polarizability `alpha_xy = 2 c^2 V_x . U+_y` (c the moment factor) from the linear equations, against
/// PySCF's energies in finite fields (central differences, field 1e-3: about 1e-6 of error), and alpha(omega) against
/// the sum over all states `2 sum_n <0|x|n><n|y|0> omega_n / (omega_n^2 - omega^2)` of the problem solved whole.
#[test]
fn the_polarizability_matches_finite_fields_and_the_sum_over_states() {
    let cases: [(bool, [f64; 3]); 2] = [(false, [0.04190679, 5.20994973, 2.12750157]), (true, [1.63271514, 4.02966516, 1.67055654])];
    for (unrestricted, diagonal) in cases {
        let (ctx, integrals, result) = rpa_roots(unrestricted, 0);
        let spins = spins(&result);
        let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, None).unwrap();
        let len = products.len();
        let c2 = products.moment_factor().powi(2);
        let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
        let gradients: Vec<Vec<f64>> = dipole.planes.iter().map(|plane| {
            let mut v = vec![0.0; len];
            products.gradient(plane, &mut v);
            v
        }).collect();
        let zero = vec![0.0; len];
        let rhs: Vec<(&[f64], &[f64])> = gradients.iter().map(|v| (&v[..], &zero[..])).collect();
        let frequencies = [0.0, 0.05];
        let settings = crate::Settings { convergence: 1e-10, max_iterations: 100, capacity: 40 };
        let mut linear = crate::LinearEquations::new(crate::Shape::replicated(len), 3, frequencies.len(), settings).unwrap();
        assert!(linear.solve(&mut products, &rhs, &frequencies, |_| {}).unwrap().converged);
        let alpha = |x: usize, y: usize, f: usize| 2.0 * c2 * vector_math::dot(&gradients[x], linear.solution(y, f).0);
        for x in 0..3 {
            let relative = (alpha(x, x, 0) - diagonal[x]).abs() / diagonal[x];
            assert!(relative < 1e-5, "unrestricted {unrestricted}: alpha_{x}{x}(0) {:.8} against {:.8}", alpha(x, x, 0), diagonal[x]);
        }
        // Every root, for the sum over states.
        let mut all = crate::Excitations::new(crate::Shape::replicated(len), len, settings).unwrap();
        assert!(all.solve(&mut products, |_| {}).unwrap().converged);
        let omega = frequencies[1];
        for x in 0..3 {
            for y in 0..3 {
                let sum: f64 = (0..len).map(|n| {
                    let (x_plus, _) = all.vectors(n);
                    let (mx, my) = (vector_math::dot(&gradients[x], x_plus), vector_math::dot(&gradients[y], x_plus));
                    2.0 * c2 * mx * my * all.omega(n) / (all.omega(n).powi(2) - omega * omega)
                }).sum();
                assert!((alpha(x, y, 1) - sum).abs() < 1e-8, "unrestricted {unrestricted}: alpha_{x}{y}({omega}) {} against {sum}", alpha(x, y, 1));
            }
        }
    }
}

/// With polarizable sites the + product is the energy's second derivative along a real rotation, the energy now with
/// the induction's `E_ind` of the rotated density (its dipoles solved again at each point), restricted and
/// unrestricted; and without the induced dipoles' response it is not (the rotation along the same vector under every
/// LAPACK: the orbitals' signs fixed).
#[test]
fn the_polarizable_plus_product_is_the_energy_hessian() {
    for unrestricted in [false, true] {
        let (ctx, integrals) = polarizable_system(&format!("pe_hessian_{unrestricted}"));
        let result = with_fixed_signs(scf(&ctx, &integrals, unrestricted));
        let eri = integrals.dense_eris().unwrap();
        let spins = spins(&result);
        let b = vector(spins.iter().map(|s| s.n_occupied * (s.orbitals.cols() - s.n_occupied)).sum(), 1.1);
        let factor = if unrestricted { 2.0 } else { 4.0 };
        let curvature_of = |induction: Option<&aedelsten::AedelstenContext>| {
            let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, induction).unwrap();
            let (sigma, _) = products_of(&mut products, &b, &vec![0.0; b.len()]);
            factor * vector_math::dot(&b, &sigma)
        };
        let (curvature, without) = (curvature_of(Some(&ctx)), curvature_of(None));
        let weight = if unrestricted { 1.0 } else { 2.0 };
        let n = integrals.h1.rows();
        let mut v_ind = vec![0.0; n * n];
        let mut at = |t: f64| {
            let mut offset = 0;
            let occupied: Vec<Matrix<f64>> = spins
                .iter()
                .map(|s| {
                    let len = s.n_occupied * (s.orbitals.cols() - s.n_occupied);
                    let block = &b[offset..offset + len];
                    offset += len;
                    rotated_occupied(s.orbitals, s.n_occupied, block, t)
                })
                .collect();
            let mut total = Matrix::<f64>::new(n, n);
            occupied.iter().for_each(|c| total.add_in_place(&occupied_density(c, weight)));
            energy(&eri, &integrals.h1, &occupied, weight) + ctx.compute_induction(total.get_data(), &mut v_ind).unwrap().energy
        };
        let step = 1e-3;
        let finite = (at(step) - 2.0 * at(0.0) + at(-step)) / (step * step);
        let relative = (finite - curvature).abs() / curvature.abs();
        assert!(relative < 1e-5, "unrestricted {unrestricted}: finite difference {finite:.10} against {curvature:.10} ({relative:e})");
        assert!((finite - without).abs() > 100.0 * (finite - curvature).abs(), "unrestricted {unrestricted}: the induction's term is not seen ({without} without it)");
    }
}

/// With polarizable sites, the static polarizability `alpha_xy = 2 c^2 V_x . U+_y` against the polarizable SCF's
/// energies in finite fields on the electrons (`h1 + f x`; the sites see the field only through the electrons, as in
/// the response), by the five-point second derivative; restricted and unrestricted.
#[test]
fn the_polarizable_polarizability_matches_finite_fields() {
    for unrestricted in [false, true] {
        let (ctx, mut integrals) = polarizable_system(&format!("pe_alpha_{unrestricted}"));
        let result = scf(&ctx, &integrals, unrestricted);
        let spins = spins(&result);
        let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, Some(&ctx)).unwrap();
        let len = products.len();
        let c2 = products.moment_factor().powi(2);
        let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
        let gradients: Vec<Vec<f64>> = dipole
            .planes
            .iter()
            .map(|plane| {
                let mut v = vec![0.0; len];
                products.gradient(plane, &mut v);
                v
            })
            .collect();
        let zero = vec![0.0; len];
        let rhs: Vec<(&[f64], &[f64])> = gradients.iter().map(|v| (&v[..], &zero[..])).collect();
        let settings = crate::Settings { convergence: 1e-10, max_iterations: 100, capacity: 40 };
        let mut linear = crate::LinearEquations::new(crate::Shape::replicated(len), 3, 1, settings).unwrap();
        assert!(linear.solve(&mut products, &rhs, &[0.0], |_| {}).unwrap().converged);
        drop(products);
        let h1 = integrals.h1.clone();
        let field = 2e-3;
        for (x, plane) in dipole.planes.iter().enumerate() {
            let alpha = 2.0 * c2 * vector_math::dot(&gradients[x], linear.solution(x, 0).0);
            let mut energy_at = |f: f64| {
                integrals.h1.get_data_mut().copy_from_slice(h1.get_data());
                integrals.h1.add_scaled_in_place(plane, f);
                scf(&ctx, &integrals, unrestricted).energy
            };
            let e: Vec<f64> = [-2.0, -1.0, 0.0, 1.0, 2.0].iter().map(|k| energy_at(k * field)).collect();
            let finite = -(-e[0] + 16.0 * e[1] - 30.0 * e[2] + 16.0 * e[3] - e[4]) / (12.0 * field * field);
            let relative = (alpha - finite).abs() / finite.abs();
            assert!(relative < 1e-5, "unrestricted {unrestricted}: alpha_{x}{x}(0) {alpha:.8} against {finite:.8} ({relative:e})");
        }
    }
}

/// The static response's first-order densities (`ResponseParameters::first_order_densities`, through `run_scf`): their
/// moments are the polarizability, `Tr(D1_j P_i) = alpha_ij`; they are symmetric and move no charge, `Tr(D1_j S) = 0`;
/// and they are the SCF densities' derivatives in a field on the electrons, `h1 - f P_j` (central differences, field
/// 5e-4, its error falling as the field squared); restricted and unrestricted.
#[test]
fn the_first_order_densities_are_the_densities_field_derivatives() {
    for unrestricted in [false, true] {
        let (ctx, mut integrals) = system(&format!("first_order_{unrestricted}"), EriStorage::Stored, false);
        let result = scf(&ctx, &integrals, unrestricted);
        let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
        let params = crate::stage::ResponseParameters { roots: 0, frequencies: vec![0.0], convergence: Some(1e-10), first_order_densities: true, ..Default::default() };
        let output = crate::stage::run_scf(&params, &spins(&result), integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, None, &dipole, None, &runtime::budget::Budget::default()).unwrap();
        let (_, alpha) = output.polarizabilities[0];
        assert_eq!(output.first_order_densities.len(), 3);
        let overlap = integrals.overlap.clone();
        for (j, d1) in output.first_order_densities.iter().enumerate() {
            for (i, plane) in dipole.planes.iter().enumerate() {
                let moment = plane.frobenius_inner(d1);
                assert!((moment - alpha[i][j]).abs() < 1e-10 * alpha[j][j].abs().max(1.0), "unrestricted {unrestricted}: Tr(D1_{j} P_{i}) {moment} against alpha {}", alpha[i][j]);
            }
            assert!(overlap.frobenius_inner(d1).abs() < 1e-10, "unrestricted {unrestricted}: D1_{j} moves charge");
            let asymmetry = d1.get_data().iter().zip(d1.transpose().get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(asymmetry < 1e-12, "unrestricted {unrestricted}: D1_{j} not symmetric ({asymmetry:e})");
        }
        let h1 = integrals.h1.clone();
        let field = 5e-4;
        for (j, plane) in dipole.planes.iter().enumerate() {
            let mut density_at = |f: f64| {
                integrals.h1.get_data_mut().copy_from_slice(h1.get_data());
                integrals.h1.add_scaled_in_place(plane, -f);
                properties::AoDensity::from_scf(&scf(&ctx, &integrals, unrestricted)).total
            };
            let (plus, minus) = (density_at(field), density_at(-field));
            let largest = output.first_order_densities[j].get_data().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let error = plus.get_data().iter().zip(minus.get_data()).zip(output.first_order_densities[j].get_data()).map(|((p, m), d)| ((p - m) / (2.0 * field) - d).abs()).fold(0.0, f64::max);
            assert!(error < 1e-5 * largest, "unrestricted {unrestricted}: D1_{j} against finite fields, largest difference {error:e} of {largest:e}");
        }
        integrals.h1.get_data_mut().copy_from_slice(h1.get_data());
    }
}

/// A molecule from `input` (bohr) with stored integrals, for the LoProp tests (ANO-type bases).
fn system_of(tag: &str, input: &str) -> (aedelsten::AedelstenContext, IntegralInput) {
    let path = std::env::temp_dir().join(format!("facett_response_{}_{tag}.inp", std::process::id()));
    std::fs::write(&path, input).unwrap();
    let mut ctx = aedelsten::AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
    std::fs::remove_file(&path).ok();
    let screening = Screening::from_thresholds(1e-14, 1e-14);
    ctx.set_shell_pairs(screening.overlap).unwrap();
    ctx.set_scratch((8, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
    ctx.set_eri_data(screening.schwarz).unwrap();
    let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Stored, false, OMEGA, screening).unwrap();
    (ctx, integrals)
}

/// Water in ANO-RCC (O 3s2p1d, H 2s1p), shifted by `shift` (bohr).
fn ano_water(shift: [f64; 3]) -> String {
    let at = |p: [f64; 3]| format!("{} {} {}", p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]);
    format!(
        "Basis set\n    O.ANO-RCC...3s2p1d\n    O1 {}\nEnd of Basis\nBasis set\n    H.ANO-RCC...2s1p\n    H1 {}\n    H2 {}\nEnd of Basis\n",
        at([0.0, 0.0, 0.2217]),
        at([0.0, 1.4309, -0.8867]),
        at([0.0, -1.4309, -0.8867])
    )
}

/// The static polarizability and its first-order densities of the restricted SCF of `input`.
fn static_response(tag: &str, input: &str) -> (aedelsten::AedelstenContext, IntegralInput, [[f64; 3]; 3], Vec<Matrix<f64>>) {
    let (ctx, integrals) = system_of(tag, input);
    let result = scf(&ctx, &integrals, false);
    let dipole = properties::OneElectronOperator::electric_dipole(&ctx).unwrap();
    let params = crate::stage::ResponseParameters { roots: 0, frequencies: vec![0.0], convergence: Some(1e-10), first_order_densities: true, ..Default::default() };
    let output = crate::stage::run_scf(&params, &spins(&result), integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, None, &dipole, None, &runtime::budget::Budget::default()).unwrap();
    let alpha = output.polarizabilities[0].1;
    (ctx, integrals, alpha, output.first_order_densities)
}

fn tensor_difference(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    (0..3).flat_map(|i| (0..3).map(move |j| (a[i][j] - b[i][j]).abs())).fold(0.0, f64::max)
}

/// The LoProp partition of water's static polarizability (`properties::loprop_polarizability`): the atoms add up to
/// the response's tensor; the two H, mirror images in y, share their diagonal; a translated molecule gives every atom
/// the same tensor; and other charge-flow weights move only the flow parts, never the local ones or the sum.
#[test]
fn the_loprop_polarizabilities_add_up_and_do_not_depend_on_the_origin() {
    use properties::loprop_polarizability::{loprop_polarizabilities, partition_atoms, ChargeFlowModel};
    let partition = |shift: [f64; 3], radii: [f64; 3], exponent: f64| {
        let (ctx, integrals, alpha, densities) = static_response("loprop_water", &ano_water(shift));
        assert_eq!(partition_atoms(&ctx).unwrap().iter().map(|a| a.label.as_str()).collect::<Vec<_>>(), ["O1", "H1", "H2"]);
        let model = ChargeFlowModel { radii: &radii, kind: properties::radii::RadiiKind::BraggSlater, exponent };
        (alpha, loprop_polarizabilities(&ctx, &integrals.overlap, &densities, None, &model).unwrap())
    };
    let bragg_slater = [0.60 * constants::ANGSTROM2AU, 0.25 * constants::ANGSTROM2AU, 0.25 * constants::ANGSTROM2AU];
    let (alpha, here) = partition([0.0; 3], bragg_slater, 7.1421297);
    assert!(tensor_difference(&alpha, &here.total) < 1e-8 * alpha[1][1], "the densities' tensor {:?} against the response's {alpha:?}", here.total);
    let (h1, h2) = (here.atoms[1].total(), here.atoms[2].total());
    for x in 0..3 {
        assert!((h1[x][x] - h2[x][x]).abs() < 1e-8, "H1 and H2 differ in alpha_{x}{x}: {} and {}", h1[x][x], h2[x][x]);
    }
    let (_, moved) = partition([1.3, -0.7, 2.1], bragg_slater, 7.1421297);
    for (a, b) in here.atoms.iter().zip(&moved.atoms) {
        let difference = tensor_difference(&a.total(), &b.total());
        assert!(difference < 1e-7, "{}: {difference:e} apart after a translation", a.atom.label);
    }
    let (_, other) = partition([0.0; 3], [1.0, 2.0, 2.0], 2.0);
    let mut flows_moved = 0.0_f64;
    for (a, b) in here.atoms.iter().zip(&other.atoms) {
        assert!(tensor_difference(&a.local, &b.local) < 1e-10, "{}: the weights moved the local part", a.atom.label);
        flows_moved = flows_moved.max(tensor_difference(&a.flow, &b.flow));
    }
    assert!(flows_moved > 1e-3, "other weights did not move the flows ({flows_moved:e})");
    assert!(tensor_difference(&here.total, &other.total) < 1e-12);
    let cited = |doi: &str| instrumentation::citations().iter().any(|r| r.reference.doi() == Some(doi));
    assert!(cited("10.1063/1.1778131") && cited("10.1063/1.1725697") && cited("10.1063/1.454033"), "LoProp and the Bragg-Slater radii not cited");
}

/// Between two atoms the flow is fixed by the charge change alone: LiH's partition is the same for any weights, and
/// each atom takes half of the flow's dipole.
#[test]
fn a_diatomic_loprop_partition_does_not_depend_on_the_weights() {
    use properties::loprop_polarizability::{loprop_polarizabilities, ChargeFlowModel};
    let input = "Basis set\n    Li.ANO-RCC...3s2p\n    Li1 0.0 0.0 0.0\nEnd of Basis\nBasis set\n    H.ANO-RCC...2s1p\n    H1 0.0 0.0 3.015\nEnd of Basis\n";
    let (ctx, integrals, _, densities) = static_response("loprop_lih", input);
    let with = |radii: [f64; 2], exponent: f64| loprop_polarizabilities(&ctx, &integrals.overlap, &densities, None, &ChargeFlowModel { radii: &radii, kind: properties::radii::RadiiKind::BraggSlater, exponent }).unwrap();
    let (a, b) = (with([2.8, 0.5], 7.1421297), with([1.0, 3.0], 0.5));
    for (x, y) in a.atoms.iter().zip(&b.atoms) {
        assert!(tensor_difference(&x.total(), &y.total()) < 1e-12, "{}: the weights moved a diatomic's partition", x.atom.label);
    }
    let shannon = loprop_polarizabilities(&ctx, &integrals.overlap, &densities, None, &ChargeFlowModel { radii: &[0.76, 0.5], kind: properties::radii::RadiiKind::Shannon, exponent: 7.1421297 }).unwrap();
    assert!(tensor_difference(&shannon.atoms[0].total(), &a.atoms[0].total()) < 1e-12);
    let cited = |doi: &str| instrumentation::citations().iter().any(|r| r.reference.doi() == Some(doi));
    assert!(cited("10.1107/S0567739476001551"), "Shannon's radii not cited");
    assert!(instrumentation::citations().iter().any(|r| matches!(r.reference, instrumentation::Reference::Entry(c) if c.is_unpublished() && c.title.contains("effective ionic radii"))), "the ionic-radii variant not cited as unpublished");
    let (li, h) = (&a.atoms[0], &a.atoms[1]);
    assert!((li.flow[2][2] - h.flow[2][2]).abs() < 1e-12 && li.flow[2][2] > 0.0, "the flow's dipole is not halved: {} and {}", li.flow[2][2], h.flow[2][2]);
}
