// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The conformance suite every CI engine has to pass (`conformance`), with the brute-force
// reference engine as the oracle, and the Davidson solver's own tests (on the reference engine,
// which needs no MPI). Engines are compared through quantities that do not depend on
// their basis, order or phases: spectra, densities, S² and energies.

use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut, Array4DView, Array4DViewMut};
use aedelsten::arrays::array6d::{Array6D, Array6DTrait, Array6DTraitMut};
use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut, MatrixViewMut};
use aedelsten::arrays::scratch::{Scratch, ByteUnit};

use super::davidson::{davidson, DavidsonSettings};
use super::reference::{ReferenceEngine, ReferenceHamiltonian};
use super::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors, GasSpace};

/// Deterministic pseudo-random numbers in [-0.5, 0.5).
pub struct Lcg(pub u64);
impl Lcg {
    /// The next number.
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

/// A core energy, a symmetric h and 8-fold symmetric (pq|rs), with a spread diagonal so that the
/// low roots are not degenerate.
pub fn random_hamiltonian(n: usize, seed: u64) -> (f64, Matrix<f64>, Array4D<f64>) {
    let mut rng = Lcg(seed);
    let mut h = Matrix::<f64>::new(n, n);
    for p in 0..n {
        for q in 0..=p {
            let v = 0.3 * rng.next() + if p == q { -2.0 + 0.4 * p as f64 } else { 0.0 };
            h[(p, q)] = v;
            h[(q, p)] = v;
        }
    }
    let pair = |p: usize, q: usize| if p >= q { p * (p + 1) / 2 + q } else { q * (q + 1) / 2 + p };
    let n_pairs = n * (n + 1) / 2;
    let mut unique = vec![0.0; n_pairs * n_pairs];
    for a in 0..n_pairs {
        for b in 0..=a {
            let v = 0.2 * rng.next() + if a == b { 0.6 } else { 0.0 };
            unique[a * n_pairs + b] = v;
            unique[b * n_pairs + a] = v;
        }
    }
    // Filled in the array's own (column-major) order: p fastest.
    let mut data = Vec::with_capacity(n.pow(4));
    for s in 0..n {
        for r in 0..n {
            for q in 0..n {
                for p in 0..n {
                    data.push(unique[pair(p, q) * n_pairs + pair(r, s)]);
                }
            }
        }
    }
    (-1.25, h, Array4D::new_from_vec(n, n, n, n, data.into_boxed_slice()))
}

/// A core energy, an h of no symmetry and (pq|rs) with only the pair symmetry (pq|rs) = (rs|pq): what a
/// one-index-transformed Hamiltonian has (the linear response's; anti-Hermitian for its h = -1 trial vectors).
pub fn general_hamiltonian(n: usize, seed: u64) -> (f64, Matrix<f64>, Array4D<f64>) {
    let mut rng = Lcg(seed);
    let mut h = Matrix::<f64>::new(n, n);
    for v in h.get_data_mut() {
        *v = 0.5 * rng.next();
    }
    let n2 = n * n;
    let mut g = Array4D::<f64>::new(n, n, n, n);
    for b in 0..n2 {
        for a in 0..=b {
            let v = 0.4 * rng.next();
            g.get_data_mut()[a + b * n2] = v;
            g.get_data_mut()[b + a * n2] = v;
        }
    }
    (0.7, h, g)
}

/// `<x|H|y>` from sigma equals `core x.y + sum h gamma + 1/2 sum (tu|vw) Gamma` from the engine's own transition
/// densities, for an `H` of `general_hamiltonian` and random x, y: the engine's sigma takes integrals without the
/// t <-> u symmetry (the densities do not depend on the integrals). Basis- and distribution-independent.
pub fn conformance_general<E: CiEngine>(label: &str, engine: &mut E, space: &CiSpace, seed: u64) {
    let n = space.n_orbitals();
    let (core, h, eri) = general_hamiltonian(n, seed);
    let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
    let ham = engine.bind(&hamiltonian).unwrap();
    let local = ham.local_dimension();
    let mut rng = Lcg(seed.wrapping_add(17) ^ (ham.rank() as u64));
    let mut vectors = CiVectors::zeros(local, 2);
    for k in 0..2 {
        for v in vectors.col_mut(k) {
            *v = rng.next();
        }
    }
    let mut sigma = CiVectors::zeros(local, 2);
    ham.sigma(&vectors, 0..2, &mut sigma).unwrap();
    for (bra, ket) in [(0, 1), (1, 0), (0, 0)] {
        let (x, y) = (vectors.col(bra), vectors.col(ket));
        let mut dots = [x.iter().zip(sigma.col(ket)).map(|(a, b)| a * b).sum::<f64>(), x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>()];
        ham.sum_over_ranks(&mut dots).unwrap();
        let (gamma, big_gamma) = densities(&ham, x, y);
        let one: f64 = h.get_data().iter().zip(gamma.get_data()).map(|(a, b)| a * b).sum();
        let two: f64 = eri.get_data().iter().zip(big_gamma.get_data()).map(|(a, b)| a * b).sum();
        let expected = core * dots[1] + one + 0.5 * two;
        assert_close(&format!("{label}: <{bra}|H|{ket}> of a general H"), dots[0], expected, 1e-10 * (1.0 + expected.abs()));
    }
}

/// A view of a whole `Array4D`, which is what `CiEngine::set_hamiltonian` takes.
pub fn view(a: &Array4D<f64>) -> Array4DView<'_, f64> {
    Array4DView::new(a.dim0(), a.dim1(), a.dim2(), a.dim3(), a.get_data())
}

/// RAS over 2 + 2 + 2 orbitals with 4 electrons: at most one hole in the first space and at most
/// one electron in the last, so the space has several occupation groups.
pub fn ras_6_orbitals(multiplicity: usize) -> CiSpace {
    let spaces = vec![
        GasSpace { cumulative_orbitals: 2, min_electrons: 3, max_electrons: 4 },
        GasSpace { cumulative_orbitals: 4, min_electrons: 3, max_electrons: 4 },
        GasSpace { cumulative_orbitals: 6, min_electrons: 4, max_electrons: 4 },
    ];
    CiSpace::gas(spaces, multiplicity).unwrap()
}

/// The spaces the conformance suite runs on, with a seed each: CAS singlet, doublet and triplet,
/// a larger CAS (enough determinants for Davidson to collapse), and a RAS space.
pub fn conformance_spaces() -> Vec<(&'static str, CiSpace, u64)> {
    vec![
        ("CAS(4,4) singlet", CiSpace::cas(4, 4, 1).unwrap(), 11),
        ("CAS(5,5) doublet", CiSpace::cas(5, 5, 2).unwrap(), 12),
        ("CAS(4,4) triplet", CiSpace::cas(4, 4, 3).unwrap(), 13),
        ("CAS(6,6) singlet", CiSpace::cas(6, 6, 1).unwrap(), 15),
        ("CAS(4,4) triplet in M_s = 0", CiSpace::cas(4, 4, 3).unwrap().with_ms(0).unwrap(), 16),
        ("CAS(5,5) quartet in M_s = -1/2", CiSpace::cas(5, 5, 4).unwrap().with_ms(-1).unwrap(), 17),
        ("RAS 2+2+2 singlet", ras_6_orbitals(1), 14),
    ]
}

fn assert_close(label: &str, a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{label}: {a} vs {b} (difference {:e})", (a - b).abs());
}

/// The roots an engine of `basis` must reproduce, from the reference: all of them for
/// determinants, only the spin-S ones for CSFs. Eigenvalues ascending, with their vectors (columns
/// of the reference's determinant basis).
fn expected_roots(reference: &ReferenceHamiltonian, basis: CiBasis) -> (Vec<f64>, Vec<Vec<f64>>) {
    let (values, vectors) = reference.exact();
    let d = values.len();
    let s = reference.space().two_s() as f64 / 2.0; // the wanted spin, whatever the sector
    let mut out = (Vec::new(), Vec::new());
    for k in 0..d {
        let v: Vec<f64> = (0..d).map(|i| vectors[(i, k)]).collect();
        if basis == CiBasis::Csfs && (reference.s2(&v).unwrap() - s * (s + 1.0)).abs() > 1e-6 {
            continue;
        }
        out.0.push(values[k]);
        out.1.push(v);
    }
    out
}

/// Engines that use MPI share one process-wide MPI, initialized once in MPI_THREAD_SINGLE mode, so
/// only one test may use it at a time.
#[cfg(feature = "mpi")]
pub fn mpi_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    guard
}

/// Where this rank's part starts in the whole vector (parts concatenated in rank order), and the
/// whole length.
fn global_offset<H: CiHamiltonian>(ham: &H) -> (usize, usize) {
    let mut lens = vec![0.0; ham.ranks()];
    ham.gather_from_ranks(&[ham.local_dimension() as f64], &mut lens).unwrap();
    let offset = lens[..ham.rank()].iter().map(|&x| x as usize).sum();
    (offset, lens.iter().map(|&x| x as usize).sum())
}

/// The whole vector from every rank's part (parts of different lengths, padded for the gather).
fn whole<H: CiHamiltonian>(ham: &H, local: &[f64]) -> Vec<f64> {
    let mut gathered = vec![0.0; ham.ranks()];
    ham.gather_from_ranks(&[local.len() as f64], &mut gathered).unwrap();
    let lens: Vec<usize> = gathered.iter().map(|&x| x as usize).collect();
    let longest = lens.iter().copied().max().unwrap_or(0);
    let mut padded = local.to_vec();
    padded.resize(longest, 0.0);
    let mut all = vec![0.0; longest * ham.ranks()];
    ham.gather_from_ranks(&padded, &mut all).unwrap();
    all.chunks(longest.max(1)).zip(&lens).flat_map(|(chunk, &len)| chunk[..len].to_vec()).collect()
}

/// The 1- and 2-RDM between `bra` and `ket`, in fresh arrays.
pub fn densities<H: CiHamiltonian>(ham: &H, bra: &[f64], ket: &[f64]) -> (Matrix<f64>, Array4D<f64>) {
    let n = ham.space().n_orbitals();
    let (mut gamma, mut big_gamma) = (Matrix::<f64>::new(n, n), Array4D::<f64>::new(n, n, n, n));
    {
        let mut g1 = MatrixViewMut::new(n, n, gamma.get_data_mut());
        let mut g2 = Array4DViewMut::new(n, n, n, n, big_gamma.get_data_mut());
        ham.rdm12(bra, ket, &mut g1, Some(&mut g2)).unwrap();
    }
    (gamma, big_gamma)
}

/// The 3-RDM and the Fock-contracted 4-RDM with `f` between `bra` and `ket`, in fresh arrays, from a scratch buffer
/// sized for `batch` pairs at once.
pub fn densities3<H: CiHamiltonian>(ham: &H, bra: &[f64], ket: &[f64], f: &Matrix<f64>, batch: usize) -> (Array6D<f64>, Array6D<f64>) {
    let n = ham.space().n_orbitals();
    let bytes = ham.rdm3_scratch_bytes(!std::ptr::eq(bra, ket), true, batch);
    let mut scratch = Scratch::new(bytes.div_ceil(1024).max(1), ByteUnit::KiB).unwrap();
    let (mut gamma3, mut fock4) = (Array6D::<f64>::new(n, n, n, n, n, n), Array6D::<f64>::new(n, n, n, n, n, n));
    ham.rdm3(bra, ket, &scratch.get_arena(), &mut gamma3.view_mut(), Some((&f.view(), &mut fock4.view_mut()))).unwrap();
    (gamma3, fock4)
}

/// The 3-RDM and the Fock-contracted 4-RDM (CAS spaces only) of root 0 and from root 0 to root 1, against the
/// reference's literal operator strings, in batches of 3 pairs and all at once; and two identities that need no
/// reference: Gamma3 traced over its last pair is (N - 2) Gamma2, and with f = 1, F4 = (N - 3) Gamma3.
fn conformance_rdm3<H: CiHamiltonian>(label: &str, ham: &H, reference: &ReferenceHamiltonian, found: &CiVectors, vectors: &[Vec<f64>], seed: u64) {
    let space = ham.space();
    if space.spaces.len() != 1 {
        return;
    }
    let n = space.n_orbitals();
    let electrons = space.n_electrons() as f64;
    let mut rng = Lcg(seed + 1000);
    let f = Matrix::<f64>::new_from_vec(n, n, (0..n * n).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice());
    let tol = 1e-8;
    for (k, batch) in [(0, 3), (1, n * n)] {
        if k >= found.len() {
            continue;
        }
        let (bra, ket) = (found.col(0), found.col(k));
        let (gamma3, fock4) = densities3(ham, bra, ket, &f, batch);
        let (ref_gamma3, ref_fock4) = densities3(reference, &vectors[0], &vectors[k], &f, batch);
        // The roots' relative sign is arbitrary: take it from the largest element.
        let (mut big, mut sign) = (0.0, 1.0);
        for (a, b) in gamma3.get_data().iter().zip(ref_gamma3.get_data()) {
            if b.abs() > big {
                big = b.abs();
                sign = (a * b).signum();
            }
        }
        if (reference.s2(&vectors[0]).unwrap() - reference.s2(&vectors[k]).unwrap()).abs() > 1e-6 {
            let largest = gamma3.get_data().iter().chain(fock4.get_data()).fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(largest < tol, "{label}: 3-RDM 0 -> {k} between different spins should vanish ({largest})");
            continue;
        }
        assert!(big > 1e-6, "{label}: 3-RDM 0 -> {k} should not vanish");
        for (i, (a, b)) in gamma3.get_data().iter().zip(ref_gamma3.get_data()).enumerate() {
            assert_close(&format!("{label}: 0 -> {k} Gamma3 [{i}]"), sign * a, *b, tol);
        }
        for (i, (a, b)) in fock4.get_data().iter().zip(ref_fock4.get_data()).enumerate() {
            assert_close(&format!("{label}: 0 -> {k} F4 [{i}]"), sign * a, *b, tol);
        }

        let (_, gamma2) = densities(ham, bra, ket);
        for s in 0..n {
            for r in 0..n {
                for q in 0..n {
                    for p in 0..n {
                        let traced: f64 = (0..n).map(|t| gamma3[(p, q, r, s, t, t)]).sum();
                        assert_close(&format!("{label}: 0 -> {k} Gamma3 traced ({p},{q},{r},{s})"), traced, (electrons - 2.0) * gamma2[(p, q, r, s)], tol);
                    }
                }
            }
        }
        if k == 0 {
            let mut one = Matrix::<f64>::new(n, n);
            for p in 0..n {
                one[(p, p)] = 1.0;
            }
            let (_, counted) = densities3(ham, bra, ket, &one, batch);
            for (i, (a, b)) in counted.get_data().iter().zip(gamma3.get_data()).enumerate() {
                assert_close(&format!("{label}: F4 with f = 1 [{i}]"), *a, (electrons - 3.0) * b, tol);
            }
        }
    }
}

/// Runs `engine` (built for `space`) through the suite. Works on any number of ranks: the dense
/// spectrum is built from whole vectors gathered from all of them, and everything else goes through
/// the interface.
pub fn conformance<E: CiEngine>(label: &str, engine: &mut E, space: &CiSpace, seed: u64) {
    let n = space.n_orbitals();
    let (core, h, eri) = random_hamiltonian(n, seed);
    let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
    assert_eq!(engine.space(), space, "{label}: space");
    let basis = engine.basis();
    let ham = engine.bind(&hamiltonian).unwrap();
    let mut reference_engine = ReferenceEngine::new(space);
    let reference = reference_engine.bind(&hamiltonian).unwrap();
    let (values, vectors) = expected_roots(&reference, basis);

    if basis == CiBasis::Determinants {
        assert_eq!(ham.dimension(), reference.dimension(), "{label}: dimension");
    }
    let d = ham.dimension();
    let local = ham.local_dimension();
    let (offset, total) = global_offset(&ham);
    assert_eq!(total, d, "{label}: the ranks' parts add up to the dimension");

    // The whole spectrum, from sigma on every unit vector (numbered in rank order).
    let mut units = CiVectors::zeros(local, d);
    for i in offset..offset + local {
        units.col_mut(i)[i - offset] = 1.0;
    }
    let mut columns = CiVectors::zeros(local, d);
    ham.sigma(&units, 0..d, &mut columns).unwrap();
    let mut dense = Matrix::<f64>::new(d, d);
    for j in 0..d {
        for (i, x) in whole(&ham, columns.col(j)).iter().enumerate() {
            dense[(i, j)] = *x;
        }
    }
    for i in 0..d {
        for j in 0..i {
            assert_close(&format!("{label}: H symmetric ({i},{j})"), dense[(i, j)], dense[(j, i)], 1e-12);
        }
    }
    let mut local_diagonal = vec![0.0; local];
    ham.diagonal(&mut local_diagonal).unwrap();
    let diagonal = whole(&ham, &local_diagonal);
    for i in 0..d {
        assert_close(&format!("{label}: diagonal {i}"), diagonal[i], dense[(i, i)], 1e-12);
    }
    let (spectrum, _) = aedelsten::arrays::matrix::MatrixMath::eigenvectors(&dense);
    assert_eq!(spectrum.len(), values.len(), "{label}: number of eigenvalues");
    for (k, (a, b)) in spectrum.iter().zip(&values).enumerate() {
        assert_close(&format!("{label}: eigenvalue {k}"), *a, *b, 1e-10);
    }

    // The explicit subspace as large as the space holds H itself: its spectrum is the expected one
    // (for CSFs, the spin-S part); this pins the Slater-Condon matrix elements and the CSF
    // transformation behind the guess.
    if let Some(sub) = ham.explicit_subspace(d).unwrap() {
        assert_eq!(sub.h.rows(), d, "{label}: an explicit subspace of the whole space");
        let (spectrum, _) = aedelsten::arrays::matrix::MatrixMath::eigenvectors(&sub.h);
        for (k, (a, b)) in spectrum.iter().zip(&values).enumerate() {
            assert_close(&format!("{label}: explicit-subspace eigenvalue {k}"), *a, *b, 1e-10);
        }
        // Every function is owned by exactly one rank.
        let mut owned = vec![sub.local.len() as f64];
        ham.sum_over_ranks(&mut owned).unwrap();
        assert_eq!(owned[0] as usize, d, "{label}: the ranks own every selected function once");
    }

    // The lowest three roots through Davidson.
    let n_roots = 3.min(d);
    let settings = DavidsonSettings { residual_threshold: 1e-10, max_subspace: 12, ..DavidsonSettings::new(n_roots) };
    let found = davidson(&ham, &settings, None).unwrap();
    assert!(found.converged, "{label}: Davidson did not converge ({:?} after {} iterations)", found.residual_norms, found.iterations);
    for k in 0..n_roots {
        assert_close(&format!("{label}: Davidson root {k}"), found.energies[k], values[k], 1e-9);
        if k + 1 < values.len() {
            assert!(values[k + 1] - values[k] > 1e-6, "{label}: the suite needs non-degenerate low roots");
        }
    }

    // Densities and S² of the roots, and a transition density, against the reference's.
    let tol = 1e-8;
    for k in 0..n_roots {
        let x = found.vectors.col(k);
        let (gamma, big_gamma) = densities(&ham, x, x);
        let (ref_gamma, ref_big_gamma) = densities(&reference, &vectors[k], &vectors[k]);
        for (i, (a, b)) in gamma.get_data().iter().zip(ref_gamma.get_data()).enumerate() {
            assert_close(&format!("{label}: root {k} gamma [{i}]"), *a, *b, tol);
        }
        for (i, (a, b)) in big_gamma.get_data().iter().zip(ref_big_gamma.get_data()).enumerate() {
            assert_close(&format!("{label}: root {k} Gamma [{i}]"), *a, *b, tol);
        }
        let energy = core
            + h.get_data().iter().zip(gamma.get_data()).map(|(a, b)| a * b).sum::<f64>()
            + 0.5 * eri.get_data().iter().zip(big_gamma.get_data()).map(|(g, d)| g * d).sum::<f64>();
        assert_close(&format!("{label}: root {k} energy from its densities"), energy, values[k], 1e-8);
        assert_close(&format!("{label}: root {k} S^2"), ham.s2(x).unwrap(), reference.s2(&vectors[k]).unwrap(), tol);

        // The spin density (quadratic in the vector, so the roots' arbitrary signs do not matter).
        let n = h.rows();
        let (mut spin, mut ref_spin) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
        ham.spin_density(x, x, &mut spin.view_mut()).unwrap();
        reference.spin_density(&vectors[k], &vectors[k], &mut ref_spin.view_mut()).unwrap();
        for (i, (a, b)) in spin.get_data().iter().zip(ref_spin.get_data()).enumerate() {
            assert_close(&format!("{label}: root {k} spin density [{i}]"), *a, *b, tol);
        }
        // Both in one pass: the same numbers.
        let (mut one_gamma, mut one_spin) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
        ham.rdm1_spin(x, x, &mut one_gamma.view_mut(), &mut one_spin.view_mut()).unwrap();
        for (i, (a, b)) in one_gamma.get_data().iter().zip(gamma.get_data()).chain(one_spin.get_data().iter().zip(spin.get_data())).enumerate() {
            assert_close(&format!("{label}: root {k} rdm1_spin [{i}]"), *a, *b, 1e-12);
        }

        // The leading coefficients over the whole space: every function once, normalized, largest first; in
        // determinants the reference's list, up to the root's sign.
        let all = ham.leading(x, d).unwrap();
        assert_eq!(all.len(), d, "{label}: root {k} leading: every function");
        assert_close(&format!("{label}: root {k} leading norm"), all.iter().map(|c| c.coefficient * c.coefficient).sum::<f64>(), 1.0, 1e-10);
        assert!(all.windows(2).all(|w| w[0].coefficient.abs() >= w[1].coefficient.abs() - 1e-14), "{label}: root {k} leading: largest first");
        let mut labels: Vec<&str> = all.iter().map(|c| c.label.as_str()).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), d, "{label}: root {k} leading: distinct labels");
        // The keys of this rank's functions name the same functions as the labels: each local coefficient is the one
        // `leading` reports under the label its keys make.
        let mut keys = vec![0u64; 3 * ham.local_dimension()];
        ham.basis_keys(&mut keys).unwrap();
        let by_label: std::collections::HashMap<&str, f64> = all.iter().map(|c| (c.label.as_str(), c.coefficient)).collect();
        for (key, &coefficient) in keys.chunks_exact(3).zip(x) {
            let label = match ham.basis() {
                CiBasis::Csfs => crate::leading::csf_label(n, key[0], key[1], key[2]),
                CiBasis::Determinants => crate::leading::determinant_label(n, key[0], key[1]),
            };
            assert_close(&format!("{label}: root {k} key {label}"), coefficient, by_label[label.as_str()], 1e-14);
        }
        if ham.basis() == CiBasis::Determinants {
            // By label: equal magnitudes may come in either order, rounding decides.
            let reference_of: std::collections::HashMap<String, f64> =
                reference.leading(&vectors[k], d).unwrap().into_iter().map(|c| (c.label, c.coefficient)).collect();
            let sign = (all[0].coefficient * reference_of[&all[0].label]).signum();
            for c in &all {
                assert_close(&format!("{label}: root {k} leading {}", c.label), sign * c.coefficient, reference_of[&c.label], 1e-8);
            }
        }
    }
    // Transition densities from root 0. Spin-summed densities between different spins vanish
    // exactly; between equal spins they must match the reference's, up to the arbitrary relative
    // sign of the two roots.
    let s2: Vec<f64> = (0..n_roots).map(|k| reference.s2(&vectors[k]).unwrap()).collect();
    for k in 1..n_roots {
        let (gamma, big_gamma) = densities(&ham, found.vectors.col(0), found.vectors.col(k));
        let (ref_gamma, ref_big_gamma) = densities(&reference, &vectors[0], &vectors[k]);
        if (s2[k] - s2[0]).abs() > 1e-6 {
            let largest = gamma.get_data().iter().chain(big_gamma.get_data()).fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(largest < tol, "{label}: transition 0 -> {k} between different spins should vanish ({largest})");
            continue;
        }
        let (mut big, mut sign) = (0.0, 1.0);
        for (a, b) in big_gamma.get_data().iter().zip(ref_big_gamma.get_data()) {
            if b.abs() > big {
                big = b.abs();
                sign = (a * b).signum();
            }
        }
        assert!(big > 1e-6, "{label}: same-spin transition 0 -> {k} should not vanish");
        for (i, (a, b)) in gamma.get_data().iter().zip(ref_gamma.get_data()).enumerate() {
            assert_close(&format!("{label}: transition 0 -> {k} gamma [{i}]"), sign * a, *b, tol);
        }
        for (i, (a, b)) in big_gamma.get_data().iter().zip(ref_big_gamma.get_data()).enumerate() {
            assert_close(&format!("{label}: transition 0 -> {k} Gamma [{i}]"), sign * a, *b, tol);
        }
        // The spin transition density, in one pass with gamma, against the reference's.
        let n = h.rows();
        let (mut one_gamma, mut spin, mut ref_spin) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
        ham.rdm1_spin(found.vectors.col(0), found.vectors.col(k), &mut one_gamma.view_mut(), &mut spin.view_mut()).unwrap();
        reference.spin_density(&vectors[0], &vectors[k], &mut ref_spin.view_mut()).unwrap();
        for (i, (a, b)) in one_gamma.get_data().iter().zip(gamma.get_data()).enumerate() {
            assert_close(&format!("{label}: transition 0 -> {k} rdm1_spin gamma [{i}]"), *a, *b, 1e-12);
        }
        for (i, (a, b)) in spin.get_data().iter().zip(ref_spin.get_data()).enumerate() {
            assert_close(&format!("{label}: transition 0 -> {k} spin density [{i}]"), sign * a, *b, tol);
        }
    }

    conformance_rdm3(label, &ham, &reference, &found.vectors, &vectors, seed);
    conformance_singles(label, &ham, &found.vectors);
    let mut reference_roots = CiVectors::with_capacity(reference.local_dimension(), vectors.len());
    for v in &vectors {
        reference_roots.push(v);
    }
    conformance_singles(&format!("{label} (reference)"), &reference, &reference_roots);
}

/// `singles` (CAS spaces): y . (E_pq x) is the transition density <y| E_pq |x> of `rdm12` for every pair, with x and y
/// two different roots (and a root with itself), summed over the ranks; the column of E_pq is p + n q.
fn conformance_singles<H: CiHamiltonian>(label: &str, ham: &H, roots: &CiVectors) {
    let space = ham.space();
    if space.spaces.len() != 1 || roots.len() < 2 {
        return;
    }
    let (n, len) = (space.n_orbitals(), ham.local_dimension());
    let mut scratch = Scratch::new(ham.singles_scratch_bytes().div_ceil(1024) + 1, ByteUnit::KiB).unwrap();
    let mut out = vec![0.0; n * n * len];
    for (bra, ket) in [(1, 0), (0, 0)] {
        let (y, x) = (roots.col(bra), roots.col(ket));
        ham.singles(x, &scratch.get_arena(), &mut out).unwrap();
        let mut dots: Vec<f64> = out.chunks_exact(len.max(1)).map(|column| column.iter().zip(y).map(|(a, b)| a * b).sum()).collect();
        dots.resize(n * n, 0.0);
        ham.sum_over_ranks(&mut dots).unwrap();
        let mut gamma = Matrix::<f64>::new(n, n);
        ham.rdm12(y, x, &mut gamma.view_mut(), None).unwrap();
        for q in 0..n {
            for p in 0..n {
                assert_close(&format!("{label}: <{bra}| E_{p}{q} |{ket}> from singles"), dots[p + n * q], gamma[(p, q)], 1e-10);
            }
        }
    }

    // `singles_of` on some pairs, out of order: the same columns as `singles`.
    let x = roots.col(0);
    ham.singles(x, &scratch.get_arena(), &mut out).unwrap();
    let pairs: Vec<usize> = (0..n * n).rev().step_by(3).collect();
    let bytes = ham.singles_of_scratch_bytes(pairs.len());
    let mut scratch = Scratch::new(bytes.div_ceil(1024) + 1, ByteUnit::KiB).unwrap();
    let mut some = vec![0.0; pairs.len() * len];
    ham.singles_of(x, &pairs, &scratch.get_arena(), &mut some).unwrap();
    for (k, &pq) in pairs.iter().enumerate() {
        for (a, b) in some[k * len..(k + 1) * len].iter().zip(&out[pq * len..(pq + 1) * len]) {
            assert_close(&format!("{label}: singles_of, pair {pq}"), *a, *b, 1e-14);
        }
    }
}

#[test]
fn the_reference_engine_passes_its_own_suite() {
    // Not a tautology: it checks the Davidson solver, the suite's own bookkeeping, and the
    // reference's transition densities against its own spectrum.
    for (label, space, seed) in conformance_spaces() {
        let mut engine = ReferenceEngine::new(&space);
        conformance(label, &mut engine, &space, seed);
    }
}

#[test]
fn davidson_collapses_and_still_converges() {
    let space = CiSpace::cas(6, 6, 1).unwrap();
    let mut engine = ReferenceEngine::new(&space);
    let (core, h, eri) = random_hamiltonian(6, 7);
    let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
    let engine = engine.bind(&hamiltonian).unwrap();
    let (values, _) = engine.exact();
    // Random integrals couple everything about equally, so the diagonal preconditioner is weak and
    // this takes 102 iterations collapsing onto Ritz vectors alone, 43 keeping the previous
    // iteration's too (GD+k), 37 without any collapse; molecular Hamiltonians are far kinder.
    // Unit-vector guesses: an explicit subspace as large as this space would give the roots at once.
    let mut iterations = [0; 2];
    for (count, keep_previous) in iterations.iter_mut().zip([false, true]) {
        let settings = DavidsonSettings { residual_threshold: 1e-9, max_subspace: 9, max_iterations: 300, explicit_subspace: 0, keep_previous, ..DavidsonSettings::new(3) };
        let found = davidson(&engine, &settings, None).unwrap();
        assert!(found.converged, "keep_previous {keep_previous}: {:?} after {} iterations", found.residual_norms, found.iterations);
        assert!(found.iterations > 3, "the subspace limit should have forced collapses");
        for k in 0..3 {
            assert_close(&format!("keep_previous {keep_previous}, root {k}"), found.energies[k], values[k], 1e-8);
        }
        *count = found.iterations;
    }
    assert!(2 * iterations[1] < iterations[0], "the previous Ritz vectors should help: {iterations:?} iterations without and with");
    assert!(crate::citations::gd_k_is_cited(), "a solve that kept the previous Ritz vectors cites GD+k");
}

#[test]
fn davidson_takes_a_guess_and_stops_at_once_on_an_eigenvector() {
    let space = CiSpace::cas(4, 4, 1).unwrap();
    let mut engine = ReferenceEngine::new(&space);
    let (core, h, eri) = random_hamiltonian(4, 3);
    let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
    let engine = engine.bind(&hamiltonian).unwrap();
    let (values, vectors) = engine.exact();
    let d = engine.dimension();
    let mut guess = CiVectors::with_capacity(d, 1);
    guess.push(&(0..d).map(|i| vectors[(i, 0)]).collect::<Vec<_>>());
    let found = davidson(&engine, &DavidsonSettings::new(1), Some(&guess)).unwrap();
    assert!(found.converged);
    assert_eq!(found.iterations, 0);
    assert_close("energy", found.energies[0], values[0], 1e-12);
}

/// A guess shorter than the roots solved for (a previous solve's wanted roots without the extra ones, or a file with
/// fewer roots than requested) is completed, not refused, from the source a guess-less start uses: the explicit
/// subspace (here the whole space, so the completion is exact and Davidson stops at once), else unit vectors on the
/// lowest diagonal elements. One exact eigenvector as the guess for three roots and two extra gives the three lowest
/// either way.
#[test]
fn davidson_completes_a_guess_shorter_than_the_roots() {
    let space = CiSpace::cas(4, 4, 1).unwrap();
    let mut engine = ReferenceEngine::new(&space);
    let (core, h, eri) = random_hamiltonian(4, 3);
    let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
    let engine = engine.bind(&hamiltonian).unwrap();
    let (values, vectors) = engine.exact();
    let d = engine.dimension();
    let mut guess = CiVectors::with_capacity(d, 1);
    guess.push(&(0..d).map(|i| vectors[(i, 0)]).collect::<Vec<_>>());
    for explicit_subspace in [d, 0] {
        let settings = DavidsonSettings { residual_threshold: 1e-9, extra_roots: 2, explicit_subspace, ..DavidsonSettings::new(3) };
        let found = davidson(&engine, &settings, Some(&guess)).unwrap();
        assert!(found.converged, "explicit subspace {explicit_subspace}");
        if explicit_subspace == d {
            assert_eq!(found.iterations, 0, "completed from the whole space: exact at once");
        }
        for k in 0..3 {
            assert_close(&format!("explicit subspace {explicit_subspace}, root {k}"), found.energies[k], values[k], 1e-9);
        }
    }
}

#[test]
fn davidson_refuses_more_roots_than_the_space_has() {
    let space = CiSpace::cas(2, 2, 3).unwrap(); // one determinant
    let mut engine = ReferenceEngine::new(&space);
    let (core, h, eri) = random_hamiltonian(2, 1);
    let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
    let engine = engine.bind(&hamiltonian).unwrap();
    assert!(davidson(&engine, &DavidsonSettings::new(2), None).is_err());
    let found = davidson(&engine, &DavidsonSettings::new(1), None).unwrap();
    assert!(found.converged);
}

#[test]
fn ci_spaces_take_the_high_spin_sector_unless_told_otherwise() {
    let s = CiSpace::cas(6, 5, 3).unwrap();
    assert_eq!((s.n_alpha, s.n_beta, s.two_s(), s.two_ms()), (4, 2, 2, 2));
    let s0 = s.with_ms(0).unwrap();
    assert_eq!((s0.n_alpha, s0.n_beta, s0.two_s(), s0.two_ms()), (3, 3, 2, 0));
    assert!(s.with_ms(1).is_err(), "M_s = 1/2 is not a component of a triplet");
    assert!(s.with_ms(4).is_err(), "M_s above S");
    let s_minus = s.with_ms(-2).unwrap();
    assert_eq!((s_minus.n_alpha, s_minus.n_beta, s_minus.two_s(), s_minus.two_ms()), (2, 4, 2, -2));
    assert!(s.with_ms(-4).is_err(), "M_s below -S");
    assert!(CiSpace::cas(4, 2, 1).unwrap().with_ms(0).is_ok() && CiSpace::cas(5, 3, 2).unwrap().with_ms(-1).is_ok());
    assert!(CiSpace::cas(6, 5, 2).is_err(), "an even multiplicity needs an odd electron count");
    assert!(CiSpace::cas(2, 2, 5).is_err(), "quintet from two electrons");
    assert!(CiSpace::cas(8, 3, 1).is_err(), "too many electrons");
}


/// An engine built with one vector per pass and set to more holds what `pass_bytes` says the passes take, in both
/// bases (the memory plan counts the difference).
#[test]
fn the_planned_pass_scratch_is_what_an_engine_holds() {
    use runtime::communicator::Communicator;
    let space = CiSpace::cas(6, 6, 1).unwrap();
    let mut det = crate::determinant::DeterminantEngine::with_vectors_per_pass(&space, CiBasis::Determinants, &Communicator::single(), 1).unwrap();
    let before = det.memory_bytes();
    det.set_vectors_per_pass(5).unwrap();
    assert_eq!(det.memory_bytes() - before, det.pass_bytes(5) - det.pass_bytes(1));
    let mut csf = crate::csf::CsfEngine::with_vectors_per_pass(&space, &Communicator::single(), 1).unwrap();
    let before = csf.memory_bytes();
    csf.set_vectors_per_pass(3).unwrap();
    assert_eq!(csf.memory_bytes() - before, csf.pass_bytes(3) - csf.pass_bytes(1));
    assert_eq!((det.preferred_vectors_per_pass(), csf.preferred_vectors_per_pass()), (8, 4));
}

/// A Hamiltonian with an exact non-Abelian symmetry: `random_hamiltonian(6, seed)` averaged over S3 acting on the
/// orbitals 0, 1, 2 and, by the same permutation, on 3, 4, 5. S3's 2-dimensional irrep gives exactly degenerate pairs.
fn s3_hamiltonian(seed: u64) -> (f64, Matrix<f64>, Array4D<f64>) {
    let (core, h, eri) = random_hamiltonian(6, seed);
    let perms: [[usize; 3]; 6] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [1, 0, 2], [0, 2, 1], [2, 1, 0]];
    let maps: Vec<[usize; 6]> = perms.iter().map(|p| [p[0], p[1], p[2], 3 + p[0], 3 + p[1], 3 + p[2]]).collect();
    let mut hs = Matrix::<f64>::new(6, 6);
    let mut es = Array4D::<f64>::new(6, 6, 6, 6);
    for m in &maps {
        for p in 0..6 {
            for q in 0..6 {
                hs[(p, q)] += h[(m[p], m[q])] / 6.0;
                for r in 0..6 {
                    for s in 0..6 {
                        es[(p, q, r, s)] += eri[(m[p], m[q], m[r], m[s])] / 6.0;
                    }
                }
            }
        }
    }
    (core, hs, es)
}

/// The guess's perturbation (`DavidsonSettings::guess_perturbation`) keeps truly degenerate states degenerate. On a
/// Hamiltonian with an exact non-Abelian symmetry (`s3_hamiltonian`: several exactly degenerate pairs among the lowest
/// roots), CAS(6,6), in determinants (every spin of M_s = 0) and in CSFs (singlets), from an explicit subspace smaller
/// than the space: with the perturbation off and at 1e-3, 1e-2 and 1e-1, every root equals the exact one (full
/// diagonalization), every degenerate set's energies agree to 1e-12, and every set's summed 1-RDM, which does not
/// depend on how the set's vectors are rotated within it, equals the unperturbed solve's: the same eigenspaces.
#[test]
fn the_guess_perturbation_keeps_degenerate_states_degenerate() {
    use runtime::communicator::Communicator;
    let (core, h, eri) = s3_hamiltonian(11);
    let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
    let space = CiSpace::cas(6, 6, 1).unwrap();
    let mut reference = ReferenceEngine::new(&space);
    let exact = reference.bind(&hamiltonian).unwrap();
    let (all, all_vectors) = exact.exact();
    let d = exact.dimension();
    let singlets: Vec<f64> = (0..d).filter(|&k| exact.s2(&(0..d).map(|i| all_vectors[(i, k)]).collect::<Vec<_>>()).unwrap().abs() < 1e-8).map(|k| all[k]).collect();
    // Consecutive energies within 1e-6 of each other: a degenerate set.
    let sets = |energies: &[f64]| {
        let mut sets: Vec<Vec<usize>> = vec![];
        for k in 0..energies.len() {
            match sets.last_mut() {
                Some(set) if energies[k] - energies[*set.last().unwrap()] < 1e-6 => set.push(k),
                _ => sets.push(vec![k]),
            }
        }
        sets
    };
    // The roots to solve: at least 8, up to the end of a degenerate set, with at least two pairs among them.
    let roots_for = |truth: &[f64]| {
        let truth_sets = sets(truth);
        let roots = truth_sets.iter().scan(0, |n, set| {
            *n += set.len();
            Some(*n)
        })
        .find(|&n| n >= 8)
        .unwrap();
        let pairs = truth_sets.iter().filter(|s| *s.last().unwrap() < roots && s.len() == 2).count();
        assert!(pairs >= 2, "only {pairs} degenerate pairs among the lowest {roots}: {:?}", &truth[..roots]);
        roots
    };
    let mut csf = crate::csf::CsfEngine::new(&space, &Communicator::single()).unwrap();
    let mut det = crate::determinant::DeterminantEngine::with_vectors_per_pass(&space, CiBasis::Determinants, &Communicator::single(), 1).unwrap();
    for (basis, truth) in [("determinants", &all), ("CSFs", &singlets)] {
        let roots = roots_for(truth);
        let truth_sets: Vec<Vec<usize>> = sets(&truth[..roots]);
        let mut unperturbed: Option<Vec<Matrix<f64>>> = None;
        let mut alone0: Option<Matrix<f64>> = None;
        let mut rotated = 0.0f64;
        for perturbation in [0.0, 1e-3, 1e-2, 1e-1] {
            let label = format!("{basis}, perturbation {perturbation}");
            let settings = DavidsonSettings { residual_threshold: 1e-10, max_iterations: 300, explicit_subspace: 20, guess_perturbation: perturbation, ..DavidsonSettings::new(roots) };
            let run = |bound: &dyn CiHamiltonian| {
                let found = davidson(bound, &settings, None).unwrap();
                assert!(found.converged, "{label}: not converged");
                let mut gamma = Matrix::<f64>::new(6, 6);
                let densities: Vec<Matrix<f64>> = truth_sets
                    .iter()
                    .map(|set| {
                        let mut sum = Matrix::<f64>::new(6, 6);
                        for &k in set {
                            bound.rdm12(found.vectors.col(k), found.vectors.col(k), &mut gamma.view_mut(), None).unwrap();
                            for (s, g) in sum.get_data_mut().iter_mut().zip(gamma.get_data()) {
                                *s += g;
                            }
                        }
                        sum
                    })
                    .collect();
                // One root of the first pair alone: its density depends on how the pair came out rotated.
                let k = truth_sets.iter().find(|s| s.len() == 2).expect("a pair")[0];
                let mut alone = Matrix::<f64>::new(6, 6);
                bound.rdm12(found.vectors.col(k), found.vectors.col(k), &mut alone.view_mut(), None).unwrap();
                (found.energies, densities, alone)
            };
            let (energies, densities, alone) = match basis {
                "determinants" => run(&det.bind(&hamiltonian).unwrap()),
                _ => run(&csf.bind(&hamiltonian).unwrap()),
            };
            for k in 0..roots {
                assert_close(&format!("{label}, root {k}"), energies[k], truth[k], 1e-9);
            }
            for set in truth_sets.iter().filter(|s| s.len() > 1) {
                let spread = energies[*set.last().unwrap()] - energies[set[0]];
                assert!(spread.abs() < 1e-12, "{label}: the degenerate set {set:?} spread by {spread:e}");
            }
            let largest = |a: &Matrix<f64>, b: &Matrix<f64>| a.get_data().iter().zip(b.get_data()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            match &alone0 {
                None => alone0 = Some(alone),
                Some(a0) => rotated = rotated.max(largest(&alone, a0)),
            }
            match &unperturbed {
                None => unperturbed = Some(densities),
                Some(densities0) => {
                    for (j, (a, b)) in densities.iter().zip(densities0).enumerate() {
                        let difference = a.get_data().iter().zip(b.get_data()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                        assert!(difference < 1e-8, "{label}: set {:?}'s summed density differs from the unperturbed by {difference:e}", truth_sets[j]);
                    }
                }
            }
        }
        // Not vacuous: the perturbation does change the solve, the pairs come out rotated otherwise.
        assert!(rotated > 1e-2, "{basis}: a pair's single-root density changed by only {rotated:e}");
    }
}
