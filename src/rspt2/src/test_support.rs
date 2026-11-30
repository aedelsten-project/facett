// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Helpers the tests share: a random reference vector with its densities, embedded in a full orbital space, and each
// case's functions built explicitly there (`ci::reference::Fci`, literal operators): what S and V are checked against.

use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut};
use aedelsten::arrays::array6d::{Array6DTrait, Array6DTraitMut};
use aedelsten::arrays::matrix::{Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::scratch::{Scratch, ByteUnit};
use integrals::transform::{eri_ao_to_mo, MoLayout};
use ci::reference::Fci;
use ci::GasSpace;

use crate::cases::Case;
use crate::densities::Densities;

fn delta(a: usize, b: usize) -> f64 {
    if a == b { 1.0 } else { 0.0 }
}

/// Deterministic pseudo-random numbers in [-0.5, 0.5).
pub struct Lcg(pub u64);
impl Lcg {
    /// The next number.
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

/// A random normalized vector of `n_alpha` + `n_beta` electrons in `na` active orbitals (the formulas are
/// operator identities: any vector will do), its densities, and the vector embedded in the full space of `ni`
/// inactive (doubly occupied), the active and `ns` secondary orbitals.
pub fn reference(ni: usize, na: usize, ns: usize, n_alpha: usize, n_beta: usize, seed: u64) -> (Densities, Fci, Vec<f64>) {
    let (d, full, c0, _) = reference_pair(ni, na, ns, n_alpha, n_beta, [seed, seed]);
    (d, full, c0)
}

/// Two random vectors of one space, bra and ket (from `seeds`; the same seed gives one vector), the densities of the
/// pair `<bra| ... |ket>` (gamma1-3; fock4 zero), and both vectors embedded in the full space as in `reference`.
pub fn reference_pair(ni: usize, na: usize, ns: usize, n_alpha: usize, n_beta: usize, seeds: [u64; 2]) -> (Densities, Fci, Vec<f64>, Vec<f64>) {
    let all = |orbitals: usize, electrons: usize| [GasSpace { cumulative_orbitals: orbitals, min_electrons: electrons, max_electrons: electrons }];
    let active = Fci::new(na, n_alpha, n_beta, &all(na, n_alpha + n_beta));
    let random = |seed: u64| {
        let mut rng = Lcg(seed);
        let mut c: Vec<f64> = (0..active.len()).map(|_| rng.next()).collect();
        let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
        c.iter_mut().for_each(|x| *x /= norm);
        c
    };
    let (bra, ket) = (random(seeds[0]), random(seeds[1]));

    let mut d = Densities::new(na);
    d.gamma0 = bra.iter().zip(&ket).map(|(x, y)| x * y).sum();
    d.gamma1.get_data_mut().copy_from_slice(active.rdm1(&bra, &ket).get_data());
    d.gamma2.get_data_mut().copy_from_slice(active.rdm2(&bra, &ket).get_data());
    d.gamma3.get_data_mut().copy_from_slice(active.rdm3(&bra, &ket, None::<&Matrix<f64>>).get_data());

    let (full, bra) = embed([ni, na, ns], n_alpha, n_beta, &active, &bra);
    let (_, ket) = embed([ni, na, ns], n_alpha, n_beta, &active, &ket);
    (d, full, bra, ket)
}

/// The vector `c` of the active-space `active` embedded in the full space of `[ni, na, ns]` (inactive doubly occupied,
/// secondary empty): the full space and the vector.
pub fn embed([ni, na, ns]: [usize; 3], n_alpha: usize, n_beta: usize, active: &Fci, c: &[f64]) -> (Fci, Vec<f64>) {
    let n = ni + na + ns;
    let electrons = 2 * ni + n_alpha + n_beta;
    let full = Fci::new(n, ni + n_alpha, ni + n_beta, &[GasSpace { cumulative_orbitals: n, min_electrons: electrons, max_electrons: electrons }]);
    let inactive = (1u64 << ni) - 1;
    let mask = (1u64 << na) - 1;
    let mut c0 = vec![0.0; full.len()];
    for (&det, &x) in active.determinants().iter().zip(c) {
        let (alpha, beta) = (det & mask, (det >> na) & mask);
        let embedded = (inactive | (alpha << ni)) | ((inactive | (beta << ni)) << n);
        c0[full.position(embedded).unwrap()] = x;
    }
    (full, c0)
}

/// Dyall's active Hamiltonian as a dense operator over the full space: one-body the active block of the inactive Fock
/// matrix of (h, eri), two-body the active ERIs; nothing on the inactive or secondary orbitals.
pub fn active_operator(full: &Fci, h: &Matrix<f64>, eri: &Array4D<f64>, [ni, na, _]: [usize; 3]) -> Matrix<f64> {
    let n = h.rows();
    let f_inactive = inactive_fock(h, eri, ni);
    let (mut h_act, mut eri_act) = (Matrix::<f64>::new(n, n), Array4D::<f64>::new(n, n, n, n));
    for u in ni..ni + na {
        for t in ni..ni + na {
            h_act[(t, u)] = f_inactive[(t, u)];
            for w in ni..ni + na {
                for v in ni..ni + na {
                    eri_act[(t, u, v, w)] = eri[(t, u, v, w)];
                }
            }
        }
    }
    full.hamiltonian(0.0, &h_act, &eri_act.view())
}

/// `<Phi_k| H_act |Phi_l> - E_act <Phi_k|Phi_l>` over `case`'s labels, from its explicit functions on `c0` with the
/// external indices `external` (full-space numbers), `h_act` from `active_operator`, `E_act = <c0| H_act |c0>`.
pub fn dyall_explicit(full: &Fci, c0: &[f64], h_act: &Matrix<f64>, case: Case, external: [usize; 4], ni: usize, na: usize) -> Matrix<f64> {
    let labels = case.labels(na);
    let m = labels.len();
    let e_act: f64 = c0.iter().zip(h_act.matvec(c0).iter()).map(|(x, y)| x * y).sum();
    let phi: Vec<Vec<f64>> = labels.iter().map(|&l| function(full, c0, case, l, external, ni)).collect();
    let h_phi: Vec<Vec<f64>> = phi.iter().map(|x| h_act.matvec(x).to_vec()).collect();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let mut out = Matrix::<f64>::new(m, m);
    for (column, (h_phi_l, phi_l)) in out.iter_mut().zip(h_phi.iter().zip(&phi)) {
        for (value, phi_k) in column.iter_mut().zip(&phi) {
            *value = dot(phi_k, h_phi_l) - e_act * dot(phi_k, phi_l);
        }
    }
    out
}

/// Case `case`'s function with active `label` and external indices `[i, j, a, b]` (orbital numbers in the full
/// space; `t` active numbers are offset by `ni`), explicitly.
pub fn function(full: &Fci, c0: &[f64], case: Case, label: [usize; 3], [i, j, a, b]: [usize; 4], ni: usize) -> Vec<f64> {
    let e2 = |p: usize, q: usize, r: usize, s: usize| full.excite(p, q, &full.excite(r, s, c0));
    let combine = |x: Vec<f64>, y: Vec<f64>, sign: f64, scale: f64| x.iter().zip(&y).map(|(x, y)| (x + sign * y) * scale).collect::<Vec<f64>>();
    let sign = if case.is_minus() { -1.0 } else { 1.0 };
    let norm_ij = 1.0 / (1.0 + delta(i, j)).sqrt();
    let norm_ab = 1.0 / (1.0 + delta(a, b)).sqrt();
    let [t, u, v] = label.map(|x| x + ni);
    match case {
        Case::A => e2(t, i, u, v),
        Case::C => e2(a, t, u, v),
        Case::D => {
            let (block, t, u) = (label[0], label[1] + ni, label[2] + ni);
            if block == 0 { e2(a, i, t, u) } else { e2(t, i, a, u) }
        }
        Case::BPlus | Case::BMinus => combine(e2(t, i, u, j), e2(t, j, u, i), sign, norm_ij),
        Case::EPlus | Case::EMinus => combine(e2(t, i, a, j), e2(t, j, a, i), sign, norm_ij),
        Case::FPlus | Case::FMinus => combine(e2(a, t, b, u), e2(b, t, a, u), sign, norm_ab),
        Case::GPlus | Case::GMinus => combine(e2(a, i, b, t), e2(b, i, a, t), sign, norm_ab),
        Case::HPlus | Case::HMinus => combine(e2(a, i, b, j), e2(b, i, a, j), sign, norm_ij * norm_ab),
    }
}

/// A symmetric h and 8-fold symmetric (pq|rs) over `n` orbitals, random, with a spread diagonal.
pub fn random_integrals(n: usize, seed: u64) -> (Matrix<f64>, Array4D<f64>) {
    let mut rng = Lcg(seed);
    let mut h = Matrix::<f64>::new(n, n);
    for q in 0..n {
        for p in 0..=q {
            let x = 0.3 * rng.next() + if p == q { -2.0 + 0.5 * p as f64 } else { 0.0 };
            h[(p, q)] = x;
            h[(q, p)] = x;
        }
    }
    let mut eri = Array4D::<f64>::new(n, n, n, n);
    for s in 0..n {
        for r in 0..=s {
            for q in 0..n {
                for p in 0..=q {
                    if p + n * q > r + n * s {
                        continue;
                    }
                    let x = 0.2 * rng.next() + if (p, q) == (r, s) { 0.5 } else { 0.0 };
                    for (a, b, c, d) in [(p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r), (r, s, p, q), (s, r, p, q), (r, s, q, p), (s, r, q, p)] {
                        eri[(a, b, c, d)] = x;
                    }
                }
            }
        }
    }
    (h, eri)
}

/// Random ERIs with h chosen so that the inactive Fock operator is about `-2, -1.7, ...` on the inactive diagonal,
/// spread around 0 on the active one and from 1.6 up on the secondary one (separated spaces, no intruders), plus a
/// little symmetric noise so that f is not diagonal. Over `[inactive, active, secondary]` orbitals.
pub fn separated_hamiltonian([ni, na, ns]: [usize; 3], seed: u64) -> (Matrix<f64>, Array4D<f64>) {
    let n = ni + na + ns;
    let (_, eri) = random_integrals(n, seed);
    let energies: Vec<f64> = (0..ni).map(|i| -2.0 + 0.3 * i as f64).chain((0..na).map(|t| -0.3 + 0.2 * t as f64)).chain((0..ns).map(|a| 1.6 + 0.4 * a as f64)).collect();
    let mut rng = Lcg(seed + 7);
    let mut h = Matrix::<f64>::new(n, n);
    for q in 0..n {
        for p in 0..=q {
            let g: f64 = (0..ni).map(|i| 2.0 * eri[(p, q, i, i)] - eri[(p, i, i, q)]).sum();
            let x = if p == q { energies[p] } else { 0.05 * rng.next() } - g;
            h[(p, q)] = x;
            h[(q, p)] = x;
        }
    }
    (h, eri)
}

/// F^I = h + sum over the first `ni` orbitals k of 2 (pq|kk) - (pk|kq).
pub fn inactive_fock(h: &Matrix<f64>, eri: &Array4D<f64>, ni: usize) -> Matrix<f64> {
    let n = h.rows();
    let mut f = Matrix::<f64>::new(n, n);
    for q in 0..n {
        for p in 0..n {
            f[(p, q)] = h[(p, q)] + (0..ni).map(|k| 2.0 * eri[(p, q, k, k)] - eri[(p, k, k, q)]).sum::<f64>();
        }
    }
    f
}

/// The integrals in the orbitals `phi' = phi u`.
pub fn rotate(h: &Matrix<f64>, eri: &Array4D<f64>, u: &Matrix<f64>) -> (Matrix<f64>, Array4D<f64>) {
    let n = h.rows();
    let mut rotated = Array4D::<f64>::new(n, n, n, n);
    let mut scratch = Scratch::new((8 * n.pow(4) + 32 * n.pow(3)).div_ceil(1 << 20) + 1, ByteUnit::MiB).unwrap();
    let all = || u.view_columns(0..n);
    eri_ao_to_mo(&mut rotated, eri, [all(), all(), all(), all()], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
    (h.congruence_transform(u), rotated)
}

/// The CASCI roots `roots` of spin (n_alpha - n_beta) / 2 (0 the lowest of that spin) in the active orbitals of
/// `[ni, na, ns]` (inactive doubly occupied): the active-space Fci, each root's CASCI energy (core and inactive energy
/// left out) and vector.
pub fn cas_states(h: &Matrix<f64>, eri: &Array4D<f64>, [ni, na, _]: [usize; 3], n_alpha: usize, n_beta: usize, roots: &[usize]) -> (Fci, Vec<(f64, Vec<f64>)>) {
    let f_inactive = inactive_fock(h, eri, ni);
    let mut h_active = Matrix::<f64>::new(na, na);
    let mut eri_active = Array4D::<f64>::new(na, na, na, na);
    for u in 0..na {
        for t in 0..na {
            h_active[(t, u)] = f_inactive[(ni + t, ni + u)];
            for w in 0..na {
                for v in 0..na {
                    eri_active[(t, u, v, w)] = eri[(ni + t, ni + u, ni + v, ni + w)];
                }
            }
        }
    }
    let electrons = n_alpha + n_beta;
    let active = Fci::new(na, n_alpha, n_beta, &[GasSpace { cumulative_orbitals: na, min_electrons: electrons, max_electrons: electrons }]);
    let (values, vectors) = active.hamiltonian(0.0, &h_active, &eri_active.view()).eigenvectors();
    let s = (n_alpha - n_beta) as f64 / 2.0;
    let of_spin: Vec<usize> = (0..active.len()).filter(|&k| (active.s2(vectors.get_col(k)) - s * (s + 1.0)).abs() < 1e-6).collect();
    let states = roots.iter().map(|&r| (values[of_spin[r]], vectors.get_col(of_spin[r]).to_vec())).collect();
    (active, states)
}

/// The densities of the pair (`bra`, `ket`) of `active` (gamma0 their overlap), with fock4 for the active Fock matrix
/// `f_active` when given.
pub fn pair_densities(active: &Fci, bra: &[f64], ket: &[f64], f_active: Option<&Matrix<f64>>) -> Densities {
    let gamma1 = active.rdm1(bra, ket);
    let mut d = Densities::new(gamma1.rows());
    d.gamma0 = bra.iter().zip(ket).map(|(x, y)| x * y).sum();
    d.gamma1.get_data_mut().copy_from_slice(gamma1.get_data());
    d.gamma2.get_data_mut().copy_from_slice(active.rdm2(bra, ket).get_data());
    d.gamma3.get_data_mut().copy_from_slice(active.rdm3(bra, ket, None::<&Matrix<f64>>).get_data());
    if let Some(f) = f_active {
        d.fock4.get_data_mut().copy_from_slice(active.rdm3(bra, ket, Some(f)).get_data());
    }
    d
}

/// f = F^I + F^A over all orbitals, F^A of the active 1-RDM `gamma1`.
pub fn state_fock(h: &Matrix<f64>, eri: &Array4D<f64>, ni: usize, gamma1: &Matrix<f64>) -> Matrix<f64> {
    let n = h.rows();
    let na = gamma1.rows();
    let mut f = inactive_fock(h, eri, ni);
    for q in 0..n {
        for p in 0..n {
            let mut fa = 0.0;
            for u in 0..na {
                for t in 0..na {
                    let (tt, uu) = (ni + t, ni + u);
                    fa += gamma1[(t, u)] * (eri[(p, q, tt, uu)] - 0.5 * eri[(p, tt, uu, q)]);
                }
            }
            f[(p, q)] += fa;
        }
    }
    f
}

/// The lowest CASCI root of spin (n_alpha - n_beta) / 2 in the active orbitals of `[ni, na, ns]` (inactive doubly
/// occupied): its densities (fock4 left zero), the active-space Fci and the vector, and the Fock matrix f = F^I + F^A
/// over all orbitals.
pub fn cas_state(h: &Matrix<f64>, eri: &Array4D<f64>, spaces: [usize; 3], n_alpha: usize, n_beta: usize) -> (Densities, Fci, Vec<f64>, Matrix<f64>) {
    let (active, mut states) = cas_states(h, eri, spaces, n_alpha, n_beta, &[0]);
    let (_, c) = states.remove(0);
    let d = pair_densities(&active, &c, &c, None);
    let f = state_fock(h, eri, spaces[0], &d.gamma1);
    (d, active, c, f)
}

/// `dyall::ActiveVectors` on the reference: literal E_pq (`Fci::excite`) and its densities.
pub struct ReferenceVectors<'a>(pub &'a Fci);

impl crate::dyall::ActiveVectors for ReferenceVectors<'_> {
    fn local_len(&self) -> usize {
        self.0.len()
    }
    fn singles(&self, x: &[f64], out: &mut [f64]) -> Result<(), String> {
        let (d, n) = (self.0.len(), (out.len() / self.0.len().max(1)).isqrt());
        for q in 0..n {
            for p in 0..n {
                out[(p + n * q) * d..(p + n * q + 1) * d].copy_from_slice(&self.0.excite(p, q, x));
            }
        }
        Ok(())
    }
    fn whole_len(&self) -> usize {
        self.0.len()
    }
    fn rank(&self) -> usize {
        0
    }
    fn ranks(&self) -> usize {
        1
    }
    fn to_whole(&self, local: &[f64], _k: usize, take: &dyn Fn(usize, usize) -> bool, out: &mut [f64]) -> Result<(), String> {
        let d = self.0.len().max(1);
        for (target, (_, source)) in out.chunks_exact_mut(d).zip(local.chunks_exact(d).enumerate().filter(|(k, _)| take(0, *k))) {
            target.copy_from_slice(source);
        }
        Ok(())
    }
    fn singles_of(&self, x: &[f64], pairs: &[usize], out: &mut [f64]) -> Result<(), String> {
        let (d, n) = (self.0.len().max(1), self.0.n_orbitals());
        for (column, &pq) in out.chunks_exact_mut(d).zip(pairs) {
            column.copy_from_slice(&self.0.excite(pq % n, pq / n, x));
        }
        Ok(())
    }
    fn sum(&self, _values: &mut [f64]) -> Result<(), String> {
        Ok(())
    }
}

/// A reference ready for the methods: pseudocanonical orbitals of a CASCI root of a random Hamiltonian with separated
/// spaces, with f_ia set through h_ia (the state does not change): zero, as for a converged CASSCF, or not, as after
/// SA-CASSCF. In those orbitals: the densities (F4 with the diagonal active f), the integral classes, f, the
/// Hamiltonian (h, eri), and the active-space CI with the root's vector.
pub struct Chain {
    /// The densities.
    pub d: Densities,
    /// The integral classes.
    pub classes: crate::integrals::IntegralClasses,
    /// f over the correlated orbitals.
    pub f: Matrix<f64>,
    /// h.
    pub h: Matrix<f64>,
    /// The ERIs.
    pub eri: Array4D<f64>,
    /// The active-space CI.
    pub active: Fci,
    /// The root's vector.
    pub c: Vec<f64>,
}

/// The reference of `Chain` over `[ni, na, ns]` orbitals, with f_ia = `f_ia`.
pub fn chain([ni, na, ns]: [usize; 3], n_alpha: usize, n_beta: usize, seed: u64, f_ia: f64) -> Chain {
    let n = ni + na + ns;
    let (h0, eri0) = separated_hamiltonian([ni, na, ns], seed);
    let (_, _, _, f0) = cas_state(&h0, &eri0, [ni, na, ns], n_alpha, n_beta);
    let (mut h, eri) = rotate(&h0, &eri0, &crate::pseudocanonical::pseudocanonical(&f0, [ni, na, ns]).rotation);
    let (_, _, _, f1) = cas_state(&h, &eri, [ni, na, ns], n_alpha, n_beta);
    for i in 0..ni {
        for a in ni + na..n {
            h[(i, a)] += f_ia - f1[(i, a)];
            h[(a, i)] += f_ia - f1[(a, i)];
        }
    }
    let (mut d, active, c, f) = cas_state(&h, &eri, [ni, na, ns], n_alpha, n_beta);
    let mut f_active = Matrix::<f64>::new(na, na);
    for t in 0..na {
        f_active[(t, t)] = f[(ni + t, ni + t)];
    }
    d.fock4.get_data_mut().copy_from_slice(active.rdm3(&c, &c, Some(&f_active)).get_data());
    let classes = crate::integrals::IntegralClasses::from_dense(ni, na, ns, inactive_fock(&h, &eri, ni), &eri);
    Chain { d, classes, f, h, eri, active, c }
}

/// Dyall's active integrals of (h, eri): the inactive Fock matrix's active block and the active ERIs.
pub fn active_integrals(h: &Matrix<f64>, eri: &Array4D<f64>, [ni, na, _]: [usize; 3]) -> (Matrix<f64>, Array4D<f64>) {
    let f_inactive = inactive_fock(h, eri, ni);
    let (mut k, mut g) = (Matrix::<f64>::new(na, na), Array4D::<f64>::new(na, na, na, na));
    for (column, source) in k.iter_mut().zip(f_inactive.view_columns(ni..ni + na).iter()) {
        column.copy_from_slice(&source[ni..ni + na]);
    }
    for w in 0..na {
        for v in 0..na {
            for u in 0..na {
                g.get_fibre_mut((u, v, w)).copy_from_slice(&eri.get_fibre((ni + u, ni + v, ni + w))[ni..ni + na]);
            }
        }
    }
    (k, g)
}

