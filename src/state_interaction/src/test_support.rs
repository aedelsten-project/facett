// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Helpers the state-interaction tests share: random active-space integrals with spin-orbit planes, and the
// spin-orbital full CI of H + H_SO over every determinant of every M_s (the oracle of the SO machinery).

use aedelsten::arrays::array4d::Array4D;
use aedelsten::arrays::matrix::{Matrix, SplitComplexMatrix};

pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    pub(crate) fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

/// A core energy, symmetric h, 8-fold symmetric (tu|vw), and three real antisymmetric A^k.
pub(crate) fn integrals(n: usize, seed: u64) -> (f64, Matrix<f64>, Array4D<f64>, [Matrix<f64>; 3]) {
    let mut rng = Rng(seed);
    let mut h = Matrix::<f64>::new(n, n);
    for p in 0..n {
        for q in 0..=p {
            let v = 0.3 * rng.next() + if p == q { -1.0 + 0.5 * p as f64 } else { 0.0 };
            h[(p, q)] = v;
            h[(q, p)] = v;
        }
    }
    let mut eri = Array4D::<f64>::new(n, n, n, n);
    let pair = |p: usize, q: usize| p.max(q) * (p.max(q) + 1) / 2 + p.min(q);
    let n_pairs = n * (n + 1) / 2;
    let mut unique = vec![0.0; n_pairs * n_pairs];
    for x in 0..n_pairs {
        for y in 0..=x {
            let v = 0.1 * rng.next() + if x == y { 0.5 } else { 0.0 };
            unique[x * n_pairs + y] = v;
            unique[y * n_pairs + x] = v;
        }
    }
    for t in 0..n {
        for u in 0..n {
            for v in 0..n {
                for w in 0..n {
                    eri[(t, u, v, w)] = unique[pair(t, u) * n_pairs + pair(v, w)];
                }
            }
        }
    }
    let a = [0, 1, 2].map(|_| {
        let mut m = Matrix::<f64>::new(n, n);
        for p in 0..n {
            for q in 0..p {
                let v = 0.05 * rng.next();
                m[(p, q)] = v;
                m[(q, p)] = -v;
            }
        }
        m
    });
    (0.7, h, eri, a)
}

/// The spin-orbital full CI of `H_sf + H_SO` over every determinant of `n_el` electrons in `n` orbitals (every
/// M_s): spin orbital `t + n s` (s = 0 alpha, 1 beta), determinants as bit strings, operators applied with their
/// fermion signs. The eigenvalues, ascending.
pub(crate) fn spin_orbital_fci(n: usize, n_el: u32, core: f64, h: &Matrix<f64>, eri: &Array4D<f64>, a: &[Matrix<f64>; 3]) -> Vec<f64> {
    let (_, matrix) = spin_orbital_hamiltonian(n, n_el, core, h, eri, a);
    matrix.eigenvalues().to_vec()
}

/// The matrix the full CI above diagonalizes, with its determinants (bit strings: spin orbital `t + n s`, s = 0 alpha,
/// 1 beta), every M_s.
pub(crate) fn spin_orbital_hamiltonian(n: usize, n_el: u32, core: f64, h: &Matrix<f64>, eri: &Array4D<f64>, a: &[Matrix<f64>; 3]) -> (Vec<u64>, SplitComplexMatrix) {
    let dets: Vec<u64> = (0u64..1 << (2 * n)).filter(|d| d.count_ones() == n_el).collect();
    let index: std::collections::HashMap<u64, usize> = dets.iter().enumerate().map(|(i, &d)| (d, i)).collect();
    let annihilate = |d: u64, p: usize| -> Option<(f64, u64)> {
        (d >> p & 1 == 1).then(|| (if (d & ((1 << p) - 1)).count_ones() % 2 == 0 { 1.0 } else { -1.0 }, d & !(1 << p)))
    };
    let create = |d: u64, p: usize| -> Option<(f64, u64)> {
        (d >> p & 1 == 0).then(|| (if (d & ((1 << p) - 1)).count_ones() % 2 == 0 { 1.0 } else { -1.0 }, d | (1 << p)))
    };
    let d = dets.len();
    let (mut re, mut im) = (Matrix::<f64>::new(d, d), Matrix::<f64>::new(d, d));
    // (sigma_k)_{s s'} as (re, im), k = x, y, z.
    let sigma = |k: usize, s: usize, s2: usize| -> (f64, f64) {
        match (k, s, s2) {
            (0, 0, 1) | (0, 1, 0) => (1.0, 0.0),
            (1, 0, 1) => (0.0, -1.0),
            (1, 1, 0) => (0.0, 1.0),
            (2, 0, 0) => (1.0, 0.0),
            (2, 1, 1) => (-1.0, 0.0),
            _ => (0.0, 0.0),
        }
    };
    for (col, &ket) in dets.iter().enumerate() {
        re[(col, col)] += core;
        for (q, s2) in (0..2 * n).map(|q| (q, q / n)) {
            let Some((sq, k1)) = annihilate(ket, q) else { continue };
            for (p, s) in (0..2 * n).map(|p| (p, p / n)) {
                let Some((sp, bra)) = create(k1, p) else { continue };
                let row = index[&bra];
                let (t, u) = (p % n, q % n);
                let sign = sp * sq;
                if s == s2 {
                    re[(row, col)] += sign * h[(t, u)];
                }
                // i sum_k A^k_tu (sigma_k)_{s s2}: i (x + i y) = -y + i x.
                for k in 0..3 {
                    let (xr, xi) = sigma(k, s, s2);
                    re[(row, col)] += sign * a[k][(t, u)] * -xi;
                    im[(row, col)] += sign * a[k][(t, u)] * xr;
                }
            }
        }
        // 1/2 sum (tu|vw) a+_{t s} a+_{v s'} a_{w s'} a_{u s}.
        for (u_, s) in (0..2 * n).map(|q| (q, q / n)) {
            let Some((s1, k1)) = annihilate(ket, u_) else { continue };
            for (w_, s2) in (0..2 * n).map(|q| (q, q / n)) {
                let Some((s2_, k2)) = annihilate(k1, w_) else { continue };
                for v_ in (0..n).map(|v| v + n * s2) {
                    let Some((s3, k3)) = create(k2, v_) else { continue };
                    for t_ in (0..n).map(|t| t + n * s) {
                        let Some((s4, bra)) = create(k3, t_) else { continue };
                        let row = index[&bra];
                        re[(row, col)] += 0.5 * s1 * s2_ * s3 * s4 * eri[(t_ % n, u_ % n, v_ % n, w_ % n)];
                    }
                }
            }
        }
    }
    (dets, SplitComplexMatrix::from_parts(re, im))
}
