// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The metric S of each case (cases.rs) from the densities: S[(row, col)] = <Phi_row|Phi_col> over the case's active
// basis, for any one choice of its external indices (the normalization makes it the same for all). The formulas are
// written in the density order below, through accessors, and checked against explicit vectors (tests).
//
// The same formulas give the metric of a pair of states, <Phi^J_row|Phi^I_col> from the densities of (bra J, ket I),
// once the density-free terms (B, E, H) carry gamma0 = <J|I> (tested).
//
// The formulas' densities: Gamma_{ijkl} = <a+_i a+_j a_l a_k> (gamma2[(i, k, j, l)]), Gamma_{ijklmn} = <a+_i a+_j
// a+_k a_n a_m a_l> (gamma3[(i, l, j, m, k, n)]), Gamma_{ij} = gamma1[(i, j)]. S is the Gram matrix itself, the
// factor of each case (1, 2 or 6; 4 and 12 for H) included.
//
// Cost: O(n^6) for A and C (n^3 x n^3), less for the rest; once per state.

use aedelsten::arrays::matrix::{MatrixTraitMut, MatrixViewMut};

use crate::cases::Case;
use crate::densities::{DensityAccess, Densities};

fn delta(a: usize, b: usize) -> f64 {
    if a == b { 1.0 } else { 0.0 }
}

/// `<Phi_row|Phi_col>` for the active labels `row` and `col` of `case`.
pub(crate) fn element<D: DensityAccess + ?Sized>(case: Case, d: &D, row: [usize; 3], col: [usize; 3]) -> f64 {
    let g1 = |p: usize, q: usize| d.gamma1(p, q);
    let g2 = |i: usize, j: usize, k: usize, l: usize| d.gamma2(i, k, j, l);
    let g3 = |i: usize, j: usize, k: usize, l: usize, m: usize, n: usize| d.gamma3(i, l, j, m, k, n);
    let [x, y, z] = row;
    let [t, u, v] = col;
    match case {
        Case::A => {
            -g3(z, t, u, y, x, v) + 2.0 * delta(t, x) * g2(z, u, y, v)
                - delta(u, y) * g2(t, z, x, v)
                - delta(t, y) * g2(z, u, x, v)
                - delta(u, x) * g2(z, t, y, v)
                + (2.0 * delta(t, x) * delta(u, y) - delta(u, x) * delta(t, y)) * g1(z, v)
        }
        Case::C => {
            g3(z, x, u, y, t, v) + delta(u, y) * g2(x, z, t, v) + delta(x, y) * g2(z, u, t, v) + delta(u, t) * g2(z, x, y, v)
                + delta(u, t) * delta(x, y) * g1(z, v)
        }
        Case::D => {
            // row [block, x, y], col [block, t, u]
            let ([e, x, y], [b, t, u]) = (row, col);
            match (e, b) {
                (0, 0) => 2.0 * g2(y, t, x, u) + 2.0 * delta(t, x) * g1(y, u),
                (1, 1) => -g2(y, t, u, x) + 2.0 * delta(t, x) * g1(y, u),
                _ => -g2(y, t, x, u) - delta(t, x) * g1(y, u),
            }
        }
        Case::BPlus | Case::BMinus => {
            let ([x, y, _], [t, u, _]) = (row, col);
            let s = if case.is_minus() { -1.0 } else { 1.0 };
            let k = if case.is_minus() { 3.0 } else { 1.0 };
            2.0 * (g2(u, t, y, x) + s * g2(u, t, x, y) + 2.0 * k * d.gamma0() * (delta(u, y) * delta(t, x) + s * delta(u, x) * delta(t, y))
                - k * (delta(u, y) * g1(t, x) + delta(t, x) * g1(u, y))
                - s * k * (delta(u, x) * g1(t, y) + delta(t, y) * g1(u, x)))
        }
        Case::FPlus | Case::FMinus => {
            let ([x, y, _], [t, u, _]) = (row, col);
            let s = if case.is_minus() { -1.0 } else { 1.0 };
            2.0 * (g2(y, x, u, t) + s * g2(y, x, t, u))
        }
        Case::EPlus | Case::EMinus => {
            let (u, t) = (row[0], col[0]);
            (if case.is_minus() { 6.0 } else { 2.0 }) * (2.0 * delta(t, u) * d.gamma0() - g1(t, u))
        }
        Case::GPlus | Case::GMinus => {
            let (u, t) = (row[0], col[0]);
            (if case.is_minus() { 6.0 } else { 2.0 }) * g1(u, t)
        }
        Case::HPlus => 4.0 * d.gamma0(),
        Case::HMinus => 12.0 * d.gamma0(),
    }
}

/// The metric of `case` over its active basis `case.labels(n)`, into `out` (square, of that length; overwritten).
pub fn overlap(case: Case, d: &Densities, out: &mut MatrixViewMut<'_, f64>) {
    let labels = case.labels(d.n_active());
    for (out_col, &col) in out.iter_mut().zip(&labels) {
        for (s, &row) in out_col.iter_mut().zip(&labels) {
            *s = element(case, d, row, col);
        }
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixView};

    use super::*;
    use crate::test_support::{function, reference};

    /// Every case's metric against the Gram matrix of its explicit functions, for distinct external indices and, in
    /// the + cases, coinciding ones; for a doublet, a singlet and a triplet reference.
    #[test]
    fn the_metrics_are_the_gram_matrices_of_the_functions() {
        let (ni, na, ns) = (2, 3, 2);
        for (n_alpha, n_beta, seed) in [(2, 1, 3), (1, 1, 4), (2, 0, 5), (2, 2, 6)] {
            let (d, full, c0) = reference(ni, na, ns, n_alpha, n_beta, seed);
            let (s0, s1) = (ni + na, ni + na + 1);
            for case in Case::ALL {
                let labels = case.labels(na);
                let m = labels.len();
                let mut s = Matrix::<f64>::new(m, m);
                overlap(case, &d, &mut s.view_mut());
                let mut externals = vec![[0, 1, s0, s1]];
                if !case.is_minus() {
                    externals.extend([[0, 0, s0, s1], [0, 1, s0, s0], [1, 1, s1, s1]]);
                }
                for external in externals {
                    let columns: Vec<f64> = labels.iter().flat_map(|&l| function(&full, &c0, case, l, external, ni)).collect();
                    let phi = MatrixView::new(full.len(), m, &columns);
                    let gram = phi.view_transposed().matmul(&phi);
                    for (k, (a, b)) in s.get_data().iter().zip(gram.get_data()).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-12,
                            "{} ({n_alpha} alpha, {n_beta} beta), externals {external:?}, element ({}, {}): formula {a}, explicit {b}",
                            case.name(),
                            k % m,
                            k / m
                        );
                    }
                }
            }
        }
    }

    /// The metric of a pair (bra J, ket I; MS-CASPT2): `<Phi^J_row|Phi^I_col>`, the case's functions on J and on I,
    /// from the pair's densities; two random, non-orthogonal states, so the density-free terms (gamma0) count. Every
    /// failing case is listed.
    #[test]
    fn the_metric_of_a_pair_is_the_overlap_of_the_two_states_functions() {
        let (ni, na, ns) = (2, 3, 2);
        let mut failures = Vec::new();
        for (n_alpha, n_beta, seed) in [(2, 1, 23), (1, 1, 24), (2, 0, 25), (2, 2, 26)] {
            let (d, full, bra, ket) = crate::test_support::reference_pair(ni, na, ns, n_alpha, n_beta, [seed, seed + 100]);
            let (s0, s1) = (ni + na, ni + na + 1);
            for case in Case::ALL {
                let labels = case.labels(na);
                let m = labels.len();
                let mut s = Matrix::<f64>::new(m, m);
                overlap(case, &d, &mut s.view_mut());
                let external = [0, 1, s0, s1];
                let on = |c: &[f64]| -> Vec<f64> { labels.iter().flat_map(|&l| function(&full, c, case, l, external, ni)).collect() };
                let (pb, pk) = (on(&bra), on(&ket));
                let explicit = MatrixView::new(full.len(), m, &pb).view_transposed().matmul(&MatrixView::new(full.len(), m, &pk));
                let (mut direct, mut transposed): (f64, f64) = (0.0, 0.0);
                for c in 0..m {
                    for r in 0..m {
                        direct = direct.max((s[(r, c)] - explicit[(r, c)]).abs());
                        transposed = transposed.max((s[(c, r)] - explicit[(r, c)]).abs());
                    }
                }
                if direct > 1e-12 {
                    failures.push(format!("{} ({n_alpha}a {n_beta}b): off by {direct:.1e} (transposed: {transposed:.1e})", case.name()));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
