// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The right-hand side of each case, V[(label, external)] = <Phi_label,external| H |0>, from the densities, the case's
// metric and the integral classes. Every case is
//
//   V = S^T C + (a one-body part, in A, C and D only),
//
// C the integrals that H|0> puts on the case's own functions: gathered here over the case's active basis and external
// indices (scattered reads by permuted indices), then one product with S. For B, E, F, G, H the coefficient carries a
// factor 1/2 against S, and B and F fold the pairs (x, y), (y, x) of the full sum onto x <= y or x < y. The one-body
// parts use the inactive Fock matrix F^I, and C also sum_y (wy|ya). Checked against <Phi|H|0> of explicit vectors
// (tests).
//
// For a pair of states (bra J, ket I; MS-CASPT2) the same formulas give <Phi^J| H |I>, Phi^J the functions on J, with
// the pair's densities: H|I> = sum_l C_l Phi^I_l + ..., C the same for every state, so V = S C with S the pair's metric
// (S, not its transpose), and the one-body parts read each density bra-side first. Tested for pairs too.

use aedelsten::arrays::matrix::{Factor, Matrix, MatrixTraitMut, MatrixView, MatrixViewMut};

use crate::cases::Case;
use crate::densities::Densities;
use crate::integrals::IntegralClasses;

fn delta(a: usize, b: usize) -> f64 {
    if a == b { 1.0 } else { 0.0 }
}

/// The coefficient of the function with active `label` and external indices `[i, j, a, b]` in the part of H|0> that
/// lies in `case`, against our (Gram) metric.
fn coefficient(case: Case, g: &IntegralClasses, label: [usize; 3], [i, j, a, b]: [usize; 4]) -> f64 {
    let [x, y, z] = label;
    let sign = if case.is_minus() { -1.0 } else { 1.0 };
    let plus = !case.is_minus();
    let norm_ij = if plus { 1.0 / (1.0 + delta(i, j)).sqrt() } else { 1.0 };
    let norm_ab = if plus { 1.0 / (1.0 + delta(a, b)).sqrt() } else { 1.0 };
    // The diagonal pair x = y of B+ and F+ stands for one term of the full sum, the others for two.
    let fold = if plus && x == y { 0.5 } else { 1.0 };
    match case {
        Case::A => g.ituv[(i, x, z, y)],
        Case::C => g.atuv[(a, x, z, y)],
        Case::D => {
            let (block, x, y) = (label[0], label[1], label[2]);
            if block == 0 { g.iatu[(i, a, y, x)] } else { g.itua[(i, x, y, a)] }
        }
        Case::BPlus | Case::BMinus => 0.5 * fold * norm_ij * (g.itju[(i, x, j, y)] + sign * g.itju[(i, y, j, x)]),
        Case::FPlus | Case::FMinus => 0.5 * fold * norm_ab * (g.atbu(a, x, b, y) + sign * g.atbu(a, y, b, x)),
        Case::EPlus | Case::EMinus => 0.5 * norm_ij * (g.aitj[(a, j, x, i)] + sign * g.aitj[(a, i, x, j)]),
        Case::GPlus | Case::GMinus => 0.5 * norm_ab * (g.aibt(a, i, b, x) + sign * g.aibt(b, i, a, x)),
        Case::HPlus | Case::HMinus => 0.5 * norm_ij * norm_ab * (g.aibj(a, i, b, j) + sign * g.aibj(a, j, b, i)),
    }
}

/// The one-body part of V for the function (`label`, `[i, j, a, b]`), zero outside A, C and D.
fn one_body(case: Case, d: &Densities, g: &IntegralClasses, label: [usize; 3], [i, _, a, _]: [usize; 4]) -> f64 {
    let n = g.active;
    let f = |p: usize, q: usize| g.inactive_fock[(p, q)];
    let (act, sec) = (|t: usize| g.inactive + t, |a: usize| g.inactive + g.active + a);
    let g1 = |p: usize, q: usize| d.gamma1[(p, q)];
    let g2 = |p: usize, q: usize, r: usize, s: usize| d.gamma2[(p, r, q, s)]; // the formulas' order, as in overlap.rs
    match case {
        Case::A => {
            let [t, u, v] = label;
            // <bra| E_vu E_it E_wi |ket> = 2 d_tw <E_vu> - <E_vu E_wt>
            (0..n).map(|w| f(i, act(w)) * (2.0 * delta(t, w) * g1(v, u) - g2(v, w, u, t) - delta(w, u) * g1(v, t))).sum()
        }
        Case::C => {
            let [t, u, v] = label;
            (0..n)
                .map(|w| {
                    let exchange: f64 = (0..n).map(|y| g.atuv[(a, y, w, y)]).sum();
                    // <bra| E_vu E_ta E_aw |ket> = <E_vu E_tw>
                    (f(act(w), sec(a)) - exchange) * (g2(v, t, u, w) + delta(u, t) * g1(v, w))
                })
                .sum()
        }
        Case::D => {
            let (block, t, u) = (label[0], label[1], label[2]);
            // <bra| E_ut E_ia E_ai |ket> = 2 <E_ut>, <bra| E_ua E_it E_ai |ket> = -<E_ut>
            (if block == 0 { 2.0 } else { -1.0 }) * f(i, sec(a)) * g1(u, t)
        }
        _ => 0.0,
    }
}

/// The columns `columns` of V of `case` (its rows `case.labels(n)`, its columns the external sets in
/// `Case::external_sets` order), into `out` (labels x columns, overwritten), given the case's metric `s`
/// (`overlap::overlap`). Once per state; the coefficient matrix is allocated here.
pub fn rhs(case: Case, d: &Densities, g: &IntegralClasses, s: &MatrixView<'_, f64>, columns: std::ops::Range<usize>, out: &mut MatrixViewMut<'_, f64>) {
    let labels = case.labels(g.active);
    let (ni, ns) = (g.inactive, g.secondary);
    let mut c = Matrix::<f64>::new(labels.len(), columns.len());
    for (c_col, external) in c.iter_mut().zip(case.external_sets_in(columns.clone(), ni, ns)) {
        for (x, &label) in c_col.iter_mut().zip(&labels) {
            *x = coefficient(case, g, label, external);
        }
    }
    // <Phi_k| H |ket> = sum_l <Phi_k|Phi_l> C_l: S itself, not its transpose (they differ for a pair of states).
    s.matmul_prealloc(&c, out);
    if matches!(case, Case::A | Case::C | Case::D) {
        for (out_col, external) in out.iter_mut().zip(case.external_sets_in(columns, ni, ns)) {
            for (x, &label) in out_col.iter_mut().zip(&labels) {
                *x += one_body(case, d, g, label, external);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array4d::Array4DTrait;
    use aedelsten::arrays::matrix::MatrixTrait;
    use aedelsten::arrays::vector_math;

    use super::*;
    use crate::overlap::overlap;
    use crate::test_support::{function, random_integrals, reference, reference_pair};

    /// Every case's V against `<Phi|H|0>` of its explicit functions, for every external index, with random integrals
    /// over the full space and the inactive Fock matrix they give; for a doublet, a singlet and a triplet reference.
    #[test]
    fn the_rhs_is_h_on_the_reference_projected_on_the_functions() {
        let (ni, na, ns) = (2, 3, 2);
        let n = ni + na + ns;
        for (n_alpha, n_beta, seed) in [(2, 1, 3), (1, 1, 4), (2, 0, 5), (2, 2, 6)] {
            let (d, full, c0) = reference(ni, na, ns, n_alpha, n_beta, seed);
            let (h, eri) = random_integrals(n, seed + 10);
            let hc = full.hamiltonian(0.0, &h, &eri.view()).matvec(&c0);
            let mut fock = h.clone();
            for q in 0..n {
                for p in 0..n {
                    fock[(p, q)] += (0..ni).map(|k| 2.0 * eri[(p, q, k, k)] - eri[(p, k, k, q)]).sum::<f64>();
                }
            }
            let g = IntegralClasses::from_dense(ni, na, ns, fock, &eri);
            for case in Case::ALL {
                let (labels, externals) = (case.labels(na), case.externals(ni, ns));
                let mut s = Matrix::<f64>::new(labels.len(), labels.len());
                overlap(case, &d, &mut s.view_mut());
                let mut v = Matrix::<f64>::new(labels.len(), externals.len());
                rhs(case, &d, &g, &s.view(), 0..externals.len(), &mut v.view_mut());
                // A range of the columns alone: those columns of the whole.
                let middle = externals.len() / 3..(2 * externals.len()).div_ceil(3);
                let mut part = Matrix::<f64>::new(labels.len(), middle.len());
                rhs(case, &d, &g, &s.view(), middle.clone(), &mut part.view_mut());
                for (x, y) in part.get_data().iter().zip(v.view_columns(middle).get_data()) {
                    assert!((x - y).abs() <= 1e-14 * y.abs().max(1.0), "{}: columns of V alone, {x} against {y}", case.name());
                }
                for (col, &[i, j, a, b]) in externals.iter().enumerate() {
                    let global = [i, j, a + ni + na, b + ni + na];
                    for (row, &label) in labels.iter().enumerate() {
                        let explicit = vector_math::dot(&function(&full, &c0, case, label, global, ni), &hc);
                        assert!(
                            (v[(row, col)] - explicit).abs() < 1e-11,
                            "{} ({n_alpha} alpha, {n_beta} beta), label {label:?}, externals {:?}: formula {}, explicit {explicit}",
                            case.name(),
                            [i, j, a, b],
                            v[(row, col)]
                        );
                    }
                }
            }
        }
    }

    /// The transition RHS for MS-CASPT2: with the densities of a pair (bra J, ket I) and the metric built from them, V
    /// is `<Phi^J|H|I>`, Phi^J the case's functions on J, for every case and external index; two random states of a
    /// doublet, a singlet and a triplet space.
    #[test]
    fn the_rhs_of_a_pair_is_h_on_the_ket_projected_on_the_bras_functions() {
        let (ni, na, ns) = (2, 3, 2);
        let n = ni + na + ns;
        let mut worst: f64 = 0.0;
        for (n_alpha, n_beta, seed) in [(2, 1, 13), (1, 1, 14), (2, 0, 15), (2, 2, 16)] {
            let (d, full, bra, ket) = reference_pair(ni, na, ns, n_alpha, n_beta, [seed, seed + 100]);
            let (h, eri) = random_integrals(n, seed + 10);
            let h_ket = full.hamiltonian(0.0, &h, &eri.view()).matvec(&ket);
            let mut fock = h.clone();
            for q in 0..n {
                for p in 0..n {
                    fock[(p, q)] += (0..ni).map(|k| 2.0 * eri[(p, q, k, k)] - eri[(p, k, k, q)]).sum::<f64>();
                }
            }
            let g = IntegralClasses::from_dense(ni, na, ns, fock, &eri);
            for case in Case::ALL {
                let (labels, externals) = (case.labels(na), case.externals(ni, ns));
                let mut s = Matrix::<f64>::new(labels.len(), labels.len());
                overlap(case, &d, &mut s.view_mut());
                let mut v = Matrix::<f64>::new(labels.len(), externals.len());
                rhs(case, &d, &g, &s.view(), 0..externals.len(), &mut v.view_mut());
                for (col, &[i, j, a, b]) in externals.iter().enumerate() {
                    let global = [i, j, a + ni + na, b + ni + na];
                    for (row, &label) in labels.iter().enumerate() {
                        let explicit = vector_math::dot(&function(&full, &bra, case, label, global, ni), &h_ket);
                        worst = worst.max((v[(row, col)] - explicit).abs());
                        assert!(
                            (v[(row, col)] - explicit).abs() < 1e-11,
                            "{} ({n_alpha} alpha, {n_beta} beta), label {label:?}, externals {:?}: formula {}, explicit {explicit}",
                            case.name(),
                            [i, j, a, b],
                            v[(row, col)]
                        );
                    }
                }
            }
        }
        assert!(worst < 1e-11);
    }
}
