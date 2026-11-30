// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The couplings between cases in CASPT2's zeroth-order Hamiltonian: in pseudocanonical orbitals F's only off-diagonal
// elements are f_kw (inactive-active), f_wc (active-secondary) and f_kc (inactive-secondary). Each coupling joins two
// cases X and Y through one of them:
//
//   <Phi^X_row,eX| F |Phi^Y_col,eY> = sum over the connections (eX, eY, orbital, coefficient) of
//                                     coefficient * sum_w f(w, orbital) T_w[(row, col)]
//
// with T_w an active-space tensor (one for each of A-D, C-D, A-B, C-F, B-E, F-G, D-E, D-G, E-H, G-H: many are
// elements of the metrics with w put in, the rest a few densities) and the connections the external deltas and
// normalizations of the functions; f(w, k) = f_kw, f(w, c) = f_wc. The couplings through f_kc (they vanish for
// converged single-state CASSCF orbitals, not for a state-specific Fock matrix after SA-CASSCF): f_kc raises (holes,
// particles) by one each, so A-E, C-G and D-H, and since E_kc annihilates the empty secondary c on |0>, a commutator
// chain gives
//
//   sum f_kc E_kc E+-_{t,ij,a}|0> = (f_ja E_ti +- f_ia E_tj)|0>  (x 3 for -, / sqrt(1 + d_ij) for +),
//   sum f_kc E_kc G+-_{t,i,ab}|0> = (f_ia E_bt +- f_ib E_at)|0>  (x 3 for -, / sqrt(1 + d_ab) for +),
//   sum f_kc E_kc H+-_{ij,ab}|0>  = (f_jb E_ai + f_ia E_bj +- f_ja E_bi +- f_ib E_aj)|0>  (x 3 for -, / norm for +),
//
// whose overlaps with A, C and D are a single density term each (`external_element`): no sum over w, the Fock
// element is in the connection's coefficient (`Via::InactiveSecondary`, orbital = k + n_inactive c). All of it is
// checked against the explicit matrix elements of F between the functions of every pair of cases (tests), which also
// shows that nothing else couples. The elements are those of the functions themselves, as `overlap`'s.

use crate::cases::Case;
use crate::densities::Densities;
use crate::overlap;

/// Through which off-diagonal Fock elements a coupling goes: `Inactive` f_kw (the connection's orbital is k),
/// `Secondary` f_wc (the orbital is c), or `InactiveSecondary` f_kc (the orbital is the pair, k + n_inactive c; no w).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Via {
    Inactive,
    Secondary,
    InactiveSecondary,
}

/// The coupling blocks: (X, Y, through which elements).
pub const COUPLINGS: [(Case, Case, Via); 24] = [
    (Case::A, Case::EPlus, Via::InactiveSecondary),
    (Case::A, Case::EMinus, Via::InactiveSecondary),
    (Case::C, Case::GPlus, Via::InactiveSecondary),
    (Case::C, Case::GMinus, Via::InactiveSecondary),
    (Case::D, Case::HPlus, Via::InactiveSecondary),
    (Case::D, Case::HMinus, Via::InactiveSecondary),
    (Case::A, Case::D, Via::Secondary),
    (Case::C, Case::D, Via::Inactive),
    (Case::A, Case::BPlus, Via::Inactive),
    (Case::A, Case::BMinus, Via::Inactive),
    (Case::C, Case::FPlus, Via::Secondary),
    (Case::C, Case::FMinus, Via::Secondary),
    (Case::BPlus, Case::EPlus, Via::Secondary),
    (Case::BMinus, Case::EMinus, Via::Secondary),
    (Case::FPlus, Case::GPlus, Via::Inactive),
    (Case::FMinus, Case::GMinus, Via::Inactive),
    (Case::D, Case::EPlus, Via::Inactive),
    (Case::D, Case::EMinus, Via::Inactive),
    (Case::D, Case::GPlus, Via::Secondary),
    (Case::D, Case::GMinus, Via::Secondary),
    (Case::EPlus, Case::HPlus, Via::Secondary),
    (Case::EMinus, Case::HMinus, Via::Secondary),
    (Case::GPlus, Case::HPlus, Via::Inactive),
    (Case::GMinus, Case::HMinus, Via::Inactive),
];

fn delta(a: usize, b: usize) -> f64 {
    if a == b { 1.0 } else { 0.0 }
}

/// The active part of a coupling through f_kc (`Via::InactiveSecondary`): `row` a label of x (A, C or D), `col` of y
/// (E, G or H): the overlap of x's function with `E_ti|0>`, `E_bt|0>` or `E_ai|0>` (module comment), without its
/// external deltas.
pub fn external_element(x: Case, d: &Densities, row: [usize; 3], col: [usize; 3]) -> f64 {
    let g1 = |p: usize, q: usize| d.gamma1[(p, q)];
    let g2 = |p: usize, q: usize, r: usize, s: usize| d.gamma2[(p, q, r, s)]; // our pair order
    let t = col[0];
    match x {
        // <A_xyz,l| E_ti |0> = d_li (2 d_xt gamma_zy - Gamma2(zy,tx) - d_yt gamma_zx)
        Case::A => {
            let [x, y, z] = row;
            2.0 * delta(x, t) * g1(z, y) - g2(z, y, t, x) - delta(y, t) * g1(z, x)
        }
        // <C_xyz,d| E_bt |0> = d_db (Gamma2(zy,xt) + d_xy gamma_zt)
        Case::C => {
            let [x, y, z] = row;
            g2(z, y, x, t) + delta(x, y) * g1(z, t)
        }
        // <D1_xy,(l,d)| E_ai |0> = 2 d_li d_da gamma_yx, <D2 ...> = - d_li d_da gamma_yx
        Case::D => {
            let [b, x, y] = row;
            (if b == 0 { 2.0 } else { -1.0 }) * g1(y, x)
        }
        _ => unreachable!("no inactive-secondary coupling from {x:?}"),
    }
}

/// `T_w[(row, col)]` of the coupling (x, y): `row` a label of x, `col` of y.
pub fn active_element(x: Case, y: Case, d: &Densities, w: usize, row: [usize; 3], col: [usize; 3]) -> f64 {
    let g1 = |p: usize, q: usize| d.gamma1[(p, q)];
    let g2 = |i: usize, j: usize, k: usize, l: usize| d.gamma2[(i, k, j, l)]; // the formulas' order, as in overlap.rs
    let s = |case: Case, r: [usize; 3], c: [usize; 3]| overlap::element(case, d, r, c);
    let minus = y.is_minus();
    let sign = if minus { -1.0 } else { 1.0 };
    match (x, y) {
        (Case::A, Case::D) => {
            let [b, t, u] = col;
            if b == 0 { s(Case::A, row, [w, t, u]) } else { s(Case::A, row, [t, w, u]) }
        }
        (Case::C, Case::D) => {
            let ([x, y, z], [b, t, u]) = (row, col);
            if b == 0 {
                -s(Case::C, row, [w, t, u])
            } else {
                2.0 * delta(t, w) * (g2(z, x, y, u) + delta(x, y) * g1(z, u)) + delta(t, u) * (g2(z, x, y, w) + delta(x, y) * g1(z, w))
                    - s(Case::C, row, [u, t, w])
            }
        }
        (Case::A, _) => {
            let ([x, y, z], [t, u, _]) = (row, col);
            let k = if minus { 3.0 } else { 1.0 };
            2.0 * k * (delta(t, w) * delta(u, x) + sign * delta(u, w) * delta(t, x)) * g1(z, y)
                - k * delta(t, w) * (g2(z, u, y, x) + delta(u, y) * g1(z, x))
                - sign * k * delta(u, w) * (g2(z, t, y, x) + delta(t, y) * g1(z, x))
                - s(Case::A, row, [u, t, w])
                - sign * s(Case::A, row, [t, u, w])
        }
        (Case::C, _) => {
            let ([x, y, z], [t, u, _]) = (row, col);
            s(Case::C, row, [u, w, t]) + sign * s(Case::C, row, [t, w, u])
                - delta(u, w) * (g2(z, x, y, t) + delta(x, y) * g1(z, t))
                - sign * delta(t, w) * (g2(z, x, y, u) + delta(x, y) * g1(z, u))
        }
        (Case::BPlus | Case::BMinus, _) => s(x, [row[0], row[1], 0], [col[0], w, 0]),
        (Case::FPlus | Case::FMinus, _) => -sign * s(x, [row[0], row[1], 0], [col[0], w, 0]),
        (Case::D, Case::EPlus | Case::EMinus) => {
            let ([b, x, y], t) = (row, col[0]);
            match (b, minus) {
                (0, _) => 2.0 * delta(t, w) * g1(y, x) - delta(t, x) * g1(y, w) - g2(y, t, x, w),
                (_, false) => g2(y, t, x, w) + g2(y, t, w, x) - delta(t, x) * g1(y, w) - delta(t, w) * g1(y, x),
                (_, true) => (g2(y, t, x, w) - g2(y, t, w, x)) / 3.0 + delta(t, x) * g1(y, w) - delta(t, w) * g1(y, x),
            }
        }
        (Case::D, _) => {
            let ([b, x, y], t) = (row, col[0]);
            match (b, minus) {
                (0, _) => sign * (g2(y, w, x, t) + delta(w, x) * g1(y, t)),
                (_, false) => delta(x, w) * g1(y, t) - g2(y, w, t, x) - g2(y, w, x, t),
                (_, true) => delta(x, w) * g1(y, t) - (g2(y, w, t, x) - g2(y, w, x, t)) / 3.0,
            }
        }
        (Case::EPlus | Case::EMinus, _) => 2.0 * delta(w, row[0]) - g1(w, row[0]),
        (Case::GPlus | Case::GMinus, _) => -g1(row[0], w),
        _ => unreachable!("no coupling between {x:?} and {y:?}"),
    }
}

/// One connection of a coupling: X's external set `ex` (its column in X's V), Y's `ey`, the orbital of the Fock element
/// (numbered within its space), and the coefficient.
#[derive(Debug, Clone, Copy)]
pub struct Connection {
    /// X's external set.
    pub ex: usize,
    /// Y's external set.
    pub ey: usize,
    /// The orbital of the Fock element.
    pub orbital: usize,
    /// The coefficient.
    pub coefficient: f64,
}

/// The connections of the coupling (x, y) over `ni` inactive and `ns` secondary orbitals from Y's columns `columns`
/// (all of them: `0..y.external_count(ni, ns)`), handed to `visit` one by one as they are made from the external
/// indices (`Case::external_index`), Y's external sets in order: no table is kept, nothing is allocated.
pub fn for_each_connection(x: Case, y: Case, ni: usize, ns: usize, columns: std::ops::Range<usize>, mut visit: impl FnMut(Connection)) {
    let sign = if y.is_minus() { -1.0 } else { 1.0 };
    let norm = |p: usize, q: usize| if y.is_minus() { 1.0 } else { 1.0 / (1.0 + delta(p, q)).sqrt() };
    let spin = |plus: f64, minus: f64| if y.is_minus() { minus } else { plus };
    let mut push = |ex: [usize; 4], ey: usize, orbital: usize, coefficient: f64| {
        visit(Connection { ex: x.external_index(ex, ni), ey, orbital, coefficient });
    };
    let pair = |k: usize, c: usize| k + ni * c;
    let factor = spin(1.0, 3.0);
    for (ey, [i, j, a, b]) in columns.clone().zip(y.external_sets_in(columns, ni, ns)) {
        match (x, y) {
            // Through f_kc: the terms of the module comment, f_ja E_ti +- f_ia E_tj and so on.
            (Case::A, Case::EPlus | Case::EMinus) => {
                push([i, 0, 0, 0], ey, pair(j, a), factor * norm(i, j));
                push([j, 0, 0, 0], ey, pair(i, a), sign * factor * norm(i, j));
            }
            (Case::C, Case::GPlus | Case::GMinus) => {
                push([0, 0, b, 0], ey, pair(i, a), factor * norm(a, b));
                push([0, 0, a, 0], ey, pair(i, b), sign * factor * norm(a, b));
            }
            (Case::D, Case::HPlus | Case::HMinus) => {
                let k = factor * norm(i, j) * norm(a, b);
                push([i, 0, a, 0], ey, pair(j, b), k);
                push([j, 0, b, 0], ey, pair(i, a), k);
                push([i, 0, b, 0], ey, pair(j, a), sign * k);
                push([j, 0, a, 0], ey, pair(i, b), sign * k);
            }
            (Case::A, Case::D) => push([i, 0, 0, 0], ey, a, 1.0),
            (Case::C, Case::D) => push([0, 0, a, 0], ey, i, 1.0),
            (Case::A, _) => {
                push([j, 0, 0, 0], ey, i, norm(i, j));
                push([i, 0, 0, 0], ey, j, sign * norm(i, j));
            }
            (Case::C, _) => {
                push([0, 0, b, 0], ey, a, norm(a, b));
                push([0, 0, a, 0], ey, b, sign * norm(a, b));
            }
            (Case::BPlus | Case::BMinus, _) => push([i, j, 0, 0], ey, a, 1.0),
            (Case::FPlus | Case::FMinus, _) => push([0, 0, a, b], ey, i, 1.0),
            (Case::D, Case::EPlus | Case::EMinus) => {
                let k = spin(1.0, 3.0) * norm(i, j);
                push([j, 0, a, 0], ey, i, k);
                push([i, 0, a, 0], ey, j, sign * k);
            }
            (Case::D, _) => {
                let k = spin(1.0, 3.0) * norm(a, b);
                push([i, 0, b, 0], ey, a, k);
                push([i, 0, a, 0], ey, b, sign * k);
            }
            (Case::EPlus | Case::EMinus, _) => {
                let k = spin(2.0, 6.0) * norm(a, b);
                push([i, j, b, 0], ey, a, k);
                push([i, j, a, 0], ey, b, sign * k);
            }
            (Case::GPlus | Case::GMinus, _) => {
                let k = spin(2.0, 6.0) * norm(i, j);
                push([i, 0, a, b], ey, j, k);
                push([j, 0, a, b], ey, i, sign * k);
            }
            _ => unreachable!("no coupling between {x:?} and {y:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array4d::{Array4D, Array4DTrait};
    use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixView};

    use super::*;
    use crate::test_support::{function, reference, Lcg};

    /// For every pair of cases, the matrix of F's inactive-active, active-secondary and inactive-secondary elements
    /// (random, symmetric) between their explicit functions, against the couplings (zero where there is none).
    #[test]
    fn the_couplings_are_the_fock_matrix_elements_between_the_functions() {
        let (ni, na, ns) = (2, 3, 2);
        let n = ni + na + ns;
        for (n_alpha, n_beta, seed) in [(2, 1, 3), (1, 1, 4), (2, 0, 5), (2, 2, 6)] {
            let (d, full, c0) = reference(ni, na, ns, n_alpha, n_beta, seed);
            let mut rng = Lcg(seed + 20);
            let mut f = Matrix::<f64>::new(n, n);
            for k in 0..ni {
                for w in ni..ni + na {
                    let v = rng.next();
                    (f[(k, w)], f[(w, k)]) = (v, v);
                }
            }
            for w in ni..ni + na {
                for c in ni + na..n {
                    let v = rng.next();
                    (f[(w, c)], f[(c, w)]) = (v, v);
                }
            }
            for k in 0..ni {
                for c in ni + na..n {
                    let v = rng.next();
                    (f[(k, c)], f[(c, k)]) = (v, v);
                }
            }
            let f_operator = full.hamiltonian(0.0, &f, &Array4D::<f64>::new(n, n, n, n).view());
            let fock = |via: Via, w: usize, orbital: usize| match via {
                Via::Inactive => f[(orbital, ni + w)],
                Via::Secondary => f[(ni + w, ni + na + orbital)],
                Via::InactiveSecondary => f[(orbital % ni, ni + na + orbital / ni)],
            };
            let functions = |case: Case| -> (Vec<f64>, usize) {
                let mut columns = Vec::new();
                let mut count = 0;
                for [i, j, a, b] in case.externals(ni, ns) {
                    for label in case.labels(na) {
                        columns.extend(function(&full, &c0, case, label, [i, j, a + ni + na, b + ni + na], ni));
                        count += 1;
                    }
                }
                (columns, count)
            };
            for x in Case::ALL {
                let (phi_x, mx) = functions(x);
                let phi_x = MatrixView::new(full.len(), mx, &phi_x);
                let fx = phi_x.view_transposed().matmul(&f_operator);
                for y in Case::ALL {
                    if x == y {
                        continue;
                    }
                    let (phi_y, my) = functions(y);
                    let explicit = fx.matmul(&MatrixView::new(full.len(), my, &phi_y));
                    // The couplings' prediction, in the same order (external sets slowest, labels fastest).
                    let (lx, ly) = (x.labels(na), y.labels(na));
                    let mut predicted = Matrix::<f64>::new(mx, my);
                    let found = COUPLINGS.iter().find(|(p, q, _)| (*p, *q) == (x, y) || (*p, *q) == (y, x));
                    if let Some(&(p, q, via)) = found {
                        for_each_connection(p, q, ni, ns, 0..q.external_count(ni, ns), |conn| {
                            for (cp, &col) in q.labels(na).iter().enumerate() {
                                for (rp, &row) in p.labels(na).iter().enumerate() {
                                    let value: f64 = match via {
                                        Via::InactiveSecondary => fock(via, 0, conn.orbital) * external_element(p, &d, row, col),
                                        _ => (0..na).map(|w| fock(via, w, conn.orbital) * active_element(p, q, &d, w, row, col)).sum(),
                                    };
                                    let (r, c) = (conn.ex * p.labels(na).len() + rp, conn.ey * q.labels(na).len() + cp);
                                    if p == x {
                                        predicted[(r, c)] += conn.coefficient * value;
                                    } else {
                                        predicted[(c, r)] += conn.coefficient * value;
                                    }
                                }
                            }
                        });
                    }
                    for c in 0..my {
                        for r in 0..mx {
                            assert!(
                                (predicted[(r, c)] - explicit[(r, c)]).abs() < 1e-11,
                                "{}-{} ({n_alpha} alpha, {n_beta} beta), x label {:?} set {}, y label {:?} set {}: couplings {}, explicit {}",
                                x.name(),
                                y.name(),
                                lx[r % lx.len()],
                                r / lx.len(),
                                ly[c % ly.len()],
                                c / ly.len(),
                                predicted[(r, c)],
                                explicit[(r, c)]
                            );
                        }
                    }
                }
            }
        }
    }
}
