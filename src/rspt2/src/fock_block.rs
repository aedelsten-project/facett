// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The zeroth-order Hamiltonian of CASPT2 within each case: with F = sum_pq f_pq E_pq in pseudocanonical orbitals (f
// diagonal within the inactive, active and secondary spaces; orbital energies e_p),
//
//   <Phi_row,ext| F |Phi_col,ext'> = delta_ext,ext' ( F_case[(row, col)] + (2 sum_k e_k + Delta_ext) S_case[(row, col)]
// )
//
// with Delta_ext the external orbital energies the case adds (+ e_a, + e_b for particles, - e_i, - e_j for holes), and
// F_case an active-space matrix from the densities, written in the density order of `overlap`, with the contractions
// of the diagonal active f,
//
//   f1 = sum_x e_x gamma1[(x, x)],   f2[(i, j)] = sum_x e_x gamma2[(i, j, x, x)],
//   f3[ijkl] = sum_x e_x gamma3[(i, k, j, l, x, x)],
//
// and fock4 (computed with the diagonal active f) in the order of the 3-RDM. Like `overlap`'s, F_case's elements are
// those of the functions themselves. The couplings between cases (off-diagonal f) are in `couplings`.
//
// The IPEA shift (G. Ghigo, B. O. Roos, P.-Å. Malmqvist, Chem. Phys. Lett. 396, 142 (2004)) moves an active orbital's
// energy towards -IP when an electron leaves it and towards -EA when one enters it: eps/2 (2 - gamma_tt) per active
// orbital an operator of the function empties, eps/2 gamma_tt per active orbital it fills (read off the operators in
// cases.rs; an orbital both filled and emptied counts twice, as OpenMolcas counts it). As there it is not an
// operator: the sum goes on the diagonal of F_case only, times the function's norm S_case[(row, row)] (so it does not
// depend on how the functions are normalized, but does on the basis `labels` chooses).

use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut};
use aedelsten::arrays::array6d::Array6DTrait;
use aedelsten::arrays::matrix::{Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixViewMut};

use crate::cases::Case;
use crate::densities::Densities;
use crate::overlap;

/// The contractions of the active orbital energies with the densities (module comment), computed once per state.
pub struct FockContractions {
    /// The active orbital energies.
    pub energies: Vec<f64>,
    /// f1 = sum_x e_x gamma1[(x, x)].
    pub f1: f64,
    /// f2[(i, j)] = sum_x e_x gamma2[(i, j, x, x)].
    pub f2: Matrix<f64>,
    /// f3[(i, j, k, l)] = sum_x e_x gamma3[(i, j, k, l, x, x)] (our pair order).
    pub f3: Array4D<f64>,
}

impl FockContractions {
    /// For the active orbital energies `energies` (the diagonal of the pseudocanonical active f).
    pub fn new(d: &Densities, energies: &[f64]) -> FockContractions {
        let n = d.n_active();
        assert_eq!(energies.len(), n, "{n} active orbital energies");
        let mut diagonal = Matrix::<f64>::new(n, n);
        for (x, &e) in energies.iter().enumerate() {
            diagonal[(x, x)] = e;
        }
        let f1 = energies.iter().enumerate().map(|(x, e)| e * d.gamma1[(x, x)]).sum();
        let mut f2 = Matrix::<f64>::new(n, n);
        d.gamma2.view_as_matrix((2, 2)).matvec_prealloc(diagonal.get_data(), f2.get_data_mut());
        let mut f3 = Array4D::<f64>::new(n, n, n, n);
        d.gamma3.view_as_matrix((4, 2)).matvec_prealloc(diagonal.get_data(), f3.get_data_mut());
        FockContractions { energies: energies.to_vec(), f1, f2, f3 }
    }
}

fn delta(a: usize, b: usize) -> f64 {
    if a == b { 1.0 } else { 0.0 }
}

/// `F_case[(row, col)]` for the active labels `row`, `col`.
fn element(case: Case, d: &Densities, c: &FockContractions, row: [usize; 3], col: [usize; 3]) -> f64 {
    let e = |p: usize| c.energies[p];
    let g1 = |p: usize, q: usize| d.gamma1[(p, q)];
    // The formulas' orders (as in overlap.rs): Gamma_{ijkl}, f2, f3[ijkl], fock4[ijklmn].
    let g2 = |i: usize, j: usize, k: usize, l: usize| d.gamma2[(i, k, j, l)];
    let f2 = |i: usize, j: usize| c.f2[(i, j)];
    let f3 = |i: usize, j: usize, k: usize, l: usize| c.f3[(i, k, j, l)];
    let f4 = |i: usize, j: usize, k: usize, l: usize, m: usize, n: usize| d.fock4[(i, l, j, m, k, n)];
    let s = overlap::element(case, d, row, col);
    let [x, y, z] = row;
    let [t, u, v] = col;
    match case {
        Case::A => {
            -f4(z, t, u, y, x, v) + (e(t) + e(u) + e(x) + e(y)) * s + 2.0 * delta(t, x) * (f3(z, u, y, v) - e(t) * g2(z, u, y, v))
                - delta(u, y) * (f3(z, t, v, x) - e(u) * g2(z, t, v, x))
                - delta(t, y) * (f3(z, u, x, v) - e(t) * g2(z, u, x, v))
                - delta(u, x) * (f3(z, t, y, v) - e(u) * g2(z, t, y, v))
                + (2.0 * delta(t, x) * delta(u, y) - delta(u, x) * delta(t, y)) * (f2(z, v) - (e(t) + e(u)) * g1(z, v))
        }
        Case::C => {
            f4(z, x, u, y, t, v) + (e(u) + e(y)) * s + delta(u, y) * (f3(x, z, t, v) - e(u) * g2(x, z, t, v))
                + delta(x, y) * (f3(z, u, t, v) - e(x) * g2(z, u, t, v))
                + delta(u, t) * (f3(z, x, y, v) - e(t) * g2(z, x, y, v))
                + delta(u, t) * delta(x, y) * (f2(z, v) - (e(t) + e(x)) * g1(z, v))
        }
        Case::D => {
            let ([b_row, x, y], [b_col, t, u]) = (row, col);
            let one_body = f2(y, u) - e(t) * g1(y, u);
            (e(x) + e(t)) * s
                + match (b_row, b_col) {
                    (0, 0) => 2.0 * f3(y, t, x, u) + 2.0 * delta(t, x) * one_body,
                    (1, 1) => -f3(y, t, u, x) + 2.0 * delta(t, x) * one_body,
                    _ => -f3(y, t, x, u) - delta(t, x) * one_body,
                }
        }
        Case::BPlus | Case::BMinus => {
            let ([x, y, _], [t, u, _]) = (row, col);
            let sign = if case.is_minus() { -1.0 } else { 1.0 };
            let k = if case.is_minus() { 3.0 } else { 1.0 };
            let pair = c.f1 - e(t) - e(u);
            2.0 * (f3(u, t, y, x) + sign * f3(t, u, y, x) + 2.0 * k * (delta(u, y) * delta(t, x) + sign * delta(u, x) * delta(t, y)) * pair
                - k * (delta(u, y) * (f2(t, x) - e(u) * g1(t, x)) + delta(t, x) * (f2(u, y) - e(t) * g1(u, y)))
                - sign * k * (delta(u, x) * (f2(t, y) - e(u) * g1(t, y)) + delta(t, y) * (f2(u, x) - e(t) * g1(u, x))))
                + (e(t) + e(u) + e(x) + e(y)) * s
        }
        Case::FPlus | Case::FMinus => {
            let ([x, y, _], [t, u, _]) = (row, col);
            let sign = if case.is_minus() { -1.0 } else { 1.0 };
            2.0 * (f3(y, x, u, t) + sign * f3(y, x, t, u))
        }
        Case::EPlus | Case::EMinus => {
            let (u, t) = (row[0], col[0]);
            let factor = if case.is_minus() { 6.0 } else { 2.0 };
            factor * (2.0 * delta(u, t) * (c.f1 + e(t)) - f2(t, u) - (e(t) + e(u)) * g1(u, t))
        }
        Case::GPlus | Case::GMinus => {
            let (u, t) = (row[0], col[0]);
            (if case.is_minus() { 6.0 } else { 2.0 }) * f2(u, t)
        }
        // No active index: F's active part acts on |0> alone, <0|F_act|0> = f1.
        Case::HPlus | Case::HMinus => c.f1 * s,
    }
}

/// The IPEA shift of the function `label` of `case` per unit shift (module comment): the active orbitals its
/// operators fill and empty.
fn ipea_factor(case: Case, d: &Densities, label: [usize; 3]) -> f64 {
    let fill = |t: usize| d.gamma1[(t, t)];
    let empty = |t: usize| 2.0 - d.gamma1[(t, t)];
    let [t, u, v] = label;
    let sum = match case {
        // E_ti E_uv
        Case::A => fill(t) + fill(u) + empty(v),
        // E_at E_uv
        Case::C => empty(t) + fill(u) + empty(v),
        // [d, t, u]: E_ai E_tu or E_ti E_au
        Case::D => {
            let [_, t, u] = label;
            fill(t) + empty(u)
        }
        // E_ti E_uj
        Case::BPlus | Case::BMinus => fill(t) + fill(u),
        // E_at E_bu
        Case::FPlus | Case::FMinus => empty(t) + empty(u),
        // E_ti E_aj
        Case::EPlus | Case::EMinus => fill(t),
        // E_ai E_bt
        Case::GPlus | Case::GMinus => empty(t),
        Case::HPlus | Case::HMinus => 0.0,
    };
    0.5 * sum
}

/// `F_case` over the case's active basis `case.labels(n)`, with the IPEA shift `ipea` (0 for none), into `out`
/// (overwritten).
pub fn fock_block(case: Case, d: &Densities, c: &FockContractions, ipea: f64, out: &mut MatrixViewMut<'_, f64>) {
    let labels = case.labels(d.n_active());
    for (out_col, &col) in out.iter_mut().zip(&labels) {
        for (f, &row) in out_col.iter_mut().zip(&labels) {
            *f = element(case, d, c, row, col);
        }
    }
    if ipea != 0.0 {
        for (k, &label) in labels.iter().enumerate() {
            out[(k, k)] += ipea * ipea_factor(case, d, label) * overlap::element(case, d, label, label);
        }
    }
}

/// `Delta_ext` of `case` for the external indices `[i, j, a, b]` (numbered within their spaces), from the inactive
/// and secondary orbital energies.
pub fn external_energy(case: Case, [i, j, a, b]: [usize; 4], inactive: &[f64], secondary: &[f64]) -> f64 {
    let (holes, particles) = case.external();
    let h = match holes {
        0 => 0.0,
        1 => inactive[i],
        _ => inactive[i] + inactive[j],
    };
    let p = match particles {
        0 => 0.0,
        1 => secondary[a],
        _ => secondary[a] + secondary[b],
    };
    p - h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlap::overlap;
    use crate::test_support::{reference, Lcg};

    /// The IPEA shift changes only the diagonal of F_case, each element by eps/2 times the bracket of its case
    /// (written out here, not from the operators) times the norm. Zero for H only.
    #[test]
    fn the_ipea_shift_is_the_bracket_on_the_diagonal() {
        let (n, eps) = (3, 0.3);
        let (d, _, _) = reference(1, n, 1, 2, 1, 81);
        let mut rng = Lcg(82);
        let energies: Vec<f64> = (0..n).map(|_| rng.next()).collect();
        let c = FockContractions::new(&d, &energies);
        let g = |t: usize| d.gamma1[(t, t)];
        for case in Case::ALL {
            let labels = case.labels(n);
            let m = labels.len();
            let (mut plain, mut shifted, mut s) = (Matrix::<f64>::new(m, m), Matrix::<f64>::new(m, m), Matrix::<f64>::new(m, m));
            fock_block(case, &d, &c, 0.0, &mut plain.view_mut());
            fock_block(case, &d, &c, eps, &mut shifted.view_mut());
            overlap(case, &d, &mut s.view_mut());
            let mut largest: f64 = 0.0;
            for (j, ((plain_col, shifted_col), &[t, u, v])) in plain.iter().zip(shifted.iter()).zip(&labels).enumerate() {
                let bracket = match case {
                    Case::A => 2.0 + g(t) + g(u) - g(v),
                    Case::C => 4.0 - g(t) + g(u) - g(v),
                    Case::D => 2.0 + g(u) - g(v),
                    Case::BPlus | Case::BMinus => g(t) + g(u),
                    Case::FPlus | Case::FMinus => 4.0 - g(t) - g(u),
                    Case::EPlus | Case::EMinus => g(t),
                    Case::GPlus | Case::GMinus => 2.0 - g(t),
                    Case::HPlus | Case::HMinus => 0.0,
                };
                for (k, (p, q)) in plain_col.iter().zip(shifted_col).enumerate() {
                    let expected = if k == j { 0.5 * eps * bracket * s[(j, j)] } else { 0.0 };
                    assert!((q - p - expected).abs() < 1e-12, "{}: ({k}, {j}) shifted by {}, expected {expected}", case.name(), q - p);
                    largest = largest.max((q - p).abs());
                }
            }
            assert_eq!(largest > 1e-3, !matches!(case, Case::HPlus | Case::HMinus), "{}: largest shift {largest}", case.name());
        }
    }
}
