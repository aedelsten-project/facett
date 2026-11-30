// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// H among an explicit set of determinants, by the Slater-Condon rules on the strings' bit masks:
// the matrix the explicit-subspace guess diagonalizes (`CiHamiltonian::explicit_subspace`). The CSF
// engine uses it too, for the determinants of the configurations it selects.
//
// A determinant is (alpha string, beta string), written as all alpha creators then all beta
// creators, each ascending (the engines' convention). With
// `H = core + sum h_pq E_pq + 1/2 sum (pq|rs) (E_pq E_rs - delta_qr E_ps)`:
// - same determinant: core + sum_p h_pp + sum over same-spin pairs p < q of (pp|qq) - (pq|qp)
//   + sum over opposite-spin pairs of (pp|qq);
// - one spin replaces q by p: sign [h_pq + sum_r (pq|rr) - (pr|rq) over the other electrons r of
//   that spin + sum_r (pq|rr) over the electrons of the other spin];
// - one spin replaces q > s by p > r: sign [(pq|rs) - (ps|rq)], the sign that of
//   a+_p a+_r a_s a_q on the string;
// - each spin replaces one (alpha q by p, beta s by r): sign_alpha sign_beta (pq|rs) (a pair of
//   beta operators passes the alpha creators with no sign).
// Anything further apart is zero. Cost: O(n^2) per pair at most, for a few hundred determinants.

use aedelsten::arrays::matrix::{Matrix, MatrixTraitMut};

use super::strings::{apply, excite};

/// The integrals the rules read: core energy, h (n x n, column-major) and the ERIs
/// (`eri[p + n (q + n (r + n s))] = (pq|rs)`).
pub(crate) struct Integrals<'a> {
    pub(crate) core: f64,
    pub(crate) h: &'a [f64],
    pub(crate) eri: &'a [f64],
    pub(crate) n: usize,
}

impl Integrals<'_> {
    #[inline]
    fn h(&self, p: usize, q: usize) -> f64 {
        self.h[p + self.n * q]
    }

    #[inline]
    fn g(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let n = self.n;
        self.eri[p + n * (q + n * (r + n * s))]
    }
}

/// The set bits of `mask`, ascending.
fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let p = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(p)
    })
}

fn diagonal(ints: &Integrals<'_>, alpha: u64, beta: u64) -> f64 {
    let mut e = ints.core;
    for string in [alpha, beta] {
        for p in bits(string) {
            e += ints.h(p, p);
            for q in bits(string & ((1u64 << p) - 1)) {
                e += ints.g(p, p, q, q) - ints.g(p, q, q, p);
            }
        }
    }
    for p in bits(alpha) {
        for q in bits(beta) {
            e += ints.g(p, p, q, q);
        }
    }
    e
}

/// `<target| H |source>` for strings of one spin with `target = source - q + p`, the other spin's
/// string `other` unchanged: h_pq in the mean field of the other electrons of this spin and of
/// the other spin, times the sign of a+_p a_q on `source`.
fn single(ints: &Integrals<'_>, source: u64, p: usize, q: usize, other: u64) -> f64 {
    let (_, sign) = excite(source, p, q).expect("a single replacement");
    let mut value = ints.h(p, q);
    for r in bits(source & !(1u64 << q)) {
        value += ints.g(p, q, r, r) - ints.g(p, r, r, q);
    }
    for r in bits(other) {
        value += ints.g(p, q, r, r);
    }
    sign * value
}

/// `<target| H |source>` for single-spin strings differing in two electrons.
fn double(ints: &Integrals<'_>, source: u64, target: u64) -> f64 {
    let removed = source & !target;
    let added = target & !source;
    let (s, q) = (removed.trailing_zeros() as usize, 63 - removed.leading_zeros() as usize);
    let (r, p) = (added.trailing_zeros() as usize, 63 - added.leading_zeros() as usize);
    // a+_p a+_r a_s a_q, applied right to left.
    let (x, s1) = apply(source, q, false).expect("occupied");
    let (x, s2) = apply(x, s, false).expect("occupied");
    let (x, s3) = apply(x, r, true).expect("empty");
    let (_, s4) = apply(x, p, true).expect("empty");
    s1 * s2 * s3 * s4 * (ints.g(p, q, r, s) - ints.g(p, s, r, q))
}

/// `<I| H |J>`.
pub(crate) fn matrix_element(ints: &Integrals<'_>, (alpha_i, beta_i): (u64, u64), (alpha_j, beta_j): (u64, u64)) -> f64 {
    let da = (alpha_i ^ alpha_j).count_ones() / 2;
    let db = (beta_i ^ beta_j).count_ones() / 2;
    match (da, db) {
        (0, 0) => diagonal(ints, alpha_j, beta_j),
        (1, 0) => {
            let (q, p) = ((alpha_j & !alpha_i).trailing_zeros() as usize, (alpha_i & !alpha_j).trailing_zeros() as usize);
            single(ints, alpha_j, p, q, beta_j)
        }
        (0, 1) => {
            let (q, p) = ((beta_j & !beta_i).trailing_zeros() as usize, (beta_i & !beta_j).trailing_zeros() as usize);
            single(ints, beta_j, p, q, alpha_j)
        }
        (2, 0) => double(ints, alpha_j, alpha_i),
        (0, 2) => double(ints, beta_j, beta_i),
        (1, 1) => {
            let (q, p) = ((alpha_j & !alpha_i).trailing_zeros() as usize, (alpha_i & !alpha_j).trailing_zeros() as usize);
            let (s, r) = ((beta_j & !beta_i).trailing_zeros() as usize, (beta_i & !beta_j).trailing_zeros() as usize);
            let (_, sign_alpha) = excite(alpha_j, p, q).expect("a single replacement");
            let (_, sign_beta) = excite(beta_j, r, s).expect("a single replacement");
            sign_alpha * sign_beta * ints.g(p, q, r, s)
        }
        _ => 0.0,
    }
}

/// H among `dets`, column-major (`out[(i, j)] = <i| H |j>`).
pub(crate) fn hamiltonian_block(ints: &Integrals<'_>, dets: &[(u64, u64)]) -> Matrix<f64> {
    let mut out = Matrix::<f64>::new(dets.len(), dets.len());
    for (column, &j) in out.iter_col_mut().zip(dets) {
        for (x, &i) in column.iter_mut().zip(dets) {
            *x = matrix_element(ints, i, j);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixTrait;

    #[test]
    fn set_bits_come_out_ascending() {
        assert_eq!(bits(0b1011_0010).collect::<Vec<_>>(), vec![1, 4, 5, 7]);
    }

    #[test]
    fn the_block_is_symmetric_for_symmetric_integrals() {
        let n = 4;
        let (core, h, eri) = crate::tests::random_hamiltonian(n, 21);
        let ints = Integrals { core, h: h.get_data(), eri: aedelsten::arrays::array4d::Array4DTrait::get_data(&eri), n };
        let dets: Vec<(u64, u64)> = [0b0011u64, 0b0101, 0b1010, 0b1100, 0b0110].iter().flat_map(|&a| [(a, 0b0011u64), (a, 0b1001)]).collect();
        let block = hamiltonian_block(&ints, &dets);
        for i in 0..dets.len() {
            for j in 0..dets.len() {
                assert!((block[(i, j)] - block[(j, i)]).abs() < 1e-12, "({i},{j})");
            }
        }
        let _ = block.rows();
    }
}
