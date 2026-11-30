// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The paired E2 and S2 products from their definitions, in the full determinant space of a small molecule: the oracle
// the CASSCF products are tested against (tests only). With the reference |0> (any normalized state of the full space,
// stationary in the parameters below), a trial vector y (orbital part y_pq over pairs with p the upper orbital:
// inactive < active < secondary; configuration part the state S orthogonal to |0>) and the sign h, E2 is the second
// derivative of the energy of
//
// |psi> = exp(-K) (|0> + C),      K = sum_pq y_pq (E_pq - h E_qp) times 1 (h = +1) or i (h = -1), C = S or i S,
//
// the orbital rotation outside the configuration change (the order that keeps |psi> a CAS state in rotated orbitals): h
// = +1 the real parameters (the energy's Hessian, E+ of the solver), h = -1 the imaginary ones (E-). Expanded to second
// order, with K_h = sum y_pq (E_pq - h E_qp) real and `a = S - K_h |0>`,
//
// 1/2 d^2E = <a| (H - E0) |a> + 2 h <0| (H - E0) (K_h^2 / 2 |0> - K_h S),
//
// whose bilinear form B gives `sigma_h(y)_i = B(e_i, y)` (e_i a unit orbital pair or configuration). The metric is
// `tau_h(y)_i = <0| [q_i, T_h(y)] |0>` with `q_i = E_qp` or `|0><I|` and `T_h(y) = K_h + |S><0| - h |0><S|`; applied to
// a minus vector it is tau_{-1}, its transpose tau_{+1}. Everything is dense vectors over the determinants and the H of
// `ci::reference`.

use aedelsten::arrays::array4d::Array4DView;
use aedelsten::arrays::matrix::{Matrix, MatrixTrait};
use ci::reference::Fci;

/// A trial vector of the oracle: the orbital part as the pairs (p, q) (p upper) and their values, the configuration
/// part as a full-space state.
pub(crate) struct Trial<'t> {
    /// The orbital pairs (p, q), p upper.
    pub pairs: &'t [(usize, usize)],
    /// Their values.
    pub orbital: &'t [f64],
    /// The configuration part, a full-space state.
    pub state: &'t [f64],
}

/// The full determinant space, its H and the reference.
pub(crate) struct Oracle {
    /// The full determinant space.
    pub fci: Fci,
    h: Matrix<f64>,
    /// The reference, over `fci`'s determinants.
    pub zero: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// A row operator: `E_qp` of a pair (p, q), or `|0><I|` of a configuration.
pub(crate) enum Row<'r> {
    Orbital(usize, usize),
    State(&'r [f64]),
}

impl Oracle {
    /// The space of `n_alpha`, `n_beta` electrons in the orbitals of `h` (MO one-electron integrals) and `eri` (MO
    /// `(pq|rs)`), and the reference `zero` (normalized, over `fci`'s determinants).
    pub fn new(h: &Matrix<f64>, eri: &Array4DView<'_, f64>, n_alpha: usize, n_beta: usize, zero: impl FnOnce(&Fci) -> Vec<f64>) -> Oracle {
        let n = h.rows();
        let fci = Fci::new(n, n_alpha, n_beta, &[ci::GasSpace { cumulative_orbitals: n, min_electrons: n_alpha + n_beta, max_electrons: n_alpha + n_beta }]);
        let hamiltonian = fci.hamiltonian(0.0, h, eri);
        let zero = zero(&fci);
        Oracle { fci, h: hamiltonian, zero }
    }

    fn apply_h(&self, v: &[f64]) -> Vec<f64> {
        let n = v.len();
        let mut out = vec![0.0; n];
        for (j, &x) in v.iter().enumerate() {
            if x != 0.0 {
                for (o, hij) in out.iter_mut().zip(&self.h.get_data()[j * n..(j + 1) * n]) {
                    *o += hij * x;
                }
            }
        }
        out
    }

    fn apply_row(&self, row: &Row<'_>, transposed: bool, v: &[f64]) -> Vec<f64> {
        match *row {
            // E_qp, its transpose E_pq.
            Row::Orbital(p, q) => if transposed { self.fci.excite(p, q, v) } else { self.fci.excite(q, p, v) },
            Row::State(state) => {
                let mut out = vec![0.0; v.len()];
                if transposed { axpy(&mut out, dot(&self.zero, v), state) } else { axpy(&mut out, dot(state, v), &self.zero) }
                out
            }
        }
    }

    fn apply_trial(&self, trial: &Trial<'_>, h: f64, transposed: bool, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        // sum y_pq (E_pq - h E_qp); transposed, sum y_pq (E_qp - h E_pq).
        for (&(p, q), &y) in trial.pairs.iter().zip(trial.orbital) {
            let (up, down) = (self.fci.excite(p, q, v), self.fci.excite(q, p, v));
            let (a, b) = if transposed { (&down, &up) } else { (&up, &down) };
            axpy(&mut out, y, a);
            axpy(&mut out, -h * y, b);
        }
        // |S><0| - h |0><S|; transposed, |0><S| - h |S><0|.
        let (on_zero, on_state) = (dot(&self.zero, v), dot(trial.state, v));
        if transposed {
            axpy(&mut out, on_state, &self.zero);
            axpy(&mut out, -h * on_zero, trial.state);
        } else {
            axpy(&mut out, on_zero, trial.state);
            axpy(&mut out, -h * on_state, &self.zero);
        }
        out
    }

    /// `K_h v` of the orbital pairs and values.
    fn apply_rotation(&self, pairs: &[(usize, usize)], values: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        for (&(p, q), &y) in pairs.iter().zip(values) {
            axpy(&mut out, y, &self.fci.excite(p, q, v));
            axpy(&mut out, -h * y, &self.fci.excite(q, p, v));
        }
        out
    }

    /// `(sigma_h(y)_i, tau_h(y)_i)` for every row.
    pub fn products(&self, rows: &[Row<'_>], trial: &Trial<'_>, h: f64) -> Vec<(f64, f64)> {
        let zero = &self.zero;
        let h_zero = self.apply_h(zero);
        let e0 = dot(zero, &h_zero);
        let shifted = |v: &[f64]| {
            let mut out = self.apply_h(v);
            axpy(&mut out, -e0, v);
            out
        };
        // u = (H - E0)|0>; for y: K|0>, a = S - K|0>, (H - E0) a.
        let u = shifted(zero);
        let k_zero = self.apply_rotation(trial.pairs, trial.orbital, h, zero);
        let mut a = trial.state.to_vec();
        axpy(&mut a, -1.0, &k_zero);
        let w = shifted(&a);
        let c_zero = self.apply_trial(trial, h, false, zero);
        let ct_zero = self.apply_trial(trial, h, true, zero);
        rows.iter()
            .map(|row| {
                // The row as a trial: its K and S.
                let (pair, state): (Vec<(usize, usize)>, Vec<f64>) = match *row {
                    Row::Orbital(p, q) => (vec![(p, q)], vec![0.0; zero.len()]),
                    Row::State(state) => (Vec::new(), state.to_vec()),
                };
                let (pair, values) = (&pair[..], &[1.0][..pair.len()]);
                let kz_zero = self.apply_rotation(pair, values, h, zero);
                let mut a_z = state.clone();
                axpy(&mut a_z, -1.0, &kz_zero);
                // (K_z K_y + K_y K_z)/2 |0> - K_z S_y - K_y S_z.
                let mut second = self.apply_rotation(pair, values, h, &k_zero);
                axpy(&mut second, 1.0, &self.apply_rotation(trial.pairs, trial.orbital, h, &kz_zero));
                second.iter_mut().for_each(|x| *x *= 0.5);
                axpy(&mut second, -1.0, &self.apply_rotation(pair, values, h, trial.state));
                axpy(&mut second, -1.0, &self.apply_rotation(trial.pairs, trial.orbital, h, &state));
                let sigma = dot(&a_z, &w) + h * dot(&u, &second);
                let a_zero = self.apply_row(row, false, zero);
                let at_zero = self.apply_row(row, true, zero);
                let tau = dot(&at_zero, &c_zero) - dot(&ct_zero, &a_zero);
                (sigma, tau)
            })
            .collect()
    }
}

impl Oracle {
    /// Half the derivative of `<psi|A|psi>` along each row's real parameter of `|psi> = exp(-K)(|0> + C)`, `A = sum_pq
    /// a_pq E_pq` (a symmetric, in the MO basis): `1/2 <0|[K_i, A]|0>` with `K_i = E_pq - E_qp` for a pair, `<I|A|0>`
    /// for a configuration.
    pub fn gradient(&self, rows: &[Row<'_>], a: &Matrix<f64>) -> Vec<f64> {
        let zero = &self.zero;
        let apply = |v: &[f64]| {
            let mut out = vec![0.0; v.len()];
            for q in 0..a.cols() {
                for p in 0..a.rows() {
                    if a[(p, q)] != 0.0 {
                        axpy(&mut out, a[(p, q)], &self.fci.excite(p, q, v));
                    }
                }
            }
            out
        };
        let a_zero = apply(zero);
        rows.iter()
            .map(|row| match *row {
                // <0|K A|0> - <0|A K|0> = (K^T|0>) . A|0> - A|0> . K|0>, K^T = -K.
                Row::Orbital(p, q) => {
                    let k_zero = self.apply_rotation(&[(p, q)], &[1.0], 1.0, zero);
                    -dot(&k_zero, &a_zero)
                }
                Row::State(state) => dot(state, &a_zero),
            })
            .collect()
    }
}

/// `(pq|rs)` and h in the orbitals `c` (all of them) from the AO ones.
pub(crate) fn mo_integrals(h_ao: &Matrix<f64>, eri: &Array4DView<'_, f64>, c: &Matrix<f64>) -> (Matrix<f64>, aedelsten::arrays::array4d::Array4D<f64>) {
    use aedelsten::arrays::array4d::Array4DTrait;
    use aedelsten::arrays::matrix::{ColumnFactor, Factor};
    let h = c.view_transposed().matmul(&h_ao.matmul(c));
    let (n, m) = (c.rows(), c.cols());
    // One index at a time: (mu nu|la si) -> (p nu|la si) -> ... -> (pq|rs).
    let mut current = eri.get_data().to_vec();
    let mut dims = [n, n, n, n];
    for axis in 0..4 {
        let mut next_dims = dims;
        next_dims[axis] = m;
        let mut next = vec![0.0; next_dims.iter().product()];
        let stride = |d: &[usize; 4], k: usize| d[..k].iter().product::<usize>();
        let (s_old, s_new) = (stride(&dims, axis), stride(&next_dims, axis));
        for (index, &value) in current.iter().enumerate() {
            if value == 0.0 {
                continue;
            }
            let mu = (index / s_old) % dims[axis];
            let rest_low = index % s_old;
            let rest_high = index / (s_old * dims[axis]);
            for p in 0..m {
                next[rest_low + s_new * (p + m * rest_high)] += c[(mu, p)] * value;
            }
        }
        current = next;
        dims = next_dims;
    }
    (h, aedelsten::arrays::array4d::Array4D::new_from_vec(m, m, m, m, current.into_boxed_slice()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf_products::tests::{scf, spins, system, vector};
    use crate::{Exchange, ScfProducts};
    use aedelsten::arrays::array4d::{Array4DTrait, Array4DView};
    use integrals::EriStorage;

    /// For a single determinant the oracle's products over the inactive-secondary pairs are the SCF products of the
    /// spin-summed, unnormalized E_ai: sigma_{+1} = 2 E+ y, sigma_{-1} = 2 E- y, tau = 2 y (restricted, singlet).
    /// Pins the oracle's conventions (h, the sign of B, the metric) against the tested SCF products.
    #[test]
    fn the_oracle_of_a_determinant_is_the_scf_products() {
        let (ctx, integrals) = system("oracle_rhf", EriStorage::Stored, false);
        let result = scf(&ctx, &integrals, false);
        let spins = spins(&result);
        let mut products = ScfProducts::new(&spins, integrals.eri_backend(&ctx, None).unwrap(), Exchange::HARTREE_FOCK, None, None).unwrap();
        let (n_occ, m) = (spins[0].n_occupied, spins[0].orbitals.cols());
        let n_vir = m - n_occ;
        let eri = integrals.dense_eris().unwrap();
        let (h, g) = mo_integrals(&integrals.h1, &eri, spins[0].orbitals);
        let g_view = Array4DView::new(m, m, m, m, g.get_data());
        let oracle = Oracle::new(&h, &g_view, n_occ, n_occ, |fci| {
            let closed = (1u64 << n_occ) - 1;
            let mut zero = vec![0.0; fci.len()];
            zero[fci.position(closed | (closed << m)).unwrap()] = 1.0;
            zero
        });
        // The SCF's parameter order: a + n_vir i.
        let pairs: Vec<(usize, usize)> = (0..n_occ).flat_map(|i| (0..n_vir).map(move |a| (n_occ + a, i))).collect();
        let rows: Vec<Row<'_>> = pairs.iter().map(|&(p, q)| Row::Orbital(p, q)).collect();
        let y = vector(pairs.len(), 0.7);
        let zero_state = vec![0.0; oracle.fci.len()];
        let trial = Trial { pairs: &pairs, orbital: &y, state: &zero_state };
        let (mut plus, mut minus) = (vec![0.0; y.len()], vec![0.0; y.len()]);
        products.products(&y, &y, &mut plus, &mut minus);
        for (h_sign, expected) in [(1.0, &plus), (-1.0, &minus)] {
            for (k, ((sigma, tau), e)) in oracle.products(&rows, &trial, h_sign).iter().zip(expected.iter()).enumerate() {
                assert!((sigma - 2.0 * e).abs() < 1e-9, "h = {h_sign}, {k}: sigma {sigma} against 2 E y {}", 2.0 * e);
                assert!((tau - 2.0 * y[k]).abs() < 1e-12, "h = {h_sign}, {k}: tau {tau}");
            }
        }
    }
}
