// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Matrix elements between the states of two runs of the same spin: overlap, Hamiltonian, one-particle transition
// densities, in the runs' biorthonormal orbitals (biorth.rs). With `C'_A`, `C'_B` the biorthonormal orbitals
// (doubly occupied D, active), `f` the doubly occupied factor and the counter-transformed CI vectors `c'`:
//
//   <A|B>   = f c'_A . c'_B
//   <A|H|B> = f [ (E_0 + E_core) <c'_A|c'_B> + sum_tu F_tu gamma_tu + 1/2 sum_tuvw (tu|vw) Gamma_tuvw ]
//
// with the doubly occupied transition density `D_I = 2 C'_A,D C'_B,D^T` (AO, bra index first, not symmetric), `G =
// J[D_I] - 1/2 K[D_I]` (`J_mn = sum (mn|ls) D_ls`, `K_ms = sum (mn|ls) D_ln`), the mixed Fock `F = C'_A^T (h + G)
// C'_B`, `E_core = sum_i (h'_ii + F_ii)` over the doubly occupied, the active integrals in mixed bases `(tu|vw)` (t, v
// the bra's active orbitals, u, w the ket's), and `gamma`, `Gamma` the engine's transition densities between the two
// vectors. Every term is what it is between orthonormal orbitals, read in the biorthonormal pair.

use aedelsten::arrays::array3d::{Array3D, Array3DTraitMut};
use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut, Array4DView};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use ci::{ActiveHamiltonian, CiEngine, CiHamiltonian};

use crate::biorth::Biorthonormal;

/// The integrals a pair of runs needs, in AO: `G = J[d] - 1/2 K[d]` of a density of any symmetry (`d` bra index
/// first) and the active integrals `(tu|vw)` in mixed bases (`c_bra`, `c_ket`: n x n_act), as an `n_act^2 x n_act^2`
/// matrix (row `t + n_act u`, column `v + n_act w`). Stored ERIs (`DenseIntegrals`) or a direct walk.
pub trait PairIntegrals {
    fn pair(&mut self, d: &Matrix<f64>, c_bra: &MatrixView<'_, f64>, c_ket: &MatrixView<'_, f64>) -> Result<(Matrix<f64>, Matrix<f64>), String>;

    /// The most `pair` holds at once for `n` basis functions and `n_act` active orbitals, in bytes.
    fn peak_bytes(&self, n: usize, n_act: usize) -> usize;
}

/// `PairIntegrals` from a dense (S1) ERI tensor `(mn|ls)` at `m + n N + l N^2 + s N^3`. One-shot: `J` one product, `K`
/// a matrix-vector product per column pair, the active integrals `Q^T E Q` with `Q = c_ket (x) c_bra` (column `v +
/// n_act w` the vectorized `c_bra[:, v] c_ket[:, w]^T`).
pub struct DenseIntegrals<'a> {
    /// The ERI tensor.
    pub eri: Array4DView<'a, f64>,
}

impl PairIntegrals for DenseIntegrals<'_> {
    fn pair(&mut self, d: &Matrix<f64>, c_bra: &MatrixView<'_, f64>, c_ket: &MatrixView<'_, f64>) -> Result<(Matrix<f64>, Matrix<f64>), String> {
        let n = d.rows();
        let e = self.eri.view_as_matrix((2, 2));
        // J (column-major vec(D)).
        let mut g = Matrix::<f64>::new(n, n);
        e.matmul_prealloc(&MatrixView::new(n * n, 1, d.get_data()), &mut MatrixViewMut::new(n * n, 1, g.get_data_mut()));
        // K_ms = sum_ln (mn|ls) D_ln: for each (l, s), the n x n block E[:, l + N s] times row l of D (column l of
        // D^T).
        let d_t = d.transpose();
        let mut k = Matrix::<f64>::new(n, n);
        let mut column = vec![0.0; n];
        for s in 0..n {
            for l in 0..n {
                let block = MatrixView::new(n, n, e.get_col(l + n * s));
                block.matvec_prealloc(d_t.get_col(l), &mut column);
                for (out, x) in k.get_col_mut(s).iter_mut().zip(&column) {
                    *out += x;
                }
            }
        }
        g.add_scaled_in_place(&k, -0.5);
        let n_act = c_bra.cols();
        let mut q = Matrix::<f64>::new(n * n, n_act * n_act);
        for w in 0..n_act {
            for v in 0..n_act {
                let column = q.get_col_mut(v + n_act * w);
                for s in 0..n {
                    let ks = c_ket[(s, w)];
                    for (l, out) in column[n * s..n * (s + 1)].iter_mut().enumerate() {
                        *out = c_bra[(l, v)] * ks;
                    }
                }
            }
        }
        let active = q.view_transposed().matmul(&e.matmul(&q));
        Ok((g, active))
    }

    /// `G`, `D^T`, `K` and a column; `Q` and `E Q`, `n^2 n_act^2` each; the result.
    fn peak_bytes(&self, n: usize, n_act: usize) -> usize {
        (3 * n * n + n + 2 * n * n * n_act * n_act + n_act.pow(4)) * size_of::<f64>()
    }
}

/// What two runs' states have between them, state by state (rows the bra run's, columns the ket run's): overlap,
/// Hamiltonian, and the one-particle transition densities in AO (`<I|E_pq|J>` through the biorthonormal orbitals, the
/// doubly occupied part included; `d_ao` slab `i + n_bra j`, n x n, bra index first) for the properties.
pub struct BetweenRuns {
    /// `<I|J>`, rows the bra run's states.
    pub overlap: Matrix<f64>,
    /// `<I|H|J>`, rows the bra run's states.
    pub hamiltonian: Matrix<f64>,
    /// The AO transition densities, slab `i + n_bra j`.
    pub densities_ao: Array3D<f64>,
}

/// The matrix elements between two runs' states (`vectors_bra`, `vectors_ket`: their CI vectors counter-transformed
/// into the biorthonormal orbitals `bi`, in one engine's basis, the same space and spin), with `h` the AO one-electron
/// Hamiltonian, `e0` the scalar energy (nuclear repulsion and the like), `n_doubly` the doubly occupied count.
/// One-shot.
#[allow(clippy::too_many_arguments)]
pub fn between_runs<E: CiEngine>(
    engine: &mut E,
    bi: &Biorthonormal,
    vectors_bra: &ci::CiVectors,
    vectors_ket: &ci::CiVectors,
    n_doubly: usize,
    h: &Matrix<f64>,
    e0: f64,
    integrals: &mut dyn PairIntegrals,
) -> Result<BetweenRuns, String> {
    let n = h.rows();
    let n_occ = bi.bra_orbitals.cols();
    let n_act = n_occ - n_doubly;
    let (bra_d, ket_d) = (bi.bra_orbitals.view_columns(0..n_doubly), bi.ket_orbitals.view_columns(0..n_doubly));
    let (bra_a, ket_a) = (bi.bra_orbitals.view_columns(n_doubly..n_occ), bi.ket_orbitals.view_columns(n_doubly..n_occ));
    let mut d_inactive = Matrix::<f64>::new(n, n);
    if n_doubly > 0 {
        bra_d.matmul_scaled_prealloc(&ket_d.view_transposed(), &mut d_inactive, 2.0, 0.0);
    }
    let (g, active) = integrals.pair(&d_inactive, &bra_a, &ket_a)?;
    let h_mo = bi.bra_orbitals.view_transposed().matmul(&h.matmul(&bi.ket_orbitals));
    let mut f_ao = h.clone();
    f_ao.add_in_place(&g);
    let f_mo = bi.bra_orbitals.view_transposed().matmul(&f_ao.matmul(&bi.ket_orbitals));
    let e_core: f64 = (0..n_doubly).map(|i| h_mo[(i, i)] + f_mo[(i, i)]).sum();
    let mut f_active = Matrix::<f64>::new(n_act, n_act);
    for u in 0..n_act {
        for t in 0..n_act {
            f_active[(t, u)] = f_mo[(n_doubly + t, n_doubly + u)];
        }
    }

    let (h0, eri0) = (Matrix::<f64>::new(n_act, n_act), Array4D::<f64>::new(n_act, n_act, n_act, n_act));
    let zero = ActiveHamiltonian::new(0.0, &h0, &eri0);
    let bound = engine.bind(&zero)?;
    let (n_bra, n_ket) = (vectors_bra.len(), vectors_ket.len());
    let (mut overlap, mut hamiltonian) = (Matrix::<f64>::new(n_bra, n_ket), Matrix::<f64>::new(n_bra, n_ket));
    let mut densities_ao = Array3D::<f64>::new(n, n, n_bra * n_ket);
    let (mut gamma, mut big_gamma) = (Matrix::<f64>::new(n_act, n_act), Array4D::<f64>::new(n_act, n_act, n_act, n_act));
    let mut dot = [0.0];
    let mut half = Matrix::<f64>::new(n, n_act);
    for j in 0..n_ket {
        for i in 0..n_bra {
            let (bra, ket) = (vectors_bra.col(i), vectors_ket.col(j));
            dot[0] = bra.iter().zip(ket).map(|(a, b)| a * b).sum();
            bound.sum_over_ranks(&mut dot)?;
            bound.rdm12(bra, ket, &mut gamma.view_mut(), Some(&mut big_gamma.view_mut()))?;
            let one: f64 = f_active.frobenius_inner(&gamma);
            let two: f64 = 0.5 * active.get_data().iter().zip(big_gamma.get_data()).map(|(a, b)| a * b).sum::<f64>();
            overlap[(i, j)] = bi.doubly_factor * dot[0];
            hamiltonian[(i, j)] = bi.doubly_factor * ((e0 + e_core) * dot[0] + one + two);
            // AO transition density: f (C'_A,act gamma C'_B,act^T + 2 d C'_A,D C'_B,D^T).
            let mut slab = densities_ao.view_sub_matrix_mut(i + n_bra * j);
            bra_a.matmul_prealloc(&gamma, &mut half);
            half.matmul_scaled_prealloc(&ket_a.view_transposed(), &mut slab, bi.doubly_factor, 0.0);
            if n_doubly > 0 {
                slab.add_scaled_in_place(&d_inactive, bi.doubly_factor * dot[0]);
            }
        }
    }
    Ok(BetweenRuns { overlap, hamiltonian, densities_ao })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::array3d::Array3DTrait;
    use crate::biorth::{biorthonormalize, counter_transform};
    use crate::test_support::{integrals, spin_orbital_hamiltonian, Rng};
    use ci::csf::CsfEngine;
    use ci::{CiSpace, CiVectors};
    use runtime::communicator::Communicator;

    /// Orthonormal columns (S = 1): `x (x^T x)^-1/2`.
    fn orthonormal(x: &Matrix<f64>) -> Matrix<f64> {
        let (values, vectors) = x.view_transposed().matmul(x).eigenvectors();
        let mut scaled = vectors.clone();
        for (column, &v) in scaled.iter_mut().zip(values.iter()) {
            column.iter_mut().for_each(|e| *e /= v.sqrt());
        }
        x.matmul(&scaled.matmul(&vectors.view_transposed()))
    }

    /// The pair of runs against brute force: an orthonormal AO basis of 4 functions, random h and ERIs, two runs'
    /// random orbitals (one doubly occupied and two active each, non-orthogonal to each other), two random CAS(2,2)
    /// singlet states each; every state expanded into the AO determinants (`det C[K, occupied]` per spin) and the
    /// overlap, the Hamiltonian and a one-electron operator taken with the AO full CI's matrices. Checks the doubly
    /// occupied energy and Fock matrix of a non-symmetric density, the mixed active integrals, the factor, and the AO
    /// transition densities.
    #[test]
    fn matrix_elements_between_runs_equal_brute_force_over_ao_determinants() {
        let (n, n_doubly, n_act) = (4, 1, 2);
        let (core, h, eri, _) = integrals(n, 17);
        let no_so = [Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n)];
        let mut rng = Rng(23);
        let random = |rng: &mut Rng, rows: usize, cols: usize| {
            let mut m = Matrix::<f64>::new(rows, cols);
            m.get_data_mut().iter_mut().for_each(|x| *x = rng.next());
            m
        };
        let mut o = random(&mut rng, n, n);
        let o_t = o.transpose();
        o.add_in_place(&o_t);
        let c_a = orthonormal(&random(&mut rng, n, n_doubly + n_act));
        let mut near = c_a.clone();
        near.add_scaled_in_place(&random(&mut rng, n, n_doubly + n_act), 0.4);
        let c_b = orthonormal(&near);
        let mut identity = Matrix::<f64>::new(n, n);
        for k in 0..n {
            identity[(k, k)] = 1.0;
        }

        let mut engine = CsfEngine::new(&CiSpace::cas(2, n_act, 1).unwrap(), &Communicator::single()).unwrap();
        let (h0, eri0) = (Matrix::<f64>::new(n_act, n_act), Array4D::<f64>::new(n_act, n_act, n_act, n_act));
        let zero = ActiveHamiltonian::new(0.0, &h0, &eri0);
        let d = engine.bind(&zero).unwrap().local_dimension();
        let vectors = |rng: &mut Rng| {
            let mut v = CiVectors::with_capacity(d, 2);
            for _ in 0..2 {
                let x: Vec<f64> = (0..d).map(|_| rng.next()).collect();
                v.push(&x);
            }
            v
        };
        let (va, vb) = (vectors(&mut rng), vectors(&mut rng));

        // Brute force: each state over the AO determinants of the full CI (alpha bits 0..n, beta bits n..2n).
        let (dets, h_ao) = spin_orbital_hamiltonian(n, 4, core, &h, &eri, &no_so);
        let (_, o_ao) = spin_orbital_hamiltonian(n, 4, 0.0, &o, &Array4D::<f64>::new(n, n, n, n), &no_so);
        let index: std::collections::HashMap<u64, usize> = dets.iter().enumerate().map(|(i, &x)| (x, i)).collect();
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).collect();
        let mut expand = |c: &Matrix<f64>, v: &[f64]| -> Vec<f64> {
            let bound = engine.bind(&zero).unwrap();
            let dets_engine = bound.determinants();
            let mut expanded = vec![0.0; dets_engine.local_dimension()];
            bound.expand(v, &mut expanded).unwrap();
            let mut keys = vec![0u64; 3 * expanded.len()];
            dets_engine.basis_keys(&mut keys).unwrap();
            let mut out = vec![0.0; dets.len()];
            for (&coefficient, key) in expanded.iter().zip(keys.chunks_exact(3)) {
                // Occupied MOs per spin: the doubly occupied one, then the active one of the string.
                let occupied = |string: u64| [0, n_doubly + (0..n_act).find(|&t| string >> t & 1 == 1).unwrap()];
                let (oa, ob) = (occupied(key[0]), occupied(key[1]));
                for &(ka, la) in &pairs {
                    let det_a = c[(ka, oa[0])] * c[(la, oa[1])] - c[(la, oa[0])] * c[(ka, oa[1])];
                    for &(kb, lb) in &pairs {
                        let det_b = c[(kb, ob[0])] * c[(lb, ob[1])] - c[(lb, ob[0])] * c[(kb, ob[1])];
                        let bits = (1u64 << ka) | (1 << la) | (1 << (kb + n)) | (1 << (lb + n));
                        out[index[&bits]] += coefficient * det_a * det_b;
                    }
                }
            }
            out
        };
        let a_ao: Vec<Vec<f64>> = (0..2).map(|i| expand(&c_a, va.col(i))).collect();
        let b_ao: Vec<Vec<f64>> = (0..2).map(|j| expand(&c_b, vb.col(j))).collect();
        let sandwich = |m: &Matrix<f64>, x: &[f64], y: &[f64]| -> f64 { (0..x.len()).map(|r| x[r] * (0..y.len()).map(|c| m[(r, c)] * y[c]).sum::<f64>()).sum() };

        let bi = biorthonormalize(&c_a.view(), &c_b.view(), &identity, n_doubly).unwrap();
        let (mut ta, mut tb) = (va.clone(), vb.clone());
        counter_transform(&mut engine, &bi.bra_active, &mut ta).unwrap();
        counter_transform(&mut engine, &bi.ket_active, &mut tb).unwrap();
        let mut dense = DenseIntegrals { eri: eri.view() };
        let between = between_runs(&mut engine, &bi, &ta, &tb, n_doubly, &h, core, &mut dense).unwrap();
        for j in 0..2 {
            for i in 0..2 {
                let (s, hh, oo) = (sandwich(&identity_of(dets.len()), &a_ao[i], &b_ao[j]), sandwich(h_ao.re(), &a_ao[i], &b_ao[j]), sandwich(o_ao.re(), &a_ao[i], &b_ao[j]));
                let ours_o = between.densities_ao.view_sub_matrix(i + 2 * j).frobenius_inner(&o);
                assert!((between.overlap[(i, j)] - s).abs() < 1e-10, "<A{i}|B{j}> {} vs {s}", between.overlap[(i, j)]);
                assert!((between.hamiltonian[(i, j)] - hh).abs() < 1e-10, "<A{i}|H|B{j}> {} vs {hh}", between.hamiltonian[(i, j)]);
                assert!((ours_o - oo).abs() < 1e-10, "<A{i}|o|B{j}> {ours_o} vs {oo}");
                assert!(s.abs() > 1e-3 && hh.abs() > 1e-3, "a non-trivial case");
            }
        }
    }

    fn identity_of(n: usize) -> Matrix<f64> {
        let mut m = Matrix::<f64>::new(n, n);
        for k in 0..n {
            m[(k, k)] = 1.0;
        }
        m
    }
}
