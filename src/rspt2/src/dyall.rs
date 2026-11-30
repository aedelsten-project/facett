// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Dyall's zeroth-order Hamiltonian within each case, for NEVPT2: H_D = the inactive and secondary orbital energies on
// their occupations + H_act, H_act the CASCI Hamiltonian (one-body the inactive Fock matrix's active block k, two-body
// the active ERIs). With the external part counted apart,
//
//   <Phi_k| H_D - E_0 |Phi_l> = Delta_ext S_kl + K_kl,   K_kl = <Phi_k| H_act |Phi_l> - E_act S_kl,
//
// K an active-space matrix (independent of the external indices, as S). For |0> an eigenstate of H_act,
// K_kl = <0| O_k^+ [H_act, O_l] |0>, and the active creators of O_l commute through H_act as
//
//   [H_act, a+_t] = sum_p k_pt a+_p + sum_prs (pt|rs) a+_p E_rs   (for either spin),
//
// so K needs the densities up to the 3-RDM contracted with the integrals in B, D, E, F, G, H, and terms of the 4-RDM
// contracted with them in A and C, built from CI-vector intermediates (the Kollmar factorization, C. Kollmar et al.,
// J. Chem. Phys. 155, 234104 (2021)), never the 4-RDM itself.

use aedelsten::arrays::array3d::{Array3DTrait, Array3DTraitMut, Array3DView, Array3DViewMut};
use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut};
use aedelsten::arrays::array6d::{Array6D, Array6DTrait, Array6DTraitMut};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;

use crate::cases::Case;
use crate::densities::{transform_every_index, DensityAccess, Densities};
use aedelsten::arrays::scratch::{Arena, ArenaError};
use crate::overlap;

/// The active integrals of H_act: `k` the inactive Fock matrix's active block, `g[(t, u, v, w)] = (tu|vw)` over the
/// active orbitals.
pub struct ActiveIntegrals<'a> {
    /// The inactive Fock matrix's active block.
    pub k: &'a Matrix<f64>,
    /// `(tu|vw)` over the active orbitals.
    pub g: &'a Array4D<f64>,
}

/// The active operators of a case's functions, left to right as in `cases.rs`: the label slot each takes its index
/// from, and whether it creates (`E_ti` gives a+_t, `E_at` a_t, `E_tu` a+_t then a_u).
fn active_operators(case: Case) -> &'static [(usize, bool)] {
    match case {
        Case::A => &[(0, true), (1, true), (2, false)],
        Case::C => &[(0, false), (1, true), (2, false)],
        Case::D => &[(1, true), (2, false)],
        Case::BPlus | Case::BMinus => &[(0, true), (1, true)],
        Case::FPlus | Case::FMinus => &[(0, false), (1, false)],
        Case::EPlus | Case::EMinus => &[(0, true)],
        Case::GPlus | Case::GMinus => &[(0, false)],
        Case::HPlus | Case::HMinus => &[],
    }
}

/// The densities of the pairs (<0|, E_rs|0>) contracted with the integrals, `X~(pt) = sum_rs (pt|rs) X(rs)`, for every
/// (p, t), up to gamma2 (what the metrics of B, D, E, F, G, H read):
///
///   gamma0~ = sum_rs (pt|rs) gamma_rs,
///   gamma1~(ab) = sum_rs (pt|rs) (e(ab,rs) + d_br gamma_as),
///   gamma2~(ab,ce) = sum_rs (pt|rs) (e(ab,ce,rs) + d_br e(as,ce) + d_er e(ab,cs)),
///
/// from <0| E_ab E_rs |0> and <0| e(ab,ce) E_rs |0> brought to normal order. Memory: n^6 + n^4 + n^2 doubles, once per
/// state.
pub struct Inserted {
    gamma0: Matrix<f64>,
    gamma1: Array4D<f64>,
    gamma2: Array6D<f64>,
}

impl Inserted {
    /// For the densities `d` and the active integrals `h`.
    pub fn new(d: &Densities, h: &ActiveIntegrals<'_>) -> Inserted {
        let n = d.n_active();
        // g as (pt) x (rs); by (pt|rs) = (rs|pt) its column pt, read as n x n over (b, s), is M_pt[(b, s)] = (pt|bs).
        let g = h.g.view_as_matrix((2, 2));
        let mut gamma0 = Matrix::<f64>::new(n, n);
        g.matvec_prealloc(d.gamma1.get_data(), gamma0.get_data_mut());
        // e(ab,rs) and e(ab,ce,rs) against (pt|rs) over rs: one product each.
        let mut gamma1 = Array4D::<f64>::new(n, n, n, n);
        d.gamma2.view_as_matrix((2, 2)).matmul_prealloc(&g.view_transposed(), &mut gamma1.view_as_matrix_mut((2, 2)));
        let mut gamma2 = Array6D::<f64>::new(n, n, n, n, n, n);
        d.gamma3.view_as_matrix((4, 2)).matmul_prealloc(&g.view_transposed(), &mut gamma2.view_as_matrix_mut((4, 2)));
        // The contractions, per pt: d_br gives gamma1 M^T and, per (c, e), e(.s, ce) M^T; d_er gives e(abc, s) M^T.
        let (gamma2_by_ce, gamma2_by_s) = (d.gamma2.view_as_matrix((2, 2)), d.gamma2.view_as_matrix((3, 1)));
        let mut by_pt1 = gamma1.view_as_matrix_mut((2, 2));
        let mut by_pt2 = gamma2.view_as_matrix_mut((4, 2));
        for ((m, out1), out2) in g.iter().zip(by_pt1.iter_mut()).zip(by_pt2.iter_mut()) {
            let m_t = MatrixView::new(n, n, m);
            let m_t = m_t.view_transposed();
            d.gamma1.matmul_scaled_prealloc(&m_t, &mut MatrixViewMut::new(n, n, out1), 1.0, 1.0);
            gamma2_by_s.matmul_scaled_prealloc(&m_t, &mut MatrixViewMut::new(n * n * n, n, &mut *out2), 1.0, 1.0);
            for (source, target) in gamma2_by_ce.iter().zip(MatrixViewMut::new(n * n, n * n, out2).iter_mut()) {
                MatrixView::new(n, n, source).matmul_scaled_prealloc(&m_t, &mut MatrixViewMut::new(n, n, target), 1.0, 1.0);
            }
        }
        Inserted { gamma0, gamma1, gamma2 }
    }

    fn at(&self, p: usize, t: usize) -> InsertedAt<'_> {
        InsertedAt { inserted: self, p, t }
    }
}

/// What the A and C intermediates need of the reference's CI, through a CI engine (`ci::CiHamiltonian`) or, in the
/// tests, the reference. Two kinds of vector: *local*, this rank's part of a vector spread over the ranks, and *whole*,
/// every coefficient on this rank, in the order of an engine over the whole space. The calls on local vectors and
/// `to_whole`, `sum` are collective; the calls on whole vectors communicate nothing.
pub trait ActiveVectors {
    /// This rank's length of a local vector.
    fn local_len(&self) -> usize;
    /// The length of a whole vector (the space's dimension).
    fn whole_len(&self) -> usize;
    /// This rank's position among the ranks, and their count.
    fn rank(&self) -> usize;
    fn ranks(&self) -> usize;
    /// `E_pq x` of a local `x` for every pair, column `p + n q` of `out` (n^2 local columns).
    fn singles(&self, x: &[f64], out: &mut [f64]) -> Result<(), String>;
    /// The `k` columns of `local` (local vectors, contiguous) made whole: those `take(rank, j)` gives to this rank, in
    /// column order, into `out` (whole columns).
    fn to_whole(&self, local: &[f64], k: usize, take: &dyn Fn(usize, usize) -> bool, out: &mut [f64]) -> Result<(), String>;
    /// `E_pq x` of a whole `x` for each `pairs[k] = p + n q` (distinct), column `k` of `out` (whole columns).
    fn singles_of(&self, x: &[f64], pairs: &[usize], out: &mut [f64]) -> Result<(), String>;
    /// Sums `values` over the ranks, in place.
    fn sum(&self, values: &mut [f64]) -> Result<(), String>;
}

/// Who does what in `Kollmar::new` over the ranks: rank r makes U_wx and U'_xw for its w (`w_range(r)`, contiguous)
/// and takes their 2n densities per w; Z_wp's density goes to `z_taker[w + n p]`, its w's rank as long as that keeps
/// every rank within an even share of the 3 n^2 densities, else the rank with the fewest (the lowest on a tie). The
/// same on every rank.
struct Shares {
    n: usize,
    bounds: Vec<usize>,
    z_taker: Vec<usize>,
}

impl Shares {
    fn new(n: usize, ranks: usize) -> Shares {
        let bounds: Vec<usize> = (0..=ranks).map(|r| r * n / ranks).collect();
        let mut shares = Shares { n, bounds, z_taker: vec![usize::MAX; n * n] };
        let mut load: Vec<usize> = (0..ranks).map(|r| 2 * n * shares.w_range(r).len()).collect();
        let even = (3 * n * n).div_ceil(ranks);
        for j in 0..n * n {
            let r = shares.owner(j % n);
            if load[r] < even {
                shares.z_taker[j] = r;
                load[r] += 1;
            }
        }
        for j in 0..n * n {
            if shares.z_taker[j] == usize::MAX {
                let r = (0..ranks).min_by_key(|&r| load[r]).expect("at least one rank");
                shares.z_taker[j] = r;
                load[r] += 1;
            }
        }
        shares
    }

    fn w_range(&self, r: usize) -> std::ops::Range<usize> {
        self.bounds[r]..self.bounds[r + 1]
    }

    fn owner(&self, w: usize) -> usize {
        self.bounds.partition_point(|&b| b <= w) - 1
    }

    /// Whether rank r needs Z_wp whole (j = w + n p): for its U and U', or for its density.
    fn needs_z(&self, r: usize, j: usize) -> bool {
        self.owner(j % self.n) == r || self.z_taker[j] == r
    }
}

/// The contractions of the 4-RDM that A and C need (the Kollmar factorization; module comment), over the reference
/// |0> and the active ERIs:
///
///   TC[(a, b, c, d, w, x)] = sum_p sum_rs (pw|rs) <0| e3(ab, cd, px) E_rs |0>,
///   TA[(a, b, c, d, x, w)] = sum_p sum_rs (pw|rs) <0| e3(ab, cd, xp) E_rs |0>,
///
/// that is sum_p <0| e3(..) |Z_wp> with Z_wp = sum_rs (wp|rs) E_rs|0>. With e3 = E_ab E_cd E_.. less its contractions
/// (`normal_order`'s pattern), every term is a transition 1- or 2-RDM between |0> and one of 3 n^2 vectors: Z_wp,
/// U_xw = sum_p E_px Z_wp and U'_xw = sum_p E_xp Z_wp. Cost O(n^6 D) (the transition densities, as products with the
/// singles of |0>: `FromBra`), no 4-RDM.
///
/// Over the ranks, by vector (`Shares`): E_rs|0> and Z are made spread over the ranks, then each rank takes whole the
/// Z_wp it needs, makes U and U' for its share of w and the transition densities it is given without communicating,
/// and the densities are summed over the ranks. Memory: 2 n^6 doubles kept; while built, on every rank 3 (n^6 + n^4)
/// for the densities; over all ranks about 2 n^2 D for the local E_rs|0> and Z, then about 3 n^2 D for the whole Z,
/// U and U' (D the space's dimension); per rank one whole |0> and 2n - 1 whole vectors of singles, then n^2 + n for the
/// densities (`FromBra`). Once per state.
pub struct Kollmar {
    tc: Array6D<f64>,
    ta: Array6D<f64>,
}

impl Kollmar {
    /// From the reference `c0` (a whole vector) through `vectors`, and the active ERIs `g`. Collective.
    pub fn new(vectors: &impl ActiveVectors, c0: &[f64], g: &Array4D<f64>) -> Result<Kollmar, String> {
        let n = g.dim0();
        let (n2, len, whole) = (n * n, vectors.local_len(), vectors.whole_len());
        let (me, shares) = (vectors.rank(), Shares::new(n, vectors.ranks()));
        // E_rs|0> (column r + n s), then Z_wp = sum_rs (wp|rs) E_rs|0> (column w + n p): one product, local.
        let mut z_local = Matrix::<f64>::new(len, n2);
        {
            let mut v = Matrix::<f64>::new(len, n2);
            vectors.singles(c0, v.get_data_mut())?;
            if len > 0 {
                v.matmul_prealloc(&g.view_as_matrix((2, 2)).view_transposed(), &mut z_local);
            }
        }
        // |0> whole on every rank; the Z_wp this rank needs whole, in column order (`slot[j]` the column of Z_j), one
        // block of p at a time (so the exchange's buffers hold n columns).
        let mut c0_whole = vec![0.0; whole];
        vectors.to_whole(c0, 1, &|_, _| true, &mut c0_whole)?;
        let mut slot = vec![usize::MAX; n2];
        let mut taken = 0;
        for (j, s) in slot.iter_mut().enumerate() {
            if shares.needs_z(me, j) {
                *s = taken;
                taken += 1;
            }
        }
        let mut z = Matrix::<f64>::new(whole, taken);
        let mut filled = 0;
        for p in 0..n {
            let count = (0..n).filter(|&w| shares.needs_z(me, w + n * p)).count();
            let block = z_local.view_columns(n * p..n * p + n);
            vectors.to_whole(block.get_data(), n, &|r, w| shares.needs_z(r, w + n * p), z.view_columns_mut(filled..filled + count).get_data_mut())?;
            filled += count;
        }
        drop(z_local);

        // For this rank's w: U_wx = sum_p E_px Z_wp (column x of the w's block) and U'_xw = sum_p E_xp Z_wp (likewise),
        // from 2n - 1 singles of each Z_wp: the pairs p + n x (column x of s), then x + n p for x != p (column n + x,
        // less one past p; for x = p the column p).
        let ws = shares.w_range(me);
        let (mut u, mut u_prime) = (Matrix::<f64>::new(whole, n * ws.len()), Matrix::<f64>::new(whole, n * ws.len()));
        let mut s = Matrix::<f64>::new(whole, (2 * n).saturating_sub(1));
        let mut pairs = vec![0; (2 * n).saturating_sub(1)];
        for (iw, w) in ws.clone().enumerate() {
            for p in 0..n {
                for (x, pair) in pairs.iter_mut().take(n).enumerate() {
                    *pair = p + n * x;
                }
                for (pair, x) in pairs.iter_mut().skip(n).zip((0..n).filter(|&x| x != p)) {
                    *pair = x + n * p;
                }
                vectors.singles_of(z.get_col(slot[w + n * p]), &pairs, s.get_data_mut())?;
                for x in 0..n {
                    vector_math::add_in_place(u.get_col_mut(x + n * iw), s.get_col(x));
                    let column = if x == p { p } else if x < p { n + x } else { n + x - 1 };
                    vector_math::add_in_place(u_prime.get_col_mut(x + n * iw), s.get_col(column));
                }
            }
        }
        drop(s);

        // The transition densities with |0> this rank is given, each in its column (U_wx's at w + n x, U'_xw's at
        // x + n w, Z_wp's at w + n p), the others zero; then summed over the ranks.
        let (mut z1, mut z2) = (Array4D::<f64>::new(n, n, n, n), Array6D::<f64>::new(n, n, n, n, n, n));
        let (mut u1, mut u2) = (Array4D::<f64>::new(n, n, n, n), Array6D::<f64>::new(n, n, n, n, n, n));
        let (mut v1, mut v2) = (Array4D::<f64>::new(n, n, n, n), Array6D::<f64>::new(n, n, n, n, n, n));
        {
            let mut from_bra = FromBra::new(vectors, &c0_whole, n)?;
            let mut density = |ket: &[f64], one: &mut Array4D<f64>, two: &mut Array6D<f64>, column: usize| {
                from_bra.density(vectors, ket, one.view_as_matrix_mut((2, 2)).get_col_mut(column), two.view_as_matrix_mut((4, 2)).get_col_mut(column))
            };
            for (iw, w) in ws.clone().enumerate() {
                for x in 0..n {
                    density(u.get_col(x + n * iw), &mut u1, &mut u2, w + n * x)?;
                    density(u_prime.get_col(x + n * iw), &mut v1, &mut v2, x + n * w)?;
                }
            }
            for j in (0..n2).filter(|&j| shares.z_taker[j] == me) {
                density(z.get_col(slot[j]), &mut z1, &mut z2, j)?;
            }
        }
        drop((z, u, u_prime));
        for values in [z1.get_data_mut(), z2.get_data_mut(), u1.get_data_mut(), u2.get_data_mut(), v1.get_data_mut(), v2.get_data_mut()] {
            vectors.sum(values)?;
        }
        let (z1, z2) = (z1.view_as_matrix((2, 2)), z2.view_as_matrix((4, 2)));

        // The traces over p of Z_wp's densities that the contractions leave, per w (the p of the vector and of the
        // density tied), read off as columns: y1 (a,d,x) = sum_p e2(ad,px) (e2 as (ad) x (px): columns p + n x),
        // y2 (a,d,x) = sum_p e2(ad,xp) (as (adx) x (p): column p), y3 (a,c,d) = sum_p e2(ap,cd) (as (a) x (pcd):
        // columns p + n (cd)), y5 (a) = sum_p gamma(ap) (column p).
        let traces = |w: usize| {
            let (mut y1, mut y2, mut y3, mut y5) = (Matrix::<f64>::new(n * n, n), vec![0.0; n * n * n], Matrix::<f64>::new(n, n * n), vec![0.0; n]);
            for (p, (e2, e1)) in z2.iter().skip(w).step_by(n).zip(z1.iter().skip(w).step_by(n)).enumerate() {
                for (target, source) in y1.iter_mut().zip(MatrixView::new(n * n, n * n, e2).iter().skip(p).step_by(n)) {
                    vector_math::add_in_place(target, source);
                }
                vector_math::add_in_place(&mut y2, MatrixView::new(n * n * n, n, e2).get_col(p));
                for (target, source) in y3.iter_mut().zip(MatrixView::new(n, n * n * n, e2).iter().skip(p).step_by(n)) {
                    vector_math::add_in_place(target, source);
                }
                vector_math::add_in_place(&mut y5, MatrixView::new(n, n, e1).get_col(p));
            }
            (y1, y2, y3, y5)
        };

        // TC (column w + n x) = sum_p <0| E_ab E_cd E_px |Z_wp> less the contractions of e3(ab,cd,px):
        //   d_bc e2(ad,px) + d_bp e2(ax,cd) + d_dp e2(ab,cx) + d_bc d_dp gamma(ax),
        // TA (column x + n w) the same for e3(ab,cd,xp): d_bc e2(ad,xp) + d_bx e2(ap,cd) + d_dx e2(ab,cp) + d_bc d_dx
        // gamma(ap). A column read as (a) x (b c d) has the fibres of one b at every n-th column; read as (a b c) x
        // (d), its slab d, whose fibres with b = c are every (n+1)-th column of it read as (a) x (b c).
        let (mut tc, mut ta) = (u2, v2);
        let (u1, v1) = (u1.view_as_matrix((2, 2)), v1.view_as_matrix((2, 2)));
        let (mut tc_by_pair, mut ta_by_pair) = (tc.view_as_matrix_mut((4, 2)), ta.view_as_matrix_mut((4, 2)));
        let mut fibre = vec![0.0; n];
        for w in 0..n {
            let (y1, y2, y3, y5) = traces(w);
            let (z2_w, z1_w) = (z2.iter().skip(w).step_by(n), z1.iter().skip(w).step_by(n));
            for x in 0..n {
                let c = tc_by_pair.get_col_mut(w + n * x);
                // d_bp: per b, its fibres less the fibres (x, c, d) of Z_wb.
                for (b, zb) in z2_w.clone().enumerate() {
                    let sources = MatrixView::new(n, n * n * n, zb);
                    for (target, source) in MatrixViewMut::new(n, n * n * n, &mut *c).iter_mut().skip(b).step_by(n).zip(sources.iter().skip(x).step_by(n)) {
                        vector_math::add_scaled_in_place(target, source, -1.0);
                    }
                }
                // Per d: d_dp, the slab less Z_wd's slab x; d_bc, + gamma^U(ad) - sum_p e2(ad,px) - gamma^Z_wd(ax).
                let (u1_wx, y1_x) = (MatrixView::new(n, n, u1.get_col(w + n * x)), MatrixView::new(n, n, y1.get_col(x)));
                for ((((slab_d, zd2), zd1), u1_d), y1_d) in MatrixViewMut::new(n * n * n, n, c).iter_mut().zip(z2_w.clone()).zip(z1_w.clone()).zip(u1_wx.iter()).zip(y1_x.iter()) {
                    vector_math::add_scaled_in_place(slab_d, MatrixView::new(n * n * n, n, zd2).get_col(x), -1.0);
                    fibre.copy_from_slice(u1_d);
                    vector_math::add_scaled_in_place(&mut fibre, y1_d, -1.0);
                    vector_math::add_scaled_in_place(&mut fibre, MatrixView::new(n, n, zd1).get_col(x), -1.0);
                    for diagonal in MatrixViewMut::new(n, n * n, slab_d).iter_mut().step_by(n + 1) {
                        vector_math::add_in_place(diagonal, &fibre);
                    }
                }

                let a = ta_by_pair.get_col_mut(x + n * w);
                // d_bx: the fibres (x, c, d) less sum_p e2(ap,cd); d_dx: the slab x less sum_p e2(ab,cp) (= y2).
                for (target, source) in MatrixViewMut::new(n, n * n * n, &mut *a).iter_mut().skip(x).step_by(n).zip(y3.iter()) {
                    vector_math::add_scaled_in_place(target, source, -1.0);
                }
                vector_math::add_scaled_in_place(MatrixViewMut::new(n * n * n, n, &mut *a).get_col_mut(x), &y2, -1.0);
                // Per d, d_bc: + gamma^U'(ad) - sum_p e2(ad,xp) - d_dx sum_p gamma(ap).
                let (v1_xw, y2_x) = (MatrixView::new(n, n, v1.get_col(x + n * w)), MatrixView::new(n * n, n, &y2));
                let y2_x = MatrixView::new(n, n, y2_x.get_col(x));
                for (d, ((slab_d, v1_d), y2_d)) in MatrixViewMut::new(n * n * n, n, a).iter_mut().zip(v1_xw.iter()).zip(y2_x.iter()).enumerate() {
                    fibre.copy_from_slice(v1_d);
                    vector_math::add_scaled_in_place(&mut fibre, y2_d, -1.0);
                    if d == x {
                        vector_math::add_scaled_in_place(&mut fibre, &y5, -1.0);
                    }
                    for diagonal in MatrixViewMut::new(n, n * n, slab_d).iter_mut().step_by(n + 1) {
                        vector_math::add_in_place(diagonal, &fibre);
                    }
                }
            }
        }
        Ok(Kollmar { tc, ta })
    }
}

/// Transition densities of one whole bra |0> with many whole kets K as products, `gamma1[(p, q)] = <0| E_pq |K>` and
/// `gamma2 = e(pq, rs) = <0| E_pq E_rs |K> - d_qr <0| E_ps |K>` (the CI engines' `rdm12`): <0| E_pq E_rs |K> =
/// (E_qp |0>) . (E_rs |K>), so gamma1 = L^T K and gamma2's columns rs = L^T (E_rs |K>), L the singles of |0> (column
/// p + n q holding E_qp |0>), made once; per ket its singles n pairs at a time (those of one s). Memory: n^2 + n whole
/// vectors.
struct FromBra {
    n: usize,
    l: Matrix<f64>,
    singles: Matrix<f64>,
    pairs: Vec<usize>,
}

impl FromBra {
    fn new(vectors: &impl ActiveVectors, bra: &[f64], n: usize) -> Result<FromBra, String> {
        let whole = vectors.whole_len();
        let mut l = Matrix::<f64>::new(whole, n * n);
        let mut pairs = vec![0; n];
        for q in 0..n {
            for (p, pair) in pairs.iter_mut().enumerate() {
                *pair = q + n * p;
            }
            vectors.singles_of(bra, &pairs, l.view_columns_mut(n * q..n * q + n).get_data_mut())?;
        }
        Ok(FromBra { n, l, singles: Matrix::<f64>::new(whole, n), pairs })
    }

    /// The densities of `ket` into `gamma1` (n^2) and `gamma2` (n^4).
    fn density(&mut self, vectors: &impl ActiveVectors, ket: &[f64], gamma1: &mut [f64], gamma2: &mut [f64]) -> Result<(), String> {
        let n = self.n;
        let l = self.l.view();
        l.view_transposed().matvec_scaled_prealloc(ket, gamma1, 1.0, 0.0);
        for (s, block) in gamma2.chunks_exact_mut(n * n * n).enumerate() {
            for (r, pair) in self.pairs.iter_mut().enumerate() {
                *pair = r + n * s;
            }
            vectors.singles_of(ket, &self.pairs, self.singles.get_data_mut())?;
            let mut out = MatrixViewMut::new(n * n, n, block);
            l.view_transposed().matmul_prealloc(&self.singles, &mut out);
            // - d_qr <0| E_ps |K>: in column rs the rows (p, r).
            for (r, column) in out.iter_col_mut().enumerate() {
                vector_math::add_scaled_in_place(&mut column[n * r..n * r + n], &gamma1[n * s..n * s + n], -1.0);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl Kollmar {
    /// TC and TA, for the tests.
    pub(crate) fn tensors(&self) -> (&Array6D<f64>, &Array6D<f64>) {
        (&self.tc, &self.ta)
    }
}

impl Kollmar {
    /// To the orbitals `phi u` (u orthogonal over the active orbitals): every index of both tensors (all six are
    /// orbital indices; the ones summed over are invariant). Scratch: n^6 doubles from `arena`.
    pub fn rotate(&mut self, u: &MatrixView<'_, f64>, arena: &Arena<'_>) -> Result<(), ArenaError> {
        let n = u.rows();
        let scratch = arena.alloc::<f64>(n.pow(6))?;
        transform_every_index(self.tc.get_data_mut(), n, 6, u, scratch);
        transform_every_index(self.ta.get_data_mut(), n, 6, u, scratch);
        Ok(())
    }
}

/// `Inserted` for one (p, t), read as the densities of a pair.
struct InsertedAt<'a> {
    inserted: &'a Inserted,
    p: usize,
    t: usize,
}

impl DensityAccess for InsertedAt<'_> {
    fn gamma0(&self) -> f64 {
        self.inserted.gamma0[(self.p, self.t)]
    }
    fn gamma1(&self, a: usize, b: usize) -> f64 {
        self.inserted.gamma1[(a, b, self.p, self.t)]
    }
    fn gamma2(&self, a: usize, b: usize, c: usize, e: usize) -> f64 {
        self.inserted.gamma2[(a, b, c, e, self.p, self.t)]
    }
    /// Not held (it would be n^8): A and C add its contribution through `Kollmar` instead (`element`).
    fn gamma3(&self, _: usize, _: usize, _: usize, _: usize, _: usize, _: usize) -> f64 {
        0.0
    }
}

/// The column dimensions of a case's metric over the full product of its label slots (B and F unpacked, so that a
/// substituted label always has a column): their sizes, first fastest, and the label slot each holds. Column order
/// equals `labels` order where `labels` is the full product (A, C, D, E, G).
fn column_dimensions(case: Case, n: usize) -> (Vec<usize>, Vec<usize>) {
    match case {
        Case::A | Case::C => (vec![n, n, n], vec![0, 1, 2]),
        Case::D => (vec![n, n, 2], vec![1, 2, 0]),
        Case::BPlus | Case::BMinus | Case::FPlus | Case::FMinus => (vec![n, n], vec![0, 1]),
        Case::EPlus | Case::EMinus | Case::GPlus | Case::GMinus => (vec![n], vec![0]),
        Case::HPlus | Case::HMinus => (vec![], vec![]),
    }
}

/// `out[b, t, a] += alpha sum_p x[b, p, a] m[(p, t)]` for column-major tensors of shape (before, n, after): one product
/// per block of the outer dimension.
fn mode_product(x: &[f64], before: usize, n: usize, m: &MatrixView<'_, f64>, alpha: f64, out: &mut [f64]) {
    for (xb, ob) in x.chunks_exact(before * n).zip(out.chunks_exact_mut(before * n)) {
        MatrixView::new(before, n, xb).matmul_scaled_prealloc(m, &mut MatrixViewMut::new(before, n, ob), alpha, 1.0);
    }
}

/// `out[b, t, w, a] += alpha sum_pr x[b, p, r, a] kernel[(p + n r, t + n w)]` over two adjacent dimensions of size n:
/// one product per block of the outer dimension.
fn pair_product(x: &[f64], before: usize, n: usize, kernel: &MatrixView<'_, f64>, alpha: f64, out: &mut [f64]) {
    for (xb, ob) in x.chunks_exact(before * n * n).zip(out.chunks_exact_mut(before * n * n)) {
        MatrixView::new(before, n * n, xb).matmul_scaled_prealloc(kernel, &mut MatrixViewMut::new(before, n * n, ob), alpha, 1.0);
    }
}

/// The tensor of shape (before, a, b, after) with its middle two dimensions swapped, into `out` (before, b, a, after):
/// fibres of `before` moved whole.
pub(crate) fn swap_dimensions(x: &[f64], before: usize, a: usize, b: usize, out: &mut [f64]) {
    for (xs, os) in x.chunks_exact(before * a * b).zip(out.chunks_exact_mut(before * a * b)) {
        let xs = Array3DView::new(before, a, b, xs);
        let mut os = Array3DViewMut::new(before, b, a, os);
        for j in 0..b {
            for i in 0..a {
                os.get_fibre_mut((j, i)).copy_from_slice(xs.get_fibre((i, j)));
            }
        }
    }
}

/// `out[.., t @ dj, .., w @ di, ..] += alpha sum_pr x[.., p @ dj, .., r @ di, ..] kernel[(p + n r, t + n w)]` over the
/// column dimensions `dims` (the m rows first), dj < di, all of size n. Adjacent dimensions are one product per outer
/// block; the only other pair, the first and third of three, goes through a copy with the first two swapped.
fn two_slot_product(x: &[f64], m: usize, dims: &[usize], (dj, di): (usize, usize), kernel: &MatrixView<'_, f64>, alpha: f64, out: &mut [f64]) {
    let n = dims[dj];
    if di == dj + 1 {
        pair_product(x, m * dims[..dj].iter().product::<usize>(), n, kernel, alpha, out);
        return;
    }
    assert!((dj, di, dims.len()) == (0, 2, 3), "two slots apart only as the first and third of three");
    let middle = dims[1];
    let (mut swapped, mut product, mut back) = (vec![0.0; x.len()], vec![0.0; x.len()], vec![0.0; x.len()]);
    swap_dimensions(x, m, n, middle, &mut swapped);
    pair_product(&swapped, m * middle, n, kernel, 1.0, &mut product);
    swap_dimensions(&product, m, middle, n, &mut back);
    vector_math::add_scaled_in_place(out, &back, alpha);
}

/// K of `case` over its active basis `case.labels(n)`, into `out` (overwritten); `inserted` (and, for A and C,
/// `kollmar`) from the same reference and integrals.
///
/// Each active operator of the column function is replaced by its commutator with H_act,
///
///   [H, a+_t] = sum_p k_pt a+_p + sum_prs (pt|rs) a+_p E_rs,   [H, a_t] = -sum_p k_pt a_p - sum_prs (pt|rs) E_sr a_p,
///
/// E_rs (E_sr) then moved to the right past the operators after a+_p (from a_p on), [E_xy, a+_w] = d_yw a+_x,
/// [E_xy, a_w] = -d_xw a_y, so that it acts on |0>. Over the metric S of every column label (`column_dimensions`) that
/// is: a product of S with k over the operator's slot; the metric of the pairs (<0|, E_rs|0>) contracted with the
/// integrals (`Inserted`), summed over the substituted index; and per later operator a product of S over the two
/// slots with a kernel of the integrals (over the one slot for an annihilator's own). A and C add their inserted
/// gamma3 from `Kollmar`. Cost: S and the inserted metrics O(m C n) evaluations, the products O(m C n^2); for A and C
/// m = C = n^3. Allocates per call (once per case and state).
pub fn dyall_block(case: Case, d: &Densities, inserted: &Inserted, kollmar: Option<&Kollmar>, h: &ActiveIntegrals<'_>, out: &mut MatrixViewMut<'_, f64>) -> Result<(), String> {
    let n = d.n_active();
    let labels = case.labels(n);
    let m = labels.len();
    let (dims, slots) = column_dimensions(case, n);
    let columns: usize = dims.iter().product();
    let strides: Vec<usize> = dims.iter().scan(1, |stride, &size| {
        let this = *stride;
        *stride *= size;
        Some(this)
    }).collect();
    // The label of every column, and the column of a label.
    let full: Vec<[usize; 3]> = (0..columns)
        .map(|c| {
            let mut label = [0; 3];
            for ((&size, &stride), &slot) in dims.iter().zip(&strides).zip(&slots) {
                label[slot] = c / stride % size;
            }
            label
        })
        .collect();
    let column_of = |label: [usize; 3]| -> usize { strides.iter().zip(&slots).map(|(stride, &slot)| stride * label[slot]).sum() };

    let mut s = Matrix::<f64>::new(m, columns);
    for (column, &col) in s.iter_mut().zip(&full) {
        for (x, &row) in column.iter_mut().zip(&labels) {
            *x = overlap::element(case, d, row, col);
        }
    }
    let g = h.g;
    // The kernels of two operators' slots, (p + n r, t + n w) -> the integral of the correction (see above).
    let kernel = |creator: bool, creator_i: bool| -> Matrix<f64> {
        let pairs = || (0..n).flat_map(move |second| (0..n).map(move |first| (first, second)));
        let mut k = Matrix::<f64>::new(n * n, n * n);
        for (column, (t, w)) in k.iter_mut().zip(pairs()) {
            for (x, (p, r)) in column.iter_mut().zip(pairs()) {
                *x = match (creator, creator_i) {
                    (true, true) => g[(p, t, r, w)],
                    (true, false) => -g[(p, t, w, r)],
                    (false, true) => g[(p, t, w, r)],
                    (false, false) => -g[(p, t, r, w)],
                };
            }
        }
        k
    };

    let mut k_full = Matrix::<f64>::new(m, columns);
    let operators = active_operators(case);
    let dimension_of = |slot: usize| slots.iter().position(|&s| s == slot).expect("an operator's slot is a column dimension");
    for (j, &(slot, creator)) in operators.iter().enumerate() {
        let dj = dimension_of(slot);
        let sign = if creator { 1.0 } else { -1.0 };
        let before = m * dims[..dj].iter().product::<usize>();
        mode_product(s.get_data(), before, n, &h.k.view(), sign, k_full.get_data_mut());
        // The inserted pairs: sum_p of their metric at the column's label with the slot set to p.
        for (column, &label) in k_full.iter_mut().zip(&full) {
            let t = label[slot];
            for p in 0..n {
                let pair = inserted.at(p, t);
                let mut source = label;
                source[slot] = p;
                for (x, &row) in column.iter_mut().zip(&labels) {
                    *x += sign * overlap::element(case, &pair, row, source);
                }
            }
        }
        // A creator's E_rs stands right of a+_p (past the later operators); an annihilator's E_sr left of a_p.
        let after = if creator { j + 1 } else { j };
        for &(slot_i, creator_i) in &operators[after..] {
            if slot_i == slot {
                // The annihilator's own: sum_p (pt|rp) over the one slot, c[(r, t)] = -sum_p (pt|rp).
                let mut c = Matrix::<f64>::new(n, n);
                for (column, t) in c.iter_mut().zip(0..n) {
                    for (x, r) in column.iter_mut().zip(0..n) {
                        *x = -(0..n).map(|p| g[(p, t, r, p)]).sum::<f64>();
                    }
                }
                mode_product(s.get_data(), before, n, &c.view(), sign, k_full.get_data_mut());
            } else {
                two_slot_product(s.get_data(), m, &dims, (dj, dimension_of(slot_i)), &kernel(creator, creator_i).view(), sign, k_full.get_data_mut());
            }
        }
    }
    // A and C: the inserted pairs' gamma3, sum_p sum_rs (pt|rs) <e3(..) E_rs> at the substituted slot, from `Kollmar`
    // (the metric's gamma3 term is -e3(zy, tx, uv) in A, +e3(zy, xt, uv) in C, row [x, y, z], col [t, u, v]; e3 is
    // symmetric in its pairs).
    if matches!(case, Case::A | Case::C) {
        let k = kollmar.ok_or_else(|| format!("Dyall's H0 in case {} needs the Kollmar intermediates", case.name()))?;
        for (column, &[t, u, v]) in k_full.iter_mut().zip(&full) {
            for (x, &[xx, y, z]) in column.iter_mut().zip(&labels) {
                *x += match case {
                    Case::A => -k.tc[(z, y, u, v, t, xx)] - k.tc[(z, y, t, xx, u, v)] + k.ta[(z, y, t, xx, u, v)],
                    _ => -k.ta[(z, y, u, v, xx, t)] + k.tc[(z, y, xx, t, u, v)] - k.ta[(z, y, xx, t, u, v)],
                };
            }
        }
    }
    for (out_column, &label) in out.iter_mut().zip(&labels) {
        out_column.copy_from_slice(k_full.get_col(column_of(label)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::matrix::MatrixTrait;

    use crate::cases::Case;
    use crate::test_support::{active_operator, cas_states, dyall_explicit, embed, separated_hamiltonian};

    /// The transition densities as products from the bra's singles equal the reference's, for kets of any kind.
    #[test]
    fn transition_densities_from_the_bras_singles_are_the_densities() {
        use aedelsten::arrays::array4d::Array4DTrait;

        use super::{ActiveVectors, FromBra};
        use crate::test_support::{chain, Chain, Lcg, ReferenceVectors};
        let n = 3;
        let Chain { active, c, .. } = chain([1, n, 1], 2, 1, 81, 0.0);
        let vectors = ReferenceVectors(&active);
        let mut from_bra = FromBra::new(&vectors, &c, n).unwrap();
        let mut rng = Lcg(82);
        for _ in 0..3 {
            let ket: Vec<f64> = (0..vectors.whole_len()).map(|_| rng.next()).collect();
            let (mut one, mut two) = (vec![0.0; n * n], vec![0.0; n.pow(4)]);
            from_bra.density(&vectors, &ket, &mut one, &mut two).unwrap();
            let (gamma1, gamma2) = (active.rdm1(&c, &ket), active.rdm2(&c, &ket));
            for (name, ours, theirs) in [("gamma1", &one, gamma1.get_data()), ("gamma2", &two, gamma2.get_data())] {
                let worst = ours.iter().zip(theirs).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
                assert!(worst < 1e-12, "{name}: off by {worst:e}");
            }
        }
    }

    /// Every w has one rank and every density of Z one taker; no rank is given more than an even share of the 3 n^2
    /// densities, or its own w's 2n each where those alone are more (more ranks than 2n/3 per w).
    #[test]
    fn the_kollmar_densities_are_shared_evenly() {
        use super::Shares;
        for n in 1..=12 {
            for ranks in 1..=16 {
                let shares = Shares::new(n, ranks);
                let mut load = vec![0; ranks];
                let mut seen = vec![0; n];
                for (r, l) in load.iter_mut().enumerate() {
                    for w in shares.w_range(r) {
                        seen[w] += 1;
                        assert_eq!(shares.owner(w), r, "n = {n}, {ranks} ranks: the owner of w = {w}");
                    }
                    *l += 2 * n * shares.w_range(r).len();
                }
                assert!(seen.iter().all(|&c| c == 1), "n = {n}, {ranks} ranks: every w once");
                let most_w = load.iter().copied().max().unwrap();
                for &r in &shares.z_taker {
                    assert!(r < ranks, "n = {n}, {ranks} ranks: a Z density without a taker");
                    load[r] += 1;
                }
                assert_eq!(load.iter().sum::<usize>(), 3 * n * n);
                let even = (3 * n * n).div_ceil(ranks);
                assert!(load.iter().all(|&l| l <= even.max(most_w)), "n = {n}, {ranks} ranks: loads {load:?}");
            }
        }
    }

    /// The test reference of this module: K from explicit vectors. It is the same for every choice of the external
    /// indices (the cases' normalization), and zero in H (no active index).
    #[test]
    fn the_explicit_block_does_not_depend_on_the_external_indices() {
        let (ni, na, ns, n_alpha, n_beta) = (2, 3, 2, 2, 1);
        let spaces = [ni, na, ns];
        let (h, eri) = separated_hamiltonian(spaces, 91);
        let (active, states) = cas_states(&h, &eri, spaces, n_alpha, n_beta, &[0]);
        let (full, c0) = embed(spaces, n_alpha, n_beta, &active, &states[0].1);
        let h_act = active_operator(&full, &h, &eri, spaces);
        let (s0, s1) = (ni + na, ni + na + 1);
        for case in Case::ALL {
            let first = dyall_explicit(&full, &c0, &h_act, case, [0, 1, s0, s1], ni, na);
            let largest = first.get_data().iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert_eq!(largest > 1e-6, !matches!(case, Case::HPlus | Case::HMinus), "{}: largest {largest}", case.name());
            let mut others = vec![[1, 0, s1, s0]];
            if !case.is_minus() {
                others.extend([[0, 0, s0, s1], [1, 1, s1, s1]]);
            }
            for external in others {
                let other = dyall_explicit(&full, &c0, &h_act, case, external, ni, na);
                for (a, b) in first.get_data().iter().zip(other.get_data()) {
                    assert!((a - b).abs() < 1e-11, "{} {external:?}: {a} vs {b}", case.name());
                }
            }
        }
    }

    /// The written cases' K against the explicit block, for a doublet, a singlet and a triplet CASCI root.
    #[test]
    fn the_blocks_match_the_explicit_vectors() {
        use aedelsten::arrays::array4d::Array4D;
        use aedelsten::arrays::matrix::{Matrix, MatrixTraitMut};

        use super::{dyall_block, ActiveIntegrals, Inserted, Kollmar};
        use crate::test_support::ReferenceVectors;
        use crate::test_support::{inactive_fock, pair_densities};

        let written = Case::ALL;
        for (ni, na, ns, n_alpha, n_beta, seed) in [(2, 3, 2, 2, 1, 92), (2, 3, 2, 2, 2, 93), (2, 3, 2, 2, 0, 94)] {
            let spaces = [ni, na, ns];
            let (h, eri) = separated_hamiltonian(spaces, seed);
            let (active, states) = cas_states(&h, &eri, spaces, n_alpha, n_beta, &[0]);
            let c = &states[0].1;
            let (full, c0) = embed(spaces, n_alpha, n_beta, &active, c);
            let h_act = active_operator(&full, &h, &eri, spaces);
            let d = pair_densities(&active, c, c, None);
            let f_inactive = inactive_fock(&h, &eri, ni);
            let (mut k, mut g) = (Matrix::<f64>::new(na, na), Array4D::<f64>::new(na, na, na, na));
            for u in 0..na {
                for t in 0..na {
                    k[(t, u)] = f_inactive[(ni + t, ni + u)];
                    for w in 0..na {
                        for v in 0..na {
                            g[(t, u, v, w)] = eri[(ni + t, ni + u, ni + v, ni + w)];
                        }
                    }
                }
            }
            let integrals = ActiveIntegrals { k: &k, g: &g };
            let inserted = Inserted::new(&d, &integrals);
            let kollmar = Kollmar::new(&ReferenceVectors(&active), c, &g).unwrap();
            for case in written {
                let explicit = dyall_explicit(&full, &c0, &h_act, case, [0, 1, ni + na, ni + na + 1], ni, na);
                let m = explicit.rows();
                let mut ours = Matrix::<f64>::new(m, m);
                dyall_block(case, &d, &inserted, Some(&kollmar), &integrals, &mut ours.view_mut()).unwrap();
                for (idx, (a, b)) in ours.get_data().iter().zip(explicit.get_data()).enumerate() {
                    assert!((a - b).abs() < 1e-10, "{} ({n_alpha} alpha, {n_beta} beta), element ({}, {}): formula {a}, explicit {b}", case.name(), idx % m, idx / m);
                }
            }
        }
    }
}
