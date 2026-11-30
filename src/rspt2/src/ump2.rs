// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Unrestricted MP2 (J. A. Pople, J. S. Binkley, R. Seeger, Int. J. Quantum Chem. 10 (S10), 1 (1976)) on a UHF's
// spin orbitals, integral-direct as `mp2`: the energy and the unrelaxed one-particle density of each spin.
//
// One walk over both spins' occupied orbitals (X(p, nu, r, sigma), p and r over alpha's then beta's, by batches of
// sigma: `mp2::fill_stores`) fills three pair stores: (ai|bj) of each spin (pairs a <= b) and the alpha-beta one (every
// pair (a_alpha, b_beta), i alpha and j beta). In rounds over each spin's occupied orbitals the stores are regrouped by
// i: the same-spin store of i's spin, and the alpha-beta one by i for alpha i or by j for beta i (`PairIntegrals::
// regroup`), each into K, an n_v x n_v' block per j:
//
//   same spin      t_ij^ab = -[(ia|jb) - (ib|ja)] / Delta,
//   opposite spin  t_ij^ab = -(ia|jb) / Delta          (i, a of the batch's spin; j, b of the other),
//
// Delta = e_a + e_b - e_i - e_j, with an imaginary shift eps Delta + eps^2 / Delta. E2 is the Hylleraas functional of
// the unshifted H0 at those amplitudes, 1/4 sum (2 <ij||ab> t + Delta t^2) over each same-spin case and sum (2 (ia|jb)
// t + Delta t^2) over alpha-beta (from the alpha batches only). The densities,
//
//   g^s_kl = delta_kl - 1/2 sum_{m ef} t^ss_mk^ef t^ss_ml^ef - sum_{m ef} t^s's_mk^ef t^s's_ml^ef   (m of spin s'),
//   g^s_ab = 1/2 sum_{mn e} t^ss_mn^ae t^ss_mn^be + sum_{m n e} t^{s s'}_mn^ae t^{s s'}_mn^be       (m of spin s),
//
// sum over the first occupied index (the same-spin one by the antisymmetry of t in i, j), so each i gives a complete
// share: the occupied block of i's spin from the same-spin case, that of the other spin from the opposite one (which
// is why the beta i make the alpha-beta amplitudes too), the secondary blocks from the alpha i. The three stores hold
// about four times RMP2's (ia|jb): the method's own size.
//
// Under MPI as `mp2`: the walk's quartets split over the ranks, each rank its run of each store's pairs, the sums
// added over the ranks at the end.

use std::ops::Range;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use runtime::communicator::Communicator;

use crate::mp2::{fill_stores, phases, Layout, Walk};
use crate::pair_store::{PairIntegrals, PairShape, RegroupBuffers, Side, AIBJ_WINDOW};

/// The spins, as indices.
pub const ALPHA: usize = 0;
/// Beta.
pub const BETA: usize = 1;

/// The energy and density sums of the batches this rank has handled, over `o[s]` correlated occupied and `v[s]`
/// secondary orbitals of each spin. Held for the whole run: `o^2 + v^2` doubles per spin.
pub struct Ump2Sums {
    /// The Hylleraas E2's alpha-alpha, beta-beta and alpha-beta parts.
    same_spin: [f64; 2],
    opposite_spin: f64,
    /// The shifted equation's E2 (equal to E2 without a shift).
    shifted: f64,
    /// Per spin, the occupied block's sum (without the delta) and the secondary block's.
    occupied: [Matrix<f64>; 2],
    secondary: [Matrix<f64>; 2],
}

impl Ump2Sums {
    /// Zero, over `o[s]` occupied and `v[s]` secondary orbitals of each spin.
    pub fn new(o: [usize; 2], v: [usize; 2]) -> Ump2Sums {
        Ump2Sums {
            same_spin: [0.0; 2],
            opposite_spin: 0.0,
            shifted: 0.0,
            occupied: o.map(|o| Matrix::new(o, o)),
            secondary: v.map(|v| Matrix::new(v, v)),
        }
    }

    /// The same-spin case of a batch `batch` of spin `s`'s occupied orbitals from its integrals `k`
    /// (`exchange_integrals` over spin `s`'s occupied and secondary orbitals: (v^2 o) x batch), overwritten with the
    /// amplitudes; `eps` the imaginary shift. Allocates nothing.
    pub fn add_same_spin(&mut self, s: usize, k: &mut MatrixViewMut<'_, f64>, batch: Range<usize>, e_occupied: &[f64], e_secondary: &[f64], eps: f64) {
        let (o, v) = (e_occupied.len(), e_secondary.len());
        assert_eq!((k.rows(), k.cols()), (v * v * o, batch.len()), "K over {} of {o} occupied, {v} secondary", batch.len());
        if v * o * batch.len() == 0 {
            return;
        }
        let eps2 = eps * eps;
        let block = v * v;
        for (column, e_i) in k.iter_col_mut().zip(&e_occupied[batch]) {
            for (t_ij, e_j) in column.chunks_exact_mut(block).zip(e_occupied) {
                // <ij||ab> = (ia|jb) - (ib|ja) in place: the partner is the transpose within the block, indexed.
                for b in 0..v {
                    for a in 0..b {
                        let (ab, ba) = (t_ij[a + v * b], t_ij[b + v * a]);
                        t_ij[a + v * b] = ab - ba;
                        t_ij[b + v * a] = ba - ab;
                    }
                    t_ij[b + v * b] = 0.0;
                }
                for (t_b, e_b) in t_ij.chunks_exact_mut(v).zip(e_secondary) {
                    for (x, e_a) in t_b.iter_mut().zip(e_secondary) {
                        let delta = e_a + e_b - e_i - e_j;
                        let shifted = delta + eps2 / delta;
                        let g = *x;
                        let t = -g / shifted;
                        self.same_spin[s] += 0.25 * (2.0 * g + delta * t) * t;
                        self.shifted += 0.25 * g * t;
                        *x = t;
                    }
                }
            }
            MatrixView::new(block, o, &*column).view_transposed().matmul_scaled_prealloc(&MatrixView::new(block, o, &*column), &mut self.occupied[s], -0.5, 1.0);
            for t_ij in column.chunks_exact(block) {
                let t = MatrixView::new(v, v, t_ij);
                t.view_transposed().matmul_scaled_prealloc(&t, &mut self.secondary[s], 0.5, 1.0);
            }
        }
    }

    /// The opposite-spin case of a batch `batch` of spin `s`'s occupied orbitals from its integrals `k`
    /// (`exchange_integrals` with spin `s`'s secondary orbitals on the left, the other spin's occupied and secondary
    /// on the right: (v_s v_s' o_s') x batch), overwritten with the amplitudes: the other spin's occupied block, and
    /// for an alpha batch the energy and both secondary blocks. Allocates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn add_opposite_spin(&mut self, s: usize, k: &mut MatrixViewMut<'_, f64>, batch: Range<usize>, e_left: &[f64], e_right: &[f64], e_secondary_left: &[f64], e_secondary_right: &[f64], eps: f64) {
        let (o, vl, vr) = (e_right.len(), e_secondary_left.len(), e_secondary_right.len());
        assert_eq!((k.rows(), k.cols()), (vl * vr * o, batch.len()), "K over {} occupied, {o} on the right, {vl} x {vr} secondary", batch.len());
        if vl * vr * o * batch.len() == 0 {
            return;
        }
        let other = 1 - s;
        let alpha = s == ALPHA;
        let eps2 = eps * eps;
        let block = vl * vr;
        for (column, e_i) in k.iter_col_mut().zip(&e_left[batch]) {
            for (t_ij, e_j) in column.chunks_exact_mut(block).zip(e_right) {
                for (t_b, e_b) in t_ij.chunks_exact_mut(vl).zip(e_secondary_right) {
                    for (x, e_a) in t_b.iter_mut().zip(e_secondary_left) {
                        let delta = e_a + e_b - e_i - e_j;
                        let shifted = delta + eps2 / delta;
                        let g = *x;
                        let t = -g / shifted;
                        if alpha {
                            self.opposite_spin += (2.0 * g + delta * t) * t;
                            self.shifted += g * t;
                        }
                        *x = t;
                    }
                }
            }
            let s_i = MatrixView::new(block, o, &*column);
            s_i.view_transposed().matmul_scaled_prealloc(&s_i, &mut self.occupied[other], -1.0, 1.0);
            if alpha {
                for t_ij in column.chunks_exact(block) {
                    let t = MatrixView::new(vl, vr, t_ij);
                    t.matmul_scaled_prealloc(&t.view_transposed(), &mut self.secondary[ALPHA], 1.0, 1.0);
                    t.view_transposed().matmul_scaled_prealloc(&t, &mut self.secondary[BETA], 1.0, 1.0);
                }
            }
        }
    }

    /// The sums over the ranks, and from them E2 and the density blocks. Collective.
    pub fn finish(mut self, comm: &Communicator) -> Result<Ump2, String> {
        let mut energies = [self.same_spin[ALPHA], self.same_spin[BETA], self.opposite_spin, self.shifted];
        comm.sum(&mut energies).map_err(|e| e.to_string())?;
        for m in self.occupied.iter_mut().chain(self.secondary.iter_mut()) {
            comm.sum(m.get_data_mut()).map_err(|e| e.to_string())?;
        }
        for d in &mut self.occupied {
            for (k, column) in d.iter_mut().enumerate() {
                column[k] += 1.0;
            }
        }
        let [aa, bb, ab, shifted] = energies;
        let Ump2Sums { occupied, secondary, .. } = self;
        Ok(Ump2 { e2: aa + bb + ab, same_spin: [aa, bb], opposite_spin: ab, e2_shifted: shifted, occupied_density: occupied, secondary_density: secondary })
    }
}

/// Unrestricted MP2's result over the correlated orbitals of each spin.
#[derive(Debug, Clone)]
pub struct Ump2 {
    /// The Hylleraas E2 (MP2's with no imaginary shift): alpha-alpha, beta-beta, alpha-beta.
    pub e2: f64,
    /// E2's alpha-alpha and beta-beta parts.
    pub same_spin: [f64; 2],
    /// E2's alpha-beta part.
    pub opposite_spin: f64,
    /// The shifted equation's E2; E2 with no shift.
    pub e2_shifted: f64,
    /// Per spin, the unrelaxed density's blocks: correlated occupied (o x o) and secondary (v x v).
    pub occupied_density: [Matrix<f64>; 2],
    /// Per spin, the secondary block.
    pub secondary_density: [Matrix<f64>; 2],
}

/// The three stores over `o[s]` occupied and `v[s]` secondary orbitals of each spin, X's rows alpha's then beta's: each
/// spin's (pairs a <= b, i and j its occupied orbitals) and the alpha-beta one (every (a_alpha, b_beta), i alpha, j
/// beta).
fn stores_of(o: [usize; 2], v: [usize; 2]) -> [(PairShape, Range<usize>, Range<usize>); 3] {
    let m = o[0] + o[1];
    [(PairShape::Triangular(v[0]), 0..o[0], 0..o[0]), (PairShape::Triangular(v[1]), o[0]..m, o[0]..m), (PairShape::Rectangular(v[0], v[1]), 0..o[0], o[0]..m)]
}

/// The bytes of the three stores a rank holds at most over `ranks` ranks: in memory every pair's block, on disk their
/// windows and buffers.
pub fn store_bytes(o: [usize; 2], v: [usize; 2], ranks: usize, disk: bool) -> usize {
    stores_of(o, v)
        .iter()
        .map(|(shape, i, j)| {
            (0..ranks.max(1))
                .map(|r| {
                    let pairs = shape.rank_pairs(r, ranks.max(1)).len();
                    if disk { PairIntegrals::disk_held_bytes(i.len(), j.len(), pairs) } else { PairIntegrals::bytes(i.len(), j.len(), pairs) }
                })
                .max()
                .unwrap_or(0)
        })
        .sum()
}

/// The phase that fills the stores with batches of `n_sigma` functions of sigma over `n` basis functions, in bytes a
/// rank: a batch's X over both spins' occupied orbitals (a share when `node_ranks` ranks hold one) and the largest
/// store scratch of any rank.
pub fn integrals_bytes(n: usize, n_sigma: usize, o: [usize; 2], v: [usize; 2], ranks: usize, disk: bool, node_ranks: usize) -> usize {
    let m = o[0] + o[1];
    let scratch = stores_of(o, v)
        .iter()
        .flat_map(|(shape, i, j)| {
            (0..ranks.max(1)).map(move |r| {
                let (pairs, dims) = (shape.rank_pairs(r, ranks.max(1)), (i.len(), j.len()));
                let finish = if disk { PairIntegrals::finish_scratch(*shape, dims, &pairs, n_sigma) } else { 0 };
                PairIntegrals::accumulate_scratch(*shape, dims, &pairs, n_sigma, disk).max(finish)
            })
        })
        .max()
        .unwrap_or(0);
    (8 * m * n * m * n_sigma).div_ceil(node_ranks.max(1)) + scratch + 1024
}

/// The phase that forms the amplitudes with `per_rank` occupied orbitals a rank a round, in bytes: K of the largest
/// spin case (v_s v_t o_t each) and the largest regrouping's buffers.
pub fn amplitudes_bytes(o: [usize; 2], v: [usize; 2], per_rank: usize, ranks: usize) -> usize {
    let k = [ALPHA, BETA].iter().flat_map(|&s| [ALPHA, BETA].map(move |t| v[s] * v[t] * o[t])).max().unwrap_or(0);
    let buffers = stores_of(o, v)
        .iter()
        .flat_map(|&(shape, ref i, ref j)| {
            let held = (0..ranks.max(1)).map(|r| shape.rank_pairs(r, ranks.max(1)).len()).max().unwrap_or(0);
            let sides: &[Side] = if matches!(shape, PairShape::Rectangular(..)) { &[Side::I, Side::J] } else { &[Side::I] };
            sides.iter().map(move |&side| RegroupBuffers::bytes(shape, (i.len(), j.len()), side, per_rank, ranks, held)).collect::<Vec<_>>()
        })
        .max()
        .unwrap_or(0);
    8 * k * per_rank + buffers + 1024
}

/// Unrestricted MP2 over each spin's `occupied` (n x o) and `secondary` (n x v) orbitals with their energies, `eps`
/// the imaginary shift: the three stores filled from one walk (`mp2::fill_stores`, as `layout` says; on disk three
/// files, `layout.disk` with `.aa`, `.bb` and `.ab` added), then per spin in rounds of `layout.per_rank` of its
/// occupied orbitals a rank, the same-spin and the opposite-spin K regrouped and added into the sums. Returns the
/// result and, on disk, the bytes this rank wrote and read. Collective.
#[allow(clippy::too_many_arguments)]
pub fn ump2(walk: &Walk<'_>, occupied: [&Matrix<f64>; 2], secondary: [&Matrix<f64>; 2], e_occupied: [&[f64]; 2], e_secondary: [&[f64]; 2], eps: f64, layout: &Layout, comm: &Communicator, node_ranks: usize) -> Result<(Ump2, Option<[usize; 2]>), String> {
    let n = occupied[0].rows();
    let (o, v) = (occupied.map(|c| c.cols()), secondary.map(|c| c.cols()));
    for s in [ALPHA, BETA] {
        assert_eq!((occupied[s].rows(), secondary[s].rows(), e_occupied[s].len(), e_secondary[s].len()), (n, n, o[s], v[s]), "orbitals and energies over the same spaces");
    }
    let (ranks, me) = (comm.size(), comm.rank());
    // The occupied orbitals of both spins, alpha's then beta's: X's two sides.
    let m = o[0] + o[1];
    let mut c = Matrix::<f64>::new(n, m);
    c.get_data_mut()[..n * o[0]].copy_from_slice(occupied[ALPHA].get_data());
    c.get_data_mut()[n * o[0]..].copy_from_slice(occupied[BETA].get_data());
    let mut stores = Vec::with_capacity(3);
    for ((shape, i_rows, j_rows), suffix) in stores_of(o, v).into_iter().zip([".aa", ".bb", ".ab"]) {
        let pairs = shape.rank_pairs(me, ranks);
        stores.push(match &layout.disk {
            Some(path) => {
                let mut name = path.as_os_str().to_owned();
                name.push(suffix);
                PairIntegrals::zeros_on_disk(shape, i_rows, j_rows, pairs, std::path::Path::new(&name), AIBJ_WINDOW)?
            }
            None => PairIntegrals::zeros(shape, i_rows, j_rows, pairs),
        });
    }
    {
        let [aa, bb, ab] = stores.as_mut_slice() else { unreachable!("three stores") };
        let (alpha, beta) = (secondary[ALPHA].view(), secondary[BETA].view());
        // The alpha-beta store: b (beta) on nu's side, a (alpha) on sigma's.
        fill_stores(walk, &c, &layout.bounds, comm, node_ranks, &mut [(aa, alpha.clone(), alpha.clone()), (bb, beta.clone(), beta.clone()), (ab, beta, alpha)], "UMP2")?;
    }
    let q = layout.per_rank.max(1);
    let rows = [ALPHA, BETA].iter().flat_map(|&s| [ALPHA, BETA].map(move |t| v[s] * v[t] * o[t])).max().unwrap_or(0);
    let mut k = Matrix::<f64>::new(rows, q);
    let mut sums = Ump2Sums::new(o, v);
    let mut blocks = vec![0..0; ranks];
    for s in [ALPHA, BETA] {
        let t = 1 - s;
        let q = q.clamp(1, o[s].div_ceil(ranks).max(1));
        let (same, cross, side) = (&stores[s], &stores[2], if s == ALPHA { Side::I } else { Side::J });
        let (mut same_buffers, mut cross_buffers) = (RegroupBuffers::new(same, Side::I, q, ranks), RegroupBuffers::new(cross, side, q, ranks));
        for start in (0..o[s]).step_by(q * ranks) {
            for (r, block) in blocks.iter_mut().enumerate() {
                *block = (start + r * q).min(o[s])..(start + (r + 1) * q).min(o[s]);
            }
            let mine = blocks[me].clone();
            let rows = same.regroup_rows(Side::I);
            let mut columns = MatrixViewMut::new(rows, mine.len(), &mut k.get_data_mut()[..rows * mine.len()]);
            report::timed(phases::INTEGRALS, || same.regroup(Side::I, &blocks, comm, &mut same_buffers, &mut columns))?;
            report::timed(phases::AMPLITUDES, || sums.add_same_spin(s, &mut columns, mine.clone(), e_occupied[s], e_secondary[s], eps));
            let rows = cross.regroup_rows(side);
            let mut columns = MatrixViewMut::new(rows, mine.len(), &mut k.get_data_mut()[..rows * mine.len()]);
            report::timed(phases::INTEGRALS, || cross.regroup(side, &blocks, comm, &mut cross_buffers, &mut columns))?;
            report::timed(phases::AMPLITUDES, || sums.add_opposite_spin(s, &mut columns, mine, e_occupied[s], e_occupied[t], e_secondary[s], e_secondary[t], eps));
        }
    }
    let traffic = stores.iter().filter_map(PairIntegrals::disk_traffic).reduce(|a, b| [a[0] + b[0], a[1] + b[1]]);
    Ok((sums.finish(comm)?, traffic))
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array4d::{Array4D, Array4DTrait};
    use aedelsten::arrays::matrix::MatrixMathMut;
    use aedelsten::arrays::scratch::{Scratch, ByteUnit};
    use integrals::transform::{eri_ao_to_mo, MoLayout};

    use super::*;
    use crate::mp2::Mp2Sums;
    use crate::test_support::{random_integrals, Lcg};

    /// A random unrestricted system: AO integrals over `n_ao` functions, per spin random orbitals (`o[s]` occupied,
    /// `v[s]` secondary) and energies with a gap; with `restricted`, beta's the same as alpha's.
    struct System {
        g: Array4D<f64>,
        occupied: [Matrix<f64>; 2],
        secondary: [Matrix<f64>; 2],
        e_occupied: [Vec<f64>; 2],
        e_secondary: [Vec<f64>; 2],
    }

    fn system(n_ao: usize, o: [usize; 2], v: [usize; 2], seed: u64, restricted: bool) -> System {
        let (_, g) = random_integrals(n_ao, seed);
        let mut rng = Lcg(seed + 1);
        let mut random = |rows: usize, cols: usize| Matrix::<f64>::new_from_vec(rows, cols, (0..rows * cols).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice());
        let (occupied_alpha, secondary_alpha) = (random(n_ao, o[0]), random(n_ao, v[0]));
        let (occupied_beta, secondary_beta) = if restricted { (occupied_alpha.clone(), secondary_alpha.clone()) } else { (random(n_ao, o[1]), random(n_ao, v[1])) };
        let shift = if restricted { [0.0, 0.0] } else { [0.0, 0.07] };
        let e_occupied = [0, 1].map(|s| (0..o[s]).map(|i| -1.5 + 0.2 * i as f64 + shift[s]).collect::<Vec<f64>>());
        let e_secondary = [0, 1].map(|s| (0..v[s]).map(|a| 0.3 + 0.25 * a as f64 - shift[s]).collect::<Vec<f64>>());
        System { g, occupied: [occupied_alpha, occupied_beta], secondary: [secondary_alpha, secondary_beta], e_occupied, e_secondary }
    }

    /// (ia|jb) with i, a of spin `s` and j, b of spin `t`.
    fn iajb(sys: &System, s: usize, t: usize) -> Array4D<f64> {
        let (o, v) = (sys.occupied.each_ref().map(|c| c.cols()), sys.secondary.each_ref().map(|c| c.cols()));
        let mut g = Array4D::<f64>::new(o[s], v[s], o[t], v[t]);
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        eri_ao_to_mo(&mut g, &sys.g, [sys.occupied[s].view(), sys.secondary[s].view(), sys.occupied[t].view(), sys.secondary[t].view()], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
        g
    }

    /// UMP2 by the spin-orbital formulas: E2 (Hylleraas at shift `eps`) as [aa, bb, ab], the shifted equation's E2,
    /// and per spin the occupied and secondary density blocks, each summed over the second occupied index.
    fn dense(sys: &System, eps: f64) -> ([f64; 3], f64, [Matrix<f64>; 2], [Matrix<f64>; 2]) {
        let (o, v) = (sys.occupied.each_ref().map(|c| c.cols()), sys.secondary.each_ref().map(|c| c.cols()));
        let (e_o, e_v) = (&sys.e_occupied, &sys.e_secondary);
        let g = [[iajb(sys, 0, 0), iajb(sys, 0, 1)], [iajb(sys, 1, 0), iajb(sys, 1, 1)]];
        let delta = |s: usize, t: usize, i: usize, j: usize, a: usize, b: usize| e_v[s][a] + e_v[t][b] - e_o[s][i] - e_o[t][j];
        let shifted = |d: f64| d + eps * eps / d;
        // <ij||ab> for one spin, (ia|jb) for alpha-beta; t by the shifted denominator.
        let bar = |s: usize, i: usize, j: usize, a: usize, b: usize| g[s][s][(i, a, j, b)] - g[s][s][(i, b, j, a)];
        let t_same = |s: usize, i: usize, j: usize, a: usize, b: usize| -bar(s, i, j, a, b) / shifted(delta(s, s, i, j, a, b));
        let t_ab = |i: usize, j: usize, a: usize, b: usize| -g[0][1][(i, a, j, b)] / shifted(delta(0, 1, i, j, a, b));
        let (mut e, mut e_shifted) = ([0.0; 3], 0.0);
        for s in [0, 1] {
            for (i, j, a, b) in (0..o[s]).flat_map(|i| (0..o[s]).flat_map(move |j| (0..v[s]).flat_map(move |a| (0..v[s]).map(move |b| (i, j, a, b))))) {
                let t = t_same(s, i, j, a, b);
                e[s] += 0.25 * (2.0 * bar(s, i, j, a, b) + delta(s, s, i, j, a, b) * t) * t;
                e_shifted += 0.25 * bar(s, i, j, a, b) * t;
            }
        }
        for (i, j, a, b) in (0..o[0]).flat_map(|i| (0..o[1]).flat_map(move |j| (0..v[0]).flat_map(move |a| (0..v[1]).map(move |b| (i, j, a, b))))) {
            let t = t_ab(i, j, a, b);
            e[2] += (2.0 * g[0][1][(i, a, j, b)] + delta(0, 1, i, j, a, b) * t) * t;
            e_shifted += g[0][1][(i, a, j, b)] * t;
        }
        let occupied = [0, 1].map(|s| {
            let mut d = Matrix::<f64>::new(o[s], o[s]);
            for k in 0..o[s] {
                for l in 0..o[s] {
                    let mut sum = 0.0;
                    for (m, e1, f) in (0..o[s]).flat_map(|m| (0..v[s]).flat_map(move |e1| (0..v[s]).map(move |f| (m, e1, f)))) {
                        sum += 0.5 * t_same(s, k, m, e1, f) * t_same(s, l, m, e1, f);
                    }
                    let (om, vt) = (o[1 - s], v[1 - s]);
                    for (m, e1, f) in (0..om).flat_map(|m| (0..v[s]).flat_map(move |e1| (0..vt).map(move |f| (m, e1, f)))) {
                        // t^{alpha beta}_{k m}^{e f} with k of spin s: alpha-beta for s = alpha, beta-alpha read from
                        // it.
                        sum += if s == 0 { t_ab(k, m, e1, f) * t_ab(l, m, e1, f) } else { t_ab(m, k, f, e1) * t_ab(m, l, f, e1) };
                    }
                    d[(k, l)] = if k == l { 1.0 } else { 0.0 } - sum;
                }
            }
            d
        });
        let secondary = [0, 1].map(|s| {
            let mut d = Matrix::<f64>::new(v[s], v[s]);
            for a in 0..v[s] {
                for b in 0..v[s] {
                    let mut sum = 0.0;
                    for (m, n, e1) in (0..o[s]).flat_map(|m| (0..o[s]).flat_map(move |n| (0..v[s]).map(move |e1| (m, n, e1)))) {
                        sum += 0.5 * t_same(s, m, n, a, e1) * t_same(s, m, n, b, e1);
                    }
                    for (m, n, e1) in (0..o[0]).flat_map(|m| (0..o[1]).flat_map(move |n| (0..v[1 - s]).map(move |e1| (m, n, e1)))) {
                        sum += if s == 0 { t_ab(m, n, a, e1) * t_ab(m, n, b, e1) } else { t_ab(m, n, e1, a) * t_ab(m, n, e1, b) };
                    }
                    d[(a, b)] = sum;
                }
            }
            d
        });
        (e, e_shifted, occupied, secondary)
    }

    /// The batches of `size` occupied orbitals of one spin (the last of a spin fewer), alpha's then beta's, this
    /// rank's: every `ranks`-th from its rank. `Ump2Sums` takes a batch of one spin's i; these drive it batch by batch,
    /// each from K made of the dense (ia|jb) (`sums_of`), asserting that each allocates nothing.
    fn spin_batches(o: [usize; 2], size: usize, rank: usize, ranks: usize) -> impl Iterator<Item = (usize, Range<usize>)> {
        let size = size.max(1);
        let all = [ALPHA, BETA].into_iter().flat_map(move |s| (0..o[s].div_ceil(size)).map(move |b| (s, b * size..((b + 1) * size).min(o[s]))));
        all.skip(rank).step_by(ranks.max(1))
    }

    /// K of the batch `batch` of spin `s`'s occupied orbitals against spin `t`'s: per i, (ia|jb) with a of `s`, j and
    /// b of `t`, a fastest (the layout `PairIntegrals::regroup` gives). From (ia|jb) as (a, b, i, j) (the orbitals
    /// [o_s, v_s, v_t, o_t] in MP2's pair layout): a v_s x v_t block per column i + o_s j, K's column i those of every
    /// j.
    fn k_of(sys: &System, s: usize, t: usize, batch: Range<usize>) -> Matrix<f64> {
        let (os, vs, ot, vt) = (sys.occupied[s].cols(), sys.secondary[s].cols(), sys.occupied[t].cols(), sys.secondary[t].cols());
        let mut blocks = Array4D::<f64>::new(vs, vt, os, ot);
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        eri_ao_to_mo(&mut blocks, &sys.g, [sys.occupied[s].view(), sys.secondary[s].view(), sys.secondary[t].view(), sys.occupied[t].view()], MoLayout::Qrps, &mut scratch.get_arena()).unwrap();
        let blocks = Matrix::<f64>::new_from_vec(vs * vt, os * ot, blocks.get_data().to_vec().into_boxed_slice());
        let mut k = Matrix::<f64>::new(vs * vt * ot, batch.len());
        for (column, i) in k.iter_mut().zip(batch) {
            for (block, source) in column.chunks_exact_mut(vs * vt).zip(blocks.iter().skip(i).step_by(os)) {
                block.copy_from_slice(source);
            }
        }
        k
    }

    fn sums_of(sys: &System, batches: impl Iterator<Item = (usize, Range<usize>)>, eps: f64) -> Ump2Sums {
        let (o, v) = (sys.occupied.each_ref().map(|c| c.cols()), sys.secondary.each_ref().map(|c| c.cols()));
        let mut sums = Ump2Sums::new(o, v);
        for (s, batch) in batches {
            let t = 1 - s;
            let (mut same, mut opposite) = (k_of(sys, s, s, batch.clone()), k_of(sys, s, t, batch.clone()));
            let before = instrumentation::memory::thread_allocations();
            sums.add_same_spin(s, &mut same.view_mut(), batch.clone(), &sys.e_occupied[s], &sys.e_secondary[s], eps);
            sums.add_opposite_spin(s, &mut opposite.view_mut(), batch, &sys.e_occupied[s], &sys.e_occupied[t], &sys.e_secondary[s], &sys.e_secondary[t], eps);
            assert_eq!(instrumentation::memory::thread_allocations(), before, "a batch allocates nothing");
        }
        sums
    }

    fn assert_close(what: &str, a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len(), "{what}: size");
        let largest = a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(largest < 1e-12, "{what}: off by {largest:e}");
    }

    /// E2 by spin case and every density block against the spin-orbital formulas, for batches of 3, 2 and 1, with
    /// and without an imaginary shift; each spin's density keeps its electron count.
    #[test]
    fn ump2_in_batches_equals_the_formulas() {
        let (o, v) = ([3, 2], [4, 5]);
        let sys = system(9, o, v, 71, false);
        for eps in [0.0, 0.3] {
            let (e, e_shifted, occupied, secondary) = dense(&sys, eps);
            for size in [3, 2, 1] {
                let r = sums_of(&sys, spin_batches(o, size, 0, 1), eps).finish(&Communicator::single()).unwrap();
                let label = format!("shift {eps}, batches of {size}");
                assert_close(&format!("{label}: E2"), &[r.same_spin[0], r.same_spin[1], r.opposite_spin, r.e2_shifted], &[e[0], e[1], e[2], e_shifted]);
                for s in [ALPHA, BETA] {
                    assert_close(&format!("{label}: occupied density of spin {s}"), r.occupied_density[s].get_data(), occupied[s].get_data());
                    assert_close(&format!("{label}: secondary density of spin {s}"), r.secondary_density[s].get_data(), secondary[s].get_data());
                    let trace = |d: &Matrix<f64>| (0..d.rows()).map(|k| d[(k, k)]).sum::<f64>();
                    let electrons = trace(&r.occupied_density[s]) + trace(&r.secondary_density[s]);
                    assert!((electrons - o[s] as f64).abs() < 1e-12, "{label}: {electrons} electrons of spin {s}");
                }
            }
        }
    }

    /// With the same orbitals and energies for both spins UMP2 is RMP2: the same E2, same- and opposite-spin parts,
    /// and each spin's density half the restricted one.
    #[test]
    fn ump2_of_a_restricted_reference_is_rmp2() {
        let (o, v) = (3, 4);
        let sys = system(8, [o, o], [v, v], 72, true);
        let r = sums_of(&sys, spin_batches([o, o], 2, 0, 1), 0.0).finish(&Communicator::single()).unwrap();
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        let mut restricted = Mp2Sums::new(o, v);
        let mut k = k_of(&sys, 0, 0, 0..o);
        restricted.add_batch(&mut k.view_mut(), 0..o, &sys.e_occupied[0], &sys.e_secondary[0], 0.0, &mut scratch.get_arena()).unwrap();
        let restricted = restricted.finish(&Communicator::single()).unwrap();
        assert_close("E2", &[r.e2, r.same_spin[0] + r.same_spin[1], r.opposite_spin], &[restricted.e2, restricted.same_spin, restricted.opposite_spin]);
        let mut half = [restricted.occupied_density.clone(), restricted.secondary_density.clone()];
        half.iter_mut().for_each(|d| d.scale_in_place(0.5));
        for s in [ALPHA, BETA] {
            assert_close(&format!("occupied density of spin {s}"), r.occupied_density[s].get_data(), half[0].get_data());
            assert_close(&format!("secondary density of spin {s}"), r.secondary_density[s].get_data(), half[1].get_data());
        }
    }

    /// The imaginary shift's error is fourth order: halving eps divides E2's distance from UMP2's by about 16.
    #[test]
    fn the_imaginary_shift_is_corrected_to_fourth_order() {
        let (o, v) = ([2, 1], [3, 4]);
        let sys = system(7, o, v, 73, false);
        let e2 = |eps: f64| sums_of(&sys, spin_batches(o, 1, 0, 1), eps).finish(&Communicator::single()).unwrap().e2;
        let exact = e2(0.0);
        let ratio = (e2(0.04) - exact) / (e2(0.02) - exact);
        assert!((ratio - 16.0).abs() < 0.5, "ratio {ratio}");
    }

    /// The batches of every rank cover each spin's occupied orbitals once, and the ranks' sums add up to one rank's:
    /// as shares under `cargo test` (ranks 1 to 4, some without a batch), and over MPI_COMM_WORLD under `mpirun -n k
    /// <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn the_ranks_spin_batches_add_up_to_one_rank_on_all_ranks() {
        let (o, v) = ([2, 1], [3, 3]);
        let sys = system(7, o, v, 74, false);
        let one = sums_of(&sys, spin_batches(o, 1, 0, 1), 0.0).finish(&Communicator::single()).unwrap();
        for ranks in 1..=4 {
            let mut covered: Vec<(usize, usize)> = (0..ranks).flat_map(|r| spin_batches(o, 1, r, ranks)).flat_map(|(s, range)| range.map(move |i| (s, i))).collect();
            covered.sort_unstable();
            assert_eq!(covered, vec![(0, 0), (0, 1), (1, 0)], "{ranks} ranks");
            let mut total = Ump2Sums::new(o, v);
            for share in (0..ranks).map(|r| sums_of(&sys, spin_batches(o, 1, r, ranks), 0.0)) {
                total.same_spin[0] += share.same_spin[0];
                total.same_spin[1] += share.same_spin[1];
                total.opposite_spin += share.opposite_spin;
                total.shifted += share.shifted;
                for s in [ALPHA, BETA] {
                    total.occupied[s].add_in_place(&share.occupied[s]);
                    total.secondary[s].add_in_place(&share.secondary[s]);
                }
            }
            let r = total.finish(&Communicator::single()).unwrap();
            assert_close(&format!("{ranks} ranks: E2"), &[r.e2], &[one.e2]);
            assert_close(&format!("{ranks} ranks: beta occupied density"), r.occupied_density[1].get_data(), one.occupied_density[1].get_data());
        }
        let world = runtime::communicator::world_for_tests();
        let r = sums_of(&sys, spin_batches(o, 1, world.rank(), world.size()), 0.0).finish(&world).unwrap();
        assert_close(&format!("{} rank(s) of the world: E2", world.size()), &[r.e2], &[one.e2]);
        assert_close("the world: alpha occupied density", r.occupied_density[0].get_data(), one.occupied_density[0].get_data());
    }

    /// On water (STO-3G, 7 functions) through the direct walk, 5 alpha and 4 beta electrons in different orbitals:
    /// `ump2` with X whole (one symmetric walk) and in batches of sigma, the stores in memory and on disk, regrouped
    /// one and more occupied orbitals a rank a round, equals the formulas on the stored AO integrals, on one rank and
    /// over the world (on one node: one X for its ranks). One rank under `cargo test`; every rank under `mpirun -n k
    /// <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn ump2_through_the_direct_walk_equals_the_formulas_on_all_ranks() {
        use integrals::{EriStorage, IntegralInput, Screening};
        let input = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                     Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";
        let path = std::env::temp_dir().join(format!("rspt2_ump2_test_{}.inp", std::process::id()));
        std::fs::write(&path, input).unwrap();
        let mut ctx = aedelsten::AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
        std::fs::remove_file(&path).ok();
        let screening = Screening::from_thresholds(1e-14, 1e-14);
        ctx.set_shell_pairs(screening.overlap).unwrap();
        ctx.set_scratch((4, ByteUnit::MiB)).unwrap();
        let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Stored, false, 0.0, screening).unwrap();
        ctx.set_eri_data(None).unwrap();
        let n = integrals.n_cont;
        let x = orbitals::form_orthonormal_basis(&integrals.overlap, 1e-10).unwrap();
        // Beta's orbitals: alpha's with the columns turned by one, so the spaces differ.
        let mut turned = Matrix::<f64>::new(n, n);
        for (j, column) in turned.iter_mut().enumerate() {
            column.copy_from_slice(x.get_col((j + 1) % n));
        }
        let o = [5, 4];
        let block = |c: &Matrix<f64>, range: Range<usize>| Matrix::<f64>::new_from_vec(n, range.len(), c.view_columns(range).get_data().to_vec().into_boxed_slice());
        let sys = System {
            g: Array4D::<f64>::new_from_vec(n, n, n, n, integrals.eris.clone().expect("stored ERIs")),
            occupied: [block(&x, 0..o[0]), block(&turned, 0..o[1])],
            secondary: [block(&x, o[0]..n), block(&turned, o[1]..n)],
            e_occupied: [0, 1].map(|s| (0..o[s]).map(|i| -1.2 + 0.15 * i as f64 + 0.05 * s as f64).collect::<Vec<f64>>()),
            e_secondary: [0, 1].map(|s| (0..n - o[s]).map(|a| 0.4 + 0.3 * a as f64 - 0.02 * s as f64).collect::<Vec<f64>>()),
        };
        let (e, _, occupied, secondary) = dense(&sys, 0.0);
        let walk = Walk { ctx: &ctx, pairwise_threshold: None };
        let world = runtime::communicator::world_for_tests();
        let node_ranks = crate::stage::node_sharing(&world, &ctx).unwrap();
        for (comm, node_ranks, how) in [(Communicator::single(), 1, "one rank"), (world.clone(), node_ranks, "the world")] {
            let shells = crate::stage::shell_bounds(&ctx).unwrap();
            for (size, disk, per_rank) in [(n, false, 5), (2, false, 1), (n, true, 2), (3, true, 1)] {
                let path = std::env::temp_dir().join(format!("rspt2_ump2_store_{}_{}_{size}.bin", std::process::id(), comm.rank()));
                let layout = Layout { bounds: crate::stage::sigma_batches(&shells, size), disk: disk.then(|| path.clone()), per_rank };
                let (r, traffic) = ump2(&walk, [&sys.occupied[0], &sys.occupied[1]], [&sys.secondary[0], &sys.secondary[1]], [&sys.e_occupied[0], &sys.e_occupied[1]], [&sys.e_secondary[0], &sys.e_secondary[1]], 0.0, &layout, &comm, node_ranks).unwrap();
                assert_eq!(traffic.is_some(), disk);
                let label = format!("{how} ({} rank(s), {node_ranks} on a node), batches of {size} functions of sigma, on disk {disk}, {per_rank} a rank a round", comm.size());
                assert_close(&format!("{label}: E2"), &[r.same_spin[0], r.same_spin[1], r.opposite_spin], &e);
                for s in [ALPHA, BETA] {
                    assert_close(&format!("{label}: occupied density of spin {s}"), r.occupied_density[s].get_data(), occupied[s].get_data());
                    assert_close(&format!("{label}: secondary density of spin {s}"), r.secondary_density[s].get_data(), secondary[s].get_data());
                }
            }
        }
    }
}
