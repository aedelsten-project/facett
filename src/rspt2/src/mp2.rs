// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Closed-shell MP2 (C. Møller, M. S. Plesset, Phys. Rev. 46, 618 (1934)), integral-direct (M. Head-Gordon, J. A.
// Pople, M. J. Frisch, Chem. Phys. Lett. 153, 503 (1988)): the energy and the unrelaxed one-particle density.
//
// (ia|jb) = (ai|bj) comes as the CASPT2 stage's case H does: X(i, nu, j, sigma) of the occupied orbitals by batches of
// sigma (the library's symmetric walk when X fits whole), each batch's two quarters added into the pair store
// (`pair_store::PairIntegrals`, pairs a <= b, each rank its run of them, in memory or on disk: `fill_stores`). Then in
// rounds over the occupied orbitals, each rank a few i a round, the store is regrouped by i (`PairIntegrals::regroup`:
// one all-to-all a round) into K, per i an n_s x n_s block per j, and K's columns go through the sums (`add_batch`). In
// place, the amplitudes
//
//   t_ij^ab = (ia|jb) / (e_i + e_j - e_a - e_b),
//
// with an imaginary shift eps (N. Forsberg, P.-Å. Malmqvist, Chem. Phys. Lett. 274, 196 (1997)) the denominator
// Delta = e_a + e_b - e_i - e_j becoming Delta + eps^2 / Delta; E2 is the Hylleraas functional of the unshifted H0 at
// those amplitudes,
//
//   E2 = sum_ijab (2 t_ij^ab - t_ij^ba) (2 (ia|jb) + Delta t_ij^ab),
//
// MP2's own at eps = 0, off by O(eps^4) otherwise; split by spin as t_ij^ab (opposite) plus t_ij^ab - t_ij^ba (same).
// The unrelaxed density over the correlated orbitals:
//
//   D_kl = 2 delta_kl - 2 sum_iab t_ik^ab (2 t_il^ab - t_il^ba),   D_ab = 2 sum_ijc t_ij^ca (2 t_ij^cb - t_ij^bc),
//
// both summed over the first occupied index, so each i gives a complete share of either block; the occupied block
// one product per i, the secondary one per (i, j).
//
// Under MPI the walk's quartets are split over the ranks (each rank the whole X of a batch, or with the ranks on one
// node one X in its shared memory); each rank adds a batch into its own pairs; the sums are added over the ranks at the
// end.

use std::ops::Range;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::scratch::{Arena, ArenaError, Scratch, ByteUnit};
use aedelsten::AedelstenContext;
use runtime::communicator::Communicator;

use crate::pair_store::{PairIntegrals, PairShape, RegroupBuffers, Side, AIBJ_WINDOW};

/// The timed phases of MP2: the labels of their spans.
pub mod phases {
    pub const HALF_TRANSFORM: &str = "MP2 half-transformed ERIs (direct walk)";
    pub const INTEGRALS: &str = "MP2 integrals (ia|jb)";
    pub const AMPLITUDES: &str = "MP2 amplitudes, energy, densities";
}

/// The energy and density sums of the batches this rank has handled, over `m` correlated occupied and `ns`
/// secondary orbitals. Held for the whole run: `m^2 + ns^2` doubles.
pub struct Mp2Sums {
    /// The Hylleraas E2's opposite- and same-spin parts.
    opposite_spin: f64,
    same_spin: f64,
    /// sum (2 t - t^T) . (ia|jb): the shifted equation's E2 (equal to E2 without a shift).
    shifted: f64,
    /// sum_iab t_ik^ab (2 t_il^ab - t_il^ba) (k, l).
    occupied: Matrix<f64>,
    /// sum_ijc t_ij^ca (2 t_ij^cb - t_ij^bc) (a, b), transposed.
    secondary: Matrix<f64>,
}

impl Mp2Sums {
    /// Zero, over `m` correlated occupied and `ns` secondary orbitals.
    pub fn new(m: usize, ns: usize) -> Mp2Sums {
        Mp2Sums { opposite_spin: 0.0, same_spin: 0.0, shifted: 0.0, occupied: Matrix::new(m, m), secondary: Matrix::new(ns, ns) }
    }

    /// The scratch of `add_batch`, in bytes: U for one i (ns^2 m).
    pub fn batch_scratch(m: usize, ns: usize) -> usize {
        8 * ns * ns * m + 64
    }

    /// The batch `batch` of the occupied orbitals (indices into `e_occupied`) from its integrals `k`
    /// (`exchange_integrals`: (ns^2 m) x batch), overwritten with the amplitudes; `eps` the imaginary shift (0 for
    /// none). Scratch from `arena` (`batch_scratch`), free again on return; nothing else allocated.
    pub fn add_batch(&mut self, k: &mut MatrixViewMut<'_, f64>, batch: Range<usize>, e_occupied: &[f64], e_secondary: &[f64], eps: f64, arena: &mut Arena<'_>) -> Result<(), ArenaError> {
        let (m, ns) = (e_occupied.len(), e_secondary.len());
        assert_eq!((k.rows(), k.cols()), (ns * ns * m, batch.len()), "K over {} of {m} occupied, {ns} secondary", batch.len());
        if ns * m * batch.len() == 0 {
            return Ok(());
        }
        let eps2 = eps * eps;
        let block = ns * ns;
        arena.scope(|scratch| {
            let mut u = MatrixViewMut::<f64>::from_arena(block, m, scratch)?;
            for (column, e_i) in k.iter_col_mut().zip(&e_occupied[batch]) {
                for ((t_ij, u_ij), e_j) in column.chunks_exact_mut(block).zip(u.get_data_mut().chunks_exact_mut(block)).zip(e_occupied) {
                    for (t_b, e_b) in t_ij.chunks_exact_mut(ns).zip(e_secondary) {
                        for (t_ab, e_a) in t_b.iter_mut().zip(e_secondary) {
                            let delta = e_a + e_b - e_i - e_j;
                            *t_ab /= -(delta + eps2 / delta);
                        }
                    }
                    // The exchange partner t_ij^ba is the transpose within the block: indexed.
                    let t = MatrixView::new(ns, ns, t_ij);
                    for (b, ((u_b, t_b), e_b)) in u_ij.chunks_exact_mut(ns).zip(t.iter_col()).zip(e_secondary).enumerate() {
                        for (a, ((u_ab, &t_ab), e_a)) in u_b.iter_mut().zip(t_b).zip(e_secondary).enumerate() {
                            let t_ba = t[(b, a)];
                            let delta = e_a + e_b - e_i - e_j;
                            let shifted = delta + eps2 / delta;
                            // 2 (ia|jb) + Delta t, with (ia|jb) = -shifted t.
                            let w = (delta - 2.0 * shifted) * t_ab;
                            self.opposite_spin += t_ab * w;
                            self.same_spin += (t_ab - t_ba) * w;
                            self.shifted -= (2.0 * t_ab - t_ba) * shifted * t_ab;
                            *u_ab = 2.0 * t_ab - t_ba;
                        }
                    }
                }
                let t = MatrixView::new(block, m, &*column);
                t.view_transposed().matmul_scaled_prealloc(&u, &mut self.occupied, 1.0, 1.0);
                for (t_ij, u_ij) in column.chunks_exact(block).zip(u.get_data().chunks_exact(block)) {
                    MatrixView::new(ns, ns, t_ij).view_transposed().matmul_scaled_prealloc(&MatrixView::new(ns, ns, u_ij), &mut self.secondary, 1.0, 1.0);
                }
            }
            Ok(())
        })
    }

    /// The sums over the ranks, and from them E2 and the density blocks. Collective.
    pub fn finish(mut self, comm: &Communicator) -> Result<Rmp2, String> {
        let mut energies = [self.opposite_spin, self.same_spin, self.shifted];
        comm.sum(&mut energies).map_err(|e| e.to_string())?;
        comm.sum(self.occupied.get_data_mut()).map_err(|e| e.to_string())?;
        comm.sum(self.secondary.get_data_mut()).map_err(|e| e.to_string())?;
        // D = S + S^T (the occupied block from 2 delta down).
        let symmetric = |s: &Matrix<f64>, scale: f64, diagonal: f64| {
            let mut d = s.transpose();
            for (k, (d_k, s_k)) in d.iter_mut().zip(s.iter()).enumerate() {
                for (d_lk, s_lk) in d_k.iter_mut().zip(s_k) {
                    *d_lk = scale * (*d_lk + s_lk);
                }
                d_k[k] += diagonal;
            }
            d
        };
        let [opposite_spin, same_spin, shifted] = energies;
        Ok(Rmp2 {
            e2: opposite_spin + same_spin,
            e2_shifted: shifted,
            opposite_spin,
            same_spin,
            occupied_density: symmetric(&self.occupied, -1.0, 2.0),
            secondary_density: symmetric(&self.secondary, 1.0, 0.0),
        })
    }
}

/// Closed-shell MP2's result over the correlated orbitals.
#[derive(Debug, Clone)]
pub struct Rmp2 {
    /// The Hylleraas E2 (MP2's with no imaginary shift), and its opposite- and same-spin parts.
    pub e2: f64,
    /// E2's opposite-spin part.
    pub opposite_spin: f64,
    /// E2's same-spin part.
    pub same_spin: f64,
    /// The shifted equation's E2: sum (2 t - t^T) . (ia|jb); E2 with no shift.
    pub e2_shifted: f64,
    /// The unrelaxed density's blocks: correlated occupied (m x m) and secondary (ns x ns).
    pub occupied_density: Matrix<f64>,
    /// The secondary block.
    pub secondary_density: Matrix<f64>,
}


/// What `rmp2` needs of the system: the context with its direct ERI data resident, the walk's pairwise Schwarz
/// threshold.
pub struct Walk<'a> {
    /// The context.
    pub ctx: &'a AedelstenContext,
    /// The walk's pairwise Schwarz threshold.
    pub pairwise_threshold: Option<f64>,
}

/// How RMP2 makes its (ia|jb): the batches of sigma (their first functions, then n: runs of whole shells; one run of
/// all n is X whole, the symmetric walk), the store in memory or in a new file at `disk` (removed when done), and the
/// occupied orbitals each rank takes a round (`per_rank`, the same on every rank).
pub struct Layout {
    /// The batches' first functions, then n.
    pub bounds: Vec<usize>,
    /// The store's file, if on disk.
    pub disk: Option<std::path::PathBuf>,
    /// Occupied orbitals per rank a round.
    pub per_rank: usize,
}

/// The bytes of RMP2's store a rank holds at most over `ranks` ranks, `m` occupied and `ns` secondary orbitals: in
/// memory every pair's m^2, on disk its window and I/O buffer.
pub fn store_bytes(m: usize, ns: usize, ranks: usize, disk: bool) -> usize {
    let shape = PairShape::Triangular(ns);
    (0..ranks.max(1))
        .map(|r| {
            let pairs = shape.rank_pairs(r, ranks.max(1)).len();
            if disk { PairIntegrals::disk_held_bytes(m, m, pairs) } else { PairIntegrals::bytes(m, m, pairs) }
        })
        .max()
        .unwrap_or(0)
}

/// The phase that fills the store with batches of `n_sigma` functions of sigma over `n` basis functions, in bytes a
/// rank: a batch's X (m^2 n n_sigma, a share when `node_ranks` ranks hold one X in their node's memory) and the store's
/// scratch (`accumulate`, on disk `finish`), the most of any rank.
pub fn integrals_bytes(n: usize, n_sigma: usize, m: usize, ns: usize, ranks: usize, disk: bool, node_ranks: usize) -> usize {
    let shape = PairShape::Triangular(ns);
    let scratch = (0..ranks.max(1))
        .map(|r| {
            let pairs = shape.rank_pairs(r, ranks.max(1));
            let finish = if disk { PairIntegrals::finish_scratch(shape, (m, m), &pairs, n_sigma) } else { 0 };
            PairIntegrals::accumulate_scratch(shape, (m, m), &pairs, n_sigma, disk).max(finish)
        })
        .max()
        .unwrap_or(0);
    (8 * m * n * m * n_sigma).div_ceil(node_ranks.max(1)) + scratch + 1024
}

/// The phase that forms the amplitudes with `per_rank` occupied orbitals a rank a round, in bytes: their K (n_s^2 m
/// each), the regrouping's buffers (with several ranks, about twice K) and `add_batch`'s scratch.
pub fn amplitudes_bytes(m: usize, ns: usize, per_rank: usize, ranks: usize) -> usize {
    let shape = PairShape::Triangular(ns);
    let held = (0..ranks.max(1)).map(|r| shape.rank_pairs(r, ranks.max(1)).len()).max().unwrap_or(0);
    8 * ns * ns * m * per_rank + RegroupBuffers::bytes(shape, (m, m), Side::I, per_rank, ranks, held) + Mp2Sums::batch_scratch(m, ns) + 1024
}

/// The stores' integrals from X of the occupied orbitals `c` (n x m) on both sides, batch by batch of sigma (`bounds`),
/// each store with its (b, a) orbitals; X the node's one in its shared memory with `node_ranks` > 1, else this rank's
/// (the walk's quartets split over the ranks); stores on disk finished at the end. `what` names the stage in errors.
/// Collective.
pub(crate) fn fill_stores(walk: &Walk<'_>, c: &Matrix<f64>, bounds: &[usize], comm: &Communicator, node_ranks: usize, stores: &mut [(&mut PairIntegrals, MatrixView<'_, f64>, MatrixView<'_, f64>)], what: &str) -> Result<(), String> {
    let (n, m) = (c.rows(), c.cols());
    let widest = bounds.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    let whole = bounds == [0, n];
    let (mut own, mut node) = (Vec::new(), None);
    if node_ranks > 1 {
        node = Some(comm.shared_array(m * n * m * widest).map_err(|e| format!("{what} integrals: X in the node's shared memory: {e}"))?);
    } else {
        own = vec![0.0; m * n * m * widest];
    }
    let x_all: &mut [f64] = match &mut node {
        Some(shared) => shared.as_mut_slice(),
        None => &mut own,
    };
    let bytes = stores.iter().map(|(store, ..)| store.scratch_bytes(widest)).max().unwrap_or(0) + 1024;
    let mut scratch = Scratch::new(bytes.div_ceil(1024), ByteUnit::KiB).map_err(|e| format!("{what} integrals: a scratch buffer of {bytes} bytes: {e:?}"))?;
    for sigma in bounds.windows(2).map(|w| w[0]..w[1]) {
        let x = &mut x_all[..m * n * m * sigma.len()];
        let batch = (!whole).then(|| sigma.clone());
        report::timed(phases::HALF_TRANSFORM, || crate::stage::half_transform(walk.ctx, walk.pairwise_threshold, c.get_data(), m, batch, node_ranks > 1, x)).map_err(|e| format!("{what} integrals: {e}"))?;
        for (store, c_b, c_a) in stores.iter_mut() {
            report::timed(phases::INTEGRALS, || store.accumulate(x, (m, n), sigma.clone(), c_b, c_a, &mut scratch.get_arena())).map_err(|e| format!("{what} integrals: {e}"))?;
        }
    }
    for (store, _, c_a) in stores.iter_mut() {
        report::timed(phases::INTEGRALS, || store.finish(c_a, bounds, &mut scratch.get_arena())).map_err(|e| format!("{what} integrals: {e}"))?;
    }
    Ok(())
}

/// Closed-shell MP2 over the `occupied` (n x m) and `secondary` (n x ns) orbitals with their energies, `eps` the
/// imaginary shift: the store filled (`fill_stores`, as `layout` says), then in rounds of `layout.per_rank` occupied
/// orbitals a rank regrouped by i into K and added into the sums. Returns the result and, on disk, the bytes this rank
/// wrote and read. Collective.
#[allow(clippy::too_many_arguments)]
pub fn rmp2(walk: &Walk<'_>, occupied: &Matrix<f64>, secondary: &Matrix<f64>, e_occupied: &[f64], e_secondary: &[f64], eps: f64, layout: &Layout, comm: &Communicator, node_ranks: usize) -> Result<(Rmp2, Option<[usize; 2]>), String> {
    let (n, m, ns) = (occupied.rows(), occupied.cols(), secondary.cols());
    assert_eq!((secondary.rows(), e_occupied.len(), e_secondary.len()), (n, m, ns), "orbitals and energies over the same spaces");
    let (ranks, me) = (comm.size(), comm.rank());
    let shape = PairShape::Triangular(ns);
    let pairs = shape.rank_pairs(me, ranks);
    let mut store = match &layout.disk {
        Some(path) => PairIntegrals::zeros_on_disk(shape, 0..m, 0..m, pairs, path, AIBJ_WINDOW)?,
        None => PairIntegrals::zeros(shape, 0..m, 0..m, pairs),
    };
    fill_stores(walk, occupied, &layout.bounds, comm, node_ranks, &mut [(&mut store, secondary.view(), secondary.view())], "MP2")?;
    let error = |e: ArenaError| format!("MP2: {e}");
    let q = layout.per_rank.clamp(1, m.div_ceil(ranks).max(1));
    let mut k = Matrix::<f64>::new(store.regroup_rows(Side::I), q);
    let mut buffers = RegroupBuffers::new(&store, Side::I, q, ranks);
    let bytes = Mp2Sums::batch_scratch(m, ns) + 1024;
    let mut scratch = Scratch::new(bytes.div_ceil(1024), ByteUnit::KiB).map_err(|e| format!("MP2: a scratch buffer of {bytes} bytes: {e:?}"))?;
    let mut sums = Mp2Sums::new(m, ns);
    let mut blocks = vec![0..0; ranks];
    for start in (0..m).step_by(q * ranks) {
        for (r, block) in blocks.iter_mut().enumerate() {
            *block = (start + r * q).min(m)..(start + (r + 1) * q).min(m);
        }
        let mine = blocks[me].clone();
        let mut columns = k.view_columns_mut(0..mine.len());
        report::timed(phases::INTEGRALS, || store.regroup(Side::I, &blocks, comm, &mut buffers, &mut columns))?;
        report::timed(phases::AMPLITUDES, || sums.add_batch(&mut columns, mine, e_occupied, e_secondary, eps, &mut scratch.get_arena())).map_err(error)?;
    }
    let traffic = store.disk_traffic();
    Ok((sums.finish(comm)?, traffic))
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array4d::{Array4D, Array4DTrait};
    use aedelsten::arrays::matrix::MatrixMathMut;
    use integrals::transform::{eri_ao_to_mo, MoLayout};

    use super::*;
    use crate::test_support::{random_integrals, Lcg};

    /// The batches of 0..m, `size` orbitals each (the last fewer), this rank's: every `ranks`-th from its rank.
    fn rank_batches(m: usize, size: usize, rank: usize, ranks: usize) -> impl Iterator<Item = Range<usize>> {
        let size = size.max(1);
        (0..m.div_ceil(size)).skip(rank).step_by(ranks.max(1)).map(move |b| b * size..((b + 1) * size).min(m))
    }

    /// MP2 by the formulas, from the full (ia|jb): E2 (Hylleraas, at shift `eps`), the shifted equation's E2 and the
    /// two density blocks.
    fn dense(g: &Array4D<f64>, e_occupied: &[f64], e_secondary: &[f64], eps: f64) -> (f64, f64, Matrix<f64>, Matrix<f64>) {
        let (m, ns) = (e_occupied.len(), e_secondary.len());
        let delta = |i: usize, j: usize, a: usize, b: usize| e_secondary[a] + e_secondary[b] - e_occupied[i] - e_occupied[j];
        let shifted = |i, j, a, b| delta(i, j, a, b) + eps * eps / delta(i, j, a, b);
        let t = |i: usize, j: usize, a: usize, b: usize| -g[(i, a, j, b)] / shifted(i, j, a, b);
        let (mut e2, mut e2_shifted) = (0.0, 0.0);
        let (mut occupied, mut secondary) = (Matrix::<f64>::new(m, m), Matrix::<f64>::new(ns, ns));
        for i in 0..m {
            for j in 0..m {
                for a in 0..ns {
                    for b in 0..ns {
                        let u = 2.0 * t(i, j, a, b) - t(i, j, b, a);
                        e2 += u * (2.0 * g[(i, a, j, b)] + delta(i, j, a, b) * t(i, j, a, b));
                        e2_shifted += u * g[(i, a, j, b)];
                    }
                }
            }
        }
        for k in 0..m {
            for l in 0..m {
                let s: f64 = (0..m).flat_map(|i| (0..ns).flat_map(move |a| (0..ns).map(move |b| (i, a, b)))).map(|(i, a, b)| t(i, k, a, b) * (2.0 * t(i, l, a, b) - t(i, l, b, a))).sum();
                occupied[(k, l)] = if k == l { 2.0 } else { 0.0 } - 2.0 * s;
            }
        }
        for a in 0..ns {
            for b in 0..ns {
                let s: f64 = (0..m).flat_map(|i| (0..m).flat_map(move |j| (0..ns).map(move |c| (i, j, c)))).map(|(i, j, c)| t(i, j, c, a) * (2.0 * t(i, j, c, b) - t(i, j, b, c))).sum();
                secondary[(a, b)] = 2.0 * s;
            }
        }
        (e2, e2_shifted, occupied, secondary)
    }

    /// A random system: random orbitals over `n_ao` functions (m occupied, ns secondary), energies with a gap, and the
    /// full (ia|jb) of those orbitals over random AO integrals: for the formulas `iajb[(i, a, j, b)]`, and as `blocks`
    /// (ns^2 x m^2) an ns x ns block (a, b) per column i + m j, the layout K is made of.
    struct System {
        occupied: Matrix<f64>,
        secondary: Matrix<f64>,
        e_occupied: Vec<f64>,
        e_secondary: Vec<f64>,
        iajb: Array4D<f64>,
        blocks: Matrix<f64>,
    }

    fn system(n_ao: usize, m: usize, ns: usize, seed: u64) -> System {
        let (_, g) = random_integrals(n_ao, seed);
        let mut rng = Lcg(seed + 1);
        let mut random = |rows: usize, cols: usize| Matrix::<f64>::new_from_vec(rows, cols, (0..rows * cols).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice());
        let (occupied, secondary) = (random(n_ao, m), random(n_ao, ns));
        let e_occupied: Vec<f64> = (0..m).map(|i| -1.5 + 0.2 * i as f64).collect();
        let e_secondary: Vec<f64> = (0..ns).map(|a| 0.3 + 0.25 * a as f64).collect();
        let mut iajb = Array4D::<f64>::new(m, ns, m, ns);
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        eri_ao_to_mo(&mut iajb, &g, [occupied.view(), secondary.view(), occupied.view(), secondary.view()], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
        // (ia|jb) as (a, b, i, j): the orbitals [o, v, v, o] in MP2's pair layout.
        let mut blocks = Array4D::<f64>::new(ns, ns, m, m);
        eri_ao_to_mo(&mut blocks, &g, [occupied.view(), secondary.view(), secondary.view(), occupied.view()], MoLayout::Qrps, &mut scratch.get_arena()).unwrap();
        let blocks = Matrix::<f64>::new_from_vec(ns * ns, m * m, blocks.get_data().to_vec().into_boxed_slice());
        System { occupied, secondary, e_occupied, e_secondary, iajb, blocks }
    }

    /// The sums of `batches` (ranges of the occupied orbitals) from K made of the dense (ia|jb) (the layout
    /// `PairIntegrals::regroup` gives by i), asserting that each batch allocates nothing.
    fn sums_of(s: &System, batches: impl Iterator<Item = Range<usize>>, eps: f64) -> Mp2Sums {
        let (m, ns) = (s.occupied.cols(), s.secondary.cols());
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        let mut sums = Mp2Sums::new(m, ns);
        for batch in batches {
            // K's column i: the blocks of i + m j, j = 0, 1, ... (every m-th column from i).
            let mut k = Matrix::<f64>::new(ns * ns * m, batch.len());
            for (column, i) in k.iter_mut().zip(batch.clone()) {
                for (block, source) in column.chunks_exact_mut(ns * ns).zip(s.blocks.iter().skip(i).step_by(m)) {
                    block.copy_from_slice(source);
                }
            }
            let before = instrumentation::memory::thread_allocations();
            sums.add_batch(&mut k.view_mut(), batch, &s.e_occupied, &s.e_secondary, eps, &mut scratch.get_arena()).unwrap();
            assert_eq!(instrumentation::memory::thread_allocations(), before, "a batch allocates nothing");
        }
        sums
    }

    fn assert_close(what: &str, a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len(), "{what}: size");
        let largest = a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(largest < 1e-12, "{what}: off by {largest:e}");
    }

    #[test]
    fn mp2_in_batches_equals_the_formulas() {
        let s = system(8, 3, 4, 62);
        let (m, ns) = (3, 4);
        for eps in [0.0, 0.3] {
            let (e2, e2_shifted, occupied, secondary) = dense(&s.iajb, &s.e_occupied, &s.e_secondary, eps);
            for size in [m, 2, 1] {
                let r = sums_of(&s, rank_batches(m, size, 0, 1), eps).finish(&Communicator::single()).unwrap();
                let label = format!("shift {eps}, batches of {size}");
                assert_close(&format!("{label}: E2"), &[r.e2, r.e2_shifted], &[e2, e2_shifted]);
                assert_close(&format!("{label}: occupied density"), r.occupied_density.get_data(), occupied.get_data());
                assert_close(&format!("{label}: secondary density"), r.secondary_density.get_data(), secondary.get_data());
                let trace = |d: &Matrix<f64>| (0..d.rows()).map(|k| d[(k, k)]).sum::<f64>();
                assert!((trace(&r.occupied_density) + trace(&r.secondary_density) - 2.0 * m as f64).abs() < 1e-12, "{label}: electron count");
                if eps == 0.0 {
                    assert!((r.e2 - r.e2_shifted).abs() < 1e-12, "{label}: no shift, one E2");
                }
                let _ = ns;
            }
        }
    }

    /// The spin parts: opposite spin sum t . (ia|jb), same spin sum (t - t^T) . (ia|jb), without a shift.
    #[test]
    fn the_spin_parts_are_the_pair_sums() {
        let s = system(7, 2, 3, 63);
        let r = sums_of(&s, rank_batches(2, 2, 0, 1), 0.0).finish(&Communicator::single()).unwrap();
        let (m, ns) = (2, 3);
        let t = |i: usize, j: usize, a: usize, b: usize| -s.iajb[(i, a, j, b)] / (s.e_secondary[a] + s.e_secondary[b] - s.e_occupied[i] - s.e_occupied[j]);
        let (mut opposite, mut same) = (0.0, 0.0);
        for (i, j, a, b) in (0..m).flat_map(|i| (0..m).flat_map(move |j| (0..ns).flat_map(move |a| (0..ns).map(move |b| (i, j, a, b))))) {
            opposite += t(i, j, a, b) * s.iajb[(i, a, j, b)];
            same += (t(i, j, a, b) - t(i, j, b, a)) * s.iajb[(i, a, j, b)];
        }
        assert_close("spin parts", &[r.opposite_spin, r.same_spin], &[opposite, same]);
    }

    /// The imaginary shift's error is fourth order: halving eps divides E2's distance from MP2's by about 16.
    #[test]
    fn the_imaginary_shift_is_corrected_to_fourth_order() {
        let s = system(7, 2, 3, 64);
        let e2 = |eps: f64| sums_of(&s, rank_batches(2, 1, 0, 1), eps).finish(&Communicator::single()).unwrap().e2;
        let exact = e2(0.0);
        let ratio = (e2(0.04) - exact) / (e2(0.02) - exact);
        assert!((ratio - 16.0).abs() < 0.5, "ratio {ratio}");
    }

    /// On water (STO-3G, 7 functions) through the direct walk: `rmp2` with X whole (the symmetric walk) and in batches
    /// of sigma, (ia|jb) in memory and on disk, regrouped one and more occupied orbitals a rank a round, equals the
    /// formulas on the (ia|jb) of the stored AO integrals, on one rank and over the world (on one node: one X for its
    /// ranks). Any orthonormal orbitals and energies with a gap serve: the walk and the batching are what is tested.
    /// One rank under `cargo test`; every rank under `mpirun -n k <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn rmp2_through_the_direct_walk_equals_the_formulas_on_all_ranks() {
        use integrals::{EriStorage, IntegralInput, Screening};
        let input = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                     Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";
        let path = std::env::temp_dir().join(format!("rspt2_mp2_test_{}.inp", std::process::id()));
        std::fs::write(&path, input).unwrap();
        let mut ctx = aedelsten::AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
        std::fs::remove_file(&path).ok();
        let screening = Screening::from_thresholds(1e-14, 1e-14);
        ctx.set_shell_pairs(screening.overlap).unwrap();
        ctx.set_scratch((4, ByteUnit::MiB)).unwrap();
        let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Stored, false, 0.0, screening).unwrap();
        ctx.set_eri_data(None).unwrap();
        let n = integrals.n_cont;
        let g = Array4D::<f64>::new_from_vec(n, n, n, n, integrals.eris.clone().expect("stored ERIs"));
        let x = orbitals::form_orthonormal_basis(&integrals.overlap, 1e-10).unwrap();
        let (m, ns) = (5, n - 5);
        let block = |range: Range<usize>| Matrix::<f64>::new_from_vec(n, range.len(), x.view_columns(range).get_data().to_vec().into_boxed_slice());
        let (occupied, secondary) = (block(0..m), block(m..n));
        let e_occupied: Vec<f64> = (0..m).map(|i| -1.2 + 0.15 * i as f64).collect();
        let e_secondary: Vec<f64> = (0..ns).map(|a| 0.4 + 0.3 * a as f64).collect();
        let mut iajb = Array4D::<f64>::new(m, ns, m, ns);
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        eri_ao_to_mo(&mut iajb, &g, [occupied.view(), secondary.view(), occupied.view(), secondary.view()], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
        let (e2, _, d_occupied, d_secondary) = dense(&iajb, &e_occupied, &e_secondary, 0.0);
        let walk = Walk { ctx: &ctx, pairwise_threshold: None };
        let world = runtime::communicator::world_for_tests();
        let node_ranks = crate::stage::node_sharing(&world, &ctx).unwrap();
        for (comm, node_ranks, how) in [(Communicator::single(), 1, "one rank"), (world.clone(), node_ranks, "the world")] {
            let shells = crate::stage::shell_bounds(&ctx).unwrap();
            for (size, disk, per_rank) in [(n, false, m), (2, false, 1), (n, true, 2), (3, true, 1)] {
                let path = std::env::temp_dir().join(format!("rspt2_mp2_store_{}_{}_{size}.bin", std::process::id(), comm.rank()));
                let layout = Layout { bounds: crate::stage::sigma_batches(&shells, size), disk: disk.then(|| path.clone()), per_rank };
                let (r, traffic) = rmp2(&walk, &occupied, &secondary, &e_occupied, &e_secondary, 0.0, &layout, &comm, node_ranks).unwrap();
                assert_eq!(traffic.is_some(), disk);
                assert!(!path.exists(), "the store's file removed");
                let label = format!("{how} ({} rank(s), {node_ranks} on a node), batches of {size} functions of sigma, on disk {disk}, {per_rank} a rank a round", comm.size());
                assert_close(&format!("{label}: E2"), &[r.e2], &[e2]);
                assert_close(&format!("{label}: occupied density"), r.occupied_density.get_data(), d_occupied.get_data());
                assert_close(&format!("{label}: secondary density"), r.secondary_density.get_data(), d_secondary.get_data());
            }
        }
    }

    /// The batches of every rank cover the occupied orbitals once, and the ranks' sums add up to one rank's: each
    /// rank's batches under `cargo test` as one rank's share (ranks 1 to 4, some without a batch), and over
    /// MPI_COMM_WORLD under `mpirun -n k <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn the_ranks_batches_add_up_to_one_rank_on_all_ranks() {
        let s = system(7, 3, 3, 65);
        let m = 3;
        let one = sums_of(&s, rank_batches(m, 1, 0, 1), 0.0).finish(&Communicator::single()).unwrap();
        for ranks in 1..=4 {
            let mut covered: Vec<usize> = (0..ranks).flat_map(|r| rank_batches(m, 1, r, ranks)).flatten().collect();
            covered.sort_unstable();
            assert_eq!(covered, (0..m).collect::<Vec<_>>(), "{ranks} ranks");
            let shares: Vec<Mp2Sums> = (0..ranks).map(|r| sums_of(&s, rank_batches(m, 1, r, ranks), 0.0)).collect();
            let mut total = Mp2Sums::new(m, 3);
            for share in shares {
                total.opposite_spin += share.opposite_spin;
                total.same_spin += share.same_spin;
                total.shifted += share.shifted;
                total.occupied.add_in_place(&share.occupied);
                total.secondary.add_in_place(&share.secondary);
            }
            let r = total.finish(&Communicator::single()).unwrap();
            assert_close(&format!("{ranks} ranks: E2"), &[r.e2], &[one.e2]);
            assert_close(&format!("{ranks} ranks: densities"), r.occupied_density.get_data(), one.occupied_density.get_data());
        }
        let world = runtime::communicator::world_for_tests();
        let r = sums_of(&s, rank_batches(m, 1, world.rank(), world.size()), 0.0).finish(&world).unwrap();
        assert_close(&format!("{} rank(s) of the world: E2", world.size()), &[r.e2], &[one.e2]);
        assert_close("the world: densities", r.secondary_density.get_data(), one.secondary_density.get_data());
    }
}
