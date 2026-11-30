// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The (ai|bj) integrals by secondary pairs (a, b): CASPT2's and NEVPT2's case H, and MP2's (ia|jb) = (ai|bj). From the
// half-transformed ERIs X(p, nu, r, sigma) of the direct walk (column-major (m, n, m, n_sigma), p and r over the m
// occupied orbitals the walk was given), i one of X's r and j one of its p (each a run of them: `i_rows`, `j_rows`),
// b from nu and a from sigma: per i the nu quarter X(j, :, i, sigma) C_b, then the sigma quarter, added batch by batch
// of sigma (`accumulate`). Pairs, b slowest:
//
// - triangular (one set of secondary orbitals, i and j over the same occupied ones): a <= b, the partner (bi|aj) =
//   (aj|bi) the same pair's transpose in (i, j);
// - rectangular (two sets: UMP2's alpha-beta case, a of i's spin and b of j's): every (a, b).
//
// Each pair holds an n_j x n_i block, `[(j, i, k)]` for the k-th pair held, in memory or in a file of this rank's
// (`PairFile`) with its third quarter by batches of sigma in another (`SectionFile`, one pass per window of b at the
// end: `finish`). A rank holds a run of the pairs (`PairShape::rank_pairs`). Memory: n_i n_j per pair.

use std::ops::Range;

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut, Array3DViewMut};
use aedelsten::arrays::matrix::{Factor, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::scratch::{Arena, ArenaError};

use crate::cases::Case;
use crate::integrals::nu_quarter_of_r;

/// The doubles of (ai|bj) on disk read into memory at once (`PairFile`'s window): 128 MB.
pub const AIBJ_WINDOW: usize = 1 << 24;

/// The doubles converted to or from bytes at once in the files' I/O.
const IO_CHUNK: usize = 1 << 17;

/// Which pairs (a, b) there are, numbered b slowest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairShape {
    /// a <= b over `ns` secondary orbitals.
    Triangular(usize),
    /// Every (a, b), a over the first `na` and b over the second `nb` secondary orbitals.
    Rectangular(usize, usize),
}

impl PairShape {
    /// How many pairs there are.
    pub fn count(self) -> usize {
        match self {
            PairShape::Triangular(ns) => ns * (ns + 1) / 2,
            PairShape::Rectangular(na, nb) => na * nb,
        }
    }

    /// The pair numbered `k`: (a, b).
    pub fn pair(self, k: usize) -> (usize, usize) {
        match self {
            PairShape::Triangular(_) => {
                let [_, _, a, b] = Case::FPlus.external_set(k, 0);
                (a, b)
            }
            PairShape::Rectangular(na, _) => (k % na.max(1), k / na.max(1)),
        }
    }

    /// The number of the pair (a, b); None for a > b when triangular.
    pub fn index(self, a: usize, b: usize) -> Option<usize> {
        match self {
            PairShape::Triangular(_) => (a <= b).then(|| self.start_of(b) + a),
            PairShape::Rectangular(na, _) => Some(a + na * b),
        }
    }

    /// The number of the first pair with this b (or, past the last b, the count).
    fn start_of(self, b: usize) -> usize {
        match self {
            PairShape::Triangular(_) => b * (b + 1) / 2,
            PairShape::Rectangular(na, _) => na * b,
        }
    }

    /// The a of the pairs with b up to `b_last`: 0..b_last + 1 (triangular) or every a.
    fn a_end(self, b_last: usize) -> usize {
        match self {
            PairShape::Triangular(_) => b_last + 1,
            PairShape::Rectangular(na, _) => na,
        }
    }

    /// The pairs `rank` of `ranks` holds: an even run of them.
    pub fn rank_pairs(self, rank: usize, ranks: usize) -> Range<usize> {
        let (count, ranks) = (self.count(), ranks.max(1));
        count * rank / ranks..count * (rank + 1) / ranks
    }

    /// The b of the pairs `pairs`, from the first's to the last's (both included); None for no pair.
    pub fn span(self, pairs: &Range<usize>) -> Option<(usize, usize)> {
        (!pairs.is_empty()).then(|| (self.pair(pairs.start).1, self.pair(pairs.end - 1).1))
    }

    /// The pairs among `pairs` whose b lies in `window`: a run of pair numbers.
    pub fn held_in(self, window: &Range<usize>, pairs: &Range<usize>) -> Range<usize> {
        let (start, end) = (self.start_of(window.start), self.start_of(window.end));
        start.max(pairs.start)..end.min(pairs.end).max(start.max(pairs.start))
    }

    /// The windows of b of `PairIntegrals::finish` over the pairs `pairs` (blocks of `ni` x `nj`, batches of at most
    /// `n_sigma` functions): consecutive b, as many as keep the window's (ai|bj) and its read buffer (n_j n_sigma per
    /// b) within `AIBJ_WINDOW` doubles each, at least one b.
    fn windows(self, (ni, nj): (usize, usize), pairs: Range<usize>, n_sigma: usize) -> impl Iterator<Item = Range<usize>> {
        let (mut next, end) = self.span(&pairs).map_or((0, 0), |(first, last)| (first, last + 1));
        std::iter::from_fn(move || {
            if next >= end {
                return None;
            }
            let start = next;
            next += 1;
            while next < end && ni * nj * self.held_in(&(start..next + 1), &pairs).len() <= AIBJ_WINDOW && nj * n_sigma * (next + 1 - start) <= AIBJ_WINDOW {
                next += 1;
            }
            Some(start..next)
        })
    }
}

/// (ai|bj) of the pairs `pairs` held, i over X's r of `i_rows` and j over its p of `j_rows`.
pub struct PairIntegrals {
    shape: PairShape,
    i_rows: Range<usize>,
    j_rows: Range<usize>,
    pairs: Range<usize>,
    store: Store,
}

/// Where the blocks are: in memory (`[(j, i, k)]`), or in this rank's file with the file of its third quarter.
enum Store {
    Memory(Array3D<f64>),
    Disk(PairFile, SectionFile),
}

impl PairIntegrals {
    /// The pairs `pairs` of `shape`, zero, in memory.
    pub fn zeros(shape: PairShape, i_rows: Range<usize>, j_rows: Range<usize>, pairs: Range<usize>) -> PairIntegrals {
        assert!(pairs.end <= shape.count(), "pairs {pairs:?} of {}", shape.count());
        let store = Store::Memory(Array3D::new(j_rows.len(), i_rows.len(), pairs.len()));
        PairIntegrals { shape, i_rows, j_rows, pairs, store }
    }

    /// `zeros` in a new file at `path` (removed when dropped) instead of memory, read through a window of at most
    /// `window` doubles (`PairFile`), and its third quarter in a file beside it (`path` with `.sections` added).
    pub fn zeros_on_disk(shape: PairShape, i_rows: Range<usize>, j_rows: Range<usize>, pairs: Range<usize>, path: &std::path::Path, window: usize) -> Result<PairIntegrals, String> {
        assert!(pairs.end <= shape.count(), "pairs {pairs:?} of {}", shape.count());
        let dims = (i_rows.len(), j_rows.len());
        let file = PairFile::create(path, dims, pairs.len(), window)?;
        let mut sections_path = path.as_os_str().to_owned();
        sections_path.push(".sections");
        let sections = SectionFile::create(std::path::Path::new(&sections_path), dims, shape, &pairs)?;
        Ok(PairIntegrals { shape, i_rows, j_rows, pairs, store: Store::Disk(file, sections) })
    }

    /// The pairs there are.
    pub fn shape(&self) -> PairShape {
        self.shape
    }

    /// The pairs held.
    pub fn pairs(&self) -> &Range<usize> {
        &self.pairs
    }

    /// The bytes of `pairs` pairs of `ni` x `nj` blocks: what memory, or the file, holds.
    pub fn bytes(ni: usize, nj: usize, pairs: usize) -> usize {
        8 * ni * nj * pairs
    }

    /// What the store on disk holds in memory: its window (at most `AIBJ_WINDOW` doubles, or every pair held) and its
    /// I/O buffer.
    pub fn disk_held_bytes(ni: usize, nj: usize, pairs: usize) -> usize {
        8 * (AIBJ_WINDOW / (ni * nj).max(1)).clamp(1, pairs.max(1)) * ni * nj + 8 * IO_CHUNK
    }

    /// The bytes of the third quarter on disk over `n` basis functions (`SectionFile`): n_i n_j n_b n.
    pub fn sections_bytes(shape: PairShape, (ni, nj): (usize, usize), n: usize, pairs: &Range<usize>) -> usize {
        8 * ni * nj * n * shape.span(pairs).map_or(0, |(first, last)| last + 1 - first)
    }

    /// The bytes written to and read from this rank's files so far; none in memory.
    pub fn disk_traffic(&self) -> Option<[usize; 2]> {
        match &self.store {
            Store::Memory(_) => None,
            Store::Disk(file, sections) => Some([file.written.get() + sections.written.get(), file.read.get() + sections.read.get()]),
        }
    }

    /// Zero, for `accumulate` to add the batches into (on disk, `finish` writes every pair whole).
    pub fn zero(&mut self) {
        if let Store::Memory(blocks) = &mut self.store {
            blocks.get_data_mut().fill(0.0);
        }
    }

    /// The blocks in memory, to set (tests and small systems).
    pub fn memory_mut(&mut self) -> Option<&mut Array3D<f64>> {
        match &mut self.store {
            Store::Memory(blocks) => Some(blocks),
            Store::Disk(..) => None,
        }
    }

    /// (ai|bj), i and j numbered within their rows, the pair (a, b) held (a <= b when triangular). Panics otherwise.
    pub fn value(&self, a: usize, i: usize, b: usize, j: usize) -> f64 {
        let k = self.held(a, b);
        match &self.store {
            Store::Memory(blocks) => blocks[(j, i, k)],
            Store::Disk(file, _) => file.value(i, j, k),
        }
    }

    /// Where the pair (a, b) is among those held. Panics if it is not held.
    fn held(&self, a: usize, b: usize) -> usize {
        match self.shape.index(a, b) {
            Some(pair) if self.pairs.contains(&pair) => pair - self.pairs.start,
            _ => panic!("secondary pair ({a}, {b}) not held (pairs {:?})", self.pairs),
        }
    }

    /// The scratch of `accumulate` for a batch of `n_sigma` functions, in bytes: the nu quarter of one i (n_j n_b
    /// n_sigma, n_b the pairs' b) and, in memory, its tile (n_j n_b a_end), on disk its block of the third quarter
    /// (the same size as the nu quarter).
    pub fn accumulate_scratch(shape: PairShape, (_, nj): (usize, usize), pairs: &Range<usize>, n_sigma: usize, disk: bool) -> usize {
        let (nb, a_end) = shape.span(pairs).map_or((0, 0), |(first, last)| (last + 1 - first, shape.a_end(last)));
        let second = if disk { nj * nb * n_sigma } else { nj * nb * a_end };
        8 * (nj * nb * n_sigma + second) + 3 * 64
    }

    /// Adds a batch of sigma (`sigma`, a run of the n basis functions) from its X (`x`, column-major (m, n, m,
    /// n_sigma)): per i the nu quarter X(j, :, i, sigma) C_b (`c_b`: n x the b orbitals) for the b of the pairs held,
    /// then in memory the sigma quarter (`c_a`: n x the a orbitals) added into the blocks, on disk the nu quarter
    /// written to the third quarter's file instead (`finish` does its sigma quarter). Scratch from `arena`
    /// (`accumulate_scratch`), free again on return; nothing else allocated.
    pub fn accumulate(&mut self, x: &[f64], (m, n): (usize, usize), sigma: Range<usize>, c_b: &MatrixView<'_, f64>, c_a: &MatrixView<'_, f64>, arena: &mut Arena<'_>) -> Result<(), String> {
        let (n_sigma, nj) = (sigma.len(), self.j_rows.len());
        assert_eq!(x.len(), m * n * m * n_sigma, "X over {m} orbitals and {n_sigma} of sigma");
        assert!(self.i_rows.end <= m && self.j_rows.end <= m && sigma.end <= n, "rows {:?}, {:?} of {m}; sigma {sigma:?} of {n}", self.i_rows, self.j_rows);
        let Some((first, last)) = self.shape.span(&self.pairs) else { return Ok(()) };
        if n_sigma == 0 || nj == 0 || self.i_rows.is_empty() {
            return Ok(());
        }
        let (nb, a_end) = (last + 1 - first, self.shape.a_end(last));
        let error = |e: ArenaError| e.to_string();
        let c_sigma = c_a.view_columns(0..a_end);
        let c_sigma = c_sigma.view_rows(sigma.clone());
        arena.scope(|scratch| {
            let mut v = MatrixViewMut::<f64>::from_arena(nj * nb, n_sigma, scratch).map_err(error)?;
            match &mut self.store {
                Store::Disk(_, sections) => {
                    let staged = scratch.alloc::<f64>(nj * n_sigma * nb).map_err(error)?;
                    for (i, r) in self.i_rows.clone().enumerate() {
                        nu_quarter_of_r(x, (m, n), r, self.j_rows.clone(), c_b, first..first + nb, &mut v);
                        // Y(j, b, i, sigma) as the file's (j, sigma, b) block of i: a copy into the file's layout.
                        for (s, column) in v.iter().enumerate() {
                            for (b, rows) in column.chunks_exact(nj).enumerate() {
                                staged[nj * (s + n_sigma * b)..][..nj].copy_from_slice(rows);
                            }
                        }
                        sections.write(&sigma, i, staged)?;
                    }
                }
                Store::Memory(blocks) => {
                    let mut tile = MatrixViewMut::<f64>::from_arena(nj * nb, a_end, scratch).map_err(error)?;
                    for (i, r) in self.i_rows.clone().enumerate() {
                        nu_quarter_of_r(x, (m, n), r, self.j_rows.clone(), c_b, first..first + nb, &mut v);
                        v.matmul_prealloc(&c_sigma, &mut tile);
                        // Column a, per b from `first` the n_j rows j.
                        for b in first..=last {
                            let held = self.shape.held_in(&(b..b + 1), &self.pairs);
                            let a0 = held.start - self.shape.start_of(b);
                            for (a, k) in (a0..).zip(held.start - self.pairs.start..held.end - self.pairs.start) {
                                let rows = &tile.get_col(a)[nj * (b - first)..][..nj];
                                for (target, value) in blocks.get_fibre_mut((i, k)).iter_mut().zip(rows) {
                                    *target += value;
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// The scratch of `accumulate` and `finish` for batches of at most `n_sigma` functions, the larger, in bytes.
    pub fn scratch_bytes(&self, n_sigma: usize) -> usize {
        let dims = (self.i_rows.len(), self.j_rows.len());
        let disk = matches!(self.store, Store::Disk(..));
        let finish = if disk { PairIntegrals::finish_scratch(self.shape, dims, &self.pairs, n_sigma) } else { 0 };
        PairIntegrals::accumulate_scratch(self.shape, dims, &self.pairs, n_sigma, disk).max(finish)
    }

    /// The scratch of `finish` for batches of at most `n_sigma` functions, in bytes: per window of b its (ai|bj) and
    /// its read buffer, the largest.
    pub fn finish_scratch(shape: PairShape, (ni, nj): (usize, usize), pairs: &Range<usize>, n_sigma: usize) -> usize {
        let windows = shape.windows((ni, nj), pairs.clone(), n_sigma);
        8 * windows.map(|w| ni * nj * shape.held_in(&w, pairs).len() + nj * n_sigma * w.len()).max().unwrap_or(0) + 2 * 64
    }

    /// On disk, once every batch of sigma is in (`bounds`: the batches' first functions, then n): the sigma quarter,
    /// (ai|bj) = sum_sigma C_sigma,a Y(j, b, i, sigma), window by window of b, each window written whole. Per batch and
    /// i one read and per b one product added into the window. `c_a`: n x the a orbitals. Scratch from `arena`
    /// (`finish_scratch`). Nothing in memory.
    pub fn finish(&mut self, c_a: &MatrixView<'_, f64>, bounds: &[usize], arena: &mut Arena<'_>) -> Result<(), String> {
        let Store::Disk(file, sections) = &self.store else { return Ok(()) };
        let (ni, nj) = (self.i_rows.len(), self.j_rows.len());
        let widest = bounds.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        let error = |e: ArenaError| e.to_string();
        for window in self.shape.windows((ni, nj), self.pairs.clone(), widest) {
            let held = self.shape.held_in(&window, &self.pairs);
            arena.scope(|scratch| {
                let values = scratch.alloc_zeroed::<f64>(ni * held.len() * nj).map_err(error)?;
                let buffer = scratch.alloc::<f64>(nj * widest * window.len()).map_err(error)?;
                for sigma in bounds.windows(2).map(|w| w[0]..w[1]) {
                    let block = &mut buffer[..nj * sigma.len() * window.len()];
                    for i in 0..ni {
                        sections.read(&sigma, i, &window, block)?;
                        for (b, y) in window.clone().zip(block.chunks_exact(nj * sigma.len())) {
                            let pairs = self.shape.held_in(&(b..b + 1), &self.pairs);
                            let a0 = pairs.start - self.shape.start_of(b);
                            let columns = c_a.view_columns(a0..a0 + pairs.len());
                            let c = columns.view_rows(sigma.clone());
                            let start = nj * (held.len() * i + pairs.start - held.start);
                            let mut target = MatrixViewMut::new(nj, pairs.len(), &mut values[start..start + nj * pairs.len()]);
                            MatrixView::new(nj, sigma.len(), y).matmul_scaled_prealloc(&c, &mut target, 1.0, 1.0);
                        }
                    }
                }
                file.write_pairs(held.start - self.pairs.start..held.end - self.pairs.start, values)
            })?;
        }
        Ok(())
    }
}

/// Which occupied index the integrals are regrouped by (`PairIntegrals::regroup`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// By i: per i, `k[(a + n_a (b + n_b j))]` = (ia|jb) for every a, b (both orders when triangular) and j.
    I,
    /// By j (rectangular only): per j, `k[(b + n_b (a + n_a i))]` = (jb|ia) for every b, a and i.
    J,
}

/// The buffers of `PairIntegrals::regroup`, made once at their largest (`RegroupBuffers::bytes`).
pub struct RegroupBuffers {
    send: Vec<f64>,
    recv: Vec<f64>,
    block: Vec<f64>,
}

impl RegroupBuffers {
    /// For rounds of at most `per_rank` target indices on every rank of `ranks`, this rank holding `held` pairs (with
    /// several ranks: what it sends and receives a round), and a pair's block (`ni` x `nj`) read from disk.
    pub fn new(store: &PairIntegrals, side: Side, per_rank: usize, ranks: usize) -> RegroupBuffers {
        let [send, recv, block] = RegroupBuffers::sizes(store.shape, (store.i_rows.len(), store.j_rows.len()), side, per_rank, ranks, store.pairs.len());
        RegroupBuffers { send: vec![0.0; send], recv: vec![0.0; recv], block: vec![0.0; block] }
    }

    /// The bytes `new` takes.
    pub fn bytes(shape: PairShape, dims: (usize, usize), side: Side, per_rank: usize, ranks: usize, held: usize) -> usize {
        8 * RegroupBuffers::sizes(shape, dims, side, per_rank, ranks, held).iter().sum::<usize>()
    }

    /// The doubles of the send and receive buffers and of the block: one rank fills K directly through one pair's
    /// values; with several, a round's send is `per_rank` targets of every rank from this rank's pairs, its receive
    /// `per_rank` targets from every pair (at most the most any rank holds, times the ranks).
    fn sizes(shape: PairShape, (ni, nj): (usize, usize), side: Side, per_rank: usize, ranks: usize, held: usize) -> [usize; 3] {
        let per_pair = per_pair(shape, side, (ni, nj));
        let most = (0..ranks.max(1)).map(|r| shape.rank_pairs(r, ranks.max(1)).len()).max().unwrap_or(0);
        let (send, recv) = if ranks > 1 { (per_rank * ranks * held * per_pair, per_rank * ranks * most * per_pair) } else { (per_pair, 0) };
        [send, recv, ni * nj]
    }
}

/// The values a pair gives one target index: by i its column of j (and, triangular, its row: the pair's other order);
/// by j its row of i.
fn per_pair(shape: PairShape, side: Side, (ni, nj): (usize, usize)) -> usize {
    match (shape, side) {
        (PairShape::Triangular(_), Side::I) => nj + ni,
        (PairShape::Rectangular(..), Side::I) => nj,
        (_, Side::J) => ni,
    }
}

impl PairIntegrals {
    /// The rows of K per target index (`regroup`): n_a n_b n_j by i, n_b n_a n_i by j.
    pub fn regroup_rows(&self, side: Side) -> usize {
        let (na, nb) = self.set_sizes();
        na * nb * match side {
            Side::I => self.j_rows.len(),
            Side::J => self.i_rows.len(),
        }
    }

    /// The numbers of a and of b orbitals.
    fn set_sizes(&self) -> (usize, usize) {
        match self.shape {
            PairShape::Triangular(ns) => (ns, ns),
            PairShape::Rectangular(na, nb) => (na, nb),
        }
    }

    /// The pairs held in order, each block (n_j x n_i, column-major) to `visit`: in memory where it is, on disk read
    /// into `block` through the file's window (one pass over the file).
    fn for_each_pair(&self, block: &mut [f64], mut visit: impl FnMut(usize, &[f64])) {
        let size = self.i_rows.len() * self.j_rows.len();
        match &self.store {
            Store::Memory(blocks) => {
                for (k, data) in self.pairs.clone().zip(blocks.get_data().chunks_exact(size.max(1))) {
                    visit(k, data);
                }
            }
            Store::Disk(file, _) => {
                let mut window = file.window.borrow_mut();
                let (ni, nj) = (self.i_rows.len(), self.j_rows.len());
                for first in (0..self.pairs.len()).step_by(file.capacity.max(1)) {
                    file.load(first, &mut window);
                    for local in window.0.clone() {
                        for (i, column) in block[..size].chunks_exact_mut(nj.max(1)).enumerate().take(ni) {
                            column.copy_from_slice(&window.1[(i * file.capacity + local - first) * nj..][..nj]);
                        }
                        visit(self.pairs.start + local, &block[..size]);
                    }
                }
            }
        }
    }

    /// The integrals regrouped by one occupied index (`side`): this rank's targets `blocks[comm.rank()]` (a run of i,
    /// or of j) into `k` (`regroup_rows` x their count, column-major), every rank's pairs contributing; `blocks[r]` the
    /// targets of rank r this round. One rank fills `k` directly; several send each rank its targets' values from
    /// their pairs (one all-to-all). `k`'s rows that no pair reaches are left as they are (none, for whole pairs).
    /// Through `buffers` (`RegroupBuffers::new`); nothing allocated. Collective.
    pub fn regroup(&self, side: Side, blocks: &[Range<usize>], comm: &runtime::communicator::Communicator, buffers: &mut RegroupBuffers, k: &mut MatrixViewMut<'_, f64>) -> Result<(), String> {
        let (ranks, me) = (comm.size(), comm.rank());
        assert_eq!(blocks.len(), ranks, "a run of targets per rank");
        assert!(side == Side::I || matches!(self.shape, PairShape::Rectangular(..)), "by j only for two sets");
        let (ni, nj) = (self.i_rows.len(), self.j_rows.len());
        let (na, nb) = self.set_sizes();
        assert_eq!((k.rows(), k.cols()), (self.regroup_rows(side), blocks[me].len()), "K for this rank's targets");
        let per_pair = per_pair(self.shape, side, (ni, nj));
        let triangular = matches!(self.shape, PairShape::Triangular(_));
        // A pair's values for target t: its column (by i), then its row (triangular); or its row (by j).
        let values = |data: &[f64], t: usize, out: &mut [f64]| match side {
            Side::I => {
                out[..nj].copy_from_slice(&data[t * nj..][..nj]);
                if triangular {
                    for (o, column) in out[nj..].iter_mut().zip(data.chunks_exact(nj)) {
                        *o = column[t];
                    }
                }
            }
            Side::J => {
                for (o, column) in out.iter_mut().zip(data.chunks_exact(nj)) {
                    *o = column[t];
                }
            }
        };
        // Into K's column of a target: per j (by i) or per i (by j), the pair's place in each block.
        let shape = self.shape;
        // A pair's values scattered into K's column, seen as (a, b, j) by i or (b, a, i) by j: one element per block.
        let place = move |pair: usize, from: &[f64], column: &mut [f64]| {
            let (a, b) = shape.pair(pair);
            match side {
                Side::I => {
                    let mut blocks = Array3DViewMut::new(na, nb, nj, column);
                    for (j, value) in from[..nj].iter().enumerate() {
                        blocks[(a, b, j)] = *value;
                    }
                    if triangular {
                        for (j, value) in from[nj..].iter().enumerate() {
                            blocks[(b, a, j)] = *value;
                        }
                    }
                }
                Side::J => {
                    let mut blocks = Array3DViewMut::new(nb, na, ni, column);
                    for (i, value) in from.iter().enumerate() {
                        blocks[(b, a, i)] = *value;
                    }
                }
            }
        };
        let RegroupBuffers { send, recv, block } = buffers;
        if ranks == 1 {
            // Straight into K, through one pair's values.
            let targets = blocks[0].clone();
            let one = &mut send[..per_pair];
            self.for_each_pair(block, |pair, data| {
                for (column, t) in k.iter_mut().zip(targets.clone()) {
                    values(data, t, one);
                    place(pair, one, column);
                }
            });
            return Ok(());
        }
        // This rank's pairs to every rank's targets: per rank, per target, per pair its values.
        let held = self.pairs.len();
        let mut send_counts = vec![0i32; ranks];
        let mut send_displs = vec![0i32; ranks];
        let mut at = 0usize;
        for (r, targets) in blocks.iter().enumerate() {
            let count = targets.len() * held * per_pair;
            (send_counts[r], send_displs[r]) = (i32::try_from(count).map_err(|_| "regroup: a message too large".to_string())?, i32::try_from(at).map_err(|_| "regroup: buffers too large".to_string())?);
            at += count;
        }
        assert!(at <= send.len(), "regroup: {at} doubles to send, a buffer of {}", send.len());
        self.for_each_pair(block, |pair, data| {
            let local = pair - self.pairs.start;
            for (targets, &displ) in blocks.iter().zip(&send_displs) {
                for (position, t) in targets.clone().enumerate() {
                    let start = displ as usize + (position * held + local) * per_pair;
                    values(data, t, &mut send[start..start + per_pair]);
                }
            }
        });
        let mine = blocks[me].len();
        let sources: Vec<Range<usize>> = (0..ranks).map(|r| shape.rank_pairs(r, ranks)).collect();
        let mut recv_counts = vec![0i32; ranks];
        let mut recv_displs = vec![0i32; ranks];
        let mut offset = 0usize;
        for (r, pairs) in sources.iter().enumerate() {
            let count = mine * pairs.len() * per_pair;
            (recv_counts[r], recv_displs[r]) = (i32::try_from(count).map_err(|_| "regroup: a message too large".to_string())?, i32::try_from(offset).map_err(|_| "regroup: buffers too large".to_string())?);
            offset += count;
        }
        assert!(offset <= recv.len(), "regroup: {offset} doubles to receive, a buffer of {}", recv.len());
        comm.all_to_all(&send[..at], &send_counts, &send_displs, &mut recv[..offset], &recv_counts, &recv_displs).map_err(|e| e.to_string())?;
        for (pairs, &displ) in sources.iter().zip(&recv_displs) {
            for (position, column) in k.iter_mut().enumerate() {
                for (local, pair) in pairs.clone().enumerate() {
                    let start = displ as usize + (position * pairs.len() + local) * per_pair;
                    place(pair, &recv[start..start + per_pair], column);
                }
            }
        }
        Ok(())
    }
}

/// Writes `values` at byte `offset` of `file` through `bytes` (a buffer of `IO_CHUNK` doubles' bytes).
fn write_doubles(file: &std::fs::File, path: &std::path::Path, bytes: &mut [u8], mut offset: u64, values: &[f64]) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    for chunk in values.chunks(IO_CHUNK) {
        for (target, value) in bytes.chunks_exact_mut(8).zip(chunk) {
            target.copy_from_slice(&value.to_ne_bytes());
        }
        file.write_all_at(&bytes[..8 * chunk.len()], offset).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        offset += 8 * chunk.len() as u64;
    }
    Ok(())
}

/// Reads `values.len()` doubles from byte `offset` of `file` through `bytes` (as `write_doubles`).
fn read_doubles(file: &std::fs::File, path: &std::path::Path, bytes: &mut [u8], mut offset: u64, values: &mut [f64]) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    for chunk in values.chunks_mut(IO_CHUNK) {
        let bytes = &mut bytes[..8 * chunk.len()];
        file.read_exact_at(bytes, offset).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        for (value, source) in chunk.iter_mut().zip(bytes.chunks_exact(8)) {
            *value = f64::from_ne_bytes(source.try_into().expect("8 bytes"));
        }
        offset += 8 * chunk.len() as u64;
    }
    Ok(())
}

/// The third quarter by batches of sigma: Y(j, b, i, sigma) = sum_nu C_nu,b X(j, nu, i, sigma) for the n_i i and n_j j,
/// the b of the pairs held (from `first`, `nb` of them) and every sigma. The batch of sigma S takes the bytes from
/// `8 n_i n_j n_b S.start` on, per i (slowest) its (j, sigma, b) block: one write per i and batch, and a window of b
/// one read per i and batch (`PairIntegrals::finish`). Removed when dropped; the bytes written and read counted.
struct SectionFile {
    file: std::fs::File,
    path: std::path::PathBuf,
    ni: usize,
    nj: usize,
    first: usize,
    nb: usize,
    bytes: std::cell::RefCell<Vec<u8>>,
    written: std::cell::Cell<usize>,
    read: std::cell::Cell<usize>,
}

impl SectionFile {
    /// A new file at `path` for the pairs `pairs` of `shape` over n_i x n_j blocks.
    fn create(path: &std::path::Path, (ni, nj): (usize, usize), shape: PairShape, pairs: &Range<usize>) -> Result<SectionFile, String> {
        let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        let (first, nb) = shape.span(pairs).map_or((0, 0), |(first, last)| (first, last + 1 - first));
        Ok(SectionFile {
            file,
            path: path.to_path_buf(),
            ni,
            nj,
            first,
            nb,
            bytes: std::cell::RefCell::new(vec![0; 8 * IO_CHUNK]),
            written: std::cell::Cell::new(0),
            read: std::cell::Cell::new(0),
        })
    }

    /// Where the block of `i` in the batch `sigma` begins, plus `b - first` of its b, in bytes.
    fn offset(&self, sigma: &Range<usize>, i: usize, b: usize) -> u64 {
        8 * (self.ni * self.nj * self.nb * sigma.start + self.nj * sigma.len() * (self.nb * i + b - self.first)) as u64
    }

    /// The (j, sigma, b) block of `i` in the batch `sigma`.
    fn write(&self, sigma: &Range<usize>, i: usize, block: &[f64]) -> Result<(), String> {
        assert_eq!(block.len(), self.nj * sigma.len() * self.nb, "the block of i {i} in sigma {sigma:?}");
        write_doubles(&self.file, &self.path, &mut self.bytes.borrow_mut(), self.offset(sigma, i, self.first), block)?;
        self.written.set(self.written.get() + 8 * block.len());
        Ok(())
    }

    /// The (j, sigma) blocks of `i` in the batch `sigma` for the b of `window`, into `block`.
    fn read(&self, sigma: &Range<usize>, i: usize, window: &Range<usize>, block: &mut [f64]) -> Result<(), String> {
        assert_eq!(block.len(), self.nj * sigma.len() * window.len(), "the window {window:?} of i {i} in sigma {sigma:?}");
        read_doubles(&self.file, &self.path, &mut self.bytes.borrow_mut(), self.offset(sigma, i, window.start), block)?;
        self.read.set(self.read.get() + 8 * block.len());
        Ok(())
    }
}

impl Drop for SectionFile {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_file(&self.path) {
            eprintln!("Warning: could not remove {}: {e}", self.path.display());
        }
    }
}

/// (ai|bj) of a rank's pairs in a file: for each i (slowest), each pair, each j, so `finish` writes a window of pairs
/// in n_i writes (`write_pairs`) and a reader takes one in n_i reads. Read through the window (at most `capacity`
/// pairs, loaded from the pair asked for on a miss: the readers go pair by pair); the bytes written and read counted.
/// Removed when dropped. I/O through a byte buffer of `IO_CHUNK` doubles.
struct PairFile {
    file: std::fs::File,
    path: std::path::PathBuf,
    ni: usize,
    nj: usize,
    pairs: usize,
    capacity: usize,
    window: std::cell::RefCell<(Range<usize>, Vec<f64>)>,
    bytes: std::cell::RefCell<Vec<u8>>,
    written: std::cell::Cell<usize>,
    read: std::cell::Cell<usize>,
}

impl PairFile {
    /// A new file at `path` for `pairs` pairs of n_i x n_j blocks, read through a window of at most `window` doubles
    /// (at least one pair).
    fn create(path: &std::path::Path, (ni, nj): (usize, usize), pairs: usize, window: usize) -> Result<PairFile, String> {
        let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        let capacity = (window / (ni * nj).max(1)).clamp(1, pairs.max(1));
        Ok(PairFile {
            file,
            path: path.to_path_buf(),
            ni,
            nj,
            pairs,
            capacity,
            window: std::cell::RefCell::new((0..0, vec![0.0; capacity * ni * nj])),
            bytes: std::cell::RefCell::new(vec![0; 8 * IO_CHUNK]),
            written: std::cell::Cell::new(0),
            read: std::cell::Cell::new(0),
        })
    }

    /// Writes `values` (per i, slowest, the pairs `held` of those this file holds, each n_j values of j) at their
    /// place: one write per i.
    fn write_pairs(&self, held: Range<usize>, values: &[f64]) -> Result<(), String> {
        let (ni, nj, row) = (self.ni, self.nj, held.len() * self.nj);
        assert!(held.end <= self.pairs && values.len() == ni * row, "pairs {held:?} of (ai|bj)");
        let mut bytes = self.bytes.borrow_mut();
        for (i, values) in values.chunks_exact(row.max(1)).enumerate() {
            write_doubles(&self.file, &self.path, &mut bytes, 8 * ((i * self.pairs + held.start) * nj) as u64, values)?;
        }
        self.written.set(self.written.get() + 8 * values.len());
        // The window may hold pairs written now.
        self.window.borrow_mut().0 = 0..0;
        Ok(())
    }

    /// (ai|bj) of the k-th pair: the window from it loaded first if it does not hold it. Panics on a read error (the
    /// file was written by this process a moment before).
    fn value(&self, i: usize, j: usize, k: usize) -> f64 {
        let mut window = self.window.borrow_mut();
        if !window.0.contains(&k) {
            self.load(k, &mut window);
        }
        window.1[(i * self.capacity + k - window.0.start) * self.nj + j]
    }

    /// The window from pair `first` on: per i, its pairs' n_j values, one read each.
    fn load(&self, first: usize, window: &mut (Range<usize>, Vec<f64>)) {
        let (ni, nj, count) = (self.ni, self.nj, self.capacity.min(self.pairs - first));
        let mut bytes = self.bytes.borrow_mut();
        for i in 0..ni {
            let target = &mut window.1[i * self.capacity * nj..][..count * nj];
            read_doubles(&self.file, &self.path, &mut bytes, 8 * ((i * self.pairs + first) * nj) as u64, target).unwrap_or_else(|e| panic!("{e}"));
        }
        self.read.set(self.read.get() + 8 * ni * count * nj);
        window.0 = first..first + count;
    }
}

impl Drop for PairFile {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_file(&self.path) {
            eprintln!("Warning: could not remove {}: {e}", self.path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array4d::{Array4D, Array4DTrait};
    use aedelsten::arrays::matrix::Matrix;
    use aedelsten::arrays::scratch::{Scratch, ByteUnit};
    use integrals::transform::{eri_ao_to_mo, MoLayout};

    use super::*;
    use crate::test_support::{random_integrals, Lcg};

    fn random(rows: usize, cols: usize, seed: u64) -> Matrix<f64> {
        let mut rng = Lcg(seed);
        Matrix::<f64>::new_from_vec(rows, cols, (0..rows * cols).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice())
    }

    /// The numbering: every pair once, b slowest, `index` its inverse; the ranks' runs cover the pairs once.
    #[test]
    fn the_pairs_are_numbered_b_slowest() {
        for shape in [PairShape::Triangular(4), PairShape::Rectangular(3, 2)] {
            let pairs: Vec<(usize, usize)> = (0..shape.count()).map(|k| shape.pair(k)).collect();
            for (k, &(a, b)) in pairs.iter().enumerate() {
                assert_eq!(shape.index(a, b), Some(k), "{shape:?}: pair {k}");
            }
            assert!(pairs.windows(2).all(|w| w[0].1 <= w[1].1), "{shape:?}: b slowest");
            for ranks in 1..=5 {
                let covered: Vec<usize> = (0..ranks).flat_map(|r| shape.rank_pairs(r, ranks)).collect();
                assert_eq!(covered, (0..shape.count()).collect::<Vec<_>>(), "{shape:?} over {ranks} ranks");
            }
        }
        assert_eq!(PairShape::Triangular(4).index(2, 1), None);
    }

    /// Regrouped by i (and, with two sets, by j) over the ranks of the world, each holding its run of the pairs, in
    /// memory and on disk: every rank's K is (ia|jb) (or (jb|ia)) of its targets for every a, b and the other index;
    /// the targets in rounds of one, two and all per rank. One rank under `cargo test`; every rank under `mpirun -n k
    /// <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn the_pairs_regrouped_by_an_occupied_index_on_all_ranks() {
        let world = runtime::communicator::world_for_tests();
        let (ranks, me) = (world.size(), world.rank());
        let (n_ao, m) = (8, 4);
        let (_, g) = random_integrals(n_ao, 81);
        let occupied = random(n_ao, m, 82);
        let (set_a, set_b) = (random(n_ao, 3, 83), random(n_ao, 2, 84));
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        let cases = [(PairShape::Triangular(3), 0..4, 0..4, &set_a, &set_a), (PairShape::Rectangular(3, 2), 0..2, 2..4, &set_a, &set_b)];
        for (shape, i_rows, j_rows, c_a, c_b) in cases {
            let (ni, nj, na, nb) = (i_rows.len(), j_rows.len(), c_a.cols(), c_b.cols());
            let mut dense = Array4D::<f64>::new(na, ni, nb, nj);
            eri_ao_to_mo(&mut dense, &g, [c_a.view(), occupied.view_columns(i_rows.clone()), c_b.view(), occupied.view_columns(j_rows.clone())], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
            let pairs = shape.rank_pairs(me, ranks);
            for disk in [false, true] {
                let path = std::env::temp_dir().join(format!("facett_test_regroup_{}_{me}_{}.bin", std::process::id(), shape.count()));
                let mut store = PairIntegrals::zeros(shape, i_rows.clone(), j_rows.clone(), pairs.clone());
                let blocks = store.memory_mut().unwrap();
                for (local, pair) in pairs.clone().enumerate() {
                    let (a, b) = shape.pair(pair);
                    for i in 0..ni {
                        for j in 0..nj {
                            blocks[(j, i, local)] = dense[(a, i, b, j)];
                        }
                    }
                }
                if disk {
                    // The same pairs written to a file through `finish` from its sections would need X; the blocks
                    // are copied into a file store instead (its layout: per i, the pairs, their j).
                    let file = PairFile::create(&path, (ni, nj), pairs.len(), 2 * ni * nj).unwrap();
                    let mut values = vec![0.0; ni * pairs.len() * nj];
                    for (local, block) in store.memory_mut().unwrap().get_data().chunks_exact((ni * nj).max(1)).enumerate() {
                        for (i, column) in block.chunks_exact(nj).enumerate() {
                            values[(i * pairs.len() + local) * nj..][..nj].copy_from_slice(column);
                        }
                    }
                    file.write_pairs(0..pairs.len(), &values).unwrap();
                    let mut sections = path.as_os_str().to_owned();
                    sections.push(".sections");
                    let sections = SectionFile::create(std::path::Path::new(&sections), (ni, nj), shape, &pairs).unwrap();
                    store.store = Store::Disk(file, sections);
                }
                let sides: &[Side] = if matches!(shape, PairShape::Triangular(_)) { &[Side::I] } else { &[Side::I, Side::J] };
                for &side in sides {
                    let targets = if side == Side::I { ni } else { nj };
                    for per_rank in [1, 2, targets.div_ceil(ranks)] {
                        let mut buffers = RegroupBuffers::new(&store, side, per_rank, ranks);
                        for start in (0..targets).step_by(per_rank * ranks) {
                            let blocks: Vec<Range<usize>> = (0..ranks).map(|r| (start + r * per_rank).min(targets)..(start + (r + 1) * per_rank).min(targets)).collect();
                            let mine = blocks[me].clone();
                            let rows = store.regroup_rows(side);
                            let mut k = Matrix::<f64>::new(rows, mine.len());
                            store.regroup(side, &blocks, &world, &mut buffers, &mut k.view_mut()).unwrap();
                            for (column, t) in k.iter().zip(mine) {
                                let mut largest = 0.0f64;
                                match side {
                                    Side::I => {
                                        for j in 0..nj {
                                            for b in 0..nb {
                                                for a in 0..na {
                                                    // (ia|jb) = (ai|bj).
                                                    largest = largest.max((column[a + na * (b + nb * j)] - dense[(a, t, b, j)]).abs());
                                                }
                                            }
                                        }
                                    }
                                    Side::J => {
                                        for i in 0..ni {
                                            for a in 0..na {
                                                for b in 0..nb {
                                                    largest = largest.max((column[b + nb * (a + na * i)] - dense[(a, i, b, t)]).abs());
                                                }
                                            }
                                        }
                                    }
                                }
                                assert!(largest < 1e-12, "{shape:?} by {side:?}, target {t}, {per_rank} a rank, on disk {disk}, {ranks} rank(s): off by {largest:e}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// (ai|bj) from X of the m occupied orbitals by batches of sigma, i and j from runs of them and a and b from one or
    /// two sets of secondary orbitals, in memory (allocating nothing) and on disk (read through a window of two
    /// pairs, both files gone when dropped): the blocks of the fully transformed tensor, for every run of pairs tried.
    #[test]
    fn the_pairs_accumulated_in_batches_are_the_blocks_of_the_mo_integrals() {
        let (n_ao, m) = (9, 4);
        let (_, g) = random_integrals(n_ao, 71);
        let occupied = random(n_ao, m, 72);
        let (set_a, set_b) = (random(n_ao, 3, 73), random(n_ao, 2, 74));
        let mut identity = Matrix::<f64>::new(n_ao, n_ao);
        for (k, column) in identity.iter_mut().enumerate() {
            column[k] = 1.0;
        }
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        let mut x = Array4D::<f64>::new(m, n_ao, m, n_ao);
        eri_ao_to_mo(&mut x, &g, [occupied.view(), identity.view(), occupied.view(), identity.view()], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
        let slab = m * n_ao * m;
        // Triangular: i and j over the same run, one set; rectangular: i over the first two, j over the last two.
        let cases = [(PairShape::Triangular(3), 1..4, 1..4, &set_a, &set_a), (PairShape::Rectangular(3, 2), 0..2, 2..4, &set_a, &set_b)];
        for (shape, i_rows, j_rows, c_a, c_b) in cases {
            let mut dense = Array4D::<f64>::new(c_a.cols(), i_rows.len(), c_b.cols(), j_rows.len());
            let (ci, cj) = (occupied.view_columns(i_rows.clone()), occupied.view_columns(j_rows.clone()));
            eri_ao_to_mo(&mut dense, &g, [c_a.view(), ci, c_b.view(), cj], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
            let count = shape.count();
            for (size, pairs, disk) in [(n_ao, 0..count, false), (2, 1..count - 1, false), (4, 0..count, true), (1, 2..count, true), (3, count..count, false)] {
                let label = format!("{shape:?}, batches of {size}, pairs {pairs:?}, on disk {disk}");
                let path = std::env::temp_dir().join(format!("facett_test_pairs_{}_{}_{size}_{}.bin", std::process::id(), count, pairs.start));
                let mut store = if disk {
                    PairIntegrals::zeros_on_disk(shape, i_rows.clone(), j_rows.clone(), pairs.clone(), &path, 2 * i_rows.len() * j_rows.len()).unwrap()
                } else {
                    PairIntegrals::zeros(shape, i_rows.clone(), j_rows.clone(), pairs.clone())
                };
                let bounds: Vec<usize> = (0..n_ao).step_by(size).chain([n_ao]).collect();
                for sigma in bounds.windows(2).map(|w| w[0]..w[1]) {
                    let before = instrumentation::memory::thread_allocations();
                    store.accumulate(&x.get_data()[slab * sigma.start..slab * sigma.end], (m, n_ao), sigma, &c_b.view(), &c_a.view(), &mut scratch.get_arena()).unwrap();
                    if !disk {
                        assert_eq!(instrumentation::memory::thread_allocations(), before, "{label}: the accumulation allocates nothing");
                    }
                }
                store.finish(&c_a.view(), &bounds, &mut scratch.get_arena()).unwrap();
                let mut largest = 0.0f64;
                for (a, b) in pairs.clone().map(|k| shape.pair(k)) {
                    for i in 0..i_rows.len() {
                        for j in 0..j_rows.len() {
                            largest = largest.max((store.value(a, i, b, j) - dense[(a, i, b, j)]).abs());
                        }
                    }
                }
                assert!(largest < 1e-12, "{label}: off by {largest:e}");
                if disk {
                    let [written, _] = store.disk_traffic().unwrap();
                    let (ni, nj) = (i_rows.len(), j_rows.len());
                    assert_eq!(written, PairIntegrals::bytes(ni, nj, pairs.len()) + PairIntegrals::sections_bytes(shape, (ni, nj), n_ao, &pairs), "{label}: each file written once");
                    drop(store);
                    assert!(!path.exists(), "{label}: the file removed");
                }
            }
        }
    }
}
