// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Sigma, the diagonal, the densities and S², on distributed vectors (layout.rs).
//
// What is local and what moves: the beta-beta part only changes beta strings, which stay in the
// same row, so it never leaves the rank. The alpha-alpha and alpha-beta parts connect rows owned
// by different ranks. Each rank works through every rank's vectors (`for_each_rank`), its own
// first, and adds what the rows contribute to its own rows; nothing is ever written to another
// rank's rows. With every rank on one node the vectors are in a shared-memory window: each rank
// writes its part, and after one synchronization reads every other rank's part directly, at its
// own pace, so a rank waits only for the whole call's imbalance. Across nodes the parts travel in
// a ring, one pairwise exchange per round (round s from rank me + s): most single replacements
// keep an alpha string within its rank's contiguous range, so the own part, the largest share,
// is computed on every rank in the same round.
//
// Blocks are column-major (layout.rs): a column (one beta string, every local alpha string) is
// contiguous. The same-spin parts use the dense blocks of the Hamiltonian (hamiltonian.rs) as
// matrix products through the arrays library (`Scalar::add_real_times`/`add_times_real`) and the
// sparse remainder as contiguous column updates; the opposite-spin part gathers, updates columns
// and scatters (`opposite_spin`).
//
// Allocation: none. Every kernel takes all its scratch from the arena it is given, first, before
// any work or communication (so a scratch buffer that is too small fails before anything happened, and
// the call can simply run again in a larger one: see mod.rs), and writes its results into storage
// the caller provides. `scratch_bytes` says how much a call needs, for sizing the scratch up
// front. Several vectors travel as one contiguous block (`k` vectors of `len`).

use std::ops::Range;

use aedelsten::arrays::matrix::{MatrixTrait, MatrixView};
use aedelsten::arrays::scratch::{Arena, ArenaError};

use super::hamiltonian::SameSpin;
use super::layout::{RankLayout, Sector};
use super::scalar::Scalar;
use super::strings::for_each_double;
use aedelsten_mpi::SharedWindow;
use runtime::communicator::Communicator;

/// Rows of the gathered block per batch in `opposite_spin` (bounds its two buffers).
const BATCH: usize = 512;

/// Where every coefficient is: the sector, every rank's layout, and how to reach the other ranks.
pub struct Context<'a> {
    /// The sector.
    pub sector: &'a Sector,
    /// Every rank's layout, in rank order.
    pub layouts: &'a [RankLayout],
    /// The ranks the vectors are spread over.
    pub comm: &'a Communicator,
    /// The shared-memory window the ranks' parts go through, when every rank is on one node.
    pub window: Option<Window<'a>>,
}

/// A shared-memory window holding `vectors` local vectors (of doubles) per rank.
#[derive(Clone, Copy)]
pub struct Window<'a> {
    /// The window.
    pub shared: &'a SharedWindow,
    /// Local vectors per rank it holds.
    pub vectors: usize,
}

/// The Hamiltonian as the kernels use it: the same-spin operators (refilled per Hamiltonian) and
/// the borrowed ERIs as the supermatrix `(pq|rs)`.
pub struct Operators<'a> {
    /// The alpha same-spin operator.
    pub alpha: &'a SameSpin,
    /// The beta same-spin operator (stored transposed).
    pub beta: &'a SameSpin,
    /// The ERIs as the n^2 x n^2 supermatrix `(pq|rs)`.
    pub g: MatrixView<'a, f64>,
    /// The core energy.
    pub core: f64,
    /// The number of active orbitals.
    pub n: usize,
}

/// A kernel failure: too little scratch (before any work; worth running again in a larger
/// scratch), or anything else.
pub enum KernelError {
    Scratch(ArenaError),
    Failed(String),
}

impl From<ArenaError> for KernelError {
    fn from(e: ArenaError) -> Self {
        KernelError::Scratch(e)
    }
}

impl From<String> for KernelError {
    fn from(e: String) -> Self {
        KernelError::Failed(e)
    }
}

impl Context<'_> {
    pub(super) fn me(&self) -> usize {
        self.comm.rank()
    }

    pub(super) fn mine(&self) -> &RankLayout {
        &self.layouts[self.me()]
    }

    pub(super) fn longest_part(&self) -> usize {
        self.layouts.iter().map(|l| l.len).max().unwrap_or(0)
    }

    /// Doubles of the buffer `for_each_rank` needs for `k` vectors (none on one rank or with a window).
    pub(super) fn rank_buffer_len<T: Scalar>(&self, k: usize) -> usize {
        if self.comm.size() == 1 || self.window.is_some() { 0 } else { k * self.longest_part() * T::F64S }
    }

    /// Hands every rank's `k` local vectors (contiguous, `k` times that rank's length) to `f`, one
    /// rank at a time, on every rank, this rank's own first, with the range of the `k` vectors they
    /// are (a window takes them in chunks of what it holds; the ring all at once). `buf` holds
    /// `rank_buffer_len(k)` doubles.
    pub(super) fn for_each_rank<T: Scalar>(&self, local: &[T], k: usize, buf: &mut [f64], mut f: impl FnMut(&RankLayout, &[T], Range<usize>)) -> Result<(), String> {
        let Some(window) = self.window else {
            return self.ring(local, k, buf, |layout, part| f(layout, part, 0..k));
        };
        let (me, ranks, len) = (self.me(), self.comm.size(), self.mine().len);
        let per_chunk = (window.vectors / T::F64S).max(1);
        let mut start = 0;
        while start < k {
            let vectors = start..(start + per_chunk).min(k);
            let part = &local[vectors.start * len..vectors.end * len];
            window.shared.write(T::as_f64s(part)).map_err(|e| e.to_string())?;
            report::timed(crate::phases::EXCHANGE, || window.shared.sync()).map_err(|e| e.to_string())?;
            f(self.mine(), part, vectors.clone());
            for s in 1..ranks {
                let from = (me + s) % ranks;
                let layout = &self.layouts[from];
                if layout.len > 0 {
                    f(layout, T::from_f64s(window.shared.read(from, vectors.len() * layout.len * T::F64S)), vectors.clone());
                }
            }
            // Before any rank writes its segment again.
            report::timed(crate::phases::EXCHANGE, || window.shared.sync()).map_err(|e| e.to_string())?;
            start = vectors.end;
        }
        Ok(())
    }

    /// `for_each_rank` without a window: in round `s` the vectors of rank `me + s`, received while
    /// this rank's go to rank `me - s` (modulo the rank count).
    fn ring<T: Scalar>(&self, local: &[T], k: usize, buf: &mut [f64], mut f: impl FnMut(&RankLayout, &[T])) -> Result<(), String> {
        f(self.mine(), local);
        let (me, ranks) = (self.me(), self.comm.size());
        let send = T::as_f64s(local);
        for s in 1..ranks {
            let (to, from) = ((me + ranks - s) % ranks, (me + s) % ranks);
            let layout = &self.layouts[from];
            let part = &mut buf[..k * layout.len * T::F64S];
            crate::timed_exchange(self.comm, crate::phases::EXCHANGE, crate::phases::EXCHANGE_WAIT, || self.comm.send_receive(send, to, part, from).map_err(|e| e.to_string()))?;
            if layout.len > 0 {
                f(layout, T::from_f64s(part));
            }
        }
        Ok(())
    }

    pub(super) fn sum<T: Scalar>(&self, values: &mut [T]) -> Result<(), String> {
        self.comm.sum(T::as_f64s_mut(values)).map_err(|e| e.to_string())
    }
}

/// Bytes of scratch a kernel call on `k` vectors at once may take (sigma needs the most), with room
/// for each buffer's alignment.
pub fn scratch_bytes(ctx: &Context, k: usize) -> usize {
    let sector = ctx.sector;
    let widest_beta = (0..sector.beta.groups.len()).map(|g| sector.beta.group_len(g)).max().unwrap_or(0);
    let widest_partners = sector.partner_strings.iter().copied().max().unwrap_or(0);
    let pair_entries = sector.alpha_by_pair.longest_row();
    let doubles = ctx.rank_buffer_len::<f64>(k) + BATCH * widest_beta + BATCH * widest_partners;
    doubles * 8 + pair_entries * std::mem::size_of::<(u32, u32, f64)>() + 4 * 64
}

/// `out = H c` for `k` vectors, each this rank's length, contiguous in `c` and `out`.
pub fn sigma<T: Scalar>(ctx: &Context, ops: &Operators, arena: &Arena, c: &[T], k: usize, out: &mut [T]) -> Result<(), KernelError> {
    let (sector, mine) = (ctx.sector, ctx.mine());
    let (alpha, beta) = (&sector.alpha, &sector.beta);
    let local = mine.len;

    // All scratch first.
    let rank_buf = arena.alloc::<f64>(ctx.rank_buffer_len::<T>(k))?;
    let entries = arena.alloc::<(u32, u32, f64)>(sector.alpha_by_pair.longest_row())?;
    let widest_beta = (0..beta.groups.len()).map(|g| beta.group_len(g)).max().unwrap_or(0);
    let gathered = arena.alloc::<T>(BATCH * widest_beta)?;
    let accumulated = arena.alloc::<T>(BATCH * sector.partner_strings.iter().copied().max().unwrap_or(0))?;

    for (o, &x) in out.iter_mut().zip(c) {
        *o = x * ops.core;
    }

    // Beta-beta: local. Dense group pairs as C_b F^T; the rest a column at a time.
    let beta_beta = instrumentation::fine_span("sigma: beta-beta");
    for (v, o) in c.chunks_exact(local.max(1)).zip(out.chunks_exact_mut(local.max(1))).take(k) {
        for (b, lb) in mine.blocks.iter().enumerate() {
            if lb.rows == 0 {
                continue;
            }
            let (ga, gb) = (sector.blocks[b].alpha_group, sector.blocks[b].beta_group);
            let source = mine.range(b);
            for tg in 0..beta.groups.len() {
                let (Some(tb), Some(ft)) = (sector.block(ga, tg), ops.beta.dense(tg, gb)) else { continue };
                T::add_times_real(&v[source.clone()], lb.rows, lb.columns, lb.rows, ft.get_data(), beta.group_len(tg), &mut o[mine.range(tb)]);
            }
            let beta_first = beta.group_start[gb];
            for col in 0..lb.columns {
                let from = mine.at(b, lb.first_alpha, col);
                let (targets, values) = ops.beta.sparse_row(beta_first + col);
                for (&ib, &value) in targets.iter().zip(values) {
                    let tg = beta.group_of[ib as usize] as usize;
                    let Some(tb) = sector.block(ga, tg) else { continue };
                    let to = mine.at(tb, lb.first_alpha, ib as usize - beta.group_start[tg]);
                    for i in 0..lb.rows {
                        o[to + i] += v[from + i] * value;
                    }
                }
            }
        }
    }

    drop(beta_beta);

    // Alpha-alpha and alpha-beta: from every rank's rows into this rank's.
    ctx.for_each_rank(c, k, rank_buf, |layout, src, vectors| {
        let alpha_alpha = instrumentation::fine_span("sigma: alpha-alpha");
        let (len, k) = (layout.len, vectors.len());
        let out = &mut out[vectors.start * local..vectors.end * local];
        for (v, o) in src.chunks_exact(len.max(1)).zip(out.chunks_exact_mut(local.max(1))).take(k) {
            for (b, lb) in layout.blocks.iter().enumerate() {
                if lb.rows == 0 {
                    continue;
                }
                let (ga, gb) = (sector.blocks[b].alpha_group, sector.blocks[b].beta_group);
                // Dense group pairs: sigma[my rows of tga] += F[my rows, its rows] C.
                for tga in 0..alpha.groups.len() {
                    let (Some(tb), Some(f)) = (sector.block(tga, gb), ops.alpha.dense(tga, ga)) else { continue };
                    let mb = &mine.blocks[tb];
                    if mb.rows == 0 {
                        continue;
                    }
                    let (row0, col0) = (mb.first_alpha - alpha.group_start[tga], lb.first_alpha - alpha.group_start[ga]);
                    let columns = f.view_columns(col0..col0 + lb.rows);
                    T::add_real_times(&columns.view_rows(row0..row0 + mb.rows), &v[layout.range(b)], lb.columns, &mut o[mine.range(tb)]);
                }
                // The sparse rest, one source string at a time, across its row.
                for row in 0..lb.rows {
                    let ja = lb.first_alpha + row;
                    let (targets, values) = ops.alpha.sparse_row(ja);
                    for (&ia, &value) in targets.iter().zip(values) {
                        let ia = ia as usize;
                        if !mine.owns(ia) {
                            continue;
                        }
                        let Some(tb) = sector.block(alpha.group_of[ia] as usize, gb) else { continue };
                        for col in 0..lb.columns {
                            o[mine.at(tb, ia, col)] += v[layout.at(b, ja, col)] * value;
                        }
                    }
                }
            }
        }
        drop(alpha_alpha);
        let _alpha_beta = instrumentation::fine_span("sigma: alpha-beta");
        opposite_spin(ctx, ops, layout, src, k, out, entries, gathered, accumulated);
    })?;
    Ok(())
}

/// The opposite-spin part, `sum_pqrs (pq|rs) E^a_pq E^b_rs`, from the rows of `layout` (one rank's
/// `k` vectors in `src`) into this rank's rows of `out`.
///
/// For each alpha pair pq, the source rows it connects to rows owned here are sorted by their
/// (source group, target group); for each such run and source block, the rows are gathered with
/// their signs into C' (`gathered`, column-major: one contiguous run of rows per beta string).
/// Every beta replacement rs of the block's beta strings then adds `(pq|rs) sign` times a column of
/// C' to a column of W (`accumulated`), a contiguous vector update, and W is added to the target
/// rows. The operation count is that of the plain double loop over alpha and beta replacements;
/// the innermost loop runs over contiguous memory instead of scattered elements.
#[allow(clippy::too_many_arguments)]
fn opposite_spin<T: Scalar>(
    ctx: &Context,
    ops: &Operators,
    layout: &RankLayout,
    src: &[T],
    k: usize,
    out: &mut [T],
    entries: &mut [(u32, u32, f64)],
    gathered: &mut [T],
    accumulated: &mut [T],
) {
    let (sector, mine) = (ctx.sector, ctx.mine());
    let (alpha, beta) = (&sector.alpha, &sector.beta);
    if layout.alpha_begin == layout.alpha_end {
        return;
    }
    let (len, local) = (layout.len.max(1), mine.len.max(1));
    for pq in 0..ops.n * ops.n {
        let g_pq = ops.g.get_col(pq);
        let list = sector.alpha_by_pair.row(pq);
        let lo = list.partition_point(|e| (e.0 as usize) < layout.alpha_begin);
        let hi = list.partition_point(|e| (e.0 as usize) < layout.alpha_end);
        let mut m_all = 0;
        for &e in &list[lo..hi] {
            if mine.owns(e.1 as usize) {
                entries[m_all] = e;
                m_all += 1;
            }
        }
        let key = |e: &(u32, u32, f64)| (alpha.group_of[e.0 as usize], alpha.group_of[e.1 as usize]);
        entries[..m_all].sort_unstable_by_key(key);
        let mut first = 0;
        while first < m_all {
            let (ga, gta) = key(&entries[first]);
            let last = first + entries[first..m_all].iter().take_while(|e| key(e) == (ga, gta)).count();
            let (ga, gta) = (ga as usize, gta as usize);
            let run = &entries[first..last];
            first = last;
            let partners = sector.beta_partners.row(gta);
            let w_len = sector.partner_strings[gta];
            for (b, lb) in layout.blocks.iter().enumerate() {
                if sector.blocks[b].alpha_group != ga || lb.rows == 0 {
                    continue;
                }
                let gb = sector.blocks[b].beta_group;
                let cols = lb.columns;
                for chunk in run.chunks(BATCH) {
                    let m = chunk.len();
                    let (cp, w) = (&mut gathered[..cols * m], &mut accumulated[..w_len * m]);
                    for (v, o) in src.chunks_exact(len).zip(out.chunks_exact_mut(local)).take(k) {
                        for (kk, &(ja, _, sign)) in chunk.iter().enumerate() {
                            for j in 0..cols {
                                cp[j * m + kk] = v[layout.at(b, ja as usize, j)] * sign;
                            }
                        }
                        w.fill(T::default());
                        for &(jcol, ib, rs, sign) in sector.beta_by_group.row(gb) {
                            let coef = sign * g_pq[rs as usize];
                            if coef == 0.0 {
                                continue;
                            }
                            let gtb = beta.group_of[ib as usize] as usize;
                            let Some(offset) = sector.partner_offset(gta, gtb) else { continue };
                            let column = offset + ib as usize - beta.group_start[gtb];
                            let source = &cp[jcol as usize * m..(jcol as usize + 1) * m];
                            for (x, &c) in w[column * m..(column + 1) * m].iter_mut().zip(source) {
                                *x += c * coef;
                            }
                        }
                        for &(g, tb, offset) in partners {
                            let (g, tb, offset) = (g as usize, tb as usize, offset as usize);
                            for (kk, &(_, ia, _)) in chunk.iter().enumerate() {
                                for t in 0..beta.group_len(g) {
                                    o[mine.at(tb, ia as usize, t)] += w[(offset + t) * m + kk];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The Hamiltonian's diagonal (this rank's part), into `out`.
pub fn diagonal(ctx: &Context, ops: &Operators, out: &mut [f64]) {
    let (sector, mine) = (ctx.sector, ctx.mine());
    let (alpha, beta, n) = (&sector.alpha, &sector.beta, ops.n);
    for (b, lb) in mine.blocks.iter().enumerate() {
        let beta_first = beta.group_start[sector.blocks[b].beta_group];
        for row in 0..lb.rows {
            let ia = lb.first_alpha + row;
            let sa = alpha.strings[ia];
            for col in 0..lb.columns {
                let jb = beta_first + col;
                let sb = beta.strings[jb];
                let mut coulomb = 0.0;
                for r in (0..n).filter(|&r| sb & (1 << r) != 0) {
                    let g_rr = ops.g.get_col(r + r * n);
                    for p in (0..n).filter(|&p| sa & (1 << p) != 0) {
                        coulomb += g_rr[p + p * n];
                    }
                }
                out[mine.at(b, ia, col)] = ops.core + ops.alpha.diagonal[ia] + ops.beta.diagonal[jb] + coulomb;
            }
        }
    }
}

/// Adds `value` times the same-spin replacement `a+_p a+_r a_s a_q` (p > r, q > s) to the 2-RDM
/// (an `Array4D`'s data, `(p, q, r, s)` at `p + q n + r n^2 + s n^3`), in all four orderings it
/// stands for.
#[inline]
fn add_same_spin<T: Scalar>(gamma2: &mut [T], n: usize, (p, q, r, s): (usize, usize, usize, usize), value: T) {
    let at = |a: usize, b: usize, c: usize, d: usize| a + n * (b + n * (c + n * d));
    gamma2[at(p, q, r, s)] += value;
    gamma2[at(r, s, p, q)] += value;
    gamma2[at(r, q, p, s)] += value * -1.0;
    gamma2[at(p, s, r, q)] += value * -1.0;
}

/// Spin-summed `gamma_pq = <bra| E_pq |ket>` into `gamma1` and, if given, `Gamma_pqrs = <bra| E_pq
/// E_rs - delta_qr E_ps |ket>` into `gamma2`, summed over ranks: the flat data of a column-major
/// n x n `Matrix` and n^4 `Array4D` (pair index `p + q n`, so element (pq, rs) is at
/// `pq + rs n^2`). Both are overwritten. With `spin1`, also `<bra| E^alpha_pq - E^beta_pq |ket>` there (the alpha
/// replacements added, the beta ones subtracted), the same layout as `gamma1`.
pub fn densities<T: Scalar>(
    ctx: &Context,
    arena: &Arena,
    n: usize,
    bra: &[T],
    ket: &[T],
    gamma1: &mut [T],
    mut gamma2: Option<&mut [T]>,
    mut spin1: Option<&mut [T]>,
) -> Result<(), KernelError> {
    let (sector, mine) = (ctx.sector, ctx.mine());
    let (alpha, beta) = (&sector.alpha, &sector.beta);
    let rank_buf = arena.alloc::<f64>(ctx.rank_buffer_len::<T>(1))?;
    gamma1.fill(T::default());
    if let Some(g2) = gamma2.as_deref_mut() {
        g2.fill(T::default());
    }
    if let Some(sp) = spin1.as_deref_mut() {
        sp.fill(T::default());
    }

    // Beta replacements: local.
    for (b, lb) in mine.blocks.iter().enumerate() {
        let ga = sector.blocks[b].alpha_group;
        let beta_first = beta.group_start[sector.blocks[b].beta_group];
        for col in 0..lb.columns {
            let jb = beta_first + col;
            let overlap = |target: usize| -> Option<T> {
                let gb = beta.group_of[target] as usize;
                let tb = sector.block(ga, gb)?;
                let from = mine.at(b, lb.first_alpha, col);
                let to = mine.at(tb, lb.first_alpha, target - beta.group_start[gb]);
                let mut total = T::default();
                for (&k, &x) in ket[from..from + lb.rows].iter().zip(&bra[to..to + lb.rows]) {
                    total += x.conj() * k;
                }
                Some(total)
            };
            for s in beta.singles.row(jb) {
                if let Some(t) = overlap(s.target as usize) {
                    gamma1[s.pq as usize] += t * s.sign;
                    if let Some(sp) = spin1.as_deref_mut() {
                        sp[s.pq as usize] += t * -s.sign;
                    }
                }
            }
            if let Some(g2) = gamma2.as_deref_mut() {
                for_each_double(beta.strings[jb], n, |target, p, q, r, s, sign| {
                    if let Some(t) = beta.index(target).and_then(|i| overlap(i)) {
                        add_same_spin(g2, n, (p, q, r, s), t * sign);
                    }
                });
            }
        }
    }

    // Alpha replacements and the alpha-beta part of the 2-RDM: ket rows from every rank.
    ctx.for_each_rank(ket, 1, rank_buf, |layout, ket_r, _| {
        for (b, lb) in layout.blocks.iter().enumerate() {
            let gb = sector.blocks[b].beta_group;
            let beta_first = beta.group_start[gb];
            for row in 0..lb.rows {
                let ja = lb.first_alpha + row;
                // <bra row ia| ket row ja> over the shared beta strings.
                let overlap = |ia: usize| -> Option<T> {
                    let tb = sector.block(alpha.group_of[ia] as usize, gb)?;
                    let mut t = T::default();
                    for col in 0..lb.columns {
                        t += bra[mine.at(tb, ia, col)].conj() * ket_r[layout.at(b, ja, col)];
                    }
                    Some(t)
                };
                for s1 in alpha.singles.row(ja) {
                    let ia = s1.target as usize;
                    if !mine.owns(ia) {
                        continue;
                    }
                    if let Some(t) = overlap(ia) {
                        gamma1[s1.pq as usize] += t * s1.sign;
                        if let Some(sp) = spin1.as_deref_mut() {
                            sp[s1.pq as usize] += t * s1.sign;
                        }
                    }
                    if let Some(g2) = gamma2.as_deref_mut() {
                        let ga = alpha.group_of[ia] as usize;
                        let pq = s1.pq as usize;
                        for col in 0..lb.columns {
                            let k = ket_r[layout.at(b, ja, col)];
                            for s2 in beta.singles.row(beta_first + col) {
                                let gtb = beta.group_of[s2.target as usize] as usize;
                                let Some(tb) = sector.block(ga, gtb) else { continue };
                                let pos = mine.at(tb, ia, s2.target as usize - beta.group_start[gtb]);
                                let value = bra[pos].conj() * k * (s1.sign * s2.sign);
                                let rs = s2.pq as usize;
                                g2[pq + rs * n * n] += value;
                                g2[rs + pq * n * n] += value;
                            }
                        }
                    }
                }
                if let Some(g2) = gamma2.as_deref_mut() {
                    for_each_double(alpha.strings[ja], n, |target, p, q, r, s, sign| {
                        let Some(ia) = alpha.index(target) else { return };
                        if !mine.owns(ia) {
                            return;
                        }
                        if let Some(t) = overlap(ia) {
                            add_same_spin(g2, n, (p, q, r, s), t * sign);
                        }
                    });
                }
            }
        }
    })?;

    ctx.sum(gamma1)?;
    if let Some(g2) = gamma2 {
        ctx.sum(g2)?;
    }
    if let Some(sp) = spin1 {
        ctx.sum(sp)?;
    }
    Ok(())
}

/// `<c| S^2 |c> = (S_z^2 + S_z + N_beta) <c|c> - sum_pq <c| E^a_pq E^b_qp |c>`, from
/// `S^2 = S_- S_+ + S_z + S_z^2` and `S_- S_+ = N_beta - sum_pq E^b_qp E^a_pq`.
pub fn s2<T: Scalar>(ctx: &Context, arena: &Arena, n: usize, c: &[T]) -> Result<f64, KernelError> {
    let (sector, mine) = (ctx.sector, ctx.mine());
    let (alpha, beta) = (&sector.alpha, &sector.beta);
    let rank_buf = arena.alloc::<f64>(ctx.rank_buffer_len::<T>(1))?;
    let mut sums = [T::default(), T::default()]; // <c|c>, sum_pq <c|E^a_pq E^b_qp|c>
    for &x in c {
        sums[0] += x.conj() * x;
    }
    ctx.for_each_rank(c, 1, rank_buf, |layout, ket, _| {
        for (b, lb) in layout.blocks.iter().enumerate() {
            let beta_first = beta.group_start[sector.blocks[b].beta_group];
            for row in 0..lb.rows {
                let ja = lb.first_alpha + row;
                for s1 in alpha.singles.row(ja) {
                    let ia = s1.target as usize;
                    if !mine.owns(ia) {
                        continue;
                    }
                    let (p, q) = (s1.pq as usize % n, s1.pq as usize / n);
                    let qp = (q + p * n) as u32;
                    let ga = alpha.group_of[ia] as usize;
                    for col in 0..lb.columns {
                        for s2 in beta.singles.row(beta_first + col).iter().filter(|s| s.pq == qp) {
                            let gtb = beta.group_of[s2.target as usize] as usize;
                            let Some(tb) = sector.block(ga, gtb) else { continue };
                            let pos = mine.at(tb, ia, s2.target as usize - beta.group_start[gtb]);
                            sums[1] += c[pos].conj() * ket[layout.at(b, ja, col)] * (s1.sign * s2.sign);
                        }
                    }
                }
            }
        }
    })?;
    ctx.sum(&mut sums)?;
    let sz = 0.5 * (alpha.n_electrons as f64 - beta.n_electrons as f64);
    let as_real = |x: T| T::as_f64s(std::slice::from_ref(&x))[0];
    Ok((sz * sz + sz + beta.n_electrons as f64) * as_real(sums[0]) - as_real(sums[1]))
}
