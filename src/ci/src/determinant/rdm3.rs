// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The 3-RDM and the Fock-contracted 4-RDM on distributed determinant vectors, as matrix products of E_pq|Psi> vectors.
//
// With V_tu = E_tu|ket> for every tu and W_ab = E_ab|bra>, `<bra| E_ba E_rs E_tu |ket> = W_ab . E_rs V_tu`. For a
// batch of tu, Y = E_rs V_tu for every rs, and one product W^T Y (n^2 x D times D x n^2 b) gives the products of the
// batch: O(N^6 D) in all, in BLAS-3. For the Fock-contracted 4-RDM, W^F_ab = E_ab F'|bra> with F'|bra> = sum_vw f_wv
// E_vw|bra> (so that <F' bra| = <bra| F, F = sum_vw f_vw E_vw, for any f) and a second product with the same Y gives
// `<bra| F E_ba E_rs E_tu |ket>`. The first pair comes out as ba and is swapped at the end; `normal_order` then
// subtracts the contractions. When bra and ket are the same vector, W is V.
//
// CAS spaces only: E_pq keeps a CAS space closed, while in a GAS space E_tu|ket> can leave it and the products would
// miss those intermediate determinants. A CAS sector is one block (layout.rs), so a vector is one column-major
// (alpha x beta) matrix, and each rank holds whole columns of its alpha rows.
//
// Memory per rank (local length D): n^2 D for V, as much again for W (transitions) and for W^F (Fock), and n^2 D per
// tu in a batch for Y; the batch is as large as the caller's arena allows, the same on every rank. Every buffer comes
// from that arena; nothing is allocated (tested in mod.rs).

use aedelsten::arrays::array4d::{Array4DTrait, Array4DTraitMut, Array4DViewMut};
use aedelsten::arrays::array6d::{Array6DTrait, Array6DTraitMut, Array6DViewMut};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;
use aedelsten::arrays::scratch::Arena;

use super::kernels::{self, Context, KernelError};
use crate::normal_order;

/// Room for the alignment of the separate buffers taken from the arena.
const ALIGNMENT_SLACK: usize = 32 * 64;

/// Doubles of scratch the 3-RDM needs on this rank: (everything but the batch, per tu in a batch).
fn scratch_doubles(ctx: &Context, n: usize, transition: bool, fock: bool) -> (usize, usize) {
    let (n2, len) = (n * n, ctx.mine().len);
    let mut fixed = n2 * len + n2 + n2 * n2 + ctx.rank_buffer_len::<f64>(1) + 3 * ctx.comm.size();
    if transition {
        fixed += n2 * len;
    }
    if fock {
        fixed += len + n2 * len + n2 + 2 * n2 * n2 + n2;
    }
    (fixed, n2 * len + ctx.rank_buffer_len::<f64>(1))
}

/// Bytes of scratch `rdm3` needs on this rank with `batch` tu at once.
pub fn scratch_bytes(ctx: &Context, n: usize, transition: bool, fock: bool, batch: usize) -> usize {
    let (fixed, per_tu) = scratch_doubles(ctx, n, transition, fock);
    8 * (fixed + batch * per_tu) + ALIGNMENT_SLACK
}

/// `out[pq + n^2 j] = E_pq x_j` for the `k` vectors of `x` (this rank's parts, contiguous) and every pair pq: `n^2 k`
/// vectors, pair fastest, overwritten. `buf` holds `rank_buffer_len(k)` doubles. Collective.
pub(crate) fn apply_all_singles(ctx: &Context, n: usize, x: &[f64], k: usize, buf: &mut [f64], out: &mut [f64]) -> Result<(), String> {
    apply_singles(ctx, n * n, None, x, k, buf, out)
}

/// A pair `apply_singles` leaves out.
pub(crate) const NOT_WANTED: u32 = u32::MAX;

/// `apply_all_singles` for some of the pairs: `columns[pq]` the output column of pair pq (`NOT_WANTED` for none), `m`
/// columns per vector, `out[c + m j] = E_pq x_j` for `c = columns[pq]`; with `columns = None` every pair, `m = n^2`,
/// `c = pq`. Overwritten. Collective.
pub(crate) fn apply_singles(ctx: &Context, m: usize, columns: Option<&[u32]>, x: &[f64], k: usize, buf: &mut [f64], out: &mut [f64]) -> Result<(), String> {
    let (sector, mine) = (ctx.sector, ctx.mine());
    let (alpha, beta) = (&sector.alpha, &sector.beta);
    let (len, rows) = (mine.len, mine.blocks[0].rows);
    let column = |pq: u32| match columns {
        None => Some(pq as usize),
        Some(table) => (table[pq as usize] != NOT_WANTED).then(|| table[pq as usize] as usize),
    };
    out.fill(0.0);

    // Beta replacements stay in the row: a whole column moves to another column.
    if len > 0 {
        for (j, x_j) in x.chunks_exact(len).enumerate() {
            for (jb, x_col) in x_j.chunks_exact(rows).enumerate() {
                for s in beta.singles.row(jb) {
                    if let Some(c) = column(s.pq) {
                        let at = (c + m * j) * len + s.target as usize * rows;
                        vector_math::add_scaled_in_place(&mut out[at..at + rows], x_col, s.sign);
                    }
                }
            }
        }
    }

    // Alpha replacements move a row, possibly to another rank's: every rank's rows in turn, each column scattered by
    // the single replacement lists into the rows this rank owns.
    let first = mine.blocks[0].first_alpha;
    ctx.for_each_rank(x, k, buf, |layout, x_r, vectors| {
        let (len_r, rows_r, first_r) = (layout.len, layout.blocks[0].rows, layout.blocks[0].first_alpha);
        if len_r == 0 || len == 0 {
            return;
        }
        for (j, x_rj) in (vectors.start..).zip(x_r.chunks_exact(len_r)) {
            for (col, x_col) in x_rj.chunks_exact(rows_r).enumerate() {
                for (row, &value) in x_col.iter().enumerate() {
                    for s in alpha.singles.row(first_r + row) {
                        let ia = s.target as usize;
                        if mine.owns(ia) {
                            if let Some(c) = column(s.pq) {
                                out[(c + m * j) * len + col * rows + ia - first] += s.sign * value;
                            }
                        }
                    }
                }
            }
        }
    })
}

/// Swaps the first pair index, ab -> ba, in every column of n^2 (the transposition partner within the column).
fn swap_first_pair(data: &mut [f64], n: usize) {
    for column in data.chunks_exact_mut(n * n) {
        for b in 0..n {
            for a in 0..b {
                column.swap(a + b * n, b + a * n);
            }
        }
    }
}

/// The normal-ordered 3-RDM `gamma3[(p, q, r, s, t, u)] = <bra| a+_p a+_r a+_t a_u a_s a_q |ket>` (spin-summed) and,
/// with `fock = Some((f, out))`, `out[(p, q, r, s, t, u)] = sum_vw f[(v, w)] <bra| a+_p a+_r a+_t a+_v a_w a_u a_s a_q
/// |ket>`, both summed over ranks and overwritten. CAS sectors only (the caller checks). All scratch from `arena`, the
/// tu batch as large as it allows on every rank. Collective.
pub fn rdm3(
    ctx: &Context,
    arena: &Arena<'_>,
    n: usize,
    bra: &[f64],
    ket: &[f64],
    gamma3: &mut Array6DViewMut<'_, f64>,
    mut fock: Option<(&MatrixView<'_, f64>, &mut Array6DViewMut<'_, f64>)>,
) -> Result<(), KernelError> {
    let (n2, len, ranks) = (n * n, ctx.mine().len, ctx.comm.size());

    // Whether bra and ket differ, and the largest batch, agreed over the ranks: both decide how many collective calls
    // follow. (A rank holding no coefficients cannot tell whether its empty parts are the same vector.)
    let gathered = arena.alloc::<f64>(3 * ranks)?;
    let room = |transition: bool| {
        let (fixed, per_tu) = scratch_doubles(ctx, n, transition, fock.is_some());
        (arena.available().saturating_sub(8 * fixed + ALIGNMENT_SLACK) / (8 * per_tu).max(1)).min(n2) as f64
    };
    let differ = if len > 0 && !std::ptr::eq(bra, ket) { 1.0 } else { 0.0 };
    ctx.comm.all_gather(&[differ, room(false), room(true)], gathered).map_err(|e| e.to_string())?;
    let transition = gathered.chunks_exact(3).any(|g| g[0] != 0.0);
    let batch = gathered.chunks_exact(3).map(|g| g[if transition { 2 } else { 1 }] as usize).min().unwrap_or(0);
    if batch == 0 {
        let needed = scratch_bytes(ctx, n, transition, fock.is_some(), 1);
        return Err(KernelError::Failed(format!("the 3-RDM needs at least {needed} bytes of scratch per rank, {} were left", arena.available())));
    }

    let rank_buf = arena.alloc::<f64>(ctx.rank_buffer_len::<f64>(batch))?;
    let v = arena.alloc::<f64>(n2 * len)?;
    let w_own = if transition { Some(arena.alloc::<f64>(n2 * len)?) } else { None };
    let fock_scratch = match fock {
        Some(_) => Some((arena.alloc::<f64>(len)?, arena.alloc::<f64>(n2 * len)?, MatrixViewMut::<f64>::from_arena(n, n, arena)?)),
        None => None,
    };
    let y_buf = arena.alloc::<f64>(batch * n2 * len)?;
    let mut gamma1 = MatrixViewMut::<f64>::from_arena(n, n, arena)?;
    let mut gamma2 = Array4DViewMut::<f64>::from_arena(n, n, n, n, arena)?;
    kernels::densities(ctx, arena, n, bra, ket, gamma1.get_data_mut(), Some(gamma2.get_data_mut()), None)?;

    apply_all_singles(ctx, n, ket, 1, rank_buf, v)?;
    let v: &[f64] = v;
    let w: &[f64] = match w_own {
        Some(w) => {
            apply_all_singles(ctx, n, bra, 1, rank_buf, w)?;
            w
        }
        None => v,
    };
    let w_fock: Option<&[f64]> = match (&fock, fock_scratch) {
        (Some((f, _)), Some((f_bra, w_fock, mut f_t))) => {
            f.transpose_prealloc(&mut f_t);
            if len > 0 {
                MatrixView::new(len, n2, w).matvec_prealloc(f_t.get_data(), f_bra);
            }
            apply_all_singles(ctx, n, f_bra, 1, rank_buf, w_fock)?;
            Some(w_fock)
        }
        _ => None,
    };

    {
        let mut products = gamma3.view_as_matrix_mut((2, 4));
        let mut fock_products = fock.as_mut().map(|(_, out)| out.view_as_matrix_mut((2, 4)));
        let mut start = 0;
        while start < n2 {
            let end = (start + batch).min(n2);
            let y = &mut y_buf[..(end - start) * n2 * len];
            apply_all_singles(ctx, n, &v[start * len..end * len], end - start, rank_buf, y)?;
            if len > 0 {
                let y = MatrixView::new(len, (end - start) * n2, &*y);
                let columns = start * n2..end * n2;
                MatrixView::new(len, n2, w).view_transposed().matmul_prealloc(&y, &mut products.view_columns_mut(columns.clone()));
                if let (Some(w_fock), Some(out)) = (w_fock, fock_products.as_mut()) {
                    MatrixView::new(len, n2, w_fock).view_transposed().matmul_prealloc(&y, &mut out.view_columns_mut(columns));
                }
            }
            start = end;
        }
        if len == 0 {
            products.get_data_mut().fill(0.0);
            if let Some(out) = fock_products.as_mut() {
                out.get_data_mut().fill(0.0);
            }
        }
    }

    ctx.sum(gamma3.get_data_mut())?;
    swap_first_pair(gamma3.get_data_mut(), n);
    normal_order::gamma3_from_products(gamma3, &gamma2.view(), &gamma1.view());
    if let Some((f, out)) = fock {
        ctx.sum(out.get_data_mut())?;
        swap_first_pair(out.get_data_mut(), n);
        normal_order::fock4_from_products(out, f, &gamma3.view(), &gamma2.view(), &gamma1.view(), arena)?;
    }
    Ok(())
}
