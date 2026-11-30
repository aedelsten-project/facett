// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The MO integrals MRPT2 needs, by class of index spaces: i, j inactive, t, u, v active, a, b secondary, each class a
// dense Array4D in Mulliken order over its spaces (`ituv[(i, t, u, v)] = (it|uv)`, indices numbered within their
// space), and the inactive Fock matrix over the correlated orbitals. Every RHS needs one class (two for D). All of them
// come from the half-transformed ERIs X(p, nu, r, sigma) of the direct walk (aedelsten's
// `compute_eri_half_transformed`, or `_sigma` for a batch of the AO index sigma), in the orbitals given: X is never
// held whole, and each batch adds its share of every class (`accumulate`).
//
// A class is (pq|rs) with p and r occupied (X's contracted indices) and q and s from X's AO indices nu and sigma,
// each class's indices ordered so that s is its largest (the pairs' a): per r and per sigma of the batch the nu quarter
// first, X(p, :, r, sigma) C_q (a disjoint share of it per batch), then the sigma quarter added into the class. (ai|bj)
// is a `pair_store::PairIntegrals` (in memory or on disk); on disk the sigma quarter of its third quarter waits for the
// last batch (`finish_pairs`).
//
// Memory, with n_i, n_a, n_s orbitals in the spaces: aibj n_s^2 n_i^2 (largest for large bases), atbu n_s^2 n_a^2,
// aibt n_s^2 n_i n_a, the rest smaller (tuvw n_a^4, for NEVPT2).

use std::ops::Range;

use aedelsten::arrays::array3d::{Array3D, Array3DTraitMut};
use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::scratch::{Arena, ArenaError};

use crate::cases::Case;
use crate::pair_store::{PairIntegrals, PairShape};

/// The MO integral classes and the inactive Fock matrix (module comment).
pub struct IntegralClasses {
    /// Inactive orbitals.
    pub inactive: usize,
    /// Active orbitals.
    pub active: usize,
    /// Secondary orbitals.
    pub secondary: usize,
    /// F^I_pq = h_pq + sum_k [2 (pq|kk) - (pk|kq)] (k frozen and inactive) over the inactive, active and secondary
    /// orbitals, in that order.
    pub inactive_fock: Matrix<f64>,
    /// (it|uv): case A.
    pub ituv: Array4D<f64>,
    /// (it|ju): case B.
    pub itju: Array4D<f64>,
    /// (at|uv): case C.
    pub atuv: Array4D<f64>,
    /// (ia|tu) and (it|ua): case D.
    pub iatu: Array4D<f64>,
    /// (it|ua): case D.
    pub itua: Array4D<f64>,
    /// (ai|tj): case E.
    pub aitj: Array4D<f64>,
    /// (tu|vw): the active Hamiltonian of NEVPT2's Dyall H0.
    pub tuvw: Array4D<f64>,
    /// The secondary pairs a <= b (numbered b slowest, as `Case::group_columns` numbers the groups of F, G and H) whose
    /// integrals with two secondary indices are held here (`aibj`, `aibt`, `atbu`): a rank's `Case::rank_groups`.
    pub pairs: Range<usize>,
    /// (ai|bj) per pair held, in memory or in this rank's file. Case H.
    aibj: PairIntegrals,
    /// (ai|bt) and (bi|at) per pair held: `aibt[(i, t, 0, k)]` and `aibt[(i, t, 1, k)]`. Case G.
    aibt: Array4D<f64>,
    /// (at|bu) per pair held: `atbu[(u, t, k)]`. Case F.
    atbu: Array3D<f64>,
}

/// The block `eri[(p, q, r, s)]` over the four ranges, as an Array4D numbered within them. One-shot; it allocates.
fn block(eri: &Array4D<f64>, [p, q, r, s]: [Range<usize>; 4]) -> Array4D<f64> {
    let mut data = Vec::with_capacity(p.len() * q.len() * r.len() * s.len());
    for l in s.clone() {
        for k in r.clone() {
            for j in q.clone() {
                data.extend_from_slice(&eri.get_fibre((j, k, l))[p.clone()]);
            }
        }
    }
    Array4D::new_from_vec(p.len(), q.len(), r.len(), s.len(), data.into_boxed_slice())
}

/// `target += source`, element by element.
fn add(target: &mut [f64], source: &[f64]) {
    for (t, s) in target.iter_mut().zip(source) {
        *t += s;
    }
}

/// The nu quarter of one r over a batch of sigma: column sigma of `v` (`rows` x `q`, column-major) the rows `rows` of
/// X's (r, sigma) slab (m x n: p, nu) times C's columns `q`, for each sigma of `x` (`X(p, nu, r, sigma)`, column-major
/// (m, n, m, n_sigma)). The rows are a row block of the slab, a product factor with its columns a stride apart.
pub(crate) fn nu_quarter_of_r(x: &[f64], (m, n): (usize, usize), r: usize, rows: Range<usize>, orbitals: &MatrixView<'_, f64>, q: Range<usize>, v: &mut MatrixViewMut<'_, f64>) {
    // An empty class (no secondary orbitals, say) has nothing to add.
    if rows.is_empty() || q.is_empty() {
        return;
    }
    let c_q = orbitals.view_columns(q.clone());
    for (slab, column) in x.chunks_exact(m * n).skip(r).step_by(m.max(1)).zip(v.iter_mut()) {
        MatrixView::new(m, n, slab).view_rows(rows.clone()).matmul_prealloc(&c_q, &mut MatrixViewMut::new(rows.len(), q.len(), column));
    }
}

/// The half-transformed ERIs `x` (`X(p, nu, r, sigma)`, column-major (m, n, m, n): both orbital indices over the same
/// m orbitals C; or a run of its sigma slabs) taken to the orbitals C W (`w` m x m), in place: `X'(p, nu, r, sigma) =
/// sum_{p' r'} W_p'p W_r'r X(p', nu, r', sigma)`. Per sigma slab (m n m, contiguous) two products, W^T times it as m x
/// (n m) and it as (m n) x m times W, each through `temp` (at least m n m doubles). 4 m^3 n^2 flops: a root's X from
/// another's when their orbitals differ by a rotation within the m (pseudocanonical orbitals), instead of a direct
/// walk.
pub fn rotate_half_transformed(x: &mut [f64], (n, m): (usize, usize), w: &MatrixView<'_, f64>, temp: &mut [f64]) {
    let slab = m * n * m;
    assert!(x.len() % slab.max(1) == 0 && x.len() <= slab * n, "X over {m} orbitals and {n} functions: whole sigma slabs");
    assert_eq!((w.rows(), w.cols()), (m, m), "W {m} x {m}");
    assert!(temp.len() >= slab, "rotate_half_transformed: {} doubles of scratch for {slab}", temp.len());
    let temp = &mut temp[..slab];
    for chunk in x.chunks_exact_mut(slab.max(1)) {
        temp.copy_from_slice(chunk);
        w.view_transposed().matmul_prealloc(&MatrixView::new(m, n * m, &*temp), &mut MatrixViewMut::new(m, n * m, &mut *chunk));
        temp.copy_from_slice(chunk);
        MatrixView::new(m * n, m, &*temp).matmul_prealloc(w, &mut MatrixViewMut::new(m * n, m, chunk));
    }
}

/// The secondary pairs a <= b of `ns` secondary orbitals that `rank` of `ranks` holds (`Case::rank_groups` of the cases
/// with two secondary indices).
pub fn rank_pairs(ni: usize, ns: usize, rank: usize, ranks: usize) -> Range<usize> {
    Case::HPlus.rank_groups(ni, ns, rank, ranks)
}

/// The secondary pair (a, b), a <= b, numbered `pair` (b slowest).
fn secondary_pair(pair: usize) -> (usize, usize) {
    let [_, _, a, b] = Case::FPlus.external_set(pair, 0);
    (a, b)
}

impl IntegralClasses {
    /// The bytes of the classes over `ni` inactive, `na` active and `ns` secondary orbitals with `pairs` secondary
    /// pairs held (exact): for memory plans.
    pub fn bytes([ni, na, ns]: [usize; 3], pairs: usize) -> usize {
        let (n, t3) = (ni + na + ns, na * na * na);
        let doubles = n * n + ni * t3 + ni * ni * na * na + ns * t3 + 2 * ni * ns * na * na + ns * ni * na * ni + t3 * na + pairs * (ni * ni + 2 * ni * na + na * na);
        8 * doubles
    }

    /// The most bytes of the classes any of `ranks` ranks holds (`bytes` with its pairs).
    pub fn most_bytes(dims @ [ni, _, ns]: [usize; 3], ranks: usize) -> usize {
        (0..ranks.max(1)).map(|r| IntegralClasses::bytes(dims, rank_pairs(ni, ns, r, ranks.max(1)).len())).max().unwrap_or(0)
    }

    /// The classes over `[inactive, active, secondary]` orbitals with the secondary pairs `pairs` held, zero, with
    /// `inactive_fock` (over the correlated orbitals, in that order): for `accumulate` to fill batch by batch.
    pub fn zeros(dims @ [ni, _, ns]: [usize; 3], pairs: Range<usize>, inactive_fock: Matrix<f64>) -> IntegralClasses {
        let aibj = PairIntegrals::zeros(PairShape::Triangular(ns), 0..ni, 0..ni, pairs.clone());
        IntegralClasses::with_store(dims, pairs, inactive_fock, aibj)
    }

    /// `zeros` with (ai|bj) in a new file at `path` (removed when the classes are dropped) instead of memory, read
    /// through a window of at most `window` doubles (`PairFile`), and its third quarter in a file beside it (`path`
    /// with `.sections` added, `SectionFile`).
    pub fn zeros_on_disk(dims @ [ni, _, ns]: [usize; 3], pairs: Range<usize>, inactive_fock: Matrix<f64>, path: &std::path::Path, window: usize) -> Result<IntegralClasses, String> {
        let aibj = PairIntegrals::zeros_on_disk(PairShape::Triangular(ns), 0..ni, 0..ni, pairs.clone(), path, window)?;
        Ok(IntegralClasses::with_store(dims, pairs, inactive_fock, aibj))
    }

    /// What the classes hold in memory with (ai|bj) on disk, the most of any of `ranks` ranks: `most_bytes` less
    /// (ai|bj), plus its window (`AIBJ_WINDOW` doubles at most, or the rank's pairs) and I/O buffer.
    pub fn most_bytes_on_disk(dims @ [ni, _, ns]: [usize; 3], ranks: usize) -> usize {
        (0..ranks.max(1))
            .map(|r| {
                let pairs = rank_pairs(ni, ns, r, ranks.max(1)).len();
                IntegralClasses::bytes(dims, pairs) - IntegralClasses::aibj_bytes(ni, pairs) + PairIntegrals::disk_held_bytes(ni, ni, pairs)
            })
            .max()
            .unwrap_or(0)
    }

    /// The bytes of (ai|bj) over `ni` inactive orbitals and `pairs` secondary pairs: what `zeros_on_disk` writes.
    pub fn aibj_bytes(ni: usize, pairs: usize) -> usize {
        PairIntegrals::bytes(ni, ni, pairs)
    }

    /// The bytes written to and read from this rank's files of (ai|bj) and its third quarter so far; none in memory.
    pub fn disk_traffic(&self) -> Option<[usize; 2]> {
        self.aibj.disk_traffic()
    }

    fn with_store([inactive, active, secondary]: [usize; 3], pairs: Range<usize>, inactive_fock: Matrix<f64>, aibj: PairIntegrals) -> IntegralClasses {
        let (i, t, a, k) = (inactive, active, secondary, pairs.len());
        assert_eq!(inactive_fock.rows(), i + t + a, "F^I over the {} correlated orbitals", i + t + a);
        assert!(pairs.end <= Case::FPlus.external_count(i, a), "pairs {pairs:?} of {a} secondary orbitals");
        IntegralClasses {
            inactive,
            active,
            secondary,
            inactive_fock,
            ituv: Array4D::new(i, t, t, t),
            itju: Array4D::new(i, t, i, t),
            atuv: Array4D::new(a, t, t, t),
            iatu: Array4D::new(i, a, t, t),
            itua: Array4D::new(i, t, t, a),
            aitj: Array4D::new(a, i, t, i),
            tuvw: Array4D::new(t, t, t, t),
            pairs,
            aibj,
            aibt: Array4D::new(i, t, 2, k),
            atbu: Array3D::new(t, t, k),
        }
    }

    /// Where the pair (a, b), a <= b, is among those held. Panics if it is not held.
    fn held(&self, a: usize, b: usize) -> usize {
        let pair = b * (b + 1) / 2 + a;
        assert!(a <= b && self.pairs.contains(&pair), "secondary pair ({a}, {b}) not held (pairs {:?})", self.pairs);
        pair - self.pairs.start
    }

    /// (ai|bj), a <= b, the pair held.
    pub fn aibj(&self, a: usize, i: usize, b: usize, j: usize) -> f64 {
        self.aibj.value(a, i, b, j)
    }

    /// (ai|bt), the pair (a, b) or (b, a) held.
    pub fn aibt(&self, a: usize, i: usize, b: usize, t: usize) -> f64 {
        if a <= b { self.aibt[(i, t, 0, self.held(a, b))] } else { self.aibt[(i, t, 1, self.held(b, a))] }
    }

    /// (at|bu), the pair (a, b) or (b, a) held.
    pub fn atbu(&self, a: usize, t: usize, b: usize, u: usize) -> f64 {
        if a <= b { self.atbu[(u, t, self.held(a, b))] } else { self.atbu[(t, u, self.held(b, a))] }
    }

    /// The scratch of `accumulate` for a batch of `n_sigma` functions of sigma with the secondary pairs `pairs` held,
    /// in bytes: per r the nu quarters (n_sigma (m n_a + m n_s + n_i n_a + m n_b), n_b the pairs' b) and the sigma
    /// quarters' tiles (m n_a (n_a + n_s), m n_s m, n_i n_a n_a, m n_b (b_last + 1)); or (ai|bj)'s
    /// (`PairIntegrals::accumulate_scratch`, after them), the larger.
    pub fn accumulate_scratch(n_sigma: usize, [ni, na, ns]: [usize; 3], pairs: &Range<usize>, disk: bool) -> usize {
        let m = ni + na;
        let (nb, a_end) = PairShape::Triangular(ns).span(pairs).map_or((0, 0), |(first, last)| (last + 1 - first, last + 1));
        let own = 8 * (n_sigma * (m * na + m * ns + ni * na + m * nb) + m * na * (na + ns) + m * ns * m + ni * na * na + m * nb * a_end) + 10 * 64;
        own.max(PairIntegrals::accumulate_scratch(PairShape::Triangular(ns), (ni, ni), pairs, n_sigma, disk))
    }

    /// The scratch of `finish_pairs` for batches of at most `n_sigma` functions with the pairs `pairs` held, in bytes
    /// (`PairIntegrals::finish_scratch`).
    pub fn finish_scratch([ni, _, ns]: [usize; 3], pairs: &Range<usize>, n_sigma: usize) -> usize {
        PairIntegrals::finish_scratch(PairShape::Triangular(ns), (ni, ni), pairs, n_sigma)
    }

    /// The most scratch of `accumulate` and `finish_pairs` any of `ranks` ranks needs for batches of `n_sigma`
    /// functions.
    pub fn most_accumulate_scratch(n_sigma: usize, dims @ [ni, _, ns]: [usize; 3], ranks: usize, disk: bool) -> usize {
        (0..ranks.max(1))
            .map(|r| {
                let pairs = rank_pairs(ni, ns, r, ranks.max(1));
                let finish = if disk { IntegralClasses::finish_scratch(dims, &pairs, n_sigma) } else { 0 };
                IntegralClasses::accumulate_scratch(n_sigma, dims, &pairs, disk).max(finish)
            })
            .max()
            .unwrap_or(0)
    }

    /// Every class held in memory set to zero, for `accumulate` to add the batches into (with (ai|bj) on disk,
    /// `finish_pairs` writes it whole).
    pub fn zero(&mut self) {
        for class in [&mut self.ituv, &mut self.itju, &mut self.atuv, &mut self.iatu, &mut self.itua, &mut self.aitj, &mut self.tuvw, &mut self.aibt] {
            class.get_data_mut().fill(0.0);
        }
        self.atbu.get_data_mut().fill(0.0);
        self.aibj.zero();
    }

    /// The classes with no two secondary indices summed over the ranks of `comm`, each element of which only the
    /// ranks of its part of `accumulate` added to (the others' zero, `zero`): every rank's whole. Collective.
    pub fn sum_parted(&mut self, comm: &runtime::communicator::Communicator) -> Result<(), String> {
        for class in [&mut self.ituv, &mut self.itju, &mut self.atuv, &mut self.iatu, &mut self.itua, &mut self.aitj, &mut self.tuvw] {
            comm.sum(class.get_data_mut()).map_err(|e| format!("CASPT2 integrals over the ranks: {e}"))?;
        }
        Ok(())
    }

    /// Adds the share of a batch of sigma (`sigma`, a run of the n basis functions) of every class, from that batch's
    /// half-transformed ERIs `x` (`X(p, nu, r, sigma)`, column-major (m, n, m, n_sigma): aedelsten's
    /// `compute_eri_half_transformed_sigma` over the m inactive and active orbitals, or the whole X for all of sigma)
    /// and the correlated orbitals (n x (inactive + active + secondary), in that order). Each class is (pq|rs), p and r
    /// occupied (see the top of this file); per r its nu quarter, column by column of the batch's sigma (one product
    /// each), then the sigma quarter (one product into a tile), the tile added into its classes:
    ///
    /// - r active: q active, s active or secondary: (it|uv), (it|ua), (tu|vw); q secondary, s occupied: (ta|uv),
    /// (ia|tu),
    ///   (ia|tj);
    /// - r inactive: q active, s active: (it|ju);
    /// - every r, the pairs held, q their b, s their a: (jb|ia) = (ai|bj) and (tb|ia) = (ai|bt) for r = i, (ib|ta) =
    ///   (bi|at) and (ub|ta) = (at|bu) for r = t. With (ai|bj) on disk its nu quarter is written per i instead
    ///   (`SectionFile`), its sigma quarter in `finish_pairs` once every batch is in.
    ///
    /// `(part, parts)`: of the classes with no two secondary indices only the r of part `part` of `parts` (of the
    /// active and of the inactive orbitals) are added (`zero`, `sum_parted`: the ranks each take a part); `(0, 1)` adds
    /// them all. Scratch from `arena` (`accumulate_scratch`), free again on return; nothing else allocated. The batches
    /// of a partition of 0..n, once each, complete the classes from zero.
    pub fn accumulate(&mut self, x: &[f64], sigma: Range<usize>, orbitals: &MatrixView<'_, f64>, arena: &mut Arena<'_>, (part, parts): (usize, usize)) -> Result<(), String> {
        let (ni, na, ns) = (self.inactive, self.active, self.secondary);
        let (n, m, n_sigma) = (orbitals.rows(), ni + na, sigma.len());
        assert_eq!((orbitals.cols(), x.len()), (m + ns, m * n * m * n_sigma), "{} correlated orbitals and X over {n_sigma} of sigma", m + ns);
        assert!(sigma.end <= n, "sigma {sigma:?} of {n} functions");
        if n_sigma == 0 || m == 0 {
            return Ok(());
        }
        let span = PairShape::Triangular(ns).span(&self.pairs);
        let (first, nb, a_end) = span.map_or((0, 0, 0), |(first, last)| (first, last + 1 - first, last + 1));
        let share = |space: Range<usize>| space.start + space.len() * part / parts..space.start + space.len() * (part + 1) / parts;
        // C's columns of each tile's s, and their rows of the batch's sigma (product factors with their columns a
        // stride apart).
        let (c_a, c_b, c_c, c_p) = (orbitals.view_columns(ni..m + ns), orbitals.view_columns(0..m), orbitals.view_columns(ni..m), orbitals.view_columns(m..m + a_end));
        let error = |e: ArenaError| e.to_string();
        let (inactive, active, secondary) = (0..ni, ni..m, m..m + ns);
        arena.scope(|scratch| {
            let mut v_a = MatrixViewMut::<f64>::from_arena(m * na, n_sigma, scratch).map_err(error)?;
            let mut v_b = MatrixViewMut::<f64>::from_arena(m * ns, n_sigma, scratch).map_err(error)?;
            let mut v_c = MatrixViewMut::<f64>::from_arena(ni * na, n_sigma, scratch).map_err(error)?;
            let mut v_p = MatrixViewMut::<f64>::from_arena(m * nb, n_sigma, scratch).map_err(error)?;
            let mut tile_a = MatrixViewMut::<f64>::from_arena(m * na, na + ns, scratch).map_err(error)?;
            let mut tile_b = MatrixViewMut::<f64>::from_arena(m * ns, m, scratch).map_err(error)?;
            let mut tile_c = MatrixViewMut::<f64>::from_arena(ni * na, na, scratch).map_err(error)?;
            let mut tile_p = MatrixViewMut::<f64>::from_arena(m * nb, a_end, scratch).map_err(error)?;
            for r in share(active.clone()) {
                let u = r - ni;
                nu_quarter_of_r(x, (m, n), r, 0..m, orbitals, active.clone(), &mut v_a);
                v_a.matmul_prealloc(&c_a.view_rows(sigma.clone()), &mut tile_a);
                // Columns s (active, then secondary), per q (active) the m rows p.
                for (s, column) in tile_a.iter().enumerate() {
                    for (q, rows) in column.chunks_exact(m).enumerate() {
                        if s < na {
                            add(self.ituv.get_fibre_mut((q, u, s)), &rows[..ni]);
                            add(self.tuvw.get_fibre_mut((q, u, s)), &rows[ni..]);
                        } else {
                            add(self.itua.get_fibre_mut((q, u, s - na)), &rows[..ni]);
                        }
                    }
                }
                // The classes with a secondary q, when there is one.
                if ns > 0 {
                    nu_quarter_of_r(x, (m, n), r, 0..m, orbitals, secondary.clone(), &mut v_b);
                    v_b.matmul_prealloc(&c_b.view_rows(sigma.clone()), &mut tile_b);
                    // Columns s (inactive, then active), per q (secondary a) the m rows p; (ta|uv) and (ia|tj) are
                    // stored with a first, so their rows are scattered.
                    for (s, column) in tile_b.iter().enumerate() {
                        for (a, rows) in column.chunks_exact(m).enumerate() {
                            if s >= ni {
                                add(self.iatu.get_fibre_mut((a, u, s - ni)), &rows[..ni]);
                                for (t, value) in rows[ni..].iter().enumerate() {
                                    self.atuv[(a, t, u, s - ni)] += value;
                                }
                            } else {
                                for (i, value) in rows[..ni].iter().enumerate() {
                                    self.aitj[(a, i, u, s)] += value;
                                }
                            }
                        }
                    }
                }
            }
            // (it|ju), with inactive and active orbitals both.
            if na > 0 {
                for r in share(inactive.clone()) {
                    nu_quarter_of_r(x, (m, n), r, 0..ni, orbitals, active.clone(), &mut v_c);
                    v_c.matmul_prealloc(&c_c.view_rows(sigma.clone()), &mut tile_c);
                    for (s, column) in tile_c.iter().enumerate() {
                        for (q, rows) in column.chunks_exact(ni.max(1)).enumerate() {
                            add(self.itju.get_fibre_mut((q, r, s)), rows);
                        }
                    }
                }
            }
            // The pairs with an active index: r inactive its rows t, r active every row p.
            if nb > 0 && na > 0 {
                for r in 0..m {
                    let rows = if r < ni { active.clone() } else { 0..m };
                    let mut v = MatrixViewMut::new(rows.len() * nb, n_sigma, &mut v_p.get_data_mut()[..rows.len() * nb * n_sigma]);
                    nu_quarter_of_r(x, (m, n), r, rows.clone(), orbitals, m + first..m + first + nb, &mut v);
                    let mut tile = MatrixViewMut::new(rows.len() * nb, a_end, &mut tile_p.get_data_mut()[..rows.len() * nb * a_end]);
                    v.matmul_prealloc(&c_p.view_rows(sigma.clone()), &mut tile);
                    self.add_pairs(&tile, r, rows.len(), first);
                }
            }
            Ok::<(), String>(())
        })?;
        // (ai|bj): r and its rows j inactive.
        let c_secondary = orbitals.view_columns(m..m + ns);
        self.aibj.accumulate(x, (m, n), sigma, &c_secondary, &c_secondary, arena)
    }

    /// The tile of the pairs with an active index (`accumulate`) of r added into `aibt` and `atbu`: column a, per b
    /// from `first` the `height` rows p. r inactive: (ai|bt) its rows t (scattered: aibt runs over i); r active (t):
    /// (bi|at) its rows i, (at|bu) its rows u.
    fn add_pairs(&mut self, tile: &MatrixViewMut<'_, f64>, r: usize, height: usize, first: usize) {
        let ni = self.inactive;
        let shape = PairShape::Triangular(self.secondary);
        let span = shape.span(&self.pairs).map_or(0..0, |(first, last)| first..last + 1);
        for b in span {
            let held = shape.held_in(&(b..b + 1), &self.pairs);
            let a0 = held.start - b * (b + 1) / 2;
            for (a, k) in (a0..).zip(held.start - self.pairs.start..held.end - self.pairs.start) {
                let rows = &tile.get_col(a)[height * (b - first)..][..height];
                if r < ni {
                    for (t, value) in rows.iter().enumerate() {
                        self.aibt[(r, t, 0, k)] += value;
                    }
                } else {
                    add(self.aibt.get_fibre_mut((r - ni, 1, k)), &rows[..ni]);
                    add(self.atbu.get_fibre_mut((r - ni, k)), &rows[ni..]);
                }
            }
        }
    }

    /// With (ai|bj) on disk, once every batch of sigma is in (`bounds`: the batches' first functions, then n): its
    /// sigma quarter (`PairIntegrals::finish`), from the correlated orbitals' secondary columns. Nothing in memory.
    pub fn finish_pairs(&mut self, orbitals: &MatrixView<'_, f64>, bounds: &[usize], arena: &mut Arena<'_>) -> Result<(), String> {
        let m = self.inactive + self.active;
        self.aibj.finish(&orbitals.view_columns(m..m + self.secondary), bounds, arena)
    }

    /// From the full MO integrals over the correlated orbitals (inactive, active, secondary, in that order; `eri[(p, q,
    /// r, s)] = (pq|rs)`) and the inactive Fock matrix over them: for tests and small systems.
    pub fn from_dense(inactive: usize, active: usize, secondary: usize, inactive_fock: Matrix<f64>, eri: &Array4D<f64>) -> IntegralClasses {
        let n = inactive + active + secondary;
        assert_eq!((inactive_fock.rows(), eri.dim0()), (n, n), "integrals over the {n} correlated orbitals");
        let (i, t, a) = (0..inactive, inactive..inactive + active, inactive + active..n);
        let pairs = 0..Case::FPlus.external_count(inactive, secondary);
        let mut classes = IntegralClasses::zeros([inactive, active, secondary], pairs.clone(), inactive_fock);
        classes.ituv = block(eri, [i.clone(), t.clone(), t.clone(), t.clone()]);
        classes.itju = block(eri, [i.clone(), t.clone(), i.clone(), t.clone()]);
        classes.atuv = block(eri, [a.clone(), t.clone(), t.clone(), t.clone()]);
        classes.iatu = block(eri, [i.clone(), a.clone(), t.clone(), t.clone()]);
        classes.itua = block(eri, [i.clone(), t.clone(), t.clone(), a.clone()]);
        classes.aitj = block(eri, [a.clone(), i.clone(), t.clone(), i]);
        classes.tuvw = block(eri, [t.clone(), t.clone(), t.clone(), t]);
        let (occupied, act) = (inactive + active, |u: usize| inactive + u);
        for (k, pair) in pairs.enumerate() {
            let (a, b) = secondary_pair(pair);
            let (a, b) = (occupied + a, occupied + b);
            for j in 0..inactive {
                for i in 0..inactive {
                    if let Some(aibj) = classes.aibj.memory_mut() {
                        aibj[(j, i, k)] = eri[(a, i, b, j)];
                    }
                }
            }
            for u in 0..active {
                for i in 0..inactive {
                    classes.aibt[(i, u, 0, k)] = eri[(a, i, b, act(u))];
                    classes.aibt[(i, u, 1, k)] = eri[(b, i, a, act(u))];
                }
                for t in 0..active {
                    classes.atbu[(u, t, k)] = eri[(a, act(t), b, act(u))];
                }
            }
        }
        classes
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array3d::Array3DTrait;
    use aedelsten::arrays::matrix::{MatrixMath, MatrixTraitMut};
    use aedelsten::arrays::scratch::{Scratch, ByteUnit};
    use integrals::transform::{eri_ao_to_mo, MoLayout};

    use super::*;
    use crate::test_support::{random_integrals, Lcg};

    /// X of C rotated by an orthogonal W equals X of C W, made directly.
    #[test]
    fn rotating_x_equals_transforming_with_the_rotated_orbitals() {
        let (n, m) = (7, 4);
        let (_, g) = random_integrals(n, 51);
        let mut rng = Lcg(52);
        let c = Matrix::<f64>::new_from_vec(n, m, (0..n * m).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice());
        // An orthogonal W: a rotation within the first two orbitals and one within the last two.
        let mut w = Matrix::<f64>::new(m, m);
        for (first, angle) in [(0, 0.3f64), (2, -1.1f64)] {
            let (s, co) = angle.sin_cos();
            w[(first, first)] = co;
            w[(first + 1, first)] = s;
            w[(first, first + 1)] = -s;
            w[(first + 1, first + 1)] = co;
        }
        let mut identity = Matrix::<f64>::new(n, n);
        for (k, column) in identity.iter_mut().enumerate() {
            column[k] = 1.0;
        }
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        let mut half = |c: &Matrix<f64>| {
            let mut x = Array4D::<f64>::new(m, n, m, n);
            eri_ao_to_mo(&mut x, &g, [c.view(), identity.view(), c.view(), identity.view()], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
            x
        };
        let mut x = half(&c);
        let reference = half(&c.matmul(&w));
        let mut temp = vec![0.0; m * n * m];
        rotate_half_transformed(x.get_data_mut(), (n, m), &w.view(), &mut temp);
        let largest = x.get_data().iter().zip(reference.get_data()).fold(0.0f64, |l, (a, b)| l.max((a - b).abs()));
        assert!(largest < 1e-12, "off by {largest:e}");
    }

    /// The size the memory plans use is the size of what is built.
    #[test]
    fn the_planned_size_of_the_classes_is_their_size() {
        let (ni, na, ns) = (2, 3, 4);
        let n = ni + na + ns;
        let (fock, g) = random_integrals(n, 7);
        let classes = IntegralClasses::from_dense(ni, na, ns, fock, &g);
        let held = [&classes.ituv, &classes.itju, &classes.atuv, &classes.iatu, &classes.itua, &classes.aitj, &classes.aibt, &classes.tuvw];
        let pairs = IntegralClasses::aibj_bytes(ni, classes.pairs.len()) / 8 + classes.atbu.get_data().len();
        let doubles = classes.inactive_fock.get_data().len() + held.iter().map(|a| a.get_data().len()).sum::<usize>() + pairs;
        assert_eq!(IntegralClasses::bytes([ni, na, ns], classes.pairs.len()), 8 * doubles);
    }

    /// With (ai|bj) on disk, read through a window of two pairs: the classes accumulated in batches of sigma and
    /// finished (`finish_pairs`) equal the dense ones, (ai|bj) and its third quarter are written once each, and both
    /// files are gone when the classes are dropped.
    #[test]
    fn the_classes_with_aibj_on_disk_equal_those_in_memory() {
        let (n_ao, dims @ [ni, na, ns]) = (9, [2, 3, 3]);
        let (n, m) = (ni + na + ns, ni + na);
        let (fock_ao, g) = random_integrals(n_ao, 47);
        let mut rng = Lcg(48);
        let orbitals = Matrix::<f64>::new_from_vec(n_ao, n, (0..n_ao * n).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice());
        let dense = dense_classes(&g, &fock_ao, &orbitals, dims);
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        let x = whole_x(&g, &orbitals, m, &mut scratch);
        let slab = m * n_ao * m;
        for (size, pairs) in [(n_ao, 0..6), (1, 1..5), (4, 5..6), (2, 2..3)] {
            let path = std::env::temp_dir().join(format!("facett_test_aibj_{}_{}_{}.bin", std::process::id(), size, pairs.start));
            let mut classes = IntegralClasses::zeros_on_disk(dims, pairs.clone(), fock_ao.congruence_transform(&orbitals), &path, 2 * ni * ni).unwrap();
            let bounds: Vec<usize> = batches(n_ao, size).map(|b| b.start).chain([n_ao]).collect();
            for sigma in batches(n_ao, size) {
                classes.accumulate(&x.get_data()[slab * sigma.start..slab * sigma.end], sigma, &orbitals.view(), &mut scratch.get_arena(), (0, 1)).unwrap();
            }
            classes.finish_pairs(&orbitals.view(), &bounds, &mut scratch.get_arena()).unwrap();
            assert_equal(&classes, &dense);
            let [written, read] = classes.disk_traffic().unwrap();
            let expected = IntegralClasses::aibj_bytes(ni, pairs.len()) + PairIntegrals::sections_bytes(PairShape::Triangular(ns), (ni, ni), n_ao, &pairs);
            assert_eq!(written, expected, "pairs {pairs:?}: (ai|bj) and its third quarter written once");
            assert!(read > 0, "read through the window");
            let mut sections = path.as_os_str().to_owned();
            sections.push(".sections");
            assert!(path.exists() && std::path::Path::new(&sections).exists());
            drop(classes);
            assert!(!path.exists() && !std::path::Path::new(&sections).exists(), "the files removed");
        }
    }

    /// In parts, as the ranks take them (each part's r of the classes with no two secondary indices, the rest zero,
    /// then summed): the dense classes, X whole and in batches of sigma.
    #[test]
    fn the_classes_in_parts_add_up_to_the_whole() {
        let (n_ao, dims @ [ni, na, ns]) = (9, [2, 3, 3]);
        let (n, m) = (ni + na + ns, ni + na);
        let (fock_ao, g) = random_integrals(n_ao, 51);
        let mut rng = Lcg(52);
        let orbitals = Matrix::<f64>::new_from_vec(n_ao, n, (0..n_ao * n).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice());
        let dense = dense_classes(&g, &fock_ao, &orbitals, dims);
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        let x = whole_x(&g, &orbitals, m, &mut scratch);
        let slab = m * n_ao * m;
        for (size, parts) in [(n_ao, 2), (3, 3), (n_ao, 4)] {
            let mut sum = IntegralClasses::zeros(dims, 0..6, fock_ao.congruence_transform(&orbitals));
            for part in 0..parts {
                let mut classes = IntegralClasses::zeros(dims, 0..6, fock_ao.congruence_transform(&orbitals));
                for sigma in batches(n_ao, size) {
                    classes.accumulate(&x.get_data()[slab * sigma.start..slab * sigma.end], sigma, &orbitals.view(), &mut scratch.get_arena(), (part, parts)).unwrap();
                }
                for (total, own) in [(&mut sum.ituv, &classes.ituv), (&mut sum.itju, &classes.itju), (&mut sum.atuv, &classes.atuv), (&mut sum.iatu, &classes.iatu), (&mut sum.itua, &classes.itua), (&mut sum.aitj, &classes.aitj), (&mut sum.tuvw, &classes.tuvw)] {
                    total.add_in_place(own);
                }
                if part == 0 {
                    // The pairs' classes are every part's whole.
                    std::mem::swap(&mut sum.aibj, &mut classes.aibj);
                    std::mem::swap(&mut sum.aibt, &mut classes.aibt);
                    std::mem::swap(&mut sum.atbu, &mut classes.atbu);
                }
            }
            assert_equal(&sum, &dense);
        }
    }

    /// X(p, nu, r, sigma) of the m occupied `orbitals` over the AO tensor `g` (the AO slots transformed with the
    /// identity: the layout the direct walk gives), whole; a batch of sigma is a run of its last index.
    fn whole_x(g: &Array4D<f64>, orbitals: &Matrix<f64>, m: usize, scratch: &mut Scratch) -> Array4D<f64> {
        let n_ao = g.dim0();
        let mut identity = Matrix::<f64>::new(n_ao, n_ao);
        for (k, column) in identity.iter_mut().enumerate() {
            column[k] = 1.0;
        }
        let mut x = Array4D::<f64>::new(m, n_ao, m, n_ao);
        eri_ao_to_mo(&mut x, g, [orbitals.view_columns(0..m), identity.view(), orbitals.view_columns(0..m), identity.view()], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
        x
    }

    /// The batches of sigma of `size` functions over `n_ao`.
    fn batches(n_ao: usize, size: usize) -> impl Iterator<Item = Range<usize>> {
        (0..n_ao).step_by(size).map(move |start| start..(start + size).min(n_ao))
    }

    /// The classes and F^I of `orbitals` (the AO tensor `g`, AO F^I `fock_ao`), dense: the reference.
    fn dense_classes(g: &Array4D<f64>, fock_ao: &Matrix<f64>, orbitals: &Matrix<f64>, [ni, na, ns]: [usize; 3]) -> IntegralClasses {
        let n = ni + na + ns;
        let all = || orbitals.view_columns(0..n);
        let mut mo = Array4D::<f64>::new(n, n, n, n);
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        eri_ao_to_mo(&mut mo, g, [all(), all(), all(), all()], MoLayout::Pqrs, &mut scratch.get_arena()).unwrap();
        IntegralClasses::from_dense(ni, na, ns, orbitals.view_transposed().matmul(&fock_ao.matmul(orbitals)), &mo)
    }

    /// Every class of `a` equal to `b`'s to 1e-12.
    fn assert_equal(a: &IntegralClasses, b: &IntegralClasses) {
        let pairs = [
            ("F^I", a.inactive_fock.get_data(), b.inactive_fock.get_data()),
            ("ituv", a.ituv.get_data(), b.ituv.get_data()),
            ("itju", a.itju.get_data(), b.itju.get_data()),
            ("atuv", a.atuv.get_data(), b.atuv.get_data()),
            ("iatu", a.iatu.get_data(), b.iatu.get_data()),
            ("itua", a.itua.get_data(), b.itua.get_data()),
            ("aitj", a.aitj.get_data(), b.aitj.get_data()),
            ("tuvw", a.tuvw.get_data(), b.tuvw.get_data()),
        ];
        for (name, x, y) in pairs {
            assert_eq!(x.len(), y.len(), "{name}: size");
            let largest = x.iter().zip(y).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
            assert!(largest < 1e-12, "{name}: off by {largest:e}");
        }
        // The pairs `a` holds, read through both orders.
        let (ni, na) = (a.inactive, a.active);
        let mut largest = 0.0f64;
        for pair in a.pairs.clone() {
            let (x, y) = secondary_pair(pair);
            for i in 0..ni {
                for j in 0..ni {
                    largest = largest.max((a.aibj(x, i, y, j) - b.aibj(x, i, y, j)).abs());
                }
                for t in 0..na {
                    largest = largest.max((a.aibt(x, i, y, t) - b.aibt(x, i, y, t)).abs()).max((a.aibt(y, i, x, t) - b.aibt(y, i, x, t)).abs());
                }
            }
            for t in 0..na {
                for u in 0..na {
                    largest = largest.max((a.atbu(x, t, y, u) - b.atbu(x, t, y, u)).abs()).max((a.atbu(y, t, x, u) - b.atbu(y, t, x, u)).abs());
                }
            }
        }
        assert!(largest < 1e-12, "aibj, aibt, atbu over the pairs {:?}: off by {largest:e}", a.pairs);
    }

    /// From the half-transformed ERIs (here the AO tensor transformed with the identity in the AO slots, the layout
    /// the direct walk gives them in), batch by batch over sigma (all at once, four, two and one function each), every
    /// class equals the block of the fully transformed tensor: the quarters, the adding with its swaps, and the
    /// batches' shares against `from_dense`; the secondary pairs all, a run inside, one, the last, none (a rank's).
    /// Zeroed, the classes take another root's batches afresh. The accumulation allocates nothing.
    #[test]
    fn the_classes_accumulated_in_batches_are_the_blocks_of_the_mo_integrals() {
        let (n_ao, dims @ [ni, na, ns]) = (9, [2, 3, 3]);
        let (n, m) = (ni + na + ns, ni + na);
        let (fock_ao, g) = random_integrals(n_ao, 43);
        let mut rng = Lcg(44);
        let orbitals = Matrix::<f64>::new_from_vec(n_ao, n, (0..n_ao * n).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice());
        let dense = dense_classes(&g, &fock_ao, &orbitals, dims);
        let mut scratch = Scratch::new(4, ByteUnit::MiB).unwrap();
        let x = whole_x(&g, &orbitals, m, &mut scratch);
        let slab = m * n_ao * m;
        for (size, pairs) in [(n_ao, 0..6), (4, 1..4), (1, 2..3), (2, 5..6), (n_ao, 3..3)] {
            let mut classes = IntegralClasses::zeros(dims, pairs, fock_ao.congruence_transform(&orbitals));
            for _ in 0..2 {
                classes.zero();
                for sigma in batches(n_ao, size) {
                    let before = instrumentation::memory::thread_allocations();
                    classes.accumulate(&x.get_data()[slab * sigma.start..slab * sigma.end], sigma, &orbitals.view(), &mut scratch.get_arena(), (0, 1)).unwrap();
                    assert_eq!(instrumentation::memory::thread_allocations(), before, "the accumulation allocates nothing");
                }
                assert_equal(&classes, &dense);
            }
        }
    }
}
