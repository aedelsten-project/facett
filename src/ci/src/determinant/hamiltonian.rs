// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The same-spin part of the spin-free Hamiltonian, prepared for sigma:
//
//   H = core + sum_pq h_pq (E^a_pq + E^b_pq)
//     + sum_sigma 1/2 sum_pqrs (pq|rs) a+_p,sigma a+_r,sigma a_s,sigma a_q,sigma      (same spin)
//     + sum_pqrs (pq|rs) E^a_pq E^b_rs                                                (opposite spins)
//
// which is `core + sum h E + 1/2 sum (pq|rs) (E_pq E_rs - delta_qr E_ps)` with E = E^a + E^b
// expanded by spin. The same-spin part of each spin (one- and two-electron) acts on strings of that
// spin alone, so it is precomputed as one operator per spin: `<I| h + same-spin two-electron |J>`
// for every pair of strings it connects. The two-electron part is taken from double replacements
// applied directly (strings::for_each_double): summed over the four orderings of an unordered pair,
// 1/2 sum (pq|rs) a+_p a+_r a_s a_q gives sign * ((pq|rs) - (ps|rq)) for the representative
// p > r, q > s. The opposite-spin part and the core energy are applied by sigma from the borrowed
// integrals (kernels.rs).
//
// Persistent data and values are separate: which elements exist, and which (target group, source
// group) blocks are dense, depend on the strings alone and are fixed when the engine is built
// (`SameSpin::new`, which also allocates every value); each Hamiltonian only refills the values in
// place (`refill`), with no allocation. A block is dense when enough of it is nonzero (a dense
// product runs several times faster per element than the sparse loop); for a CAS the single block
// is about half full at 12 orbitals and about a fifteenth at 16.

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut, MatrixView};


use super::strings::{for_each_double, Csr, StringSpace};

/// A (target group, source group) block is stored dense when at least this fraction of it is
/// nonzero...
const DENSE_FRACTION: f64 = 0.125;
/// ...and it has at most this many elements (128 MiB).
const MAX_DENSE: usize = 1 << 24;

/// Which (target group, source group) blocks are stored dense: by the thresholds above, or (for
/// testing both paths of every kernel) none or all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePolicy {
    Auto,
    #[allow(dead_code)] // tests only
    Never,
    #[allow(dead_code)] // tests only
    Always,
}

/// The same-spin operator of one spin: its pattern (fixed) and values (refilled per Hamiltonian).
#[derive(Debug, Clone)]
pub struct SameSpin {
    n_groups: usize,
    /// Stored as F^T (source x target) rather than F (target x source); see `new`.
    transposed: bool,
    /// Dense blocks by (target group, source group), column-major: at `target + source * n_groups`.
    dense: Vec<Option<Matrix<f64>>>,
    /// Every element not in a dense block, by source string: the targets (sorted), and their
    /// values in the parallel array.
    sparse: Csr<u32>,
    values: Vec<f64>,
    /// The diagonal, per string.
    pub diagonal: Vec<f64>,
}

impl SameSpin {
    /// The pattern for `strings`, with every value allocated (and zero). For the alpha operator the
    /// dense blocks are `F (target strings x source strings)`; for beta (`transposed`) they are
    /// `F^T (source x target)`, the right-hand factor in `sigma_b += C_b F^T`.
    pub fn new(strings: &StringSpace, transposed: bool, policy: DensePolicy) -> SameSpin {
        let n = strings.n_orbitals;
        let n_groups = strings.groups.len();
        // Every element, by source: the distinct targets, sorted.
        let mut scratch: Vec<u32> = Vec::new();
        let all = Csr::build(strings.len(), |j, emit| {
            scratch.clear();
            for s in strings.singles.row(j) {
                scratch.push(s.target);
            }
            for_each_double(strings.strings[j], n, |target, _, _, _, _, _| {
                if let Some(i) = strings.index(target) {
                    scratch.push(i as u32);
                }
            });
            scratch.sort_unstable();
            scratch.dedup();
            for &t in scratch.iter() {
                emit(t);
            }
        });

        let mut nonzeros = vec![0usize; n_groups * n_groups];
        for j in 0..strings.len() {
            let sg = strings.group_of[j] as usize;
            for &i in all.row(j) {
                nonzeros[strings.group_of[i as usize] as usize + sg * n_groups] += 1;
            }
        }
        let dense: Vec<Option<Matrix<f64>>> = (0..n_groups * n_groups)
            .map(|k| {
                let (tg, sg) = (k % n_groups, k / n_groups);
                let (t_len, s_len) = (strings.group_len(tg), strings.group_len(sg));
                let size = t_len * s_len;
                let worth_it = size > 0
                    && match policy {
                        DensePolicy::Auto => size <= MAX_DENSE && nonzeros[k] as f64 >= DENSE_FRACTION * size as f64,
                        DensePolicy::Never => false,
                        DensePolicy::Always => true,
                    };
                worth_it.then(|| if transposed { Matrix::new(s_len, t_len) } else { Matrix::new(t_len, s_len) })
            })
            .collect();
        let sparse = Csr::build(strings.len(), |j, emit| {
            let sg = strings.group_of[j] as usize;
            for &i in all.row(j) {
                if dense[strings.group_of[i as usize] as usize + sg * n_groups].is_none() {
                    emit(i);
                }
            }
        });
        let values = vec![0.0; sparse.len()];
        SameSpin { n_groups, transposed, dense, sparse, values, diagonal: vec![0.0; strings.len()] }
    }

    /// The values for a new Hamiltonian, in place: `h` the one-electron integrals (n x n), `g` the
    /// ERIs as the n^2 x n^2 supermatrix `(pq|rs)`. Both are read through their flat column-major
    /// data, where h[(p, q)] sits at the pair index `p + q n` of a `Single`.
    pub fn refill(&mut self, strings: &StringSpace, h: &MatrixView<'_, f64>, g: &MatrixView<'_, f64>) {
        let h = h.get_data();
        let n = strings.n_orbitals;
        let n_groups = self.n_groups;
        self.values.fill(0.0);
        self.diagonal.fill(0.0);
        for block in self.dense.iter_mut().flatten() {
            block.fill(0.0);
        }
        let element = |p: usize, q: usize, r: usize, s: usize| g.get_col(r + s * n)[p + q * n];
        for j in 0..strings.len() {
            let sg = strings.group_of[j] as usize;
            let jc = j - strings.group_start[sg];
            let (start, targets) = (self.sparse.row_start(j), self.sparse.row(j));
            let (dense, values, diagonal, transposed) = (&mut self.dense, &mut self.values, &mut self.diagonal, self.transposed);
            let mut add = |i: usize, v: f64| {
                if i == j {
                    diagonal[j] += v;
                }
                let tg = strings.group_of[i] as usize;
                if let Some(block) = dense[tg + sg * n_groups].as_mut() {
                    let ic = i - strings.group_start[tg];
                    let rows = block.rows();
                    let at = if transposed { jc + ic * rows } else { ic + jc * rows };
                    block.get_data_mut()[at] += v;
                } else {
                    let slot = targets.binary_search(&(i as u32)).expect("element outside the operator's pattern");
                    values[start + slot] += v;
                }
            };
            for s in strings.singles.row(j) {
                add(s.target as usize, s.sign * h[s.pq as usize]);
            }
            for_each_double(strings.strings[j], n, |target, p, q, r, s, sign| {
                if let Some(i) = strings.index(target) {
                    add(i, sign * (element(p, q, r, s) - element(p, s, r, q)));
                }
            });
        }
    }

    /// The block of (target group, source group), if it is stored dense.
    #[inline]
    pub fn dense(&self, target_group: usize, source_group: usize) -> Option<&Matrix<f64>> {
        self.dense[target_group + source_group * self.n_groups].as_ref()
    }

    /// The sparse elements from source string `j`: targets and values.
    #[inline]
    pub fn sparse_row(&self, j: usize) -> (&[u32], &[f64]) {
        let targets = self.sparse.row(j);
        let start = self.sparse.row_start(j);
        (targets, &self.values[start..start + targets.len()])
    }

    /// Bytes of persistent storage (the pattern and every value).
    pub fn memory_bytes(&self) -> usize {
        let dense: usize = self.dense.iter().flatten().map(|m| m.get_data().len()).sum();
        (dense + self.values.len() + self.diagonal.len()) * 8 + self.sparse.len() * 4 + self.sparse.rows() * 8
    }
}
