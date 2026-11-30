// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The orbital step's model: the perturbative super-CI (C. Kollmar, K. Sivalingam, B. Helmich-Paris, C. Angeli, F.
// Neese, J. Comput. Chem. 40, 1463 (2019); the blocks as C. Angeli, S. Evangelisti, R. Cimiraglia, D. Maynau, J. Chem.
// Phys. 117, 10525 (2002) solve them). The rotations are the first-order amplitudes of the singly excited
// configurations E_pq |0> (p in a higher space than q) with Dyall's Hamiltonian as H0,
//
//   sum_{p'q'} <0| E_qp (H_D - E_0) E_p'q' |0> T_p'q' = -<0| E_qp H |0> = -g_pq / 2,
//
// g_pq = dE/dkappa_pq of the rotation C <- C exp(kappa), kappa_pq = x = -kappa_qp. With the inactive and the virtual
// orbitals canonical (F = F^I + F^A diagonal in each block and label, e_p its diagonal) the classes separate, and
// spin-free:
//
//   inactive i -> virtual a:   2 (e_a - e_i) T_ai = -g_ai / 2,
//   active   -> virtual a:     (e_a gamma + K) T_a. = -g_a. / 2,         K_tu = -sum_w h_uw gamma_tw - sum_wxy (uw|xy) d_twxy,
//   inactive i -> active:      (K~ - e_i gamma~) T_.i = -g_.i / 2,      gamma~ = 2 - gamma^T,
//                              K~_tu = sum_v h_vu gamma~_tv + 2 sum_vw (tu|vw) gamma_vw - sum_wx (tw|xu) gamma_xw
//                                      - sum_vwx (vw|xu) d_vwxt,
//
// h = F^I's active block (Dyall's one-electron part), gamma the 1-RDM and d the 2-RDM (E = h gamma + 1/2 (pq|rs) d).
// Each active block is solved through one generalized eigenproblem, K C = lambda gamma C and K~ C~ = lambda~ gamma~ C~,
// whose denominators are e_a + lambda and lambda~ - e_i. Directions of near-zero metric are left out: an active
// orbital exactly empty or exactly doubly occupied, whose rotations with the virtual or the inactive orbitals are
// redundant. The amplitudes are linear in g: T = -H0^-1 g, the model's inverse Hessian, which the quasi-Newton history
// corrects (it misses, among others, the CI's response).
//
// Every buffer is allocated in `new`; `load` (once a macro-iteration) and `inverse_hessian` allocate nothing. The
// transformations to and from the canonical orbitals act block by block: V_v^T g_vi V_i, V_v^T g_va, g_ai V_i.

use aedelsten::arrays::array4d::{Array4D, Array4DTrait};
use aedelsten::arrays::matrix::{eigenvectors_work_len, ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};

use crate::orbital_gradient::OrbitalGradient;

/// Metric eigenvalues below this fraction of the largest are linear dependencies.
const METRIC_THRESHOLD: f64 = 1e-10;

/// The smallest magnitude of a denominator: an inverse Hessian bounded by 1 / this.
const SMALLEST_DENOMINATOR: f64 = 1e-2;

/// The model of one macro-iteration, for orbitals sorted frozen | inactive | active | virtual and the rotation pairs
/// `(p, q)`, p > q. Holds, with m = max(n_i, n_v, n_a), n_i^2 + n_v^2 + 2 m^2 + 11 n_a^2 + 3 (n_v n_i + n_v n_a +
/// n_a n_i) doubles (`bytes`).
pub(crate) struct PerturbativeModel {
    pairs: Vec<(usize, usize)>,
    /// The first inactive, active and virtual orbital.
    first_inactive: usize,
    first_active: usize,
    first_virtual: usize,
    /// The inactive and the virtual orbitals grouped by label (indices within their space; group k is
    /// `order[starts[k]..starts[k + 1]]`).
    inactive_order: Vec<usize>,
    inactive_starts: Vec<usize>,
    virtual_order: Vec<usize>,
    virtual_starts: Vec<usize>,
    /// The canonicalizing transformations, block diagonal by label, and the orbital energies.
    v_inactive: Matrix<f64>,
    v_virtual: Matrix<f64>,
    energy_inactive: Vec<f64>,
    energy_virtual: Vec<f64>,
    /// The active blocks' generalized eigenvectors (the first `kept` columns) and eigenvalues.
    c: Matrix<f64>,
    lambda: Vec<f64>,
    kept: usize,
    c_hole: Matrix<f64>,
    lambda_hole: Vec<f64>,
    kept_hole: usize,
    /// Eigenproblem scratch, m x m.
    block: Matrix<f64>,
    block_vectors: Matrix<f64>,
    block_values: Vec<f64>,
    work: Vec<f64>,
    /// gamma (symmetrized), gamma~, K and K~.
    gamma: Matrix<f64>,
    hole: Matrix<f64>,
    k: Matrix<f64>,
    k_hole: Matrix<f64>,
    metric: MetricScratch,
    /// `inverse_hessian`'s blocks: (virtual, inactive), (virtual, active), (active, inactive), each in the orbitals, in
    /// the canonical ones, and a product's intermediate.
    g_vi: Matrix<f64>,
    gc_vi: Matrix<f64>,
    tmp_vi: Matrix<f64>,
    g_va: Matrix<f64>,
    gc_va: Matrix<f64>,
    p_va: Matrix<f64>,
    g_ai: Matrix<f64>,
    gc_ai: Matrix<f64>,
    p_ai: Matrix<f64>,
}

/// The scratch of `metric_eigenvectors`, n_a x n_a.
struct MetricScratch {
    s_values: Vec<f64>,
    s_vectors: Matrix<f64>,
    x: Matrix<f64>,
    ax: Matrix<f64>,
    reduced: Matrix<f64>,
    y: Matrix<f64>,
}

/// The block of a rotation pair and its element there.
enum Block {
    VirtualInactive(usize, usize),
    VirtualActive(usize, usize),
    ActiveInactive(usize, usize),
}

impl PerturbativeModel {
    /// The bytes `new` allocates for `n_mo` orbitals, the spaces `[frozen, inactive, active]` (the rest virtual) and
    /// `n_pairs` rotations, for memory plans.
    pub(crate) fn bytes(n_mo: usize, [n_frozen, n_inactive, n_active]: [usize; 3], n_pairs: usize) -> usize {
        let (n_i, n_a) = (n_inactive, n_active);
        let n_v = n_mo - n_frozen - n_i - n_a;
        let m = n_i.max(n_v).max(n_a);
        let f64s = n_i * n_i + n_v * n_v + n_i + n_v
            + 2 * n_a * n_a + 2 * n_a
            + 2 * m * m + m + eigenvectors_work_len(m)
            + 4 * n_a * n_a
            + 5 * n_a * n_a + n_a
            + 3 * (n_v * n_i + n_v * n_a + n_a * n_i);
        8 * f64s + n_pairs * size_of::<(usize, usize)>() + (2 * (n_i + n_v) + 2) * size_of::<usize>()
    }

    /// For the orbitals and labels of `gradient` and the rotation `pairs`.
    pub(crate) fn new(gradient: &OrbitalGradient, pairs: &[(usize, usize)]) -> PerturbativeModel {
        use crate::orbital_gradient::Space;
        let n = gradient.n_orbitals();
        let count = |s: Space| (0..n).filter(|&p| gradient.space(p) == s).count();
        let (n_f, n_i, n_a) = (count(Space::Frozen), count(Space::Inactive), count(Space::Active));
        let n_v = n - n_f - n_i - n_a;
        let (first_inactive, first_active, first_virtual) = (n_f, n_f + n_i, n_f + n_i + n_a);
        // Groups of equal label, each in order of its first orbital; no scratch beyond the outputs.
        let group = |first: usize, size: usize| {
            let (mut order, mut starts) = (Vec::with_capacity(size), Vec::with_capacity(size + 1));
            starts.push(0);
            for p in 0..size {
                if (0..p).any(|q| gradient.same_label(first + p, first + q)) {
                    continue;
                }
                order.extend((p..size).filter(|&r| gradient.same_label(first + p, first + r)));
                starts.push(order.len());
            }
            (order, starts)
        };
        let (inactive_order, inactive_starts) = group(first_inactive, n_i);
        let (virtual_order, virtual_starts) = group(first_virtual, n_v);
        let m = n_i.max(n_v).max(n_a);
        PerturbativeModel {
            pairs: pairs.to_vec(),
            first_inactive,
            first_active,
            first_virtual,
            inactive_order,
            inactive_starts,
            virtual_order,
            virtual_starts,
            v_inactive: Matrix::new(n_i, n_i),
            v_virtual: Matrix::new(n_v, n_v),
            energy_inactive: vec![0.0; n_i],
            energy_virtual: vec![0.0; n_v],
            c: Matrix::new(n_a, n_a),
            lambda: vec![0.0; n_a],
            kept: 0,
            c_hole: Matrix::new(n_a, n_a),
            lambda_hole: vec![0.0; n_a],
            kept_hole: 0,
            block: Matrix::new(m, m),
            block_vectors: Matrix::new(m, m),
            block_values: vec![0.0; m],
            work: vec![0.0; eigenvectors_work_len(m)],
            gamma: Matrix::new(n_a, n_a),
            hole: Matrix::new(n_a, n_a),
            k: Matrix::new(n_a, n_a),
            k_hole: Matrix::new(n_a, n_a),
            metric: MetricScratch {
                s_values: vec![0.0; n_a],
                s_vectors: Matrix::new(n_a, n_a),
                x: Matrix::new(n_a, n_a),
                ax: Matrix::new(n_a, n_a),
                reduced: Matrix::new(n_a, n_a),
                y: Matrix::new(n_a, n_a),
            },
            g_vi: Matrix::new(n_v, n_i),
            gc_vi: Matrix::new(n_v, n_i),
            tmp_vi: Matrix::new(n_v, n_i),
            g_va: Matrix::new(n_v, n_a),
            gc_va: Matrix::new(n_v, n_a),
            p_va: Matrix::new(n_v, n_a),
            g_ai: Matrix::new(n_a, n_i),
            gc_ai: Matrix::new(n_a, n_i),
            p_ai: Matrix::new(n_a, n_i),
        }
    }

    /// The model of this macro-iteration: from the gradient's last `compute` (F^I, F^A), the 1- and 2-RDMs of the CI
    /// (`gamma`, `big_gamma`) and the active integrals `eri[(t, u, v, w)] = (tu|vw)`.
    pub(crate) fn load(&mut self, gradient: &OrbitalGradient, gamma: &Matrix<f64>, big_gamma: &Array4D<f64>, eri: &Array4D<f64>) {
        let s = self;
        canonicalize(gradient, s.first_inactive, &s.inactive_order, &s.inactive_starts, &mut s.v_inactive, &mut s.energy_inactive, &mut s.block, &mut s.block_vectors, &mut s.block_values, &mut s.work);
        canonicalize(gradient, s.first_virtual, &s.virtual_order, &s.virtual_starts, &mut s.v_virtual, &mut s.energy_virtual, &mut s.block, &mut s.block_vectors, &mut s.block_values, &mut s.work);

        let n_a = s.gamma.rows();
        let active = s.first_active..s.first_virtual;
        // F^I's active block in place, a factor of the products below (rows of a column block: strided).
        let fi_active = gradient.fi.view_columns(active.clone());
        let h = fi_active.view_rows(active);
        for (u, (g_column, h_column)) in s.gamma.iter_mut().zip(s.hole.iter_mut()).enumerate() {
            for (t, (g_tu, h_tu)) in g_column.iter_mut().zip(h_column.iter_mut()).enumerate() {
                *g_tu = 0.5 * (gamma[(t, u)] + gamma[(u, t)]);
                *h_tu = if t == u { 2.0 } else { 0.0 } - *g_tu;
            }
        }
        // K = -gamma h - d (uw|xy)^T over the merged (w, x, y).
        let (eri_13, d_13) = (eri.view_as_matrix((1, 3)), big_gamma.view_as_matrix((1, 3)));
        s.gamma.matmul_scaled_prealloc(&h, &mut s.k, -1.0, 0.0);
        d_13.matmul_scaled_prealloc(&eri_13.view_transposed(), &mut s.k, -1.0, 1.0);
        // K~ = gamma~ h + 2 (tu|vw) gamma_vw - (tw|xu) gamma_xw - d^T (vw|xu) over the merged (v, w, x).
        s.hole.matmul_prealloc(&h, &mut s.k_hole);
        eri.view_as_matrix((2, 2)).matvec_scaled_prealloc(s.gamma.get_data(), s.k_hole.get_data_mut(), 2.0, 1.0);
        for (u, column) in s.k_hole.iter_mut().enumerate() {
            eri_13.view_columns(u * n_a * n_a..(u + 1) * n_a * n_a).matvec_scaled_prealloc(s.gamma.get_data(), column, -1.0, 1.0);
        }
        big_gamma.view_as_matrix((3, 1)).view_transposed().matmul_scaled_prealloc(&eri.view_as_matrix((3, 1)), &mut s.k_hole, -1.0, 1.0);
        symmetrize(&mut s.k);
        symmetrize(&mut s.k_hole);
        s.kept = metric_eigenvectors(&s.k, &s.gamma, &mut s.metric, &mut s.block_values, &mut s.work, &mut s.c, &mut s.lambda);
        s.kept_hole = metric_eigenvectors(&s.k_hole, &s.hole, &mut s.metric, &mut s.block_values, &mut s.work, &mut s.c_hole, &mut s.lambda_hole);
    }

    /// The model's inverse Hessian on the pair vector `q` (the pairs' order): `out = H0^-1 q`, the negative of the
    /// amplitudes for the gradient `q`, each denominator at least `SMALLEST_DENOMINATOR` in magnitude.
    pub(crate) fn inverse_hessian(&mut self, q: &[f64], out: &mut [f64]) {
        let s = self;
        let bounded = |d: f64| if d.abs() >= SMALLEST_DENOMINATOR { d } else { SMALLEST_DENOMINATOR.copysign(d) };
        let (i0, a0, v0) = (s.first_inactive, s.first_active, s.first_virtual);
        let block = |p: usize, r: usize| {
            if r >= a0 {
                Block::VirtualActive(p - v0, r - a0)
            } else if p >= v0 {
                Block::VirtualInactive(p - v0, r - i0)
            } else {
                Block::ActiveInactive(p - a0, r - i0)
            }
        };
        for m in [&mut s.g_vi, &mut s.g_va, &mut s.g_ai] {
            m.get_data_mut().fill(0.0);
        }
        for (&value, &(p, r)) in q.iter().zip(&s.pairs) {
            match block(p, r) {
                Block::VirtualInactive(a, i) => s.g_vi[(a, i)] = value,
                Block::VirtualActive(a, t) => s.g_va[(a, t)] = value,
                Block::ActiveInactive(t, i) => s.g_ai[(t, i)] = value,
            }
        }
        // To the canonical orbitals.
        s.g_vi.matmul_prealloc(&s.v_inactive, &mut s.tmp_vi);
        s.v_virtual.view_transposed().matmul_prealloc(&s.tmp_vi, &mut s.gc_vi);
        s.v_virtual.view_transposed().matmul_prealloc(&s.g_va, &mut s.gc_va);
        s.g_ai.matmul_prealloc(&s.v_inactive, &mut s.gc_ai);

        // A block without rows or without kept directions is zero (and is never iterated by columns or multiplied
        // over an empty inner dimension).
        let (n_v, n_i) = (s.g_va.rows(), s.g_ai.cols());
        // Inactive -> virtual: q_ai / (4 (e_a - e_i)).
        if n_v > 0 {
            for (column, &e_i) in s.gc_vi.iter_mut().zip(&s.energy_inactive) {
                for (value, &e_a) in column.iter_mut().zip(&s.energy_virtual) {
                    *value /= bounded(4.0 * (e_a - e_i));
                }
            }
        }
        // Active -> virtual: sum_m C_m (C_m^T q_a. / 2) / (e_a + lambda_m).
        if n_v > 0 && s.kept > 0 {
            let c = s.c.view_columns(0..s.kept);
            let mut p_va = MatrixViewMut::new(n_v, s.kept, &mut s.p_va.get_data_mut()[..n_v * s.kept]);
            s.gc_va.matmul_scaled_prealloc(&c, &mut p_va, 0.5, 0.0);
            for (column, &l) in p_va.iter_mut().zip(&s.lambda) {
                for (value, &e_a) in column.iter_mut().zip(&s.energy_virtual) {
                    *value /= bounded(e_a + l);
                }
            }
            p_va.matmul_prealloc(&c.view_transposed(), &mut s.gc_va);
        } else {
            s.gc_va.get_data_mut().fill(0.0);
        }
        // Inactive -> active: sum_m C~_m (C~_m^T q_.i / 2) / (lambda~_m - e_i).
        if n_i > 0 && s.kept_hole > 0 {
            let c_hole = s.c_hole.view_columns(0..s.kept_hole);
            let mut p_ai = MatrixViewMut::new(s.kept_hole, n_i, &mut s.p_ai.get_data_mut()[..s.kept_hole * n_i]);
            c_hole.view_transposed().matmul_scaled_prealloc(&s.gc_ai, &mut p_ai, 0.5, 0.0);
            for (column, &e_i) in p_ai.iter_mut().zip(&s.energy_inactive) {
                for (value, &l) in column.iter_mut().zip(&s.lambda_hole) {
                    *value /= bounded(l - e_i);
                }
            }
            c_hole.matmul_prealloc(&p_ai, &mut s.gc_ai);
        } else {
            s.gc_ai.get_data_mut().fill(0.0);
        }

        // Back to the orbitals.
        s.gc_vi.matmul_prealloc(&s.v_inactive.view_transposed(), &mut s.tmp_vi);
        s.v_virtual.matmul_prealloc(&s.tmp_vi, &mut s.g_vi);
        s.v_virtual.matmul_prealloc(&s.gc_va, &mut s.g_va);
        s.gc_ai.matmul_prealloc(&s.v_inactive.view_transposed(), &mut s.g_ai);
        for (value, &(p, r)) in out.iter_mut().zip(&s.pairs) {
            *value = match block(p, r) {
                Block::VirtualInactive(a, i) => s.g_vi[(a, i)],
                Block::VirtualActive(a, t) => s.g_va[(a, t)],
                Block::ActiveInactive(t, i) => s.g_ai[(t, i)],
            };
        }
    }
}

/// The canonical orbitals of one space (its first orbital `first`), label by label: `v` (block diagonal, zero between
/// labels) and the orbital energies, the eigenvectors and eigenvalues of F = F^I + F^A in each group.
#[allow(clippy::too_many_arguments)]
fn canonicalize(gradient: &OrbitalGradient, first: usize, order: &[usize], starts: &[usize], v: &mut Matrix<f64>, energy: &mut [f64], block: &mut Matrix<f64>, vectors: &mut Matrix<f64>, values: &mut [f64], work: &mut [f64]) {
    v.get_data_mut().fill(0.0);
    for bounds in starts.windows(2) {
        let group = &order[bounds[0]..bounds[1]];
        let k = group.len();
        let mut f = MatrixViewMut::new(k, k, &mut block.get_data_mut()[..k * k]);
        for (column, &q) in f.iter_mut().zip(group) {
            for (value, &p) in column.iter_mut().zip(group) {
                *value = gradient.fock(first + p, first + q);
            }
        }
        let mut u = MatrixViewMut::new(k, k, &mut vectors.get_data_mut()[..k * k]);
        assert!(f.eigenvectors_prealloc(&mut values[..k], &mut u, work), "the canonical orbitals: LAPACK failed");
        for (j, &q) in group.iter().enumerate() {
            energy[q] = values[j];
            for (value, &p) in u.get_col(j).iter().zip(group) {
                v[(p, q)] = *value;
            }
        }
    }
}

fn symmetrize(m: &mut Matrix<f64>) {
    for j in 0..m.cols() {
        for i in 0..j {
            let mean = 0.5 * (m[(i, j)] + m[(j, i)]);
            m[(i, j)] = mean;
            m[(j, i)] = mean;
        }
    }
}

/// The generalized eigenvectors of `a C = lambda s C` (both symmetric) with `C^T s C = 1`, over the directions where
/// the metric `s` is not near zero: the first columns of `c` and of `lambda`, their number returned. `values` and
/// `work`: eigenproblem scratch for n x n.
fn metric_eigenvectors(a: &Matrix<f64>, s: &Matrix<f64>, scratch: &mut MetricScratch, values: &mut [f64], work: &mut [f64], c: &mut Matrix<f64>, lambda: &mut [f64]) -> usize {
    let n = a.rows();
    assert!(s.eigenvectors_prealloc(&mut scratch.s_values, &mut scratch.s_vectors, work), "the metric: LAPACK failed");
    let largest = scratch.s_values.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let mut kept = 0;
    for (j, &value) in scratch.s_values.iter().enumerate() {
        if value > METRIC_THRESHOLD * largest {
            let scale = value.sqrt().recip();
            for (x, &v) in scratch.x.get_col_mut(kept).iter_mut().zip(scratch.s_vectors.get_col(j)) {
                *x = v * scale;
            }
            kept += 1;
        }
    }
    let x = MatrixView::new(n, kept, &scratch.x.get_data()[..n * kept]);
    let mut ax = MatrixViewMut::new(n, kept, &mut scratch.ax.get_data_mut()[..n * kept]);
    a.matmul_prealloc(&x, &mut ax);
    let mut reduced = MatrixViewMut::new(kept, kept, &mut scratch.reduced.get_data_mut()[..kept * kept]);
    x.view_transposed().matmul_prealloc(&ax, &mut reduced);
    for j in 0..kept {
        for i in 0..j {
            let mean = 0.5 * (reduced[(i, j)] + reduced[(j, i)]);
            reduced[(i, j)] = mean;
            reduced[(j, i)] = mean;
        }
    }
    let mut y = MatrixViewMut::new(kept, kept, &mut scratch.y.get_data_mut()[..kept * kept]);
    assert!(reduced.eigenvectors_prealloc(&mut values[..kept], &mut y, work), "the active block: LAPACK failed");
    let mut c_kept = MatrixViewMut::new(n, kept, &mut c.get_data_mut()[..n * kept]);
    x.matmul_prealloc(&y, &mut c_kept);
    lambda[..kept].copy_from_slice(&values[..kept]);
    kept
}
