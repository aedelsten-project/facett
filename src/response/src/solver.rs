// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The paired subspace solvers of linear response (J. Olsen, H. J. Aa. Jensen, P. Jørgensen, J. Comput. Phys. 74, 265
// (1988)), in the Hermitian/anti-Hermitian form (T. Saue, H. J. Aa. Jensen, J. Chem. Phys. 118, 522 (2003);
// B. Helmich-Paris, J. Chem. Phys. 150, 174121 (2019)):
//
//   excitations       E+ X+ = omega S X-,  E- X- = omega S^T X+         (`Excitations`)
//   linear equations  E+ U+ - omega S U- = V+,  E- U- - omega S^T U+ = V-  (`LinearEquations`)
//
// with the products of `PairedProducts`. Two orthonormal bases, B+ and B- (not necessarily of one size), hold the
// Hermitian and the anti-Hermitian trial vectors with their products Sigma+ = E+ B+, Sigma- = E- B-; the reduced
// matrices are E+r = B+^T Sigma+, E-r = B-^T Sigma- (symmetrized) and Sr = B+^T S B-.
//
// The reduced eigenproblem without a nonsymmetric 2k x 2k problem: with y+ = E+r^1/2 x+, y- = E-r^1/2 x-, it is
// y+ = omega C y-, y- = omega C^T y+ for C = E+r^-1/2 Sr E-r^-1/2, so 1/omega are the singular values of C and y+, y-
// its left and right singular vectors (one SVD; the lowest omega is the largest singular value). x+ and x- are
// normalized to x+^T Sr x- = 1. E+r and E-r must be positive definite (the reference stable for real and for imaginary
// rotations): a Ritz value at or below zero is an error naming which.
//
// New directions are the residuals R+ = Sigma+ x+ - omega S X-, R- = Sigma- x- - omega S^T X+ (less V for the linear
// equations) preconditioned with the diagonals e (of E+ and E-) and s (of S): the inverse of [e, -omega s; -omega s,
// e], t+ = -(e R+ + omega s R-) / (e^2 - omega^2 s^2), t- = -(e R- + omega s R+) / (e^2 - omega^2 s^2) (Helmich-Paris,
// eq. 16). Each joins its basis after Gram-Schmidt against it (twice). When a basis would pass its capacity, both are
// collapsed onto the current solutions, their products transformed with them (no new products).
//
// Under MPI the vectors may be distributed (the CI part of a CASSCF's): every dot product goes through
// `PairedProducts::sum_over_ranks`, the reduced solutions are taken from rank 0 (`agree`), and the start is chosen
// from every rank's diagonal (`gather_from_ranks`), so every rank adds the same directions. The capacity is clamped by
// the problem's total dimension (`Shape`), never by one rank's part.
//
// Memory: `bytes` of each solver, allocated in `new`: four `len x capacity` matrices (the bases and their products),
// the solutions and residuals (`len` each per root or system), and the reduced problem's `capacity^2` buffers. The
// iterations allocate nothing.

use aedelsten::arrays::matrix::{eigenvectors_work_len, svd_work_len, ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;

/// What the solvers need of a response problem: the products, the metric, the diagonals.
pub trait PairedProducts {
    /// The number of parameters of a + or a - vector (this rank's part, if they are distributed).
    fn len(&self) -> usize;
    /// `sigma_plus = E+ plus`, `sigma_minus = E- minus` (outputs overwritten). Collective under MPI.
    fn products(&mut self, plus: &[f64], minus: &[f64], sigma_plus: &mut [f64], sigma_minus: &mut [f64]);
    /// The products of a block of trials: `counts[0]` + vectors back to back in `plus`, `counts[1]` - vectors in
    /// `minus` (`len()` each), their products likewise into `sigma_plus` and `sigma_minus`; trial i of each sign is
    /// paired with trial i of the other, a missing partner being zero. The default makes them a pair at a time with
    /// `products`, `zero` (a zero vector) standing in for a missing partner and `spill` (one vector) taking its
    /// product. Collective under MPI.
    #[allow(clippy::too_many_arguments)]
    fn products_block(&mut self, counts: [usize; 2], plus: &[f64], minus: &[f64], sigma_plus: &mut [f64], sigma_minus: &mut [f64], zero: &[f64], spill: &mut [f64]) {
        let len = zero.len();
        for k in 0..counts[0].max(counts[1]) {
            let range = k * len..(k + 1) * len;
            let plus_in = if k < counts[0] { &plus[range.clone()] } else { zero };
            let minus_in = if k < counts[1] { &minus[range.clone()] } else { zero };
            match (k < counts[0], k < counts[1]) {
                (true, true) => {
                    let (plus_out, minus_out) = (&mut sigma_plus[range.clone()], &mut sigma_minus[range]);
                    self.products(plus_in, minus_in, plus_out, minus_out);
                }
                (true, false) => self.products(plus_in, minus_in, &mut sigma_plus[range], spill),
                (false, _) => self.products(plus_in, minus_in, spill, &mut sigma_minus[range]),
            }
        }
    }
    /// `out = S minus` (a - vector to a + vector).
    fn metric(&self, minus: &[f64], out: &mut [f64]);
    /// `out = S^T plus`.
    fn metric_transposed(&self, plus: &[f64], out: &mut [f64]);
    /// The diagonal e of E+ and E- (one approximation for both) for the preconditioner and the start.
    fn diagonal(&self) -> &[f64];
    /// The diagonal s of S.
    fn metric_diagonal(&self) -> &[f64];
    /// Sums `values` over the ranks the vectors are spread over (nothing when they are replicated).
    fn sum_over_ranks(&self, _values: &mut [f64]) {}
    /// Makes `values` rank 0's on every rank (nothing without MPI).
    fn agree(&self, _values: &mut [f64]) {}
    /// This rank's position among the ranks the vectors are spread over (0 when they are replicated), and how many
    /// there are (1 when they are replicated).
    fn rank(&self) -> usize {
        0
    }
    fn ranks(&self) -> usize {
        1
    }
    /// Every rank's `local` (same length on all), concatenated in rank order, into `out` (room for `ranks()
    /// local.len()`). Collective under MPI.
    fn gather_from_ranks(&self, local: &[f64], out: &mut [f64]) {
        out.copy_from_slice(local);
    }
    /// The J/K walks over the ERIs the products have made so far (none for products that need no ERIs).
    fn walks(&self) -> Walks {
        Walks::default()
    }
    /// Removes from a new direction what is not a parameter (a CASSCF reference's own configuration), before it joins
    /// a basis (nothing by default). Collective under MPI.
    fn project(&self, _v: &mut [f64]) {}
}

/// J/K walks over the ERIs: how many, and the densities they served in all (a range-separated walk counts once).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Walks {
    /// The walks.
    pub walks: usize,
    /// The densities they served.
    pub densities: usize,
}

impl Walks {
    /// The walks made since `earlier`.
    pub fn since(self, earlier: Walks) -> Walks {
        Walks { walks: self.walks - earlier.walks, densities: self.densities - earlier.densities }
    }
}

/// How a problem's vectors lie over the ranks: `len` parameters on this rank, `total` the problem's dimension over all
/// ranks (a direction `PairedProducts::project` removes not counted), spread over `ranks` (as `PairedProducts::ranks`:
/// 1 when the vectors are replicated).
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// The parameters on this rank.
    pub len: usize,
    /// The problem's dimension over all ranks.
    pub total: usize,
    /// The ranks the vectors are spread over.
    pub ranks: usize,
}

impl Shape {
    /// Vectors of `len` parameters held whole on every rank.
    pub fn replicated(len: usize) -> Shape {
        Shape { len, total: len, ranks: 1 }
    }
}

/// How a solver iterates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The norm of the residual (R+, R-) below which a root or a system is converged.
    pub convergence: f64,
    /// The iterations allowed.
    pub max_iterations: usize,
    /// The most vectors each basis holds before a collapse.
    pub capacity: usize,
}

/// What a solve did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    /// Whether every root or system converged.
    pub converged: bool,
    /// The iterations taken.
    pub iterations: usize,
    /// Pairs of products (one of each sign) made.
    pub products: usize,
    /// The vectors per basis the solve started from.
    pub start: usize,
    /// How often the bases were collapsed onto the current solutions.
    pub collapses: usize,
}

/// One iteration's state, for the caller's report: per root (or system) its value (omega; for the linear equations
/// the frequency) and residual norm, and how many are not converged yet.
pub struct Iteration<'s> {
    /// The iteration, from 1.
    pub iteration: usize,
    /// The pairs of products so far.
    pub products: usize,
    /// The roots or systems not converged.
    pub open: usize,
    /// Per root or system, its value.
    pub values: &'s [f64],
    /// Per root or system, its residual norm.
    pub residuals: &'s [f64],
}

/// A preconditioner denominator `e^2 - omega^2 s^2` is held at least this far from zero.
const SMALLEST_DENOMINATOR: f64 = 1e-8;

/// A direction with less than this of its length left after orthogonalization adds nothing to a basis.
const SMALLEST_DIRECTION: f64 = 1e-8;

/// A start direction needs at least this metric diagonal to count as an excitation (a CASSCF's rotation into an empty
/// active orbital has next to none).
const START_METRIC: f64 = 1e-6;

/// Diagonal elements within this of the last start vector's join the start, so a degenerate set enters whole.
const DEGENERATE_START: f64 = 1e-8;

/// Roots the solver may add to those asked for, to keep a degenerate level whole (`Excitations::complete_levels`):
/// enough for the largest level of a point group (five, Ih's H).
const EXTRA_ROOTS: usize = 4;

/// The two bases, their products and the reduced matrices.
struct Subspace {
    capacity: usize,
    plus: Matrix<f64>,
    minus: Matrix<f64>,
    sigma_plus: Matrix<f64>,
    sigma_minus: Matrix<f64>,
    n_plus: usize,
    n_minus: usize,
    /// Columns from these on have no products yet.
    done_plus: usize,
    done_minus: usize,
    /// E+r, E-r and Sr, column-major with leading dimension their rows.
    e_plus: Vec<f64>,
    e_minus: Vec<f64>,
    s: Vec<f64>,
    zero: Vec<f64>,
    spill: Vec<f64>,
    metric_scratch: Vec<f64>,
    coefficients: Vec<f64>,
    products: usize,
}

impl Subspace {
    fn bytes(len: usize, capacity: usize) -> usize {
        8 * (4 * len * capacity + 4 * len + 3 * capacity * capacity + capacity)
    }

    fn new(len: usize, capacity: usize) -> Subspace {
        Subspace {
            capacity,
            plus: Matrix::new(len, capacity),
            minus: Matrix::new(len, capacity),
            sigma_plus: Matrix::new(len, capacity),
            sigma_minus: Matrix::new(len, capacity),
            n_plus: 0,
            n_minus: 0,
            done_plus: 0,
            done_minus: 0,
            e_plus: vec![0.0; capacity * capacity],
            e_minus: vec![0.0; capacity * capacity],
            s: vec![0.0; capacity * capacity],
            zero: vec![0.0; len],
            spill: vec![0.0; len],
            metric_scratch: vec![0.0; len],
            coefficients: vec![0.0; capacity],
            products: 0,
        }
    }

    fn clear(&mut self) {
        (self.n_plus, self.n_minus, self.done_plus, self.done_minus, self.products) = (0, 0, 0, 0, 0);
    }

    /// Whether `extra` more directions fit each basis.
    fn fits(&self, extra: usize) -> bool {
        self.n_plus.max(self.n_minus) + extra <= self.capacity
    }

    /// Orthonormalizes `t` against the + (or -) basis and appends it; false when nothing is left of it.
    fn add<P: PairedProducts>(&mut self, plus_side: bool, t: &mut [f64], products: &P) -> bool {
        let (basis, n) = if plus_side { (&mut self.plus, &mut self.n_plus) } else { (&mut self.minus, &mut self.n_minus) };
        if *n == self.capacity {
            return false;
        }
        products.project(t);
        let mut length = [vector_math::dot(t, t)];
        products.sum_over_ranks(&mut length);
        if !(length[0] > 0.0) {
            return false;
        }
        vector_math::scale_in_place(t, 1.0 / length[0].sqrt());
        if *n > 0 {
            let coefficients = &mut self.coefficients[..*n];
            for _ in 0..2 {
                let old = basis.view_columns(0..*n);
                old.view_transposed().matvec_prealloc(&*t, coefficients);
                products.sum_over_ranks(coefficients);
                old.matvec_scaled_prealloc(&*coefficients, t, -1.0, 1.0);
            }
        }
        let mut left = [vector_math::dot(t, t)];
        products.sum_over_ranks(&mut left);
        if left[0].sqrt() < SMALLEST_DIRECTION {
            return false;
        }
        let scale = 1.0 / left[0].sqrt();
        for (target, &x) in basis.get_col_mut(*n).iter_mut().zip(t.iter()) {
            *target = x * scale;
        }
        *n += 1;
        true
    }

    /// The products of the columns added since the last call, as one block (in pairs, a missing partner zero).
    fn compute_products<P: PairedProducts>(&mut self, products: &mut P) {
        let counts = [self.n_plus - self.done_plus, self.n_minus - self.done_minus];
        if counts == [0, 0] {
            return;
        }
        products.products_block(
            counts,
            self.plus.view_columns(self.done_plus..self.n_plus).get_data(),
            self.minus.view_columns(self.done_minus..self.n_minus).get_data(),
            self.sigma_plus.view_columns_mut(self.done_plus..self.n_plus).get_data_mut(),
            self.sigma_minus.view_columns_mut(self.done_minus..self.n_minus).get_data_mut(),
            &self.zero,
            &mut self.spill,
        );
        self.products += counts[0].max(counts[1]);
        (self.done_plus, self.done_minus) = (self.n_plus, self.n_minus);
    }

    /// E+r, E-r (symmetrized) and Sr from the bases.
    fn reduce<P: PairedProducts>(&mut self, products: &P) {
        let (kp, km) = (self.n_plus, self.n_minus);
        for (basis, sigma, out, k) in [(&self.plus, &self.sigma_plus, &mut self.e_plus, kp), (&self.minus, &self.sigma_minus, &mut self.e_minus, km)] {
            let block = &mut out[..k * k];
            basis.view_columns(0..k).view_transposed().matmul_prealloc(&sigma.view_columns(0..k), &mut MatrixViewMut::new(k, k, block));
            products.sum_over_ranks(block);
            for j in 0..k {
                for i in 0..j {
                    let mean = 0.5 * (block[i + k * j] + block[j + k * i]);
                    block[i + k * j] = mean;
                    block[j + k * i] = mean;
                }
            }
        }
        for j in 0..km {
            products.metric(self.minus.get_col(j), &mut self.metric_scratch);
            self.plus.view_columns(0..kp).view_transposed().matvec_prealloc(&self.metric_scratch[..], &mut self.s[j * kp..(j + 1) * kp]);
        }
        products.sum_over_ranks(&mut self.s[..kp * km]);
    }

    /// `out = B x` over the + (or -) basis, and with `sigma` the products' combination too.
    fn combine(&self, plus_side: bool, x: &[f64], out: &mut [f64], sigma: Option<&mut [f64]>) {
        let (basis, products, n) = if plus_side { (&self.plus, &self.sigma_plus, self.n_plus) } else { (&self.minus, &self.sigma_minus, self.n_minus) };
        basis.view_columns(0..n).matvec_prealloc(&x[..n], out);
        if let Some(sigma) = sigma {
            products.view_columns(0..n).matvec_prealloc(&x[..n], sigma);
        }
    }

    /// Both bases collapsed onto the combinations whose coefficients are the columns of `x_plus` (`n_plus` rows,
    /// `count` columns, leading dimension `capacity`) and `x_minus`, orthonormalized, their products transformed alike;
    /// `scratch` holds `len x count`.
    fn collapse(&mut self, x_plus: &mut [f64], x_minus: &mut [f64], count: usize, scratch: &mut Matrix<f64>) {
        let capacity = self.capacity;
        for (plus_side, x) in [(true, x_plus), (false, x_minus)] {
            let (basis, sigma, n, done) = if plus_side {
                (&mut self.plus, &mut self.sigma_plus, &mut self.n_plus, &mut self.done_plus)
            } else {
                (&mut self.minus, &mut self.sigma_minus, &mut self.n_minus, &mut self.done_minus)
            };
            // The coefficient vectors orthonormalized: the basis is orthonormal, so the combinations are too.
            let mut kept = 0;
            for c in 0..count {
                let (before, rest) = x.split_at_mut(c * capacity);
                let column = &mut rest[..*n];
                for _ in 0..2 {
                    for k in 0..kept {
                        let previous = &before[k * capacity..k * capacity + *n];
                        let overlap = vector_math::dot(previous, column);
                        vector_math::add_scaled_in_place(column, previous, -overlap);
                    }
                }
                let length = vector_math::dot(column, column).sqrt();
                if length < SMALLEST_DIRECTION {
                    continue;
                }
                vector_math::scale_in_place(column, 1.0 / length);
                if kept != c {
                    x.copy_within(c * capacity..c * capacity + *n, kept * capacity);
                }
                kept += 1;
            }
            // The coefficients' first n rows: a strided block, as a product operand (its columns are capacity apart).
            let columns = MatrixView::new(capacity, kept, &x[..capacity * kept]);
            let q = columns.view_rows(0..*n);
            for m in [&mut *basis, &mut *sigma] {
                let mut out = scratch.view_columns_mut(0..kept);
                m.view_columns(0..*n).matmul_prealloc(&q, &mut out);
                m.get_data_mut()[..scratch.rows() * kept].copy_from_slice(&scratch.get_data()[..scratch.rows() * kept]);
            }
            (*n, *done) = (kept, kept);
        }
    }
}

/// The inverse square root of the symmetric positive definite `k x k` matrix `a` into `out` (both leading dimension
/// k), from its eigenvectors; its lowest eigenvalue as the error when that is not positive.
fn inverse_sqrt(a: &[f64], k: usize, out: &mut [f64], vectors: &mut [f64], scaled: &mut [f64], values: &mut [f64], work: &mut [f64]) -> Result<(), f64> {
    let ok = MatrixView::new(k, k, a).eigenvectors_prealloc(&mut values[..k], &mut MatrixViewMut::new(k, k, &mut vectors[..k * k]), work);
    assert!(ok, "the response's reduced matrix could not be diagonalized");
    if !(values[0] > 0.0) {
        return Err(values[0]);
    }
    for ((column, source), &value) in scaled[..k * k].chunks_mut(k).zip(vectors[..k * k].chunks(k)).zip(&values[..k]) {
        let factor = 1.0 / value.sqrt();
        for (target, &v) in column.iter_mut().zip(source) {
            *target = v * factor;
        }
    }
    MatrixView::new(k, k, &scaled[..k * k]).matmul_prealloc(&MatrixView::new(k, k, &vectors[..k * k]).view_transposed(), &mut MatrixViewMut::new(k, k, &mut out[..k * k]));
    Ok(())
}

/// The message for a reduced E+ or E- that is not positive definite.
fn not_positive_definite(plus: bool, lowest: f64) -> String {
    if plus {
        format!("linear response: E+ (real rotations) has a Ritz value of {lowest:.3e} Eh: the reference is not a minimum (an SCF: check it with --stability; a CASSCF: a lower solution exists along this direction)")
    } else {
        format!("linear response: E- (imaginary rotations) has a Ritz value of {lowest:.3e} Eh: the reference is unstable toward a complex wave function")
    }
}

/// `t = -(e R+ + omega s R-) / d`, `t' = -(e R- + omega s R+) / d`, `d = e^2 - omega^2 s^2` held away from zero.
fn precondition(e: &[f64], s: &[f64], omega: f64, r_plus: &[f64], r_minus: &[f64], t_plus: &mut [f64], t_minus: &mut [f64]) {
    for (((t_p, t_m), (r_p, r_m)), (&e, &s)) in t_plus.iter_mut().zip(t_minus.iter_mut()).zip(r_plus.iter().zip(r_minus)).zip(e.iter().zip(s)) {
        let d = e * e - omega * omega * s * s;
        let d = if d.abs() < SMALLEST_DENOMINATOR { SMALLEST_DENOMINATOR.copysign(d) } else { d };
        *t_p = -(e * r_p + omega * s * r_m) / d;
        *t_m = -(e * r_m + omega * s * r_p) / d;
    }
}

/// The scratch of the reduced problems: eigenvectors and inverse square roots of E+r and E-r, C and its SVD, and the
/// linear equations' 2k x 2k matrix and its inverse.
struct Reduced {
    capacity: usize,
    vectors: Vec<f64>,
    scaled: Vec<f64>,
    values: Vec<f64>,
    work: Vec<f64>,
    root_plus: Vec<f64>,
    root_minus: Vec<f64>,
    c: Vec<f64>,
    temporary: Vec<f64>,
    /// C's singular values and vectors (U kp x k, V^T k x km) and the SVD's work.
    singular: Vec<f64>,
    left: Vec<f64>,
    right_t: Vec<f64>,
    svd_work: Vec<f64>,
    system: Vec<f64>,
    inverse: Vec<f64>,
    inverse_work: Vec<f64>,
    pivot: Vec<i32>,
    right: Vec<f64>,
    solution: Vec<f64>,
}

impl Reduced {
    fn bytes(capacity: usize, linear: bool) -> usize {
        let c2 = capacity * capacity;
        let base = 8 * (8 * c2 + 2 * capacity + eigenvectors_work_len(capacity.max(1)) + svd_work_len(capacity, capacity));
        base + if linear { 8 * 3 * 4 * c2 + 2 * 8 * 2 * capacity + 4 * 2 * capacity } else { 0 }
    }

    fn new(capacity: usize, linear: bool) -> Reduced {
        let c2 = capacity * capacity;
        let two = if linear { 2 * capacity } else { 0 };
        Reduced {
            capacity,
            vectors: vec![0.0; c2],
            scaled: vec![0.0; c2],
            values: vec![0.0; capacity],
            work: vec![0.0; eigenvectors_work_len(capacity.max(1))],
            root_plus: vec![0.0; c2],
            root_minus: vec![0.0; c2],
            c: vec![0.0; c2],
            temporary: vec![0.0; c2],
            singular: vec![0.0; capacity],
            left: vec![0.0; c2],
            right_t: vec![0.0; c2],
            svd_work: vec![0.0; svd_work_len(capacity, capacity)],
            system: vec![0.0; two * two],
            inverse: vec![0.0; two * two],
            inverse_work: vec![0.0; two * two],
            pivot: vec![0; two],
            right: vec![0.0; two],
            solution: vec![0.0; two],
        }
    }

    /// The `roots` lowest omega of the subspace into `omega`, their coefficients into the columns of `x_plus`,
    /// `x_minus` (leading dimension `capacity`).
    fn excitations(&mut self, space: &Subspace, roots: usize, omega: &mut [f64], x_plus: &mut [f64], x_minus: &mut [f64]) -> Result<(), String> {
        let (kp, km, capacity) = (space.n_plus, space.n_minus, self.capacity);
        inverse_sqrt(&space.e_plus[..kp * kp], kp, &mut self.root_plus, &mut self.vectors, &mut self.scaled, &mut self.values, &mut self.work)
            .map_err(|lowest| not_positive_definite(true, lowest))?;
        inverse_sqrt(&space.e_minus[..km * km], km, &mut self.root_minus, &mut self.vectors, &mut self.scaled, &mut self.values, &mut self.work)
            .map_err(|lowest| not_positive_definite(false, lowest))?;
        // C = E+r^-1/2 Sr E-r^-1/2 (kp x km) and its SVD.
        let root_plus = MatrixView::new(kp, kp, &self.root_plus[..kp * kp]);
        let root_minus = MatrixView::new(km, km, &self.root_minus[..km * km]);
        MatrixView::new(kp, km, &space.s[..kp * km]).matmul_prealloc(&root_minus, &mut MatrixViewMut::new(kp, km, &mut self.temporary[..kp * km]));
        root_plus.matmul_prealloc(&MatrixView::new(kp, km, &self.temporary[..kp * km]), &mut MatrixViewMut::new(kp, km, &mut self.c[..kp * km]));
        let k = kp.min(km);
        let ok = MatrixView::new(kp, km, &self.c[..kp * km]).singular_value_decomposition_prealloc(
            &mut self.singular[..k],
            &mut MatrixViewMut::new(kp, k, &mut self.left[..kp * k]),
            &mut MatrixViewMut::new(k, km, &mut self.right_t[..k * km]),
            &mut self.svd_work,
        );
        assert!(ok, "the response's reduced C could not be decomposed");
        let found = self.singular[..k].iter().filter(|&&s| s > 0.0).count();
        if found < roots {
            return Err(format!("linear response: the subspace holds {found} excitations, {roots} asked for"));
        }
        let right_t = MatrixView::new(k, km, &self.right_t[..k * km]);
        for r in 0..roots {
            let s = self.singular[r];
            omega[r] = 1.0 / s;
            // x+ = E+r^-1/2 u_r, x- = E-r^-1/2 v_r (v_r the row r of V^T, as a transposed operand), both times s^-1/2.
            let norm = 1.0 / s.sqrt();
            root_plus.matvec_scaled_prealloc(&self.left[r * kp..(r + 1) * kp], &mut x_plus[r * capacity..r * capacity + kp], norm, 0.0);
            root_minus.matmul_scaled_prealloc(&right_t.view_rows(r..r + 1).view_transposed(), &mut MatrixViewMut::new(km, 1, &mut x_minus[r * capacity..r * capacity + km]), norm, 0.0);
        }
        Ok(())
    }

    /// The reduced linear equations at `omega` for the right-hand side `(g_plus, g_minus)` (lengths n_plus, n_minus),
    /// the solution's coefficients into `x_plus`, `x_minus`.
    fn linear(&mut self, space: &Subspace, omega: f64, g_plus: &[f64], g_minus: &[f64], x_plus: &mut [f64], x_minus: &mut [f64]) -> Result<(), String> {
        let (kp, km) = (space.n_plus, space.n_minus);
        let k = kp + km;
        let system = &mut self.system[..k * k];
        for j in 0..k {
            for i in 0..k {
                system[i + k * j] = match (i < kp, j < kp) {
                    (true, true) => space.e_plus[i + kp * j],
                    (false, false) => space.e_minus[(i - kp) + km * (j - kp)],
                    (true, false) => -omega * space.s[i + kp * (j - kp)],
                    (false, true) => -omega * space.s[j + kp * (i - kp)],
                };
            }
        }
        let ok = MatrixView::new(k, k, &self.system[..k * k]).invert_prealloc(&mut MatrixViewMut::new(k, k, &mut self.inverse[..k * k]), &mut self.inverse_work[..k * k], &mut self.pivot[..k]);
        if !ok {
            return Err(format!("linear response: the reduced equations at omega = {omega} Eh are singular (a frequency at an excitation energy?)"));
        }
        self.right[..kp].copy_from_slice(g_plus);
        self.right[kp..k].copy_from_slice(g_minus);
        MatrixView::new(k, k, &self.inverse[..k * k]).matvec_prealloc(&self.right[..k], &mut self.solution[..k]);
        x_plus[..kp].copy_from_slice(&self.solution[..kp]);
        x_minus[..km].copy_from_slice(&self.solution[kp..k]);
        Ok(())
    }
}

/// The lowest excitation energies and their vectors (the module's comment).
pub struct Excitations {
    /// The roots asked for, those solved (more when a level is completed) and the most the buffers hold.
    asked: usize,
    roots: usize,
    limit: usize,
    /// The degeneracy window of `complete_levels` (0: off).
    window: f64,
    settings: Settings,
    space: Subspace,
    reduced: Reduced,
    omega: Vec<f64>,
    /// Coefficients over B+ and B-, one column of `capacity` per root.
    x_plus: Vec<f64>,
    x_minus: Vec<f64>,
    /// X+, X- (len x roots), the residuals, and the collapse's scratch.
    vectors_plus: Matrix<f64>,
    vectors_minus: Matrix<f64>,
    residual_plus: Matrix<f64>,
    residual_minus: Matrix<f64>,
    scratch: Matrix<f64>,
    residual_norms: Vec<f64>,
    t_plus: Vec<f64>,
    t_minus: Vec<f64>,
    order: Vec<usize>,
    agreed: Vec<f64>,
    /// The start's selection over the ranks: this rank's `capacity` lowest (e / s, local index) pairs, every rank's,
    /// and the candidates (e / s, rank, local index).
    ranks: usize,
    offer: Vec<f64>,
    gathered: Vec<f64>,
    candidates: Vec<(f64, usize, usize)>,
}

impl Excitations {
    /// The bytes `new` allocates.
    pub fn bytes(shape: Shape, roots: usize, capacity: usize) -> usize {
        let (len, roots) = (shape.len, (roots + EXTRA_ROOTS + 1).min(shape.total));
        let start = 8 * 2 * capacity * (1 + shape.ranks) + 24 * capacity * shape.ranks;
        Subspace::bytes(len, capacity) + Reduced::bytes(capacity, false) + 8 * (5 * len * roots + 2 * len + 2 * capacity * roots + 2 * roots + len + roots * (1 + 2 * capacity)) + start
    }

    /// For `roots` excitations of a problem of `shape`; the capacity at least twice the roots plus one.
    pub fn new(shape: Shape, roots: usize, settings: Settings) -> Result<Excitations, String> {
        let (len, total) = (shape.len, shape.total);
        if roots == 0 || roots > total {
            return Err(format!("linear response: {roots} excitations asked for, of {total} parameters"));
        }
        let capacity = settings.capacity.min(total);
        if capacity < (2 * roots + 1).min(total) {
            return Err(format!("linear response: a subspace of {} vectors is too small for {roots} excitations (at least {})", settings.capacity, 2 * roots + 1));
        }
        // Room for the extra roots and the guard of `complete_levels`.
        let (asked, roots) = (roots, (roots + EXTRA_ROOTS + 1).min(total));
        Ok(Excitations {
            asked,
            limit: roots,
            window: 0.0,
            ranks: shape.ranks,
            offer: vec![0.0; 2 * capacity],
            gathered: vec![0.0; 2 * capacity * shape.ranks],
            candidates: vec![(0.0, 0, 0); capacity * shape.ranks],
            roots: asked,
            settings: Settings { capacity, ..settings },
            space: Subspace::new(len, capacity),
            reduced: Reduced::new(capacity, false),
            omega: vec![0.0; roots],
            x_plus: vec![0.0; capacity * roots],
            x_minus: vec![0.0; capacity * roots],
            vectors_plus: Matrix::new(len, roots),
            vectors_minus: Matrix::new(len, roots),
            residual_plus: Matrix::new(len, roots),
            residual_minus: Matrix::new(len, roots),
            scratch: Matrix::new(len, roots),
            residual_norms: vec![0.0; roots],
            t_plus: vec![0.0; len],
            t_minus: vec![0.0; len],
            order: (0..len).collect(),
            agreed: vec![0.0; roots * (1 + 2 * capacity)],
        })
    }

    /// Keeps degenerate levels whole: roots within `window` (Eh) of each other are one level, and the roots asked for
    /// are increased (by at most `EXTRA_ROOTS`) where they would cut one. One root beyond them, a guard, is converged
    /// with them; when it lies within `window` of the last root it joins the roots and a new guard follows, otherwise
    /// it is dropped. A converged guard decides, not a Ritz value (only an upper bound on its root, which proves
    /// nothing when it lies above the window), nor ties of the diagonal (which chain across sets that end in different
    /// levels). With the extra roots used up, the last level may still be cut. 0 (the default) is off.
    pub fn complete_levels(&mut self, window: f64) {
        self.window = window;
    }

    /// The roots solved for: those asked for, or more when `complete_levels` kept a level whole.
    pub fn roots(&self) -> usize {
        self.roots
    }

    /// The excitation energy of root `r` (ascending).
    pub fn omega(&self, r: usize) -> f64 {
        self.omega[r]
    }

    /// X+ and X- of root `r`, normalized to `X+ . S X- = 1`.
    pub fn vectors(&self, r: usize) -> (&[f64], &[f64]) {
        (self.vectors_plus.get_col(r), self.vectors_minus.get_col(r))
    }

    /// The norm of root `r`'s residual (R+, R-).
    pub fn residual(&self, r: usize) -> f64 {
        self.residual_norms[r]
    }

    /// Solves from unit vectors on the smallest e / s of the diagonals over all ranks (twice the roots, whole
    /// degenerate sets), with `report` after every iteration.
    pub fn solve<P: PairedProducts>(&mut self, products: &mut P, mut report: impl FnMut(&Iteration<'_>)) -> Result<Outcome, String> {
        let len = products.len();
        assert_eq!(len, self.t_plus.len(), "linear response: the solver was made for {} parameters", self.t_plus.len());
        assert_eq!(products.ranks(), self.ranks, "linear response: the solver was made for vectors over {} ranks", self.ranks);
        let (mut roots, capacity) = (self.asked, self.settings.capacity);
        self.roots = roots;
        // The roots iterated: those asked for and, with `complete_levels`, the guard.
        let guarded = |roots: usize| if self.window > 0.0 { (roots + 1).min(self.limit) } else { roots };
        let mut n = guarded(roots);
        self.space.clear();
        // Start: unit vectors on the smallest uncoupled excitation energies e / s (directions without metric weight
        // are no excitations and come last), whole degenerate sets, at most half the capacity. Each rank offers its
        // `capacity` lowest; every rank orders all offers by (e / s, rank, local index), so all pick the same set.
        let (diagonal, metric) = (products.diagonal(), products.metric_diagonal());
        let energy = |k: usize| if metric[k] > START_METRIC { diagonal[k] / metric[k] } else { f64::INFINITY };
        self.order.sort_unstable_by(|&a, &b| energy(a).total_cmp(&energy(b)).then(a.cmp(&b)));
        for (k, pair) in self.offer.chunks_exact_mut(2).enumerate() {
            pair.copy_from_slice(&match self.order.get(k) {
                Some(&index) => [energy(index), index as f64],
                None => [f64::INFINITY, -1.0],
            });
        }
        products.gather_from_ranks(&self.offer, &mut self.gathered);
        let mut n_candidates = 0;
        for (rank, chunk) in self.gathered.chunks_exact(2 * capacity).enumerate() {
            for pair in chunk.chunks_exact(2).filter(|pair| pair[1] >= 0.0) {
                self.candidates[n_candidates] = (pair[0], rank, pair[1] as usize);
                n_candidates += 1;
            }
        }
        let candidates = &mut self.candidates[..n_candidates];
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let (wanted, me) = ((2 * n).min(capacity / 2).max(n), products.rank());
        let mut count = 0;
        for &(value, rank, index) in candidates.iter() {
            if count >= wanted && (count >= capacity || value - candidates[count - 1].0 > DEGENERATE_START) {
                break;
            }
            for side in [true, false] {
                let t = if side { &mut self.t_plus } else { &mut self.t_minus };
                t.fill(0.0);
                if rank == me {
                    t[index] = 1.0;
                }
                self.space.add(side, t, products);
            }
            count += 1;
        }
        let (start, mut collapses) = (self.space.n_plus.max(self.space.n_minus), 0);
        let mut iteration = 0;
        loop {
            iteration += 1;
            self.space.compute_products(products);
            self.space.reduce(products);
            self.reduced.excitations(&self.space, n, &mut self.omega, &mut self.x_plus, &mut self.x_minus)?;
            // Rank 0's solutions on every rank.
            let (agreed, block) = (&mut self.agreed, 2 * capacity + 1);
            for r in 0..n {
                agreed[r * block] = self.omega[r];
                agreed[r * block + 1..r * block + 1 + capacity].copy_from_slice(&self.x_plus[r * capacity..(r + 1) * capacity]);
                agreed[r * block + 1 + capacity..(r + 1) * block].copy_from_slice(&self.x_minus[r * capacity..(r + 1) * capacity]);
            }
            products.agree(agreed);
            for r in 0..n {
                self.omega[r] = agreed[r * block];
                self.x_plus[r * capacity..(r + 1) * capacity].copy_from_slice(&agreed[r * block + 1..r * block + 1 + capacity]);
                self.x_minus[r * capacity..(r + 1) * capacity].copy_from_slice(&agreed[r * block + 1 + capacity..(r + 1) * block]);
            }
            // X and the residuals: R+ = Sigma+ x+ - omega S X-, R- = Sigma- x- - omega S^T X+.
            for r in 0..n {
                let omega = self.omega[r];
                let (xp, xm) = (&self.x_plus[r * capacity..(r + 1) * capacity], &self.x_minus[r * capacity..(r + 1) * capacity]);
                self.space.combine(true, xp, self.vectors_plus.get_col_mut(r), Some(self.residual_plus.get_col_mut(r)));
                self.space.combine(false, xm, self.vectors_minus.get_col_mut(r), Some(self.residual_minus.get_col_mut(r)));
                products.metric(self.vectors_minus.get_col(r), &mut self.t_plus);
                vector_math::add_scaled_in_place(self.residual_plus.get_col_mut(r), &self.t_plus, -omega);
                products.metric_transposed(self.vectors_plus.get_col(r), &mut self.t_minus);
                vector_math::add_scaled_in_place(self.residual_minus.get_col_mut(r), &self.t_minus, -omega);
                let (rp, rm) = (self.residual_plus.get_col(r), self.residual_minus.get_col(r));
                self.residual_norms[r] = vector_math::dot(rp, rp) + vector_math::dot(rm, rm);
            }
            products.sum_over_ranks(&mut self.residual_norms[..n]);
            for norm in &mut self.residual_norms[..n] {
                *norm = norm.sqrt();
            }
            let products_so_far = self.space.products;
            let open = self.residual_norms[..n].iter().filter(|&&n| n >= self.settings.convergence).count();
            report(&Iteration { iteration, products: products_so_far, open, values: &self.omega[..n], residuals: &self.residual_norms[..n] });
            if open == 0 {
                // The converged guard within the window of the last root (the same omega on every rank): it joins the
                // roots, and a new guard is converged with them.
                if n > roots && self.omega[roots] - self.omega[roots - 1] <= self.window {
                    roots += 1;
                    self.roots = roots;
                    if iteration < self.settings.max_iterations {
                        n = guarded(roots);
                        if n > roots {
                            continue;
                        }
                    }
                }
                return Ok(Outcome { converged: true, iterations: iteration, products: products_so_far, start, collapses });
            }
            if iteration == self.settings.max_iterations {
                return Ok(Outcome { converged: false, iterations: iteration, products: products_so_far, start, collapses });
            }
            if !self.space.fits(open) {
                self.space.collapse(&mut self.x_plus, &mut self.x_minus, n, &mut self.scratch);
                collapses += 1;
            }
            let mut added = 0;
            for r in 0..n {
                if self.residual_norms[r] < self.settings.convergence {
                    continue;
                }
                precondition(products.diagonal(), products.metric_diagonal(), self.omega[r], self.residual_plus.get_col(r), self.residual_minus.get_col(r), &mut self.t_plus, &mut self.t_minus);
                added += usize::from(self.space.add(true, &mut self.t_plus, products));
                added += usize::from(self.space.add(false, &mut self.t_minus, products));
            }
            if added == 0 {
                return Ok(Outcome { converged: false, iterations: iteration, products: products_so_far, start, collapses });
            }
        }
    }
}

/// The linear response equations for several right-hand sides at several frequencies (the module's comment).
pub struct LinearEquations {
    n_rhs: usize,
    n_frequencies: usize,
    settings: Settings,
    space: Subspace,
    reduced: Reduced,
    /// Coefficients over B+ and B-, one column of `capacity` per system (right-hand side j at frequency f: `f n_rhs +
    /// j`).
    x_plus: Vec<f64>,
    x_minus: Vec<f64>,
    g_plus: Vec<f64>,
    g_minus: Vec<f64>,
    solutions_plus: Matrix<f64>,
    solutions_minus: Matrix<f64>,
    residual_plus: Matrix<f64>,
    residual_minus: Matrix<f64>,
    scratch: Matrix<f64>,
    values: Vec<f64>,
    residual_norms: Vec<f64>,
    t_plus: Vec<f64>,
    t_minus: Vec<f64>,
    agreed: Vec<f64>,
}

impl LinearEquations {
    /// The bytes `new` allocates.
    pub fn bytes(shape: Shape, n_rhs: usize, n_frequencies: usize, capacity: usize) -> usize {
        let (len, systems) = (shape.len, n_rhs * n_frequencies);
        Subspace::bytes(len, capacity) + Reduced::bytes(capacity, true) + 8 * (5 * len * systems + 2 * len + 4 * capacity * systems + 2 * capacity + 2 * systems)
    }

    /// For `n_rhs` right-hand sides at `n_frequencies` frequencies of a problem of `shape`; the capacity at least the
    /// number of systems plus one.
    pub fn new(shape: Shape, n_rhs: usize, n_frequencies: usize, settings: Settings) -> Result<LinearEquations, String> {
        let (len, systems) = (shape.len, n_rhs * n_frequencies);
        if systems == 0 {
            return Err("linear response: no right-hand side or no frequency".to_string());
        }
        let capacity = settings.capacity.min(shape.total);
        if capacity < (systems + 1).min(shape.total) {
            return Err(format!("linear response: a subspace of {} vectors is too small for {systems} systems (at least {})", settings.capacity, systems + 1));
        }
        Ok(LinearEquations {
            n_rhs,
            n_frequencies,
            settings: Settings { capacity, ..settings },
            space: Subspace::new(len, capacity),
            reduced: Reduced::new(capacity, true),
            x_plus: vec![0.0; capacity * systems],
            x_minus: vec![0.0; capacity * systems],
            g_plus: vec![0.0; capacity],
            g_minus: vec![0.0; capacity],
            solutions_plus: Matrix::new(len, systems),
            solutions_minus: Matrix::new(len, systems),
            residual_plus: Matrix::new(len, systems),
            residual_minus: Matrix::new(len, systems),
            scratch: Matrix::new(len, systems),
            values: vec![0.0; systems],
            residual_norms: vec![0.0; systems],
            t_plus: vec![0.0; len],
            t_minus: vec![0.0; len],
            agreed: vec![0.0; 2 * capacity * systems],
        })
    }

    /// U+ and U- of right-hand side `j` at frequency `f`.
    pub fn solution(&self, j: usize, f: usize) -> (&[f64], &[f64]) {
        let system = f * self.n_rhs + j;
        (self.solutions_plus.get_col(system), self.solutions_minus.get_col(system))
    }

    /// The norm of the residual of right-hand side `j` at frequency `f`.
    pub fn residual(&self, j: usize, f: usize) -> f64 {
        self.residual_norms[f * self.n_rhs + j]
    }

    /// Solves `E+ U+ - omega S U- = V+`, `E- U- - omega S^T U+ = V-` for every `rhs[j] = (V+, V-)` and every
    /// `frequencies[f]`, from the preconditioned right-hand sides, with `report` after every iteration.
    pub fn solve<P: PairedProducts>(&mut self, products: &mut P, rhs: &[(&[f64], &[f64])], frequencies: &[f64], mut report: impl FnMut(&Iteration<'_>)) -> Result<Outcome, String> {
        assert!(rhs.len() == self.n_rhs && frequencies.len() == self.n_frequencies, "linear response: the solver was made for {} right-hand sides at {} frequencies", self.n_rhs, self.n_frequencies);
        let (n_rhs, capacity) = (self.n_rhs, self.settings.capacity);
        let systems = n_rhs * self.n_frequencies;
        self.space.clear();
        for (f, &omega) in frequencies.iter().enumerate() {
            for (j, (v_plus, v_minus)) in rhs.iter().enumerate() {
                self.values[f * n_rhs + j] = omega;
                // The residual of U = 0 is -V.
                let (r_plus, r_minus) = (self.residual_plus.get_col_mut(0), self.residual_minus.get_col_mut(0));
                for (r, &v) in r_plus.iter_mut().zip(*v_plus) {
                    *r = -v;
                }
                for (r, &v) in r_minus.iter_mut().zip(*v_minus) {
                    *r = -v;
                }
                precondition(products.diagonal(), products.metric_diagonal(), omega, self.residual_plus.get_col(0), self.residual_minus.get_col(0), &mut self.t_plus, &mut self.t_minus);
                self.space.add(true, &mut self.t_plus, products);
                self.space.add(false, &mut self.t_minus, products);
            }
        }
        let (start, mut collapses) = (self.space.n_plus.max(self.space.n_minus), 0);
        let mut iteration = 0;
        loop {
            iteration += 1;
            self.space.compute_products(products);
            self.space.reduce(products);
            let (kp, km) = (self.space.n_plus, self.space.n_minus);
            for system in 0..systems {
                let (v_plus, v_minus) = rhs[system % n_rhs];
                self.space.plus.view_columns(0..kp).view_transposed().matvec_prealloc(v_plus, &mut self.g_plus[..kp]);
                self.space.minus.view_columns(0..km).view_transposed().matvec_prealloc(v_minus, &mut self.g_minus[..km]);
                products.sum_over_ranks(&mut self.g_plus[..kp]);
                products.sum_over_ranks(&mut self.g_minus[..km]);
                let block = system * capacity..(system + 1) * capacity;
                self.reduced.linear(&self.space, self.values[system], &self.g_plus[..kp], &self.g_minus[..km], &mut self.x_plus[block.clone()], &mut self.x_minus[block])?;
            }
            // Rank 0's solutions on every rank.
            for system in 0..systems {
                let at = 2 * capacity * system;
                self.agreed[at..at + capacity].copy_from_slice(&self.x_plus[system * capacity..(system + 1) * capacity]);
                self.agreed[at + capacity..at + 2 * capacity].copy_from_slice(&self.x_minus[system * capacity..(system + 1) * capacity]);
            }
            products.agree(&mut self.agreed);
            for system in 0..systems {
                let at = 2 * capacity * system;
                self.x_plus[system * capacity..(system + 1) * capacity].copy_from_slice(&self.agreed[at..at + capacity]);
                self.x_minus[system * capacity..(system + 1) * capacity].copy_from_slice(&self.agreed[at + capacity..at + 2 * capacity]);
            }
            // U and the residuals: R+ = Sigma+ x+ - omega S U- - V+, R- = Sigma- x- - omega S^T U+ - V-.
            for system in 0..systems {
                let omega = self.values[system];
                let (v_plus, v_minus) = rhs[system % n_rhs];
                let (xp, xm) = (&self.x_plus[system * capacity..(system + 1) * capacity], &self.x_minus[system * capacity..(system + 1) * capacity]);
                self.space.combine(true, xp, self.solutions_plus.get_col_mut(system), Some(self.residual_plus.get_col_mut(system)));
                self.space.combine(false, xm, self.solutions_minus.get_col_mut(system), Some(self.residual_minus.get_col_mut(system)));
                products.metric(self.solutions_minus.get_col(system), &mut self.t_plus);
                let r_plus = self.residual_plus.get_col_mut(system);
                vector_math::add_scaled_in_place(r_plus, &self.t_plus, -omega);
                vector_math::add_scaled_in_place(r_plus, v_plus, -1.0);
                products.metric_transposed(self.solutions_plus.get_col(system), &mut self.t_minus);
                let r_minus = self.residual_minus.get_col_mut(system);
                vector_math::add_scaled_in_place(r_minus, &self.t_minus, -omega);
                vector_math::add_scaled_in_place(r_minus, v_minus, -1.0);
                let (rp, rm) = (self.residual_plus.get_col(system), self.residual_minus.get_col(system));
                self.residual_norms[system] = vector_math::dot(rp, rp) + vector_math::dot(rm, rm);
            }
            products.sum_over_ranks(&mut self.residual_norms);
            for norm in &mut self.residual_norms {
                *norm = norm.sqrt();
            }
            let products_so_far = self.space.products;
            let open = self.residual_norms.iter().filter(|&&n| n >= self.settings.convergence).count();
            report(&Iteration { iteration, products: products_so_far, open, values: &self.values, residuals: &self.residual_norms });
            if open == 0 {
                return Ok(Outcome { converged: true, iterations: iteration, products: products_so_far, start, collapses });
            }
            if iteration == self.settings.max_iterations {
                return Ok(Outcome { converged: false, iterations: iteration, products: products_so_far, start, collapses });
            }
            if !self.space.fits(open) {
                self.space.collapse(&mut self.x_plus, &mut self.x_minus, systems, &mut self.scratch);
                collapses += 1;
            }
            let mut added = 0;
            for system in 0..systems {
                if self.residual_norms[system] < self.settings.convergence {
                    continue;
                }
                precondition(products.diagonal(), products.metric_diagonal(), self.values[system], self.residual_plus.get_col(system), self.residual_minus.get_col(system), &mut self.t_plus, &mut self.t_minus);
                added += usize::from(self.space.add(true, &mut self.t_plus, products));
                added += usize::from(self.space.add(false, &mut self.t_minus, products));
            }
            if added == 0 {
                return Ok(Outcome { converged: false, iterations: iteration, products: products_so_far, start, collapses });
            }
        }
    }
}

#[cfg(test)]
mod tests;
