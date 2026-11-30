// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The paired E2 and S2 products of a single-state CASSCF reference |0>. E2 is the
// second derivative of the energy of `exp(-K) (|0> + C)` with real (h = +1, E+) or imaginary (h = -1, E-)
// parameters: the orbital rotations of the pairs (p, q), p the upper orbital (inactive-active, inactive-secondary,
// active-secondary; frozen orbitals are not rotated) and the configuration part S, orthogonal to |0>, in the CI
// engine's own basis. With `W_pq = kappa_pq`, `W_qp = -h kappa_pq` (an m x m MO matrix) and `H~ = [K, H]` its
// one-index transformation,
//
//   sigma_pq = -(F_qp - h F_pq),   F = F[H~; |0>] + F[H; gamma~, Gamma~],
//   sigma_I  = P ( <I|H~|0> + <I|(H - E0)|S> ),
//
// F[H'; densities]_qp = sum_s D_qs h'_ps + sum Gamma_qstu g'_pstu the generalized Fock matrix (its rows: inactive i,
// `2 (F'^I + F'^A)_pi`; active v, `sum_w gamma_vw F'^I_pw + Q'_pv`; secondary zero), the transition densities
// `gamma~ = <0|E|S> + h <S|E|0>` (and so for Gamma), and P the projector off |0>. The one-index transformation enters
// by its effect on the reference's quantities: `F~^X = W F^X - F^X W + G[W^T D^X - D^X W^T]` for X = I, A (G[D] =
// J[D] - 1/2 K[D^T] of an AO density of any symmetry), and Q~ by transforming each index of `Q_pv = sum Gamma_vwxy
// (pw|xy)` in turn, from the MO integrals with two active indices `(pq|xy)` and `(px|qy)` (made once; the whole
// matrices spread over the ranks by active pair, their active columns on every rank). The metric is the same for both
// signs: `tau_pq = sum_s D_qs kappa_ps - sum_r D_pr kappa_rq`, `tau_I = S_I`.
//
// With polarizable sites the reference is the polarizable CASSCF's: h1 holds its converged dipoles' operator (the
// static part, in F^I and the active Hamiltonian), and the + products gain the induction kernel: the dipoles the
// trial's total density change `C (W^T D - D W^T + gamma~) C^T` induces (D = D^I + D^A, no static field), their
// operator added to F~^I as a one-electron operator of H~ (it reaches the inactive and active rows and the CI part as
// F~^I does), the second derivative of E_ind(D) (E. D. Hedegård, J. M. H. Olsen, S. Knecht, J. Kongsted, H. J. Aa.
// Jensen, J. Chem. Phys. 142, 114113 (2015), eqs. (41)-(42)). A - product's density change is antisymmetric: no
// induction.
//
// The two signs share their J/K builds. A + trial's transformed densities are symmetric (W antisymmetric) and so is its
// gamma~; a - trial's are antisymmetric. J of an antisymmetric density vanishes and `K[D]^T = K[D^T]`, so G[D] keeps
// the symmetry of D, and the G of the two signs' densities summed is the + product's G in its symmetric part and the -
// product's in its antisymmetric part (B. Helmich-Paris, J. Chem. Phys. 150, 174121 (2019), eqs. 43-45, for the SCF
// response); the parts stay apart in the MO basis, `C^T G C`.
//
// The pairs of a block of trials share one walk: the two densities of each pair (the transformed inactive densities;
// the transformed active and transition densities) for up to `batch` pairs go into one direct walk, which computes each
// integral batch once for all of them. The integrals with two active indices are made the same way, `2 batch` pair
// densities a walk.
//
// A vector is the orbital parameters (on rank 0 only, so that the solver's sums over ranks count them once) followed
// by this rank's part of the configuration vector. Per pair of products (one of each sign): two densities of a general
// J/K walk, one CI sigma call of H on both S and one of H~ on |0> per sign, two transition densities per sign, and
// three m x m by m x n_act products per active pair on its rank (Q~) per sign, summed over the ranks (m x n_act).

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut};
use aedelsten::AedelstenContext;
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView};
use aedelsten::arrays::vector_math;
use ci::{ActiveHamiltonian, CiEngine, CiHamiltonian, CiVectors};
use integrals::EriBackend;
use runtime::communicator::Communicator;

use crate::solver::{PairedProducts, Walks};

/// An orbital rotation's weight and its pair (p, q), p the upper orbital.
pub type Rotation = (f64, (usize, usize));

/// A converged single-state CASSCF: its orbitals sorted frozen | inactive | active | secondary (n x m), the space
/// sizes, and its CI vector in `engine`'s basis (this rank's part, normalized).
pub struct CasReference<'r> {
    /// Frozen | inactive | active | secondary, n x m.
    pub orbitals: &'r Matrix<f64>,
    /// The frozen orbitals.
    pub n_frozen: usize,
    /// The inactive orbitals.
    pub n_inactive: usize,
    /// The active orbitals.
    pub n_active: usize,
    /// The CI vector, this rank's part, normalized.
    pub vector: &'r [f64],
}

/// The products of a CASSCF reference (this module's comment).
pub struct CasProducts<'a, E: CiEngine> {
    engine: &'a mut E,
    eris: EriBackend<'a>,
    c: Matrix<f64>,
    /// Frozen plus inactive: the doubly occupied orbitals.
    n_doubly: usize,
    n_active: usize,
    /// The rotation pairs (p upper, q lower), in parameter order.
    pairs: Vec<(usize, usize)>,
    /// The ranks the engine spreads its vectors over; this rank holds the orbital parameters if it is rank 0.
    communicator: Communicator,
    holds_orbitals: bool,
    c0: Vec<f64>,
    e0: f64,
    gamma0: Matrix<f64>,
    big_gamma0: Array4D<f64>,
    /// Gamma permuted for Q~'s exchange terms: `gamma_ka[(v, k, a, o)] = Gamma_vako`, `gamma_ok[(v, k, a, o)] =
    /// Gamma_vaok`.
    gamma_ka: Array4D<f64>,
    gamma_ok: Array4D<f64>,
    /// F^I, F^A (MO, m x m), Q_pv (m x n_act).
    fi: Matrix<f64>,
    fa: Matrix<f64>,
    q0: Matrix<f64>,
    /// The integrals with two active indices, per active pair x >= y: on every rank their active columns `(pu|xy)`
    /// (m x n_act, index `x (x + 1)/2 + y`); on the pair's own rank (the pair's index modulo the ranks) the whole
    /// `(pq|xy)` and `(px|qy)` (m x m each, over (p, q)), for the pairs in `owned`.
    slices: Vec<Matrix<f64>>,
    owned: Vec<(usize, usize)>,
    coulomb: Vec<Matrix<f64>>,
    exchange: Vec<Matrix<f64>>,
    /// The active Hamiltonian (core 0): F^I's active block and (tu|vw).
    h_active: Matrix<f64>,
    eri_active: Array4D<f64>,
    /// The reference's MO densities: 2 on the doubly occupied orbitals; gamma on the active ones.
    d_inactive: Matrix<f64>,
    d_active: Matrix<f64>,
    /// The parameter of the pair (p, q) at `p + m q`.
    pair_of: Vec<Option<usize>>,
    diagonal: Vec<f64>,
    metric_diagonal: Vec<f64>,
    scratch: Scratch,
    /// The pairs of products one walk serves, and per pair what its products keep from the walk's densities.
    batch: usize,
    slots: Vec<Slot>,
    /// With polarizable sites: the context whose induced dipoles respond, and the operator of a + product's total
    /// density change (MO, m x m).
    induction: Option<(&'a AedelstenContext, Matrix<f64>)>,
}

/// `G[D] = J[D] - 1/2 K[D^T]` of an AO density of any symmetry into `out`, `j`, `k` scratch (n x n).
fn two_electron(eris: &mut EriBackend<'_>, d: &Matrix<f64>, out: &mut Matrix<f64>, k: &mut Matrix<f64>, scratch: &mut Matrix<f64>) {
    eris.build_j_and_k_general(d, out, k, scratch, 1.0, 1.0, 1.0);
    // K's transpose, its row `col` read along the column `col` of `out` (a transposed partner).
    for (col, out_col) in out.iter_mut().enumerate() {
        for (row, value) in out_col.iter_mut().enumerate() {
            *value -= 0.5 * k[(col, row)];
        }
    }
}

/// `C^T A C`.
fn to_mo<A: Factor>(c: &Matrix<f64>, a: &A) -> Matrix<f64> {
    c.view_transposed().matmul(&a.matmul(c))
}

/// `C D C^T`.
fn to_ao(c: &Matrix<f64>, d: &Matrix<f64>) -> Matrix<f64> {
    c.matmul(&d.matmul(&c.view_transposed()))
}

impl<'a, E: CiEngine> CasProducts<'a, E> {
    /// The products of `reference`, with `engine` built for its CI space, the one-electron Hamiltonian `h1` (AO; a
    /// polarizable CASSCF's with its converged dipoles' operator) and the ERIs of `eris`; with `induction` (the context
    /// of polarizable sites, its polarization set with a response batch) the + products' induction kernel. Makes the
    /// reference's Fock matrices and the integrals with two active indices (the active pairs x >= y' densities, `2
    /// batch` a walk). A block of trials is made `batch` pairs a walk. Collective over `communicator`, the ranks
    /// `engine` spreads its vectors over.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        reference: &CasReference<'_>,
        engine: &'a mut E,
        h1: &Matrix<f64>,
        mut eris: EriBackend<'a>,
        induction: Option<&'a AedelstenContext>,
        batch: usize,
        communicator: &Communicator,
    ) -> Result<CasProducts<'a, E>, String> {
        let c = reference.orbitals.clone();
        let (n, m) = (c.rows(), c.cols());
        let (n_doubly, n_act) = (reference.n_frozen + reference.n_inactive, reference.n_active);
        if n_doubly + n_act > m || n_act == 0 {
            return Err(format!("a CASSCF reference of {m} orbitals with {n_doubly} doubly occupied and {n_act} active"));
        }
        let batch = batch.max(1);
        let (mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
        let mut g = Matrix::<f64>::new(n, n);
        let mut walk = Walk::new(n, batch);

        // The integrals with two active indices, from the pair densities C_x C_y^T, `2 batch` a walk: every walk on
        // every rank (they are collective), the whole matrices kept by the pair's rank. The pairs in the order of
        // `pair_index`.
        let active_pairs: Vec<(usize, usize)> = (0..n_act).flat_map(|x| (0..=x).map(move |y| (x, y))).collect();
        let (mut slices, mut owned) = (Vec::with_capacity(active_pairs.len()), Vec::new());
        let (mut coulomb, mut exchange) = (Vec::new(), Vec::new());
        for chunk in active_pairs.chunks(2 * batch) {
            for (slab, &(x, y)) in chunk.iter().enumerate() {
                let column = |v: usize| c.view_columns(n_doubly + v..n_doubly + v + 1);
                column(x).matmul_prealloc(&column(y).view_transposed(), &mut walk.d.view_sub_matrix_mut(slab));
            }
            // J[C_x C_y^T]_{mu nu} = (mu nu|xy); K[C_x C_y^T]_{mu ka} = (mu x|ka y).
            walk.build(&mut eris, chunk.len(), &mut scratch);
            for (slab, &(x, y)) in chunk.iter().enumerate() {
                let j_mo = to_mo(&c, &walk.j.view_sub_matrix(slab));
                slices.push(Matrix::new_from_vec(m, n_act, j_mo.get_data()[n_doubly * m..(n_doubly + n_act) * m].to_vec().into_boxed_slice()));
                if pair_index(x, y) % communicator.size() == communicator.rank() {
                    owned.push((x, y));
                    coulomb.push(j_mo);
                    exchange.push(to_mo(&c, &walk.k.view_sub_matrix(slab)));
                }
            }
        }

        // F^I and the active Hamiltonian.
        let mut d_inactive = Matrix::<f64>::new(m, m);
        for (i, column) in d_inactive.iter_mut().take(n_doubly).enumerate() {
            column[i] = 2.0;
        }
        two_electron(&mut eris, &to_ao(&c, &d_inactive), &mut g, &mut k, &mut scratch);
        walk.made.walks += 1;
        walk.made.densities += 1;
        let mut fi = to_mo(&c, h1);
        fi.add_in_place(&to_mo(&c, &g));
        let mut h_active = Matrix::<f64>::new(n_act, n_act);
        copy_block_out(&fi, n_doubly, &mut h_active);
        // (tu|vw): the (t, u) slab of the pair (v, w) is the active rows of its slice (ru|vw).
        let mut eri_active = Array4D::<f64>::new(n_act, n_act, n_act, n_act);
        for w in 0..n_act {
            for v in 0..n_act {
                let mut slab = eri_active.view_sub_matrix_mut((v, w));
                for (target, source) in slab.iter_mut().zip(slices[pair_index(v, w)].iter()) {
                    target.copy_from_slice(&source[n_doubly..n_doubly + n_act]);
                }
            }
        }

        // The reference's densities and energy.
        let hamiltonian = ActiveHamiltonian::new(0.0, &h_active, &eri_active);
        let bound = engine.bind(&hamiltonian)?;
        let local = bound.local_dimension();
        if reference.vector.len() != local {
            return Err(format!("a CI vector of {} for an engine of {local}", reference.vector.len()));
        }
        let mut gamma0 = Matrix::<f64>::new(n_act, n_act);
        let mut big_gamma0 = Array4D::<f64>::new(n_act, n_act, n_act, n_act);
        bound.rdm12(reference.vector, reference.vector, &mut gamma0.view_mut(), Some(&mut big_gamma0.view_mut()))?;
        let mut zero = CiVectors::zeros(local, 1);
        zero.col_mut(0).copy_from_slice(reference.vector);
        let mut h_zero = CiVectors::zeros(local, 1);
        bound.sigma(&zero, 0..1, &mut h_zero)?;
        let mut e0 = [reference.vector.iter().zip(h_zero.col(0)).map(|(a, b)| a * b).sum::<f64>()];
        bound.sum_over_ranks(&mut e0)?;
        let mut ci_diagonal = vec![0.0; local];
        bound.diagonal(&mut ci_diagonal)?;
        if (bound.rank(), bound.ranks()) != (communicator.rank(), communicator.size()) {
            return Err(format!("the CI engine's vectors over {} ranks (this one {}), the response's over {} (this one {})", bound.ranks(), bound.rank(), communicator.size(), communicator.rank()));
        }
        let holds_orbitals = bound.rank() == 0;
        drop(bound);

        // F^A and Q.
        let mut d_active = Matrix::<f64>::new(m, m);
        add_block_in(&gamma0, 1.0, n_doubly, &mut d_active);
        two_electron(&mut eris, &to_ao(&c, &d_active), &mut g, &mut k, &mut scratch);
        walk.made.walks += 1;
        walk.made.densities += 1;
        let fa = to_mo(&c, &g);
        // Q_pv = sum_wxy Gamma_vwxy (pw|xy): per pair (x, y) the slice (p, w) times Gamma's (v, w) slab transposed.
        let mut q0 = Matrix::<f64>::new(m, n_act);
        for y in 0..n_act {
            for x in 0..n_act {
                slices[pair_index(x, y)].matmul_scaled_prealloc(&big_gamma0.view_sub_matrix((x, y)).view_transposed(), &mut q0, 1.0, 1.0);
            }
        }
        // Gamma's indices permuted for Q~'s exchange terms, whose blocks are then slabs: `gamma_ka[(v, k, a, o)] =
        // Gamma_vako`, `gamma_ok[(v, k, a, o)] = Gamma_vaok` (the (v, k) slab of (a, o) from Gamma's fibres along v).
        let (mut gamma_ka, mut gamma_ok) = (Array4D::<f64>::new(n_act, n_act, n_act, n_act), Array4D::<f64>::new(n_act, n_act, n_act, n_act));
        for o in 0..n_act {
            for a in 0..n_act {
                for (k, column) in gamma_ka.view_sub_matrix_mut((a, o)).iter_mut().enumerate() {
                    column.copy_from_slice(big_gamma0.get_fibre((a, k, o)));
                }
                for (k, column) in gamma_ok.view_sub_matrix_mut((a, o)).iter_mut().enumerate() {
                    column.copy_from_slice(big_gamma0.get_fibre((a, o, k)));
                }
            }
        }

        // The rotation pairs and the diagonals: the one-index approximation to E's orbital diagonal, `FP_pp D_qq +
        // FP_qq D_pp - (F_pp + F_qq)` (FP = F^I + F^A, F the generalized Fock matrix: 2 FP_ii, `sum_w gamma_vw F^I_vw +
        // Q_vv`, 0; half the CASSCF optimizer's Hessian diagonal, RHF's 2 (eps_a - eps_i)), and the metric's diagonal,
        // the occupation differences.
        // The occupations (2, gamma's diagonal, 0), F^I + F^A's diagonal, and the generalized Fock matrix's diagonal on
        // the active orbitals, `sum_w gamma_vw F^I_vw + Q_vv`.
        let mut occupations = vec![0.0; m];
        occupations[..n_doubly].fill(2.0);
        for ((v, column), occupation) in gamma0.iter().enumerate().zip(&mut occupations[n_doubly..]) {
            *occupation = column[v];
        }
        let fp_diagonal: Vec<f64> = fi.iter().zip(fa.iter()).enumerate().map(|(r, (a, b))| a[r] + b[r]).collect();
        let mut generalized_active = vec![0.0; n_act];
        for (g_column, f_column) in gamma0.iter().zip(fi.iter().skip(n_doubly)) {
            for (value, (g, f)) in generalized_active.iter_mut().zip(g_column.iter().zip(&f_column[n_doubly..n_doubly + n_act])) {
                *value += g * f;
            }
        }
        for ((v, column), value) in q0.iter().enumerate().zip(&mut generalized_active) {
            *value += column[n_doubly + v];
        }
        let occupation = |p: usize| occupations[p];
        let mut pairs = Vec::new();
        for q in reference.n_frozen..n_doubly + n_act {
            let first_upper = if q < n_doubly { n_doubly } else { n_doubly + n_act };
            for p in first_upper..m {
                pairs.push((p, q));
            }
        }
        let (mut diagonal, mut metric_diagonal) = (Vec::new(), Vec::new());
        if holds_orbitals {
            let fp = |r: usize| fp_diagonal[r];
            let generalized = |r: usize| {
                if r < n_doubly {
                    2.0 * fp(r)
                } else if r < n_doubly + n_act {
                    generalized_active[r - n_doubly]
                } else {
                    0.0
                }
            };
            for &(p, q) in &pairs {
                diagonal.push(fp(p) * occupation(q) + fp(q) * occupation(p) - generalized(p) - generalized(q));
                metric_diagonal.push(occupation(q) - occupation(p));
            }
        }
        diagonal.extend(ci_diagonal.iter().map(|h| h - e0[0]));
        metric_diagonal.extend(std::iter::repeat_n(1.0, local));

        let mut pair_of = vec![None; m * m];
        for (k, &(p, q)) in pairs.iter().enumerate() {
            pair_of[p + m * q] = Some(k);
        }
        let scratch = Scratch::new(n, m, n_act, pairs.len(), batch, walk, reference.vector);
        let slots = (0..batch).map(|_| Slot::new(m, n_act, induction.is_some())).collect();
        Ok(CasProducts {
            engine,
            eris,
            c,
            communicator: communicator.clone(),
            n_doubly,
            n_active: n_act,
            pairs,
            holds_orbitals,
            c0: reference.vector.to_vec(),
            e0: e0[0],
            gamma0,
            big_gamma0,
            gamma_ka,
            gamma_ok,
            fi,
            fa,
            q0,
            slices,
            owned,
            coulomb,
            exchange,
            h_active,
            eri_active,
            d_inactive,
            d_active,
            pair_of,
            diagonal,
            metric_diagonal,
            scratch,
            batch,
            slots,
            induction: induction.map(|ctx| (ctx, Matrix::new(m, m))),
        })
    }

    /// The bytes `new` holds beyond the CI engine for `n` basis functions, `m` orbitals, `n_active` of them active
    /// and `n_pairs` rotations, with `ci` coefficients on this rank of `ranks` and `batch` pairs of products a walk:
    /// the integrals with two active indices (per active pair x >= y m x n_act on every rank, and two m x m on the
    /// pair's rank: about n_act^2 m^2 / ranks), the reference's matrices, the diagonals, a walk's densities, J and K
    /// (`6 batch n^2`), and the buffers of the products (with `induction` one m x m more, and one per pair of a walk).
    #[allow(clippy::too_many_arguments)]
    pub fn bytes(n: usize, m: usize, n_active: usize, n_pairs: usize, ci: usize, ranks: usize, batch: usize, induction: bool) -> usize {
        let batch = batch.max(1);
        let active_pairs = n_active * (n_active + 1) / 2;
        let integrals = active_pairs * m * n_active + active_pairs.div_ceil(ranks) * 2 * m * m + if induction { m * m } else { 0 };
        let reference = n * m + 4 * m * m + m * n_active + 2 * n_active * n_active + 4 * n_active.pow(4) + 2 * m * m;
        8 * (integrals + reference + 2 * (n_pairs + ci) + ci) + Scratch::bytes(n, m, n_active, n_pairs, ci, batch) + batch * Slot::bytes(m, n_active, induction)
    }

    /// The property gradient of a real symmetric one-electron operator with AO matrix `a`, into `out` (`len()`
    /// long, overwritten): half the derivative of `<psi|A|psi>` along each real parameter of `exp(-K)(|0> + C)`, the
    /// parametrization of E2. On the orbital rows `1/2 <0|[E_pq - E_qp, A]|0> = (a D - D a)_qp` (a in the MO basis),
    /// on the configuration rows `P <I|A|0>`. The transition moment of a root is `<0|A|n> = V . X+` (up to its phase),
    /// X+ and X- normalized to `X+ . S X- = 1`; alpha = 2 V . U+.
    pub fn gradient(&mut self, a: &Matrix<f64>, out: &mut [f64]) -> Result<(), String> {
        let (m, n_act, n_doubly) = (self.c.cols(), self.n_active, self.n_doubly);
        let mo = to_mo(&self.c, a);
        let n_orb = self.orbital_len();
        if self.holds_orbitals {
            // (a D - D a)_qp of each pair, D = D^I + D^A.
            let mut density = self.d_inactive.clone();
            density.add_in_place(&self.d_active);
            let mut difference = Matrix::<f64>::new(m, m);
            commutator(&mo, &density, &mut difference);
            for (o, &(p, q)) in out[..n_orb].iter_mut().zip(&self.pairs) {
                *o = difference[(q, p)];
            }
        }
        let mut h = Matrix::<f64>::new(n_act, n_act);
        copy_block_out(&mo, n_doubly, &mut h);
        let eri = Array4D::<f64>::new(n_act, n_act, n_act, n_act);
        let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);
        let bound = self.engine.bind(&hamiltonian)?;
        let mut a_zero = CiVectors::zeros(self.c0.len(), 1);
        bound.sigma(&self.scratch.zero, 0..1, &mut a_zero)?;
        let mut overlap = [self.c0.iter().zip(a_zero.col(0)).map(|(x, y)| x * y).sum::<f64>()];
        bound.sum_over_ranks(&mut overlap)?;
        for ((o, v), c) in out[n_orb..].iter_mut().zip(a_zero.col(0)).zip(&self.c0) {
            *o = v - overlap[0] * c;
        }
        Ok(())
    }

    /// The number of orbital parameters (all ranks).
    pub fn n_orbital(&self) -> usize {
        self.pairs.len()
    }

    /// The rotation pairs (p upper, q lower; indices of the sorted orbitals), in parameter order.
    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    /// What a root is made of, from its weights `X+ * (S X-)` element by element (this rank's part of a vector; they
    /// sum to 1 over all parameters): the `count` orbital rotations of largest |weight| as (weight, (p, q)) (rank 0's;
    /// none on the other ranks, which hold no orbital parameters), and the `count` configurations of largest |weight|,
    /// labelled by the engine (the same list on every rank). Collective. One-shot.
    pub fn leading(&mut self, weights: &[f64], count: usize) -> Result<(Vec<Rotation>, Vec<ci::Contribution>), String> {
        let n_orb = self.orbital_len();
        let mut rotations: Vec<(f64, (usize, usize))> = weights[..n_orb].iter().copied().zip(self.pairs.iter().copied()).collect();
        rotations.sort_unstable_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        rotations.truncate(count);
        let hamiltonian = ActiveHamiltonian::new(0.0, &self.h_active, &self.eri_active);
        let bound = self.engine.bind(&hamiltonian)?;
        let configurations = bound.leading(&weights[n_orb..], count)?;
        Ok((rotations, configurations))
    }

    /// The AO transition density `C gamma C^T`, `gamma_rs = <0|E_rs|n>`, of a root with `x_plus`, `x_minus` (this
    /// rank's parts, normalized to `X+ . S X- = 1`), into `out` (n x n, overwritten; the same on every rank). With
    /// `Z = (X+ + X-)/2`, `Y = (X+ - X-)/2` it is `T(Z) + T(Y)^T`, T(v) the transition density of the excitation
    /// operators' combination v: `<0|[E_rs, q_k^+]|0>` summed with v_k, which over the orbital rotations is
    /// `K^T D - D K^T` (K the m x m matrix of v's rotations at (p, q), D = D^I + D^A) and over the configurations
    /// `<0|E_tu|v>` on the active block; `<0|[E_rs, q_k]|0>` is its transpose for a real reference. Its contraction
    /// with a real symmetric operator is the moment `V . X+` (`gradient`). Collective. One-shot.
    pub fn transition_density(&mut self, x_plus: &[f64], x_minus: &[f64], out: &mut Matrix<f64>) -> Result<(), String> {
        let (m, n_act, n_doubly) = (self.c.cols(), self.n_active, self.n_doubly);
        let n_orb = self.orbital_len();
        let half = |sign: f64| -> Vec<f64> { x_plus.iter().zip(x_minus).map(|(p, q)| 0.5 * (p + sign * q)).collect() };
        let (z, y) = (half(1.0), half(-1.0));
        let mut gamma = Matrix::<f64>::new(m, m);
        if self.holds_orbitals {
            let mut density = self.d_inactive.clone();
            density.add_in_place(&self.d_active);
            let mut term = Matrix::<f64>::new(m, m);
            for (v, transpose) in [(&z, false), (&y, true)] {
                // K^T, from the rotations at (q, p).
                let mut k_t = Matrix::<f64>::new(m, m);
                for (&value, &(p, q)) in v[..n_orb].iter().zip(&self.pairs) {
                    k_t[(q, p)] = value;
                }
                commutator(&k_t, &density, &mut term);
                if transpose {
                    gamma.add_in_place(&term.transpose());
                } else {
                    gamma.add_in_place(&term);
                }
            }
        }
        self.communicator.sum(gamma.get_data_mut()).map_err(|e| e.to_string())?;
        let hamiltonian = ActiveHamiltonian::new(0.0, &self.h_active, &self.eri_active);
        let bound = self.engine.bind(&hamiltonian)?;
        let mut block = Matrix::<f64>::new(n_act, n_act);
        bound.rdm12(&self.c0, &z[n_orb..], &mut block.view_mut(), None)?;
        add_block_in(&block, 1.0, n_doubly, &mut gamma);
        bound.rdm12(&self.c0, &y[n_orb..], &mut block.view_mut(), None)?;
        add_block_in(&block.transpose(), 1.0, n_doubly, &mut gamma);
        let ao = to_ao(&self.c, &gamma);
        out.get_data_mut().copy_from_slice(ao.get_data());
        Ok(())
    }

    /// The reference and the configuration parts `parts` (this rank's, in the engine's basis) gathered whole onto
    /// every rank with their keys: root 0 the reference, root k + 1 `parts[k]`. Collective. One-shot.
    pub fn gather_configurations(&mut self, parts: &[&[f64]]) -> Result<mcscf::CiVectorsOnFile, String> {
        let local = self.c0.len();
        let mut vectors = CiVectors::zeros(local, parts.len() + 1);
        vectors.col_mut(0).copy_from_slice(&self.c0);
        for (k, part) in parts.iter().enumerate() {
            vectors.col_mut(k + 1).copy_from_slice(part);
        }
        let mut dimension = [local as f64];
        self.communicator.sum(&mut dimension).map_err(|e| e.to_string())?;
        let hamiltonian = ActiveHamiltonian::new(0.0, &self.h_active, &self.eri_active);
        let bound = self.engine.bind(&hamiltonian)?;
        mcscf::gather_vectors(&bound, &vectors, parts.len() + 1, dimension[0] as usize)
    }

    fn orbital_len(&self) -> usize {
        if self.holds_orbitals { self.pairs.len() } else { 0 }
    }

    /// The products of up to `batch` pairs (`counts` the + and - trials, `trials` them back to back, this rank's parts,
    /// `outs` their products likewise; trial i of each sign paired with trial i of the other). Per pair W and the
    /// transition densities gamma~ = <0|E|S> + h <S|E|0> (and Gamma~) of each present sign, kept in its slot, and the
    /// AO densities of the pair, `C (sum_h W^T D^I - D^I W^T) C^T` and `C (sum_h W^T D^A - D^A W^T + D(gamma~)) C^T`;
    /// one walk for them all; then per pair G of its two densities, split by symmetry into the + and the - product's
    /// (this module's comment), and the products. With the induction a + trial's total density change is kept in its
    /// slot.
    fn walk(&mut self, counts: [usize; 2], trials: [&[f64]; 2], outs: [&mut [f64]; 2]) {
        let n_orb = self.orbital_len();
        let (n_pairs, n_doubly) = (self.pairs.len(), self.n_doubly);
        let len = self.diagonal.len();
        let count = counts[0].max(counts[1]);
        let trial = |sign: usize, i: usize| (i < counts[sign]).then(|| &trials[sign][i * len..(i + 1) * len]);
        let x = &mut self.scratch;
        // The orbital parameters of every trial, from rank 0: per pair the + then the - (zero for a missing one).
        let kappa = &mut x.kappa[..2 * count * n_pairs];
        if self.holds_orbitals {
            kappa.fill(0.0);
            for i in 0..count {
                for sign in 0..SIGNS.len() {
                    if let Some(y) = trial(sign, i) {
                        kappa[(2 * i + sign) * n_pairs..(2 * i + sign + 1) * n_pairs].copy_from_slice(&y[..n_orb]);
                    }
                }
            }
        }
        self.communicator.broadcast(kappa, 0).expect("the orbital parameters from rank 0");

        for (i, slot) in self.slots.iter_mut().enumerate().take(count) {
            // The transition densities of the pair's trials.
            {
                let hamiltonian = ActiveHamiltonian::new(0.0, &self.h_active, &self.eri_active);
                let bound = self.engine.bind(&hamiltonian).expect("the CI engine bound to the active Hamiltonian");
                for (sign, h) in SIGNS.into_iter().enumerate() {
                    if let Some(y) = trial(sign, i) {
                        let s_local = &y[n_orb..];
                        bound.rdm12(&self.c0, s_local, &mut slot.gamma_t[sign].view_mut(), Some(&mut slot.big_gamma_t[sign].view_mut())).expect("transition densities");
                        bound.rdm12(s_local, &self.c0, &mut x.gamma_r.view_mut(), Some(&mut x.big_gamma_r.view_mut())).expect("transition densities");
                        slot.gamma_t[sign].add_scaled_in_place(&x.gamma_r, h);
                        vector_math::add_scaled_in_place(slot.big_gamma_t[sign].get_data_mut(), x.big_gamma_r.get_data(), h);
                    }
                }
            }
            // The transformed densities of the present signs summed, the + trial's total kept for the induction.
            let mut beta = 0.0;
            for (sign, h) in SIGNS.into_iter().enumerate() {
                if trial(sign, i).is_none() {
                    continue;
                }
                let w = &mut x.sides[sign].w;
                fill_w(w, &self.pairs, &kappa[(2 * i + sign) * n_pairs..(2 * i + sign + 1) * n_pairs], h);
                transform_density(w, &self.d_inactive, &mut x.d_inactive_t, beta);
                transform_density(w, &self.d_active, &mut x.d_active_t, beta);
                add_block_in(&slot.gamma_t[sign], 1.0, n_doubly, &mut x.d_active_t);
                beta = 1.0;
                if sign == 0
                    && let Some(total) = slot.total.as_mut()
                {
                    total.get_data_mut().copy_from_slice(x.d_inactive_t.get_data());
                    total.add_in_place(&x.d_active_t);
                }
            }
            for (slab, d) in [(2 * i, &x.d_inactive_t), (2 * i + 1, &x.d_active_t)] {
                self.c.matmul_prealloc(d, &mut x.half);
                x.half.matmul_prealloc(&self.c.view_transposed(), &mut x.walk.d.view_sub_matrix_mut(slab));
            }
        }

        x.walk.build(&mut self.eris, 2 * count, &mut x.jk_scratch);

        let [out_plus, out_minus] = outs;
        for i in 0..count {
            // G of the pair's densities in the MO basis, split into the + product's and the - product's.
            {
                let x = &mut self.scratch;
                let [plus, minus] = &mut x.sides;
                for (slab, (g_plus, g_minus)) in [(2 * i, (&mut plus.g_i, &mut minus.g_i)), (2 * i + 1, (&mut plus.g_a, &mut minus.g_a))] {
                    two_electron_of(&x.walk.j.view_sub_matrix(slab), &x.walk.k.view_sub_matrix(slab), &mut x.g);
                    x.g.matmul_prealloc(&self.c, &mut x.half);
                    self.c.view_transposed().matmul_prealloc(&x.half, g_minus);
                    split_by_symmetry(g_minus, g_plus);
                }
            }
            // The CI sigma of the pair's S with H (a missing trial's column zero).
            {
                let x = &mut self.scratch;
                let hamiltonian = ActiveHamiltonian::new(0.0, &self.h_active, &self.eri_active);
                let bound = self.engine.bind(&hamiltonian).expect("the CI engine bound to the active Hamiltonian");
                for sign in 0..SIGNS.len() {
                    match trial(sign, i) {
                        Some(y) => x.state.col_mut(sign).copy_from_slice(&y[n_orb..]),
                        None => x.state.col_mut(sign).fill(0.0),
                    }
                }
                bound.sigma(&x.state, 0..SIGNS.len(), &mut x.sigma_state).expect("the CI sigma");
            }
            for (sign, out) in [(0, &mut *out_plus), (1, &mut *out_minus)] {
                if let Some(y) = trial(sign, i) {
                    let x = &mut self.scratch;
                    fill_w(&mut x.sides[sign].w, &self.pairs, &x.kappa[(2 * i + sign) * n_pairs..(2 * i + sign + 1) * n_pairs], SIGNS[sign]);
                    self.product(sign, i, y, &mut out[i * len..(i + 1) * len]);
                }
            }
        }
    }

    /// `sigma_h(y)` for the trial of sign `SIGNS[index]` of the walk's pair `pair` (this rank's part in, out), from its
    /// side (W, the G of its densities) and slot made by `walk`, and H S in `sigma_state`.
    fn product(&mut self, index: usize, pair: usize, y: &[f64], out: &mut [f64]) {
        let (n_act, n_doubly) = (self.n_active, self.n_doubly);
        let n_orb = self.orbital_len();
        let h = SIGNS[index];
        let x = &mut self.scratch;
        let side = &x.sides[index];
        let slot = &self.slots[pair];
        let (gamma_t, big_gamma_t) = (&slot.gamma_t[index], &slot.big_gamma_t[index]);
        let s_local = &y[n_orb..];

        // F~^I = W F^I - F^I W + G[D~^I] (+ the induction's operator of the total density change); the inactive rows'
        // 2 (F~^I + W F^A - F^A W + G[D~^A + D(gamma~)])_pi.
        commutator(&side.w, &self.fi, &mut x.fi_t);
        x.fi_t.add_in_place(&side.g_i);
        if let (Some((ctx, operator)), Some(total)) = (self.induction.as_mut().filter(|_| h > 0.0), slot.total.as_ref()) {
            self.c.matmul_prealloc(total, &mut x.half);
            x.half.matmul_prealloc(&self.c.view_transposed(), &mut x.ao);
            ctx.compute_induction_response(x.ao.get_data(), 1, x.g.get_data_mut()).expect("the induced dipoles' response");
            x.g.matmul_prealloc(&self.c, &mut x.half);
            self.c.view_transposed().matmul_prealloc(&x.half, operator);
            x.fi_t.add_in_place(&*operator);
        }
        commutator(&side.w, &self.fa, &mut x.inactive);
        x.inactive.add_in_place(&x.fi_t);
        x.inactive.add_in_place(&side.g_a);
        // The generalized Fock matrix F[H~; |0>] + F[H; gamma~], held transposed, `ft[(p, q)] = F_qp`: its inactive
        // columns 2 (F~^I + ...)_pi, its active ones below, the secondary zero.
        x.ft.fill(0.0);
        for (target, source) in x.ft.iter_mut().zip(x.inactive.iter()).take(n_doubly) {
            vector_math::add_scaled_in_place(target, source, 2.0);
        }
        // Q~'s other three indices and Q[Gamma~], into fq (p, v), from this rank's pairs, then summed over the ranks.
        // W has only the rotation pairs, `W_qp = -h W_pq`, so `W^T = -h W` and every contraction over a general index r
        // is a product with W's active columns Wc:
        //   (pa|bc) Gamma~_vabc - sum_r (pr|bc) W_ra Gamma_vabc       from J_bc:  Slice_bc G~^T - (J_bc Wc) G^T
        //   + sum_r (pa|rc) W_br Gamma_vabc - sum_r (pa|br) W_rc Gamma_vabc   from K_xy = (px|ry) and its transpose:
        //   (K Wc)_pk (-h Gamma_{v x k y} - Gamma_{v x y k}),
        // with G the (v, a) slabs of the pair (b, c) and of (c, b), and the exchange blocks the (v, k) slabs of the
        // permuted Gamma (`gamma_ka`, `gamma_ok`), each a transposed operand.
        let wc = side.w.view_columns(n_doubly..n_doubly + n_act);
        x.fq.fill(0.0);
        for ((&(b, c), coulomb), exchange) in self.owned.iter().zip(&self.coulomb).zip(&self.exchange) {
            coulomb.matmul_prealloc(&wc, &mut x.zq);
            let slice = &self.slices[pair_index(b, c)];
            for (first, second) in [(b, c), (c, b)].into_iter().take(if b == c { 1 } else { 2 }) {
                x.zq.matmul_scaled_prealloc(&self.big_gamma0.view_sub_matrix((first, second)).view_transposed(), &mut x.fq, -1.0, 1.0);
                slice.matmul_scaled_prealloc(&big_gamma_t.view_sub_matrix((first, second)).view_transposed(), &mut x.fq, 1.0, 1.0);
            }
            for (transposed, (a, other)) in [(false, (b, c)), (true, (c, b))] {
                if !transposed {
                    exchange.matmul_prealloc(&wc, &mut x.zq);
                } else if b != c {
                    exchange.view_transposed().matmul_prealloc(&wc, &mut x.zq);
                } else {
                    continue;
                }
                x.zq.matmul_scaled_prealloc(&self.gamma_ka.view_sub_matrix((a, other)).view_transposed(), &mut x.fq, -h, 1.0);
                x.zq.matmul_scaled_prealloc(&self.gamma_ok.view_sub_matrix((a, other)).view_transposed(), &mut x.fq, -1.0, 1.0);
            }
        }
        self.communicator.sum(x.fq.get_data_mut()).expect("Q~ over the ranks");
        // Active columns of F^T: (W Q)_pv + Q~_pv + sum_w F~^I_pw gamma_vw + sum_w F^I_pw gamma~_vw (Q~'s first index
        // is W Q).
        side.w.matmul_prealloc(&self.q0, &mut x.wq);
        {
            let mut active = x.ft.view_columns_mut(n_doubly..n_doubly + n_act);
            active.get_data_mut().copy_from_slice(x.wq.get_data());
            active.add_in_place(&x.fq);
            x.fi_t.view_columns(n_doubly..n_doubly + n_act).matmul_scaled_prealloc(&self.gamma0.view_transposed(), &mut active, 1.0, 1.0);
            self.fi.view_columns(n_doubly..n_doubly + n_act).matmul_scaled_prealloc(&gamma_t.view_transposed(), &mut active, 1.0, 1.0);
        }
        if self.holds_orbitals {
            // sigma_pq = -(F_qp - h F_pq) = -(ft[(p, q)] - h ft[(q, p)]).
            for (o, &(p, q)) in out[..n_orb].iter_mut().zip(&self.pairs) {
                *o = -(x.ft[(p, q)] - h * x.ft[(q, p)]);
            }
        }

        // The configuration part: P (<I|H~|0> + (H - E0) S), H~ the active Hamiltonian of F~^I's active block and
        // g~_tuvw = sum_r W_tr (ru|vw) - (tr|vw) W_ru + W_vr (tu|rw) - (tu|vr) W_rw = A^vw_tu + A^tu_vw, with
        // `A^vw = -h Wc^T S_vw - S_vw^T Wc` from the slice S_vw = (ru|vw).
        copy_block_out(&x.fi_t, n_doubly, &mut x.h_t);
        // A^vw into the (t, u) slabs of (v, w) and (w, v), then g~ = X + X^T of the (tu, vw) supermatrix.
        for v in 0..n_act {
            for w in 0..=v {
                let slice = &self.slices[pair_index(v, w)];
                wc.view_transposed().matmul_scaled_prealloc(slice, &mut x.block, -h, 0.0);
                slice.view_transposed().matmul_scaled_prealloc(&wc, &mut x.block, -1.0, 1.0);
                for (first, second) in [(v, w), (w, v)].into_iter().take(if v == w { 1 } else { 2 }) {
                    x.eri_t.view_sub_matrix_mut((first, second)).get_data_mut().copy_from_slice(x.block.get_data());
                }
            }
        }
        x.eri_t.view_as_matrix_mut((2, 2)).symmetrize_in_place(1.0);
        let transformed_hamiltonian = ActiveHamiltonian::new(0.0, &x.h_t, &x.eri_t);
        let bound = self.engine.bind(&transformed_hamiltonian).expect("the CI engine bound to the transformed Hamiltonian");
        bound.sigma(&x.zero, 0..1, &mut x.sigma_zero).expect("the CI sigma of H~");
        let ci_out = &mut out[n_orb..];
        for (((o, a), b), s) in ci_out.iter_mut().zip(x.sigma_zero.col(0)).zip(x.sigma_state.col(index)).zip(s_local) {
            *o = a + b - self.e0 * s;
        }
        let mut overlap = [self.c0.iter().zip(ci_out.iter()).map(|(a, b)| a * b).sum::<f64>()];
        bound.sum_over_ranks(&mut overlap).expect("the overlap with the reference");
        for (o, c) in ci_out.iter_mut().zip(&self.c0) {
            *o -= overlap[0] * c;
        }
    }

    /// The metric on one vector: `tau_pq = sum_s D_qs kappa_ps - sum_r D_pr kappa_rq`, `tau_I = S_I`. D is 2 on the
    /// doubly occupied orbitals and gamma on the active ones, so with q doubly occupied the first sum is `2 kappa_pq`,
    /// with q active `sum_s gamma_qs kappa_ps`, and the second sum is there only for p active.
    fn metric_of(&self, y: &[f64], out: &mut [f64]) {
        let n_orb = self.orbital_len();
        if self.holds_orbitals {
            let (n_doubly, n_act) = (self.n_doubly, self.n_active);
            let m = self.c.cols();
            let kappa = |p: usize, q: usize| self.pair_of.get(p + m * q).copied().flatten().map_or(0.0, |k| y[k]);
            // gamma is symmetric: its row of q is its column.
            for (o, &(p, q)) in out[..n_orb].iter_mut().zip(&self.pairs) {
                let mut value = if q < n_doubly {
                    2.0 * kappa(p, q)
                } else {
                    self.gamma0.get_col(q - n_doubly).iter().enumerate().map(|(s, g)| g * kappa(p, n_doubly + s)).sum()
                };
                if (n_doubly..n_doubly + n_act).contains(&p) {
                    value -= self.gamma0.get_col(p - n_doubly).iter().enumerate().map(|(r, g)| g * kappa(n_doubly + r, q)).sum::<f64>();
                }
                *o = value;
            }
        }
        out[n_orb..].copy_from_slice(&y[n_orb..]);
    }
}

/// The signs of the paired products, in the order of `Scratch::sides` and of a slot's transition densities.
const SIGNS: [f64; 2] = [1.0, -1.0];

/// One sign's W and the MO G of its transformed inactive and of its transformed active and transition densities (m x
/// m each), for the pair whose products are being made.
struct Side {
    w: Matrix<f64>,
    g_i: Matrix<f64>,
    g_a: Matrix<f64>,
}

/// What a pair of a walk keeps from its densities to its products: the transition densities of each sign (n_act^2
/// and n_act^4) and, with the induction, the + trial's total density change (MO, m x m).
struct Slot {
    gamma_t: [Matrix<f64>; 2],
    big_gamma_t: [Array4D<f64>; 2],
    total: Option<Matrix<f64>>,
}

impl Slot {
    fn new(m: usize, n_act: usize, induction: bool) -> Slot {
        let four = || Array4D::<f64>::new(n_act, n_act, n_act, n_act);
        Slot { gamma_t: [Matrix::new(n_act, n_act), Matrix::new(n_act, n_act)], big_gamma_t: [four(), four()], total: induction.then(|| Matrix::new(m, m)) }
    }

    fn bytes(m: usize, n_act: usize, induction: bool) -> usize {
        8 * (2 * n_act * n_act + 2 * n_act.pow(4) + if induction { m * m } else { 0 })
    }
}

/// A walk's AO densities and their J and K, `n x n x 2 batch` each: the slabs in use back to back.
struct Walk {
    d: Array3D<f64>,
    j: Array3D<f64>,
    k: Array3D<f64>,
    /// The walks made, with the reference's two builds of `new`.
    made: Walks,
}

impl Walk {
    fn new(n: usize, batch: usize) -> Walk {
        let stack = || Array3D::<f64>::new(n, n, 2 * batch);
        Walk { d: stack(), j: stack(), k: stack(), made: Walks::default() }
    }

    /// J and K of the first `count` densities, in one walk (`scratch` n x n).
    fn build(&mut self, eris: &mut EriBackend<'_>, count: usize, scratch: &mut Matrix<f64>) {
        let used = count * scratch.rows() * scratch.rows();
        eris.build_j_and_k_general_multi(count, &self.d.get_data()[..used], &mut self.j.get_data_mut()[..used], &mut self.k.get_data_mut()[..used], scratch, 1.0, 1.0, 1.0);
        self.made.walks += 1;
        self.made.densities += count;
    }
}

/// The buffers of the products, made by `new`.
struct Scratch {
    /// The orbital parameters of a walk's trials: per pair the + then the -.
    kappa: Vec<f64>,
    sides: [Side; 2],
    walk: Walk,
    /// m x m: the transformed inactive and active densities of a pair's signs summed, F~^I, the inactive rows' sum, the
    /// generalized Fock matrix transposed.
    d_inactive_t: Matrix<f64>,
    d_active_t: Matrix<f64>,
    fi_t: Matrix<f64>,
    inactive: Matrix<f64>,
    ft: Matrix<f64>,
    /// m x n_act: W Q, a product with W's active columns, and Q~ from the pairs; n_act x n_act: a block of g~.
    wq: Matrix<f64>,
    zq: Matrix<f64>,
    fq: Matrix<f64>,
    block: Matrix<f64>,
    /// n x n: an AO density, G and the builder's scratch; n x m: half a transformation.
    ao: Matrix<f64>,
    g: Matrix<f64>,
    jk_scratch: Matrix<f64>,
    half: Matrix<f64>,
    /// The transition densities <S|E|0>, and the transformed active Hamiltonian.
    gamma_r: Matrix<f64>,
    big_gamma_r: Array4D<f64>,
    h_t: Matrix<f64>,
    eri_t: Array4D<f64>,
    /// The CI vectors: S and H S of both signs, |0> and H~ |0>.
    state: CiVectors,
    sigma_state: CiVectors,
    zero: CiVectors,
    sigma_zero: CiVectors,
}

impl Scratch {
    fn new(n: usize, m: usize, n_act: usize, n_pairs: usize, batch: usize, walk: Walk, c0: &[f64]) -> Scratch {
        let square = || Matrix::<f64>::new(m, m);
        let ao = || Matrix::<f64>::new(n, n);
        let four = || Array4D::<f64>::new(n_act, n_act, n_act, n_act);
        let mut zero = CiVectors::zeros(c0.len(), 1);
        zero.col_mut(0).copy_from_slice(c0);
        let side = || Side { w: square(), g_i: square(), g_a: square() };
        Scratch {
            kappa: vec![0.0; SIGNS.len() * batch * n_pairs],
            sides: [side(), side()],
            walk,
            d_inactive_t: square(),
            d_active_t: square(),
            fi_t: square(),
            inactive: square(),
            ft: square(),
            wq: Matrix::new(m, n_act),
            zq: Matrix::new(m, n_act),
            fq: Matrix::new(m, n_act),
            block: Matrix::new(n_act, n_act),
            ao: ao(),
            g: ao(),
            jk_scratch: ao(),
            half: Matrix::new(n, m),
            gamma_r: Matrix::new(n_act, n_act),
            big_gamma_r: four(),
            h_t: Matrix::new(n_act, n_act),
            eri_t: four(),
            state: CiVectors::zeros(c0.len(), SIGNS.len()),
            sigma_state: CiVectors::zeros(c0.len(), SIGNS.len()),
            zero,
            sigma_zero: CiVectors::zeros(c0.len(), 1),
        }
    }

    /// The doubles held: 11 m^2 + 3 m n_act + 3 n^2 + 6 batch n^2 + n m + 3 n_act^2 + 2 n_act^4 + 6 CI vectors and the
    /// pairs `2 batch` times.
    fn bytes(n: usize, m: usize, n_act: usize, n_pairs: usize, ci: usize, batch: usize) -> usize {
        8 * (11 * m * m + 3 * m * n_act + 3 * n * n + 6 * batch * n * n + n * m + 3 * n_act * n_act + 2 * n_act.pow(4) + 6 * ci + 2 * batch * n_pairs)
    }
}

/// `small` (k x k) set to `big`'s diagonal block at rows and columns `offset..offset + k`.
fn copy_block_out(big: &Matrix<f64>, offset: usize, small: &mut Matrix<f64>) {
    let k = small.rows();
    for (target, source) in small.iter_mut().zip(big.iter().skip(offset)) {
        target.copy_from_slice(&source[offset..offset + k]);
    }
}

/// `big`'s diagonal block at rows and columns `offset..offset + k` gains `scale` times `small` (k x k).
fn add_block_in(small: &Matrix<f64>, scale: f64, offset: usize, big: &mut Matrix<f64>) {
    let k = small.rows();
    for (target, source) in big.iter_mut().skip(offset).zip(small.iter()) {
        vector_math::add_scaled_in_place(&mut target[offset..offset + k], source, scale);
    }
}

/// The index of the unordered active pair (x, y) in `CasProducts::coulomb`.
fn pair_index(x: usize, y: usize) -> usize {
    if x >= y { x * (x + 1) / 2 + y } else { y * (y + 1) / 2 + x }
}

/// `out = W^T D - D W^T + beta out`.
fn transform_density(w: &Matrix<f64>, d: &Matrix<f64>, out: &mut Matrix<f64>, beta: f64) {
    w.view_transposed().matmul_scaled_prealloc(d, out, 1.0, beta);
    d.matmul_scaled_prealloc(&w.view_transposed(), out, -1.0, 1.0);
}

/// `out = W F - F W`.
fn commutator(w: &Matrix<f64>, f: &Matrix<f64>, out: &mut Matrix<f64>) {
    w.matmul_prealloc(f, out);
    f.matmul_scaled_prealloc(w, out, -1.0, 1.0);
}

/// `out = J - 1/2 K^T`, `G[D]` of a density of any symmetry from its J and K (n x n).
fn two_electron_of(j: &MatrixView<'_, f64>, k: &MatrixView<'_, f64>, out: &mut Matrix<f64>) {
    // K's transpose, its row `col` read along the column `col` of `out` (a transposed partner).
    for (col, (out_col, j_col)) in out.iter_mut().zip(j.iter()).enumerate() {
        for (row, (value, j_value)) in out_col.iter_mut().zip(j_col).enumerate() {
            *value = j_value - 0.5 * k[(col, row)];
        }
    }
}

/// W of a trial of sign `h` from its orbital parameters: `W_pq = kappa_pq`, `W_qp = -h kappa_pq` over the rotation
/// pairs, zero elsewhere.
fn fill_w(w: &mut Matrix<f64>, pairs: &[(usize, usize)], kappa: &[f64], h: f64) {
    w.fill(0.0);
    for (&(p, q), &value) in pairs.iter().zip(kappa) {
        w[(p, q)] = value;
        w[(q, p)] = -h * value;
    }
}

/// `g` (in: a matrix A; out: its antisymmetric part `(A - A^T)/2`) and `symmetric` (out: `(A + A^T)/2`).
fn split_by_symmetry(g: &mut Matrix<f64>, symmetric: &mut Matrix<f64>) {
    g.symmetrize_prealloc(symmetric, 0.5);
    g.add_scaled_in_place(symmetric, -1.0);
}

impl<E: CiEngine> PairedProducts for CasProducts<'_, E> {
    fn len(&self) -> usize {
        self.diagonal.len()
    }

    fn products(&mut self, plus: &[f64], minus: &[f64], sigma_plus: &mut [f64], sigma_minus: &mut [f64]) {
        let _span = instrumentation::span(crate::phases::CAS_PRODUCTS);
        self.walk([1, 1], [plus, minus], [sigma_plus, sigma_minus]);
    }

    /// `batch` pairs a walk.
    fn products_block(&mut self, counts: [usize; 2], plus: &[f64], minus: &[f64], sigma_plus: &mut [f64], sigma_minus: &mut [f64], _zero: &[f64], _spill: &mut [f64]) {
        let _span = instrumentation::span(crate::phases::CAS_PRODUCTS);
        let len = self.diagonal.len();
        let pairs = counts[0].max(counts[1]);
        let (mut plus, mut minus, mut sigma_plus, mut sigma_minus) = (plus, minus, sigma_plus, sigma_minus);
        for start in (0..pairs).step_by(self.batch) {
            let taken = [counts[0].saturating_sub(start).min(self.batch), counts[1].saturating_sub(start).min(self.batch)];
            let (p, rest) = plus.split_at(taken[0] * len);
            let (m, rest_minus) = minus.split_at(taken[1] * len);
            let (sp, rest_sp) = std::mem::take(&mut sigma_plus).split_at_mut(taken[0] * len);
            let (sm, rest_sm) = std::mem::take(&mut sigma_minus).split_at_mut(taken[1] * len);
            self.walk(taken, [p, m], [sp, sm]);
            (plus, minus, sigma_plus, sigma_minus) = (rest, rest_minus, rest_sp, rest_sm);
        }
    }

    fn walks(&self) -> Walks {
        self.scratch.walk.made
    }

    fn metric(&self, minus: &[f64], out: &mut [f64]) {
        self.metric_of(minus, out);
    }

    fn metric_transposed(&self, plus: &[f64], out: &mut [f64]) {
        self.metric_of(plus, out);
    }

    fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    fn metric_diagonal(&self) -> &[f64] {
        &self.metric_diagonal
    }

    fn sum_over_ranks(&self, values: &mut [f64]) {
        self.communicator.sum(values).expect("a sum over the ranks");
    }

    fn agree(&self, values: &mut [f64]) {
        self.communicator.broadcast(values, 0).expect("the reduced solutions from rank 0");
    }

    fn rank(&self) -> usize {
        self.communicator.rank()
    }

    fn ranks(&self) -> usize {
        self.communicator.size()
    }

    fn gather_from_ranks(&self, local: &[f64], out: &mut [f64]) {
        self.communicator.all_gather(local, out).expect("a gather over the ranks");
    }

    /// The reference's configuration out of the configuration part.
    fn project(&self, v: &mut [f64]) {
        let ci = &mut v[self.orbital_len()..];
        let mut overlap = [self.c0.iter().zip(ci.iter()).map(|(a, b)| a * b).sum::<f64>()];
        self.communicator.sum(&mut overlap).expect("the overlap with the reference");
        for (x, c) in ci.iter_mut().zip(&self.c0) {
            *x -= overlap[0] * c;
        }
    }
}

#[cfg(test)]
mod tests;
