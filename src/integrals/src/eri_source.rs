// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The ERI data available for a Fock build, and J/K from it: the storage (Stored or Direct) and the range separation
// (one tensor, or long and short) dispatched in one place, `EriBackend`, so that a Fock build is a method call
// whichever they are.

use aedelsten::arrays::array4d::Array4DView;
use aedelsten::arrays::matrix::{Matrix, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;
use aedelsten::fock_constructors;

/// The top-level storage decision: materialize the dense (S1, n^4) tensor
/// up front, or never materialize one at all and re-evaluate integrals
/// every SCF iteration straight into J/K (see DirectEriSource). Dense is the
/// only stored layout on purpose: post-SCF methods are simplest written
/// against it, and a packed (S8) tensor buys little -- a basis too large to
/// hold n^4 is not far from too large to hold n^4/8, and Direct takes over
/// there anyway. `mem_budget::choose_eri_storage` picks automatically;
/// `--eri-storage` overrides it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EriStorage {
    Stored,
    Direct,
}

/// The stored (dense) ERI data one Fock build needs. `short` is `Some` iff this source is range-separated
/// (`full_or_long` then holds the long-range tensor instead of the full
/// one); Coulomb (J) always uses the true, unattenuated operator, so
/// build_j sums long+short when both are present rather than needing a
/// separate full-range tensor -- only exchange (K) is ever range-split
/// (see xc::ExchangeMixing's doc comment for where the two K
/// coefficients come from). It borrows the buffers rather than owning them:
/// they belong to input::IntegralInput, which outlives the SCF so
/// that later steps (properties, MP2) can reuse them without recomputing.
pub struct EriSource<'a> {
    n: usize,
    full_or_long: &'a [f64],
    short: Option<&'a [f64]>,
}

impl<'a> EriSource<'a> {
    /// The stored tensors of `n` functions: `full_or_long`, and `short` when range-separated.
    pub fn new(n: usize, full_or_long: &'a [f64], short: Option<&'a [f64]>) -> Self {
        EriSource { n, full_or_long, short }
    }

    fn view<'b>(&self, eris: &'b [f64]) -> Array4DView<'b, f64> {
        Array4DView::new(self.n, self.n, self.n, self.n, eris)
    }

    /// Whether the exchange is range-separated (a long- and a short-range part).
    pub fn is_range_separated(&self) -> bool {
        self.short.is_some()
    }

    /// The full-range tensor, `None` when this source is range-separated (it then holds the long-range one).
    pub(crate) fn full_range(&self) -> Option<Array4DView<'a, f64>> {
        self.short.is_none().then(|| Array4DView::new(self.n, self.n, self.n, self.n, self.full_or_long))
    }

    fn build_j_one<M, J>(&self, eris: &[f64], d: &M, j_mat: &mut J)
    where
        M: MatrixTrait<f64>,
        J: MatrixMathMut<f64>,
    {
        fock_constructors::construct_j_stored(&self.view(eris), d, j_mat, 1.0);
    }

    fn build_k_one<M, K>(&self, eris: &[f64], d: &M, k_mat: &mut K, coeff: f64)
    where
        M: MatrixTrait<f64>,
        K: MatrixMathMut<f64>,
    {
        fock_constructors::construct_k_stored(&self.view(eris), d, k_mat, coeff);
    }

    fn build_k_unrestricted_one<M, K>(&self, eris: &[f64], d_alpha: &M, d_beta: &M, k_alpha: &mut K, k_beta: &mut K, coeff: f64)
    where
        M: MatrixTrait<f64>,
        K: MatrixMathMut<f64>,
    {
        fock_constructors::construct_k_unrestricted_stored(&self.view(eris), d_alpha, d_beta, k_alpha, k_beta, coeff);
    }

    /// J against `d_total`, into `j_mat` (fully overwritten). `scratch` is
    /// only touched (and only needs to be n x n) when this source is
    /// range-separated.
    pub fn build_j<M, J>(&self, d_total: &M, j_mat: &mut J, scratch: &mut J)
    where
        M: MatrixTrait<f64>,
        J: MatrixMathMut<f64>,
    {
        self.build_j_one(self.full_or_long, d_total, j_mat);
        if let Some(short) = self.short {
            self.build_j_one(short, d_total, scratch);
            j_mat.add_in_place(scratch);
        }
    }

    /// Restricted-style J and K (single density) into `j_mat`/`k_mat`.
    /// `coeff` scales the full-range (or, for a range-separated source,
    /// long-range) exchange contribution; `coeff_short` scales the
    /// short-range one and is only read when `is_range_separated()`. A
    /// source is range-separated when any stage of the job needs it, so
    /// full-range exchange passes the same value for both (long + short =
    /// full); 0.0 for `coeff_short` drops the short-range part there. `coeff == coeff_short == 0.0`
    /// skips building K at all (a pure DFT functional's Fock build never
    /// needs it). When this source isn't range-separated, J and K are
    /// built in one fused pass over the ERI tensor rather than two; a range-separated source has to touch both
    /// tensors regardless, so there's no fusion win available there.
    pub fn build_j_and_k<M, K>(&self, d: &M, j_mat: &mut K, k_mat: &mut K, scratch: &mut K, coeff: f64, coeff_short: f64)
    where
        M: MatrixTrait<f64>,
        K: MatrixMathMut<f64>,
    {
        if self.short.is_none() {
            if coeff == 0.0 {
                self.build_j_one(self.full_or_long, d, j_mat);
                k_mat.fill(0.0);
            } else {
                fock_constructors::construct_j_and_k_stored(&self.view(self.full_or_long), d, j_mat, k_mat, 1.0, coeff);
            }
            return;
        }
        self.build_j(d, j_mat, scratch);
        self.build_k(d, k_mat, scratch, coeff, coeff_short);
    }

    /// K alone (single density) -- see build_j_and_k's doc comment for what
    /// `coeff`/`coeff_short` mean; used instead of build_j_and_k when the
    /// caller doesn't also want J from the same call (or wants to skip
    /// zeroing/rebuilding it).
    pub fn build_k<M, K>(&self, d: &M, k_mat: &mut K, scratch: &mut K, coeff: f64, coeff_short: f64)
    where
        M: MatrixTrait<f64>,
        K: MatrixMathMut<f64>,
    {
        let short_active = self.short.is_some() && coeff_short != 0.0;
        if coeff == 0.0 && !short_active {
            k_mat.fill(0.0);
            return;
        }
        self.build_k_one(self.full_or_long, d, k_mat, coeff);
        if let Some(short) = self.short {
            if coeff_short != 0.0 {
                self.build_k_one(short, d, scratch, coeff_short);
                k_mat.add_in_place(scratch);
            }
        }
    }

    /// J and K of a density of any symmetry (a transition density, a response trial density): `J = coeff_j J[D]`,
    /// `J_ab = sum_cd D_cd (ab|cd)` (only D's symmetric part enters, J is symmetric), and K as `build_k` with its
    /// `coeff`/`coeff_short`, `K_ac = sum_bd D_bd (ab|cd)`, not symmetric for a non-symmetric D (`K[D]^T = K[D^T]`).
    /// The dense contractions make no assumption about D's symmetry, so `build_k` would do; this is the stored side of
    /// `EriBackend::build_j_and_k_general`. A zero coefficient leaves that matrix zero.
    #[allow(clippy::too_many_arguments)]
    pub fn build_j_and_k_general<M, K>(&self, d: &M, j_mat: &mut K, k_mat: &mut K, scratch: &mut K, coeff_j: f64, coeff: f64, coeff_short: f64)
    where
        M: MatrixTrait<f64>,
        K: MatrixMathMut<f64>,
    {
        if coeff_j == 0.0 {
            j_mat.fill(0.0);
        } else {
            self.build_j(d, j_mat, scratch);
            j_mat.scale_in_place(coeff_j);
        }
        self.build_k(d, k_mat, scratch, coeff, coeff_short);
    }

    /// `build_j_and_k_general` of `n_mat` densities of `n x n` back to back in `d`, their J and K in the same places
    /// of `j` and `k`: one density after the other, the stored tensor read once per density.
    #[allow(clippy::too_many_arguments)]
    pub fn build_j_and_k_general_multi(&self, n: usize, d: &[f64], j: &mut [f64], k: &mut [f64], scratch: &mut Matrix<f64>, coeff_j: f64, coeff: f64, coeff_short: f64) {
        let size = n * n;
        for ((d, j), k) in d.chunks_exact(size).zip(j.chunks_exact_mut(size)).zip(k.chunks_exact_mut(size)) {
            self.build_j_and_k_general(&MatrixView::new(n, n, d), &mut MatrixViewMut::new(n, n, j), &mut MatrixViewMut::new(n, n, k), &mut scratch.view_mut(), coeff_j, coeff, coeff_short);
        }
    }

    /// Unrestricted-style K (both spin channels, one pass per range
    /// tensor). Same `coeff`/`coeff_short` convention as build_k;
    /// `scratch_alpha`/`scratch_beta` are only touched when range-
    /// separated.
    #[allow(clippy::too_many_arguments)]
    pub fn build_k_unrestricted<M, K>(
        &self,
        d_alpha: &M,
        d_beta: &M,
        k_alpha: &mut K,
        k_beta: &mut K,
        scratch_alpha: &mut K,
        scratch_beta: &mut K,
        coeff: f64,
        coeff_short: f64,
    ) where
        M: MatrixTrait<f64>,
        K: MatrixMathMut<f64>,
    {
        let short_active = self.short.is_some() && coeff_short != 0.0;
        if coeff == 0.0 && !short_active {
            k_alpha.fill(0.0);
            k_beta.fill(0.0);
            return;
        }
        self.build_k_unrestricted_one(self.full_or_long, d_alpha, d_beta, k_alpha, k_beta, coeff);
        if let Some(short) = self.short {
            if coeff_short != 0.0 {
                self.build_k_unrestricted_one(short, d_alpha, d_beta, scratch_alpha, scratch_beta, coeff_short);
                k_alpha.add_in_place(scratch_alpha);
                k_beta.add_in_place(scratch_beta);
            }
        }
    }

    /// J and unrestricted K together, for EriBackend's unified call site
    /// (see its own doc comment for why that site wants one fused method
    /// name rather than two separate calls). A source that is not
    /// range-separated and wants exchange takes Aedelsten's fused
    /// J/K_alpha/K_beta builder: one sweep over the n^4 tensor instead of
    /// two, which is what limits a dense build. Everything else is build_j
    /// then build_k_unrestricted back to back, reusing `scratch_alpha` for
    /// both (safe -- build_j is fully done with it before
    /// build_k_unrestricted starts); a range-separated source would need a
    /// third scratch matrix to fuse per tensor.
    #[allow(clippy::too_many_arguments)]
    pub fn build_j_and_k_unrestricted<M, K>(
        &self,
        d_alpha: &M,
        d_beta: &M,
        d_total: &M,
        j_mat: &mut K,
        k_alpha: &mut K,
        k_beta: &mut K,
        scratch_alpha: &mut K,
        scratch_beta: &mut K,
        coeff: f64,
        coeff_short: f64,
    ) where
        M: MatrixTrait<f64>,
        K: MatrixMathMut<f64>,
    {
        if self.short.is_none() && coeff != 0.0 {
            fock_constructors::construct_j_and_k_unrestricted_stored(&self.view(self.full_or_long), d_alpha, d_beta, d_total, j_mat, k_alpha, k_beta, 1.0, coeff);
            return;
        }
        self.build_j(d_total, j_mat, scratch_alpha);
        self.build_k_unrestricted(d_alpha, d_beta, k_alpha, k_beta, scratch_alpha, scratch_beta, coeff, coeff_short);
    }
}

/// Direct (no stored ERI tensor) J/K source: each Fock build re-walks
/// Aedelsten's shell-quartet loop via `AedelstenContext::compute_fock_direct`,
/// through the context's direct builds (`compute_fock_direct_restricted`,
/// `_unrestricted`), which take the matrices as column-major
/// slices. Requires `ctx.set_shell_pairs`/`set_scratch`/`set_eri_data` to
/// have been called (the system's setup does), the same precondition those have.
///
/// Range-separated builds use a `FullRange` + `LongRange` pass pair, not `LongRange` + `ShortRange`: Ädelsten
/// evaluates the short range as full minus long range, running both Boys recursions, so a `ShortRange` pass costs
/// about a `FullRange` and a `LongRange` one together. `FullRange` + `LongRange` gets the identical J and K (see
/// build_j_and_k's doc comment for the algebra) for about 2/3 the Boys-recursion work, in the same two shell-quartet
/// walks.
///
/// `pairwise_threshold` is the direct builds' Cauchy-Schwarz pairwise screening; `None` screens nothing, so a Direct
/// build gives what the stored tensor gives, to rounding.
///
/// `threshold_scale` multiplies that threshold in the builds' density
/// screening only (1 by default): the pairs the Schwarz and overlap
/// thresholds removed when the ERI data was set up stay removed.
///
/// `pairwise_threshold` is the current Schwarz level; an iterative stage
/// moves it down to `final_threshold` (`set_screening_level`).
pub struct DirectEriSource<'a> {
    ctx: &'a aedelsten::AedelstenContext,
    omega: Option<f64>, // Some(omega) iff range-separated.
    pairwise_threshold: Option<f64>,
    final_threshold: Option<f64>,
    threshold_scale: f64,
    // Second-pass (LongRange) scratch, only touched when omega.is_some():
    // j_scratch absorbs that pass's J contribution (always built with
    // coeff_j=0.0 -- see build_j_and_k -- so it stays zero and is simply
    // discarded: the direct builds overwrite every output they are given).
    // Sized once at construction and reused for the whole SCF solve, same
    // pattern as RestrictedScratch/UnrestrictedScratch. k_scratch_beta
    // stays unused (and its n x n allocation wasted) for a restricted
    // source -- deliberately not worth a second struct just to avoid that.
    j_scratch: Matrix<f64>,
    k_scratch_alpha: Matrix<f64>,
    k_scratch_beta: Matrix<f64>,
}

impl<'a> DirectEriSource<'a> {
    /// Walks at `pairwise_threshold` until `set_screening_level` moves it towards `final_threshold` (not above it).
    pub fn new(ctx: &'a aedelsten::AedelstenContext, n: usize, omega: Option<f64>, pairwise_threshold: Option<f64>, final_threshold: Option<f64>) -> Self {
        DirectEriSource {
            ctx,
            omega,
            pairwise_threshold,
            final_threshold,
            threshold_scale: 1.0,
            j_scratch: Matrix::new(n, n),
            k_scratch_alpha: Matrix::new(n, n),
            k_scratch_beta: Matrix::new(n, n),
        }
    }

    /// Whether the exchange is range-separated (a long- and a short-range part).
    pub fn is_range_separated(&self) -> bool {
        self.omega.is_some()
    }

    /// The builds' screening threshold times `scale` from the next build on.
    pub fn set_threshold_scale(&mut self, scale: f64) {
        self.threshold_scale = scale;
    }

    fn build_threshold(&self) -> Option<f64> {
        self.pairwise_threshold.map(|t| t * self.threshold_scale)
    }

    /// The context and pairwise threshold, for walks this crate drives with its own accumulator (transform.rs).
    pub(crate) fn walk_setup(&self) -> (&'a aedelsten::AedelstenContext, Option<f64>) {
        (self.ctx, self.pairwise_threshold)
    }

    /// Restricted-style J and K, fused into one shell-quartet walk (two,
    /// full+long, if range-separated -- see this struct's doc comment for
    /// why full+long rather than long+short). The algebra for the
    /// range-separated case: K_short = K_full - K_long exactly (same
    /// linearity the Boys-function kernel itself already exploits), so
    ///   K = coeff*K_long + coeff_short*K_short
    ///     = coeff_short*K_full + (coeff - coeff_short)*K_long,
    /// and J = J_long + J_short = J_full needs no combining at all -- it's
    /// just read directly off the Full pass. A failed build panics with the library's reason (`build_failed`): the
    /// Fock builds of the solvers return no `Result`, and the SCF turns the panic into its error.
    pub fn build_j_and_k(&mut self, d: &Matrix<f64>, j_mat: &mut Matrix<f64>, k_mat: &mut Matrix<f64>, coeff: f64, coeff_short: f64) {
        let k_full_coeff = if self.omega.is_some() { coeff_short } else { coeff };
        let threshold = self.build_threshold();
        // Recorded per rank (the report crate): this is exactly the loop the MPI shell-pair-quartet
        // partition is splitting, so the per-rank spread in the final timing table is a direct read
        // on whether that partition is actually balanced.
        let span = instrumentation::span(crate::phases::DIRECT_FOCK_FULL);
        self.ctx
            .compute_fock_direct_restricted(
                d.get_data(), j_mat.get_data_mut(), k_mat.get_data_mut(), 1.0, k_full_coeff,
                aedelsten::ERIRangeOperator::FullRange, threshold,
            )
            .unwrap_or_else(|e| build_failed("direct Fock build (full range)", e));
        drop(span);
        if let Some(omega) = self.omega {
            let span = instrumentation::span(crate::phases::DIRECT_FOCK_LONG);
            self.ctx
                .compute_fock_direct_restricted(
                    d.get_data(), self.j_scratch.get_data_mut(), self.k_scratch_alpha.get_data_mut(), 0.0, coeff - coeff_short,
                    aedelsten::ERIRangeOperator::LongRange { omega }, threshold,
                )
                .unwrap_or_else(|e| build_failed("direct Fock build (long range)", e));
            drop(span);
            k_mat.add_in_place(&self.k_scratch_alpha);
        }
    }

    /// Unrestricted-style J/K_alpha/K_beta -- see build_j_and_k's doc
    /// comment for the full+long algebra (applied here per spin channel)
    /// and this module's doc comment for why
    /// fusing J with both spin channels' K (rather than mirroring
    /// EriSource's separate build_j/build_k_unrestricted calls) is the
    /// entire point of a direct build.
    #[allow(clippy::too_many_arguments)]
    pub fn build_j_and_k_unrestricted(
        &mut self,
        d_alpha: &Matrix<f64>,
        d_beta: &Matrix<f64>,
        d_total: &Matrix<f64>,
        j_mat: &mut Matrix<f64>,
        k_alpha: &mut Matrix<f64>,
        k_beta: &mut Matrix<f64>,
        coeff: f64,
        coeff_short: f64,
    ) {
        let k_full_coeff = if self.omega.is_some() { coeff_short } else { coeff };
        let threshold = self.build_threshold();
        // Recorded per rank, like build_j_and_k's.
        let span = instrumentation::span(crate::phases::DIRECT_FOCK_FULL);
        self.ctx
            .compute_fock_direct_unrestricted(
                d_alpha.get_data(), d_beta.get_data(), d_total.get_data(),
                j_mat.get_data_mut(), k_alpha.get_data_mut(), k_beta.get_data_mut(), 1.0, k_full_coeff,
                aedelsten::ERIRangeOperator::FullRange, threshold,
            )
            .unwrap_or_else(|e| build_failed("direct Fock build (full range)", e));
        drop(span);
        if let Some(omega) = self.omega {
            let span = instrumentation::span(crate::phases::DIRECT_FOCK_LONG);
            self.ctx
                .compute_fock_direct_unrestricted(
                    d_alpha.get_data(), d_beta.get_data(), d_total.get_data(),
                    self.j_scratch.get_data_mut(), self.k_scratch_alpha.get_data_mut(), self.k_scratch_beta.get_data_mut(),
                    0.0, coeff - coeff_short,
                    aedelsten::ERIRangeOperator::LongRange { omega }, threshold,
                )
                .unwrap_or_else(|e| build_failed("direct Fock build (long range)", e));
            drop(span);
            k_alpha.add_in_place(&self.k_scratch_alpha);
            k_beta.add_in_place(&self.k_scratch_beta);
        }
    }

    /// J and K of a density of any symmetry (`EriSource::build_j_and_k_general`), in one walk through the context's
    /// general builder (two, full+long, if range-separated: the algebra of `build_j_and_k`). A zero coefficient leaves
    /// that matrix zero.
    pub fn build_j_and_k_general(&mut self, d: &Matrix<f64>, j_mat: &mut Matrix<f64>, k_mat: &mut Matrix<f64>, coeff_j: f64, coeff: f64, coeff_short: f64) {
        let k_full_coeff = if self.omega.is_some() { coeff_short } else { coeff };
        let threshold = self.build_threshold();
        let span = instrumentation::span(crate::phases::DIRECT_FOCK_FULL);
        self.ctx
            .compute_fock_direct_general(
                d.get_data(), j_mat.get_data_mut(), k_mat.get_data_mut(), coeff_j, k_full_coeff,
                aedelsten::ERIRangeOperator::FullRange, threshold,
            )
            .unwrap_or_else(|e| build_failed("direct Fock build of a general density (full range)", e));
        drop(span);
        if let Some(omega) = self.omega {
            if coeff != coeff_short {
                let span = instrumentation::span(crate::phases::DIRECT_FOCK_LONG);
                self.ctx
                    .compute_fock_direct_general(
                        d.get_data(), self.j_scratch.get_data_mut(), self.k_scratch_alpha.get_data_mut(), 0.0, coeff - coeff_short,
                        aedelsten::ERIRangeOperator::LongRange { omega }, threshold,
                    )
                    .unwrap_or_else(|e| build_failed("direct Fock build of a general density (long range)", e));
                drop(span);
                k_mat.add_in_place(&self.k_scratch_alpha);
            }
        }
    }

    /// `build_j_and_k_general` of `n_mat` densities of `n x n` back to back in `d`, their J and K in the same places
    /// of `j` and `k`: the full range in one walk for all of them (the context's multi-density builder), the long
    /// range of a range-separated exchange one walk per density.
    #[allow(clippy::too_many_arguments)]
    pub fn build_j_and_k_general_multi(&mut self, n_mat: usize, d: &[f64], j: &mut [f64], k: &mut [f64], coeff_j: f64, coeff: f64, coeff_short: f64) {
        let k_full_coeff = if self.omega.is_some() { coeff_short } else { coeff };
        let threshold = self.build_threshold();
        let span = instrumentation::span(crate::phases::DIRECT_FOCK_FULL);
        self.ctx
            .compute_fock_direct_general_multi(d, j, k, n_mat, coeff_j, k_full_coeff, aedelsten::ERIRangeOperator::FullRange, threshold)
            .unwrap_or_else(|e| build_failed("direct Fock build of general densities (full range)", e));
        drop(span);
        if let Some(omega) = self.omega
            && coeff != coeff_short
        {
            let size = d.len() / n_mat;
            for (d, k) in d.chunks_exact(size).zip(k.chunks_exact_mut(size)) {
                let span = instrumentation::span(crate::phases::DIRECT_FOCK_LONG);
                self.ctx
                    .compute_fock_direct_general(
                        d, self.j_scratch.get_data_mut(), self.k_scratch_alpha.get_data_mut(), 0.0, coeff - coeff_short,
                        aedelsten::ERIRangeOperator::LongRange { omega }, threshold,
                    )
                    .unwrap_or_else(|e| build_failed("direct Fock build of a general density (long range)", e));
                drop(span);
                vector_math::add_scaled_in_place(k, self.k_scratch_alpha.get_data(), 1.0);
            }
        }
    }
}

/// Ends a direct Fock build that the library refused, with its reason; a scratch buffer too small names the setting
/// that raises it (the need depends on the basis's largest shells only).
fn build_failed(what: &str, error: aedelsten::AedelstenError) -> ! {
    match error {
        aedelsten::AedelstenError::Arena(_) => panic!("{what} failed: {error}; raise `integral-scratch` (`--integral-scratch`, in MiB)"),
        _ => panic!("{what} failed: {error}"),
    }
}

/// EriSource (Stored) and DirectEriSource (Direct) behind one interface for every Fock build. Both variants' methods
/// take `&mut self` even though EriSource's own methods only need `&self`; kept uniform across both match arms rather
/// than exposing the asymmetry to every caller. A Direct backend shares the context (its scratch is mutated through
/// a RefCell), which lets the polarizable-embedding induction use the context during the same Fock build.
pub enum EriBackend<'a> {
    Stored(EriSource<'a>),
    Direct(DirectEriSource<'a>),
}

impl<'a> EriBackend<'a> {
    /// Whether the exchange is range-separated (a long- and a short-range part).
    pub fn is_range_separated(&self) -> bool {
        match self {
            EriBackend::Stored(s) => s.is_range_separated(),
            EriBackend::Direct(d) => d.is_range_separated(),
        }
    }

    /// A Direct backend's pairwise screening threshold (unscaled), its current Schwarz level; `None` for a stored
    /// tensor or a Direct one that does not screen.
    pub fn pairwise_threshold(&self) -> Option<f64> {
        match self {
            EriBackend::Stored(_) => None,
            EriBackend::Direct(d) => d.pairwise_threshold,
        }
    }

    /// The current and the final Schwarz level of a Direct backend still above its final one; `None` once there, for
    /// a stored tensor, or without screening.
    pub fn screening_levels(&self) -> Option<(f64, f64)> {
        match self {
            EriBackend::Direct(DirectEriSource { pairwise_threshold: Some(current), final_threshold: Some(last), .. }) if current > last => Some((*current, *last)),
            _ => None,
        }
    }

    /// Whether the walks screen at the final Schwarz level (always for a stored tensor).
    pub fn at_final_screening(&self) -> bool {
        self.screening_levels().is_none()
    }

    /// A Direct backend's walks at the Schwarz `level` from the next build on, not below its final level.
    pub fn set_screening_level(&mut self, level: f64) {
        if let EriBackend::Direct(d) = self {
            d.pairwise_threshold = Some(d.final_threshold.map_or(level, |last| level.max(last)));
        }
    }

    /// A Direct backend's screening threshold times `scale` from the next build on (DirectEriSource's doc comment);
    /// a stored tensor has nothing to screen.
    pub fn set_threshold_scale(&mut self, scale: f64) {
        if let EriBackend::Direct(dr) = self {
            dr.set_threshold_scale(scale);
        }
    }

    /// J and K of a density of any symmetry: `J = coeff_j J[D]` (symmetric), K with `coeff` and `coeff_short` as in
    /// `build_j_and_k`, not symmetric for a non-symmetric D (`K[D]^T = K[D^T]`). A zero coefficient leaves that matrix
    /// zero. A Direct backend is one shell-quartet walk (two if range-separated).
    #[allow(clippy::too_many_arguments)]
    pub fn build_j_and_k_general(&mut self, d: &Matrix<f64>, j_mat: &mut Matrix<f64>, k_mat: &mut Matrix<f64>, scratch: &mut Matrix<f64>, coeff_j: f64, coeff: f64, coeff_short: f64) {
        match self {
            EriBackend::Stored(s) => s.build_j_and_k_general(d, j_mat, k_mat, scratch, coeff_j, coeff, coeff_short),
            EriBackend::Direct(dr) => dr.build_j_and_k_general(d, j_mat, k_mat, coeff_j, coeff, coeff_short),
        }
    }

    /// `build_j_and_k_general` of `n_mat` densities of `n x n` back to back in `d` (`n_mat n^2` doubles), their J and K
    /// in the same places of `j` and `k` (overwritten), `scratch` n x n. A Direct backend computes each integral batch
    /// once for all of them (one walk; a range-separated exchange's long range one walk per density), screening a
    /// batch only when no density needs it.
    #[allow(clippy::too_many_arguments)]
    pub fn build_j_and_k_general_multi(&mut self, n_mat: usize, d: &[f64], j: &mut [f64], k: &mut [f64], scratch: &mut Matrix<f64>, coeff_j: f64, coeff: f64, coeff_short: f64) {
        let n = scratch.rows();
        assert!(n_mat > 0 && d.len() == n_mat * n * n && j.len() == d.len() && k.len() == d.len(), "general densities, J and K: {n_mat} of {n} x {n} each");
        match self {
            EriBackend::Stored(s) => s.build_j_and_k_general_multi(n, d, j, k, scratch, coeff_j, coeff, coeff_short),
            EriBackend::Direct(dr) => dr.build_j_and_k_general_multi(n_mat, d, j, k, coeff_j, coeff, coeff_short),
        }
    }

    /// Restricted J and K of `d` (see `EriSource::build_j_and_k` for `coeff` and `coeff_short`).
    pub fn build_j_and_k(&mut self, d: &Matrix<f64>, j_mat: &mut Matrix<f64>, k_mat: &mut Matrix<f64>, scratch: &mut Matrix<f64>, coeff: f64, coeff_short: f64) {
        match self {
            EriBackend::Stored(s) => s.build_j_and_k(d, j_mat, k_mat, scratch, coeff, coeff_short),
            EriBackend::Direct(dr) => dr.build_j_and_k(d, j_mat, k_mat, coeff, coeff_short),
        }
    }

    /// Unrestricted J and K_alpha, K_beta (see `EriSource::build_j_and_k_unrestricted`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_j_and_k_unrestricted(
        &mut self,
        d_alpha: &Matrix<f64>,
        d_beta: &Matrix<f64>,
        d_total: &Matrix<f64>,
        j_mat: &mut Matrix<f64>,
        k_alpha: &mut Matrix<f64>,
        k_beta: &mut Matrix<f64>,
        scratch_alpha: &mut Matrix<f64>,
        scratch_beta: &mut Matrix<f64>,
        coeff: f64,
        coeff_short: f64,
    ) {
        match self {
            EriBackend::Stored(s) => {
                s.build_j_and_k_unrestricted(d_alpha, d_beta, d_total, j_mat, k_alpha, k_beta, scratch_alpha, scratch_beta, coeff, coeff_short)
            }
            EriBackend::Direct(dr) => dr.build_j_and_k_unrestricted(d_alpha, d_beta, d_total, j_mat, k_alpha, k_beta, coeff, coeff_short),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 6;

    /// An integral with the full 8-fold symmetry of a real ERI, deterministic but structureless.
    fn eri_value(a: usize, b: usize, c: usize, d: usize, salt: f64) -> f64 {
        let pair = |x: usize, y: usize| {
            let (hi, lo) = if x >= y { (x, y) } else { (y, x) };
            hi * (hi + 1) / 2 + lo
        };
        let (p, q) = (pair(a, b), pair(c, d));
        let (hi, lo) = if p >= q { (p, q) } else { (q, p) };
        ((hi * 131 + lo * 17) as f64 + salt).sin() * 0.5
    }

    fn dense(salt: f64) -> Box<[f64]> {
        let mut g = vec![0.0; N * N * N * N];
        for d in 0..N {
            for c in 0..N {
                for b in 0..N {
                    for a in 0..N {
                        g[a + N * (b + N * (c + N * d))] = eri_value(a, b, c, d, salt);
                    }
                }
            }
        }
        g.into_boxed_slice()
    }

    // Leaked so the test sources can borrow them for 'static; a few KB per test.
    fn source(range_separated: bool) -> EriSource<'static> {
        let make = |salt| -> &'static [f64] { Box::leak(dense(salt)) };
        EriSource::new(N, make(0.0), range_separated.then(|| make(1.5)))
    }

    fn density(salt: usize, symmetric: bool) -> Matrix<f64> {
        let mut d = Matrix::<f64>::new(N, N);
        for i in 0..N {
            for j in 0..N {
                let (r, c) = if symmetric && j < i { (j, i) } else { (i, j) };
                d[(i, j)] = 0.25 * (((r * 7 + c * 3 + salt) % 11) as f64) - 0.9 + 0.05 * (r as f64) - 0.11 * (c as f64);
            }
        }
        d
    }

    fn close(label: &str, x: &Matrix<f64>, y: &Matrix<f64>) {
        for i in 0..N {
            for j in 0..N {
                assert!((x[(i, j)] - y[(i, j)]).abs() < 1e-10, "{label} at ({i},{j}): {} vs {}", x[(i, j)], y[(i, j)]);
            }
        }
    }

    fn zero() -> Matrix<f64> {
        Matrix::<f64>::new(N, N)
    }

    #[test]
    fn the_general_j_and_k_of_a_nonsymmetric_density_match_the_explicit_sums() {
        let d = density(3, false);
        for range_separated in [false, true] {
            let src = source(range_separated);
            let (mut j, mut k, mut scratch) = (zero(), zero(), zero());
            src.build_j_and_k_general(&d, &mut j, &mut k, &mut scratch, 2.0, -1.0, -0.4);
            // J[a,b] = sum_cd D[c,d] (ab|cd) over the full operator (long + short); K[a,c] = sum_bd D[b,d] (ab|cd),
            // long-range (or full) and short-range parts scaled separately.
            let (mut j_reference, mut k_reference) = (zero(), zero());
            for a in 0..N {
                for c in 0..N {
                    let (mut j_sum, mut k_sum) = (0.0, 0.0);
                    for b in 0..N {
                        for e in 0..N {
                            let long = eri_value(a, b, c, e, 0.0);
                            let short = if range_separated { eri_value(a, b, c, e, 1.5) } else { 0.0 };
                            k_sum += d[(b, e)] * (-1.0 * long - 0.4 * short);
                            let (long, short) = (eri_value(a, c, b, e, 0.0), if range_separated { eri_value(a, c, b, e, 1.5) } else { 0.0 });
                            j_sum += d[(b, e)] * 2.0 * (long + short);
                        }
                    }
                    j_reference[(a, c)] = j_sum;
                    k_reference[(a, c)] = k_sum;
                }
            }
            close(&format!("general J vs explicit sum (range separated: {range_separated})"), &j, &j_reference);
            close(&format!("general K vs explicit sum (range separated: {range_separated})"), &k, &k_reference);
        }
    }

    #[test]
    fn the_general_build_agrees_with_the_symmetric_one_for_a_symmetric_density() {
        let d = density(5, true);
        let src = source(true);
        let (mut j_general, mut general, mut j_symmetric, mut symmetric, mut scratch) = (zero(), zero(), zero(), zero(), zero());
        src.build_j_and_k_general(&d, &mut j_general, &mut general, &mut scratch, 1.0, -0.5, -0.2);
        src.build_j_and_k(&d, &mut j_symmetric, &mut symmetric, &mut scratch, -0.5, -0.2);
        close("general vs symmetric J", &j_general, &j_symmetric);
        close("general vs symmetric K", &general, &symmetric);
    }

    #[test]
    fn the_general_k_of_a_nonsymmetric_density_really_is_not_symmetric_and_transposes_with_the_density() {
        let d = density(2, false);
        let d_t = {
            let mut t = zero();
            for i in 0..N {
                for j in 0..N {
                    t[(i, j)] = d[(j, i)];
                }
            }
            t
        };
        let src = source(false);
        let (mut j, mut k, mut k_of_transpose, mut scratch) = (zero(), zero(), zero(), zero());
        src.build_j_and_k_general(&d, &mut j, &mut k, &mut scratch, 0.0, 1.0, 0.0);
        src.build_j_and_k_general(&d_t, &mut j, &mut k_of_transpose, &mut scratch, 0.0, 1.0, 0.0);
        let mut k_t = zero();
        let mut asymmetry = 0.0_f64;
        for i in 0..N {
            for j in 0..N {
                k_t[(i, j)] = k[(j, i)];
                asymmetry = asymmetry.max((k[(i, j)] - k[(j, i)]).abs());
            }
        }
        assert!(asymmetry > 1e-3, "K of a nonsymmetric density came out symmetric ({asymmetry})");
        close("K[D]^T vs K[D^T]", &k_t, &k_of_transpose);
    }

    #[test]
    fn zero_coefficients_skip_the_general_j_and_k() {
        let src = source(false);
        let (mut j, mut k, mut scratch) = (density(2, false), density(1, false), zero());
        src.build_j_and_k_general(&density(4, false), &mut j, &mut k, &mut scratch, 0.0, 0.0, 0.0);
        close("skipped J", &j, &zero());
        close("skipped K", &k, &zero());
    }

    // The fused unrestricted path against the two separate builds it replaces.
    #[test]
    fn the_fused_unrestricted_build_matches_the_separate_j_and_k_builds() {
        let (d_alpha, d_beta) = (density(0, true), density(6, true));
        let mut d_total = zero();
        for i in 0..N {
            for j in 0..N {
                d_total[(i, j)] = d_alpha[(i, j)] + d_beta[(i, j)];
            }
        }
        let src = source(false);
        let (mut j_fused, mut ka_fused, mut kb_fused) = (zero(), zero(), zero());
        let (mut s_a, mut s_b) = (zero(), zero());
        src.build_j_and_k_unrestricted(&d_alpha, &d_beta, &d_total, &mut j_fused, &mut ka_fused, &mut kb_fused, &mut s_a, &mut s_b, -1.0, 0.0);

        let (mut j_ref, mut ka_ref, mut kb_ref) = (zero(), zero(), zero());
        src.build_j(&d_total, &mut j_ref, &mut s_a);
        src.build_k_unrestricted(&d_alpha, &d_beta, &mut ka_ref, &mut kb_ref, &mut s_a, &mut s_b, -1.0, 0.0);
        close("fused J", &j_fused, &j_ref);
        close("fused K_alpha", &ka_fused, &ka_ref);
        close("fused K_beta", &kb_fused, &kb_ref);
    }
}
