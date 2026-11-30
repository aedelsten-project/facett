// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Unrestricted (spin-polarized) Fock-builder state and per-iteration Fock build, called by the solver through
// scf/state.rs; scf/restricted.rs is the closed-shell sibling.

use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut};

use aedelsten::arrays::matrix::Factor;

use integrals::EriBackend;
use hdf5::{Checkpointer, RestartBlock};
use orbitals::{column_dot_products, density_from_coefficients_into};
use crate::optimizer::SpinOrbitals;
use xc::ExchangeMixing;
use xc::UnrestrictedXc;
use crate::incremental::{Incremental, IncrementalSettings};
use crate::induction::Induction;
use crate::symmetry::FockSymmetry;

/// The unrestricted Fock builder, as `RestrictedState` with a block per spin.
pub struct UnrestrictedState<'a> {
    x: Matrix<f64>,
    x_t: Matrix<f64>,
    h_core: &'a Matrix<f64>,
    eris: EriBackend<'a>,
    scalar_energy: f64,
    verbosity: i32,
    /// The alpha AO orbitals of the last build, captured on every call as RestrictedState's: whatever is here when
    /// the solver returns is the converged result (`FockBuilderState::into_converged` reads it). Each of these doubles
    /// as the build's working buffer for the AO orbitals of its spin.
    pub converged_orbitals_ao: Matrix<f64>,
    /// The alpha occupations of the last build.
    pub converged_occupations: Box<[f64]>,
    /// The beta orbitals of the last build (AO).
    pub converged_orbitals_beta_ao: Matrix<f64>,
    /// The beta occupations of the last build.
    pub converged_occupations_beta: Box<[f64]>,
    // The orbitals of the last Fock build in the solver's orthonormal basis (ndim x ndim), for
    // natural_orbitals: the total density is formed from these directly, which needs no overlap
    // matrix. A memcpy per build.
    last_orbitals_orth_alpha: Matrix<f64>,
    last_orbitals_orth_beta: Matrix<f64>,
    scratch: UnrestrictedScratch,
    // See RestrictedState::checkpoint's doc comment.
    checkpoint: Option<Checkpointer>,
    // See RestrictedState::xc's doc comment.
    xc: Option<UnrestrictedXc<'a>>,
    // Some when the context has polarizable embedding set up -- see RestrictedState::induction.
    induction: Option<Induction<'a>>,
    // See RestrictedState::symmetry.
    symmetry: Option<FockSymmetry<'a>>,
    // See RestrictedState::incremental.
    incremental: Option<Incremental>,
}

// Same purpose as RestrictedScratch (see its doc comment): everything
// unrestricted_fock_build needs beyond the converged_* fields above, reused
// across iterations instead of allocated fresh each call. c_ao_t/c_scaled
// are shared scratch for both spin channels -- each is fully overwritten
// before being read within a single density_from_coefficients_into call,
// so reusing the same buffer for alpha and then beta within one Fock build
// is safe.
struct UnrestrictedScratch {
    c_ao_t: Matrix<f64>,         // ndim x n
    c_scaled: Matrix<f64>,       // n x ndim
    p_alpha: Matrix<f64>,        // n x n
    p_beta: Matrix<f64>,         // n x n
    p_total: Matrix<f64>,        // n x n
    j: Matrix<f64>,              // n x n
    k_alpha: Matrix<f64>,        // n x n
    k_beta: Matrix<f64>,         // n x n
    // Only touched when eris.is_range_separated() -- see RestrictedScratch's
    // range_scratch for the single-buffer version of this comment;
    // unrestricted needs two (alpha, beta), reused sequentially first for
    // J's short-range term (range_scratch_a alone) then for K's.
    range_scratch_a: Matrix<f64>,
    range_scratch_b: Matrix<f64>,
    fock_alpha_ao: Matrix<f64>,  // n x n
    fock_beta_ao: Matrix<f64>,   // n x n
    intermediate: Matrix<f64>,   // n x ndim, reused for alpha then beta
    v_ind: Matrix<f64>,          // n x n, the induction operator (only touched with polarizable embedding)
}

impl UnrestrictedScratch {
    fn new(n: usize, ndim: usize) -> Self {
        UnrestrictedScratch {
            c_ao_t: Matrix::new(ndim, n),
            c_scaled: Matrix::new(n, ndim),
            p_alpha: Matrix::new(n, n),
            p_beta: Matrix::new(n, n),
            p_total: Matrix::new(n, n),
            j: Matrix::new(n, n),
            k_alpha: Matrix::new(n, n),
            k_beta: Matrix::new(n, n),
            range_scratch_a: Matrix::new(n, n),
            range_scratch_b: Matrix::new(n, n),
            fock_alpha_ao: Matrix::new(n, n),
            fock_beta_ao: Matrix::new(n, n),
            intermediate: Matrix::new(n, ndim),
            v_ind: Matrix::new(n, n),
        }
    }
}

impl<'a> UnrestrictedState<'a> {
    /// `incremental_builds` as in RestrictedState::new.
    #[allow(clippy::too_many_arguments)]
    pub fn new(n: usize, x: Matrix<f64>, h_core: &'a Matrix<f64>, eris: EriBackend<'a>, scalar_energy: f64, verbosity: i32, xc: Option<UnrestrictedXc<'a>>, induction: Option<&'a aedelsten::AedelstenContext>, incremental_builds: IncrementalSettings) -> Self {
        let ndim = x.cols();
        let x_t = x.transpose();
        let incremental = (matches!(eris, EriBackend::Direct(_)) && incremental_builds.interval >= 2).then(|| Incremental::new(n, 2, incremental_builds));
        UnrestrictedState {
            x,
            x_t,
            h_core,
            eris,
            scalar_energy,
            verbosity,
            converged_orbitals_ao: Matrix::<f64>::new(n, ndim),
            converged_occupations: vec![0.0; ndim].into_boxed_slice(),
            converged_orbitals_beta_ao: Matrix::<f64>::new(n, ndim),
            converged_occupations_beta: vec![0.0; ndim].into_boxed_slice(),
            last_orbitals_orth_alpha: Matrix::<f64>::new(ndim, ndim),
            last_orbitals_orth_beta: Matrix::<f64>::new(ndim, ndim),
            scratch: UnrestrictedScratch::new(n, ndim),
            checkpoint: None,
            xc,
            induction: induction.map(Induction::new),
            symmetry: None,
            incremental,
        }
    }

    /// With polarizable embedding, the induction operator and energy of the last build (`None` without it).
    pub(crate) fn last_induction(&self) -> Option<(&Matrix<f64>, f64)> {
        self.induction.as_ref().map(|induction| (&self.scratch.v_ind, induction.energy()))
    }

    pub(crate) fn induction(&self) -> Option<&Induction<'a>> {
        self.induction.as_ref()
    }

    pub(crate) fn induction_mut(&mut self) -> Option<&mut Induction<'a>> {
        self.induction.as_mut()
    }

    /// Average every Fock matrix (both spins) over the context's point group (see scf/symmetry.rs).
    pub(crate) fn set_symmetry(&mut self, symmetry: FockSymmetry<'a>) {
        self.symmetry = Some(symmetry);
    }
}

impl UnrestrictedState<'_> {
    pub(crate) fn symmetry(&self) -> Option<&FockSymmetry<'_>> {
        self.symmetry.as_ref()
    }

    /// Writes the raw restart file every few builds through `checkpoint`.
    pub fn set_checkpoint(&mut self, checkpoint: Checkpointer) {
        self.checkpoint = Some(checkpoint);
    }

    /// The Schwarz level of the builds after a best entry of largest error `measure` (`state::screening_step`), the
    /// next build full when it moved.
    pub(crate) fn screening_step(&mut self, measure: f64, convergence: f64, k: f64) -> Option<(f64, f64)> {
        let moved = crate::state::screening_step(&mut self.eris, measure, convergence, k);
        if moved.is_some() {
            self.request_full_build();
        }
        moved
    }

    /// The builds at the final Schwarz level for a probe, the next one full: the level left (`None` at the final one).
    pub(crate) fn screening_probe(&mut self) -> Option<f64> {
        let (current, last) = self.eris.screening_levels()?;
        self.eris.set_screening_level(last);
        self.request_full_build();
        Some(current)
    }

    /// The builds back at the Schwarz `level` after a probe, the next one full.
    pub(crate) fn screening_return(&mut self, level: f64) {
        self.eris.set_screening_level(level);
        self.request_full_build();
    }

    /// Whether the builds screen at the final Schwarz level.
    pub(crate) fn at_final_screening(&self) -> bool {
        self.eris.at_final_screening()
    }

    pub(crate) fn is_incremental(&self) -> bool {
        self.incremental.is_some()
    }

    /// The next Fock build is full (incremental builds only).
    pub(crate) fn request_full_build(&mut self) {
        if let Some(incremental) = self.incremental.as_mut() {
            incremental.request_full();
        }
    }

    /// The next build exact: full, its dipoles at the final threshold.
    pub(crate) fn request_exact_next(&mut self) {
        self.request_full_build();
        if let Some(induction) = self.induction.as_mut() {
            induction.request_exact_next();
        }
    }

    /// Whether the last Fock build was exact: full (or with stored ERIs), its dipoles at the final threshold.
    pub(crate) fn last_build_exact(&self) -> bool {
        self.incremental.as_ref().is_none_or(Incremental::last_exact) && self.induction.as_ref().is_none_or(Induction::last_exact)
    }

    pub(crate) fn exact_from_next(&self) -> bool {
        self.incremental.as_ref().is_none_or(Incremental::exact_from_next) && self.induction.as_ref().is_none_or(Induction::exact_from_next)
    }

    /// Fock builds may be incremental and the dipoles guided by the error again, the next build exact.
    pub(crate) fn allow_incremental(&mut self) {
        if let Some(incremental) = self.incremental.as_mut() {
            incremental.allow_incremental();
        }
        if let Some(induction) = self.induction.as_mut() {
            induction.allow_inexact();
        }
    }

    /// Every Fock build from the next on is exact.
    pub(crate) fn request_exact(&mut self) {
        if let Some(incremental) = self.incremental.as_mut() {
            incremental.request_exact();
        }
        if let Some(induction) = self.induction.as_mut() {
            induction.request_exact();
        }
    }

    /// The alpha AO-basis Fock matrix of the last build -- see RestrictedState::fock_ao.
    pub fn fock_alpha_ao(&self) -> &Matrix<f64> {
        &self.scratch.fock_alpha_ao
    }

    /// The beta AO-basis Fock matrix of the last build.
    pub fn fock_beta_ao(&self) -> &Matrix<f64> {
        &self.scratch.fock_beta_ao
    }

    /// The natural orbitals of the last Fock build's total density, most occupied first: the
    /// eigenvectors of P = Ca n_a Ca^T + Cb n_b Cb^T, formed in the orthonormal basis (where the
    /// eigenproblem is an ordinary one) and carried back to the AO basis through X. Occupations are
    /// the eigenvalues (0 to 2); "energies" are c^T F c with F the spin-averaged Fock matrix, which
    /// is what they can mean for orbitals that are eigenfunctions of no single Fock operator.
    pub fn natural_orbitals(&mut self) -> SpinOrbitals {
        let (n, ndim) = (self.x.rows(), self.x.cols());

        // P_spin = (C sqrt(n)) (C sqrt(n))^T, for each spin, summed.
        let mut p = Matrix::<f64>::new(ndim, ndim);
        let mut p_beta = Matrix::<f64>::new(ndim, ndim);
        for (c, occupations, out) in [
            (&self.last_orbitals_orth_alpha, &self.converged_occupations, &mut p),
            (&self.last_orbitals_orth_beta, &self.converged_occupations_beta, &mut p_beta),
        ] {
            let mut w = c.clone();
            for (j, &occupation) in occupations.iter().enumerate() {
                let scale = occupation.max(0.0).sqrt();
                for v in w.get_col_mut(j) {
                    *v *= scale;
                }
            }
            let w_t = w.transpose();
            w.matmul_prealloc(&w_t, out);
        }
        p.add_in_place(&p_beta);

        // dsyev returns ascending eigenvalues; natural orbitals are listed most occupied first.
        let (eigenvalues, eigenvectors) = p.eigenvectors();
        let mut u = Matrix::<f64>::new(ndim, ndim);
        let mut occupations = vec![0.0; ndim];
        for k in 0..ndim {
            let source = ndim - 1 - k;
            u.get_col_mut(k).copy_from_slice(eigenvectors.get_col(source));
            occupations[k] = eigenvalues[source];
        }

        // Most natural occupations are exactly 2 or 0, large degenerate sets the diagonalization mixes arbitrarily
        // (across irreps too, so they could not be labelled): within each, pseudo-canonical in the spin-averaged Fock
        // matrix, lowest energy first.
        let mut f_average = self.scratch.fock_alpha_ao.clone();
        f_average.add_in_place(&self.scratch.fock_beta_ao);
        f_average.scale_in_place(0.5);
        let f_orthonormal = self.x_t.matmul(&f_average.matmul(&self.x));
        orbitals::pseudo_canonical_within_degenerate(&occupations, &mut u, &f_orthonormal);

        let mut orbitals = Matrix::<f64>::new(n, ndim);
        self.x.matmul_prealloc(&u, &mut orbitals);

        f_average.matmul_prealloc(&orbitals, &mut self.scratch.intermediate);
        let energies = column_dot_products(&orbitals, &self.scratch.intermediate);

        SpinOrbitals { orbitals, occupations: occupations.into_boxed_slice(), energies, labels: None }
    }
}

/// The energy of the alpha and beta densities of `orbitals` (orthonormal basis, `ndim x ndim` each) with
/// `occupations`, and their Fock matrices in the orthonormal basis into `fock`.
pub fn unrestricted_fock_build(s: &mut UnrestrictedState<'_>, orbitals: &[Matrix<f64>], occupations: &[Vec<f64>], fock: &mut [Matrix<f64>]) -> f64 {
    let (orbitals_alpha, orbitals_beta) = (&orbitals[0], &orbitals[1]);
    let (occ_alpha, occ_beta) = (occupations[0].as_slice(), occupations[1].as_slice());

    s.last_orbitals_orth_alpha.get_data_mut().copy_from_slice(orbitals_alpha.get_data());
    s.last_orbitals_orth_beta.get_data_mut().copy_from_slice(orbitals_beta.get_data());

    // Both spin blocks captured -- see UnrestrictedState's doc comment.
    s.x.matmul_prealloc(orbitals_alpha, &mut s.converged_orbitals_ao);
    s.converged_occupations.copy_from_slice(occ_alpha);
    s.x.matmul_prealloc(orbitals_beta, &mut s.converged_orbitals_beta_ao);
    s.converged_occupations_beta.copy_from_slice(occ_beta);

    // c_scaled/c_ao_t are shared scratch, safe to reuse for alpha and then
    // beta within this one call -- see density_from_coefficients_into's and
    // UnrestrictedScratch's doc comments.
    // With a point group the solver's orbitals are not projected: the densities are checked instead (scf/symmetry.rs).
    density_from_coefficients_into(
        &s.converged_orbitals_ao, occ_alpha,
        &mut s.scratch.c_scaled, &mut s.scratch.c_ao_t, &mut s.scratch.p_alpha,
    );
    density_from_coefficients_into(
        &s.converged_orbitals_beta_ao, occ_beta,
        &mut s.scratch.c_scaled, &mut s.scratch.c_ao_t, &mut s.scratch.p_beta,
    );

    s.scratch.p_total.get_data_mut().copy_from_slice(s.scratch.p_alpha.get_data());
    s.scratch.p_total.add_in_place(&s.scratch.p_beta);
    // With a point group, each spin's density must be totally symmetric for the averaged Fock matrices to belong to
    // it (scf/symmetry.rs): a partly filled degenerate shell ends the solve here, in its first build.
    if let Some(symmetry) = s.symmetry.as_mut() {
        symmetry.check_build_density(&s.scratch.p_alpha, "alpha ");
        symmetry.check_build_density(&s.scratch.p_beta, "beta ");
    }

    // Coulomb is +1.0 against the total density, same as restricted (see
    // EriSource::build_j). Exchange is -1.0 (not -0.5): Pa/Pb are per-spin
    // densities, already single-counted, so there's no double-occupation
    // factor to correct for. Scaled
    // by this functional's exact-exchange mixing -- see
    // restricted_fock_build's identical comment on the same computation.
    let (coeff, coeff_short) = match s.xc.as_ref().map(|xc| xc.exchange_mixing()) {
        // Full-range exchange is the long- and the short-range part at one coefficient: a source that holds the ERIs
        // range-split (a range-separated functional elsewhere in the job) sums them.
        None => (1.0, 1.0),
        Some(ExchangeMixing::Global(f)) => (f, f),
        Some(ExchangeMixing::RangeSeparated { coeff_long, coeff_short, .. }) => (coeff_long, coeff_short),
    };
    // Fused into one call (rather than build_j then build_k_unrestricted
    // separately) so a Direct backend only walks the shell-quartet loop
    // once for J+K_alpha+K_beta together -- see EriBackend's and
    // DirectEriSource::build_j_and_k_unrestricted's doc comments. A Stored
    // backend reads its tensor twice, internally.
    // Incremental: as in restricted_fock_build, per spin.
    let incremental = s.incremental.as_mut().is_some_and(|incremental| incremental.begin(&[&s.scratch.p_alpha, &s.scratch.p_beta]));
    let span = s.incremental.as_ref().map(|_| instrumentation::span(if incremental { crate::phases::FOCK_INCREMENTAL } else { crate::phases::FOCK_FULL }));
    if let Some(changes) = s.incremental.as_ref() {
        s.eris.set_threshold_scale(changes.threshold_scale());
    }
    let (d_alpha, d_beta, d_total) = match s.incremental.as_ref() {
        Some(changes) if incremental => (changes.density_change(0), changes.density_change(1), changes.total_change()),
        _ => (&s.scratch.p_alpha, &s.scratch.p_beta, &s.scratch.p_total),
    };
    s.eris.build_j_and_k_unrestricted(
        d_alpha, d_beta, d_total,
        &mut s.scratch.j, &mut s.scratch.k_alpha, &mut s.scratch.k_beta,
        &mut s.scratch.range_scratch_a, &mut s.scratch.range_scratch_b,
        -1.0 * coeff, -1.0 * coeff_short,
    );
    if let Some(incremental) = s.incremental.as_mut() {
        incremental.finish(&[&s.scratch.p_alpha, &s.scratch.p_beta], &mut s.scratch.j, &mut [&mut s.scratch.k_alpha, &mut s.scratch.k_beta]);
    }
    drop(span);

    s.scratch.fock_alpha_ao.get_data_mut().copy_from_slice(s.h_core.get_data());
    s.scratch.fock_alpha_ao.add_in_place(&s.scratch.j);
    s.scratch.fock_alpha_ao.add_in_place(&s.scratch.k_alpha);
    s.scratch.fock_beta_ao.get_data_mut().copy_from_slice(s.h_core.get_data());
    s.scratch.fock_beta_ao.add_in_place(&s.scratch.j);
    s.scratch.fock_beta_ao.add_in_place(&s.scratch.k_beta);

    // DFT exchange-correlation, if requested -- see restricted_fock_build's
    // comment on the same call.
    let exc = match s.xc.as_mut() {
        Some(xc) => xc.accumulate(&s.scratch.p_alpha, &s.scratch.p_beta, &mut s.scratch.fock_alpha_ao, &mut s.scratch.fock_beta_ao),
        None => 0.0,
    };

    // Polarizable embedding -- see restricted_fock_build's comment on the same
    // call. The induced dipoles are driven by the TOTAL (charge) density, and
    // the resulting operator acts identically on both spin channels.
    let induction_energy = match s.induction.as_mut() {
        Some(induction) => {
            let energy = induction.compute(s.scratch.p_total.get_data(), s.scratch.v_ind.get_data_mut());
            s.scratch.fock_alpha_ao.add_in_place(&s.scratch.v_ind);
            s.scratch.fock_beta_ao.add_in_place(&s.scratch.v_ind);
            energy
        }
        None => 0.0,
    };

    // Energy terms -- same symmetric-matrix dot-product-as-trace shortcut
    // as the restricted path (see restricted_fock_build's comment).
    let one_electron_energy = s.h_core.frobenius_inner(&s.scratch.p_total);
    s.scratch.k_alpha.add_in_place(&s.scratch.j); // k_alpha now holds J+K_alpha
    s.scratch.k_beta.add_in_place(&s.scratch.j);  // k_beta now holds J+K_beta
    let two_electron_energy = 0.5 * (
        s.scratch.k_alpha.frobenius_inner(&s.scratch.p_alpha)
        + s.scratch.k_beta.frobenius_inner(&s.scratch.p_beta)
    );
    // fock_alpha_ao and fock_beta_ao are complete (J, K, Vxc, V_ind): averaged over the point group, once per build
    // (see restricted_fock_build).
    if let Some(symmetry) = s.symmetry.as_mut() {
        symmetry.clean(&mut s.scratch.fock_alpha_ao);
        symmetry.clean(&mut s.scratch.fock_beta_ao);
    }
    let energy = one_electron_energy + two_electron_energy + s.scalar_energy + exc + induction_energy;

    if s.verbosity >= 10 {
        report::say!("One-electron energy  {:.10}", one_electron_energy);
        report::say!("Two-electron energy  {:.10}", two_electron_energy);
        report::say!("Nuclear repulsion + AIMP/multipole energy  {:.10}", s.scalar_energy);
        report::say!("Induction energy  {:.10}", induction_energy);
        report::say!("Total energy    {:.10}", energy);
    }

    // Fock in the orthonormal basis for each spin, written straight into the solver's matrices. intermediate is
    // reused for alpha and then beta: matmul_prealloc overwrites it in full before x_t.matmul_prealloc reads it.
    let (fock_alpha, fock_beta) = fock.split_at_mut(1);
    s.scratch.fock_alpha_ao.matmul_prealloc(&s.x, &mut s.scratch.intermediate);
    s.x_t.matmul_prealloc(&s.scratch.intermediate, &mut fock_alpha[0]);
    s.scratch.fock_beta_ao.matmul_prealloc(&s.x, &mut s.scratch.intermediate);
    s.x_t.matmul_prealloc(&s.scratch.intermediate, &mut fock_beta[0]);

    if let Some(checkpoint) = s.checkpoint.as_mut() {
        checkpoint.tick(energy, &[
            RestartBlock { orbitals: &s.converged_orbitals_ao, occupations: &s.converged_occupations },
            RestartBlock { orbitals: &s.converged_orbitals_beta_ao, occupations: &s.converged_occupations_beta },
        ]);
    }

    energy
}
