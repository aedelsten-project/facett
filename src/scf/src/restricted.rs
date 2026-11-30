// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Restricted (closed-shell) Fock-builder state and per-iteration Fock build, called by the solver through
// scf/state.rs; scf/unrestricted.rs is the spin-polarized sibling.

use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut};

use aedelsten::arrays::matrix::Factor;

use integrals::EriBackend;
use hdf5::{Checkpointer, RestartBlock};
use orbitals::density_from_coefficients_into;
use xc::ExchangeMixing;
use xc::RestrictedXc;
use crate::incremental::{Incremental, IncrementalSettings};
use crate::induction::Induction;
use crate::symmetry::FockSymmetry;

/// The restricted Fock builder: the orthonormalizer, the scratch, what a build adds (exchange-correlation,
/// induction, the point group's averaging, incremental builds), and the orbitals of its last build.
pub struct RestrictedState<'a> {
    x: Matrix<f64>,      // n x ndim
    x_t: Matrix<f64>,    // ndim x n, cached since X is fixed for the whole solve
    h_core: &'a Matrix<f64>, // n x n
    eris: EriBackend<'a>,
    scalar_energy: f64,
    verbosity: i32,
    /// The AO orbitals of the last build (n x ndim), captured on every call: the solver's last build is of its result,
    /// so whatever is here when it returns is the converged result (`FockBuilderState::into_converged` reads it).
    pub converged_orbitals_ao: Matrix<f64>, // n x ndim
    /// The occupations of the last build (ndim).
    pub converged_occupations: Box<[f64]>,  // ndim
    // Every other per-iteration working matrix -- sized once here, at
    // construction, and reused in place by every build
    // for the rest of the solve. See RestrictedScratch's own comment.
    scratch: RestrictedScratch,
    // Writes the raw restart file every few Fock builds -- see hdf5::Checkpointer. None on
    // ranks other than the root.
    checkpoint: Option<Checkpointer>,
    // None for plain Hartree-Fock; Some for a DFT functional -- see
    // xc/restricted.rs. Owns its own grid/AO-on-grid data and per-iteration
    // scratch, entirely separate from the HF scratch above.
    xc: Option<RestrictedXc<'a>>,
    // Some when the context has polarizable embedding set up (see
    // AedelstenContext::set_polarization): the induced dipoles depend on the
    // density, so their operator and energy are part of every Fock build (scf/induction.rs); the operator of the
    // last build is `scratch.v_ind`.
    induction: Option<Induction<'a>>,
    // Some with a point group: the Fock matrix averaged over it in every build (see scf/symmetry.rs).
    symmetry: Option<FockSymmetry<'a>>,
    // Some with direct ERIs and a full build less often than every build: J and K of the density's change (see
    // scf/incremental.rs).
    incremental: Option<Incremental>,
}

// Working matrices restricted_fock_build needs but doesn't otherwise keep
// around, held here so a multi-hundred-iteration SCF solve doesn't
// allocate/free P, J, K, etc. on every single Fock build -- the SCF loop is
// exactly the hot path where that would show up. Every field is written in
// full before it's read each call (via matmul_prealloc, transpose_prealloc,
// or an explicit get_data_mut().copy_from_slice(...)), so reusing the same
// backing memory across iterations is safe: nothing here depends on what a
// previous call left behind.
struct RestrictedScratch {
    c_ao_t: Matrix<f64>,       // ndim x n, transpose of converged_orbitals_ao
    c_scaled: Matrix<f64>,     // n x ndim, converged_orbitals_ao with columns scaled by occupation
    p: Matrix<f64>,            // n x n
    j: Matrix<f64>,            // n x n
    k: Matrix<f64>,            // n x n
    // Only touched when eris.is_range_separated() -- holds the short-range
    // contribution to J or K just long enough to be added into j/k, reused
    // sequentially between the two since J is fully built before K starts
    // (see EriSource::build_j_and_k).
    range_scratch: Matrix<f64>,
    fock_ao: Matrix<f64>,      // n x n
    intermediate: Matrix<f64>, // n x ndim, fock_ao * x
    v_ind: Matrix<f64>,        // n x n, the induction operator (only touched with polarizable embedding)
}

impl RestrictedScratch {
    fn new(n: usize, ndim: usize) -> Self {
        RestrictedScratch {
            c_ao_t: Matrix::new(ndim, n),
            c_scaled: Matrix::new(n, ndim),
            p: Matrix::new(n, n),
            j: Matrix::new(n, n),
            k: Matrix::new(n, n),
            range_scratch: Matrix::new(n, n),
            fock_ao: Matrix::new(n, n),
            intermediate: Matrix::new(n, ndim),
            v_ind: Matrix::new(n, n),
        }
    }
}

impl<'a> RestrictedState<'a> {
    /// `incremental_builds`: with direct ERIs, how the Fock builds go incremental.
    #[allow(clippy::too_many_arguments)]
    pub fn new(n: usize, x: Matrix<f64>, h_core: &'a Matrix<f64>, eris: EriBackend<'a>, scalar_energy: f64, verbosity: i32, xc: Option<RestrictedXc<'a>>, induction: Option<&'a aedelsten::AedelstenContext>, incremental_builds: IncrementalSettings) -> Self {
        let ndim = x.cols();
        let x_t = x.transpose();
        let incremental = (matches!(eris, EriBackend::Direct(_)) && incremental_builds.interval >= 2).then(|| Incremental::new(n, 1, incremental_builds));
        RestrictedState {
            x,
            x_t,
            h_core,
            eris,
            scalar_energy,
            verbosity,
            converged_orbitals_ao: Matrix::<f64>::new(n, ndim),
            converged_occupations: vec![0.0; ndim].into_boxed_slice(),
            scratch: RestrictedScratch::new(n, ndim),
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

    /// Average every Fock matrix over the context's point group (see scf/symmetry.rs).
    pub(crate) fn set_symmetry(&mut self, symmetry: FockSymmetry<'a>) {
        self.symmetry = Some(symmetry);
    }
}

impl RestrictedState<'_> {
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

    pub(crate) fn symmetry(&self) -> Option<&FockSymmetry<'_>> {
        self.symmetry.as_ref()
    }

    /// The AO-basis Fock matrix of the last build: the one belonging to exactly the orbitals and
    /// occupations that build captured (nothing else writes it), which the final orbitals are
    /// canonicalized with.
    pub fn fock_ao(&self) -> &Matrix<f64> {
        &self.scratch.fock_ao
    }
}

/// The energy of the density of `orbitals` (orthonormal basis, `ndim x ndim`) with `occ`, and its Fock matrix in the
/// orthonormal basis into `fock`.
pub fn restricted_fock_build(s: &mut RestrictedState<'_>, orbitals: &Matrix<f64>, occ: &[f64], fock: &mut Matrix<f64>) -> f64 {
    // AO-basis MO coefficients: C = X * orbitals. Captured directly into
    // converged_orbitals_ao (see RestrictedState's doc comment) -- no
    // separate "AO basis" copy step later.
    s.x.matmul_prealloc(orbitals, &mut s.converged_orbitals_ao);
    s.converged_occupations.copy_from_slice(occ);

    // Density, built directly in the AO basis from C_ao. Writes into s.scratch.p; no allocation.
    // With a point group the solver's orbitals are not projected: the density below is checked instead, and the
    // averaged Fock matrix keeps them symmetric (scf/symmetry.rs).
    density_from_coefficients_into(
        &s.converged_orbitals_ao, occ,
        &mut s.scratch.c_scaled, &mut s.scratch.c_ao_t, &mut s.scratch.p,
    );
    // With a point group the density must be totally symmetric for the averaged Fock matrix to belong to it
    // (scf/symmetry.rs): a partly filled degenerate shell ends the solve here, in its first build.
    if let Some(symmetry) = s.symmetry.as_mut() {
        symmetry.check_build_density(&s.scratch.p, "");
    }

    // J and K (+1.0 Coulomb; -0.5 exchange, the restricted convention
    // correcting for P's double occupation), scaled by this
    // functional's exact-exchange mixing: full HF strength for plain HF,
    // 0.0 for a pure DFT functional (skips K entirely), a fixed fraction
    // for a global hybrid (e.g. 0.20 for B3LYP), or two separate long-/
    // short-range coefficients for a range-separated one (e.g. CAM-B3LYP)
    // -- see EriSource::build_j_and_k and xc::ExchangeMixing's own doc
    // comments for how the two cases are handled.
    let (coeff, coeff_short) = match s.xc.as_ref().map(|xc| xc.exchange_mixing()) {
        // Full-range exchange is the long- and the short-range part at one coefficient: a source that holds the ERIs
        // range-split (a range-separated functional elsewhere in the job) sums them.
        None => (1.0, 1.0),
        Some(ExchangeMixing::Global(f)) => (f, f),
        Some(ExchangeMixing::RangeSeparated { coeff_long, coeff_short, .. }) => (coeff_long, coeff_short),
    };
    // Incremental: J and K of the density's change since the last build, completed with that build's.
    let incremental = s.incremental.as_mut().is_some_and(|incremental| incremental.begin(&[&s.scratch.p]));
    let span = s.incremental.as_ref().map(|_| instrumentation::span(if incremental { crate::phases::FOCK_INCREMENTAL } else { crate::phases::FOCK_FULL }));
    if let Some(changes) = s.incremental.as_ref() {
        s.eris.set_threshold_scale(changes.threshold_scale());
    }
    let density = match s.incremental.as_ref() {
        Some(changes) if incremental => changes.density_change(0),
        _ => &s.scratch.p,
    };
    s.eris.build_j_and_k(density, &mut s.scratch.j, &mut s.scratch.k, &mut s.scratch.range_scratch, -0.5 * coeff, -0.5 * coeff_short);
    if let Some(incremental) = s.incremental.as_mut() {
        incremental.finish(&[&s.scratch.p], &mut s.scratch.j, &mut [&mut s.scratch.k]);
    }
    drop(span);

    s.scratch.fock_ao.get_data_mut().copy_from_slice(s.h_core.get_data());
    s.scratch.fock_ao.add_in_place(&s.scratch.j);
    s.scratch.fock_ao.add_in_place(&s.scratch.k);

    // DFT exchange-correlation, if requested: adds Vxc into fock_ao in
    // place and returns Exc, exactly the same way J/K above added their own
    // contribution -- see xc/restricted.rs for the actual grid/density/libxc work.
    let exc = match s.xc.as_mut() {
        Some(xc) => xc.accumulate(&s.scratch.p, &mut s.scratch.fock_ao),
        None => 0.0,
    };

    // Polarizable embedding: the induced dipoles solve their equations for the
    // current density, and the operator they give (dE_ind/dP) joins the Fock
    // matrix while E_ind = -1/2 mu.F joins the energy (scf/induction.rs).
    let induction_energy = match s.induction.as_mut() {
        Some(induction) => {
            let energy = induction.compute(s.scratch.p.get_data(), s.scratch.v_ind.get_data_mut());
            s.scratch.fock_ao.add_in_place(&s.scratch.v_ind);
            energy
        }
        None => 0.0,
    };

    // fock_ao is complete here (h1 + J + K + Vxc + V_ind): averaged over the point group, once per build, before it
    // goes back to the solver (the DFT grid and the polarizable sites need not be symmetric). The energy below uses
    // the unaveraged terms, which for a totally symmetric P give the same traces.
    if let Some(symmetry) = s.symmetry.as_mut() {
        symmetry.clean(&mut s.scratch.fock_ao);
    }
    // Energy terms. h_core/j/k/P are all symmetric, so an elementwise dot
    // product IS the trace of their product (sum_ij A_ij B_ij == tr(A B)
    // when both are symmetric) -- cheaper than forming the full A*B product
    // just to trace it.
    let one_electron_energy = s.h_core.frobenius_inner(&s.scratch.p);
    s.scratch.j.add_in_place(&s.scratch.k); // j now holds J+K
    let two_electron_energy = 0.5 * s.scratch.j.frobenius_inner(&s.scratch.p);
    let energy = one_electron_energy + two_electron_energy + s.scalar_energy + exc + induction_energy;

    if s.verbosity >= 10 {
        report::say!("One-electron energy  {:.10}", one_electron_energy);
        report::say!("Two-electron energy  {:.10}", two_electron_energy);
        report::say!("Nuclear repulsion + AIMP/multipole energy  {:.10}", s.scalar_energy);
        report::say!("Induction energy  {:.10}", induction_energy);
        report::say!("Total energy    {:.10}", energy);
    }

    // Fock in the orthonormal basis: X^T * fock_ao * X, written straight into the solver's matrix.
    s.scratch.fock_ao.matmul_prealloc(&s.x, &mut s.scratch.intermediate); // n x ndim
    s.x_t.matmul_prealloc(&s.scratch.intermediate, fock);

    if let Some(checkpoint) = s.checkpoint.as_mut() {
        checkpoint.tick(energy, &[RestartBlock { orbitals: &s.converged_orbitals_ao, occupations: &s.converged_occupations }]);
    }

    energy
}
