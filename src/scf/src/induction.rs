// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The induced dipoles of a polarizable embedding in the SCF's Fock builds. The density and the dipoles converge
// together, so the dipoles of a build are solved only as far as the density is converged: to
// `integrals::dipole_threshold` of the best entry's largest error (an inexact Newton method's inner solves). A build
// solved looser than the final threshold is inexact: the solver converges only on exact builds, and asks for them
// (`request_exact`) as it does of incremental Fock builds.

use aedelsten::AedelstenContext;

/// One build's solve: the threshold it was solved to and the solver's iterations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DipoleSolve {
    /// The threshold it was solved to.
    pub threshold: f64,
    /// The solver's iterations.
    pub iterations: usize,
}

pub(crate) struct Induction<'a> {
    ctx: &'a AedelstenContext,
    // The threshold the setup solves to; a build solved to it is exact.
    final_threshold: f64,
    // The threshold of the next build unless an exact one is asked for: from the best entry's largest error, the final
    // one before any.
    guided: f64,
    // Every build from the next on at the final threshold.
    exact_from_next: bool,
    // The next build at the final threshold.
    exact_next: bool,
    energy: f64,
    last: Option<DipoleSolve>,
}

impl<'a> Induction<'a> {
    pub(crate) fn new(ctx: &'a AedelstenContext) -> Self {
        let final_threshold = integrals::final_dipole_threshold();
        Induction { ctx, final_threshold, guided: final_threshold, exact_from_next: false, exact_next: false, energy: 0.0, last: None }
    }

    /// The dipoles of `density` solved, the operator into `v_ind` (overwritten); returns the induction energy.
    /// Collective under MPI. Panics on a broken setup, which a Fock build cannot report otherwise.
    pub(crate) fn compute(&mut self, density: &[f64], v_ind: &mut [f64]) -> f64 {
        let threshold = if self.exact_from_next || self.exact_next { self.final_threshold } else { self.guided };
        self.exact_next = false;
        let report = if threshold <= self.final_threshold {
            self.ctx.compute_induction(density, v_ind)
        } else {
            self.ctx.compute_induction_within(density, v_ind, threshold)
        }
        .expect("induced-dipole calculation failed");
        self.last = Some(DipoleSolve { threshold: threshold.max(self.final_threshold), iterations: report.iterations });
        self.energy = report.energy;
        report.energy
    }

    /// The threshold of the builds after a best entry of largest error `largest` (the same on every rank).
    pub(crate) fn guide(&mut self, largest: f64) {
        self.guided = integrals::dipole_threshold(largest);
    }

    /// The energy of the last build.
    pub(crate) fn energy(&self) -> f64 {
        self.energy
    }

    /// The last build's solve (`None` before the first).
    pub(crate) fn last(&self) -> Option<DipoleSolve> {
        self.last
    }

    /// Whether the last build's dipoles were solved to the final threshold.
    pub(crate) fn last_exact(&self) -> bool {
        self.last.is_none_or(|solve| solve.threshold <= self.final_threshold)
    }

    /// Whether every build from the next on is solved to the final threshold.
    pub(crate) fn exact_from_next(&self) -> bool {
        self.exact_from_next
    }

    /// Every build from the next on at the final threshold.
    pub(crate) fn request_exact(&mut self) {
        self.exact_from_next = true;
    }

    /// The next build at the final threshold.
    pub(crate) fn request_exact_next(&mut self) {
        self.exact_next = true;
    }

    /// The builds guided by the error again, the next one at the final threshold.
    pub(crate) fn allow_inexact(&mut self) {
        self.exact_from_next = false;
        self.exact_next = true;
    }
}

