// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The Fock builder the solver calls once per iteration: the restricted or unrestricted state (scf/restricted.rs,
// scf/unrestricted.rs), which owns the chemistry (densities, J and K, exchange-correlation, induction, the energy) and
// keeps the orbitals of its last build, the solver's result.

use hdf5::Checkpointer;
use orbitals::canonical_orbitals;
use crate::optimizer::SpinOrbitals;
use crate::restricted::{restricted_fock_build, RestrictedState};
use crate::induction::{DipoleSolve, Induction};
use crate::solver::FockBuild;
use crate::unrestricted::{unrestricted_fock_build, UnrestrictedState};
use crate::symmetry::{FockSymmetrisation, FockSymmetry};
use aedelsten::arrays::matrix::{Matrix, MatrixTrait};
use integrals::EriBackend;

/// The Schwarz level `eris` moves to after a best entry of largest error `measure` (`integrals::next_screening_level`
/// with `k` and the SCF's threshold `convergence`), decided on rank 0 and broadcast: `Some((from, to))` when it moved.
pub(crate) fn screening_step(eris: &mut EriBackend<'_>, measure: f64, convergence: f64, k: f64) -> Option<(f64, f64)> {
    let (current, last) = eris.screening_levels()?;
    let mut next = [integrals::next_screening_level(current, last, measure, k, convergence)];
    runtime::communicator::world().broadcast(&mut next, 0).expect("the Schwarz level from rank 0");
    (next[0] < current).then(|| {
        eris.set_screening_level(next[0]);
        (current, next[0])
    })
}

/// The restricted or unrestricted Fock builder.
pub enum FockBuilderState<'a> {
    Restricted(RestrictedState<'a>),
    Unrestricted(UnrestrictedState<'a>),
}

impl<'a> FockBuilderState<'a> {
    /// Have the state write the raw restart file as the solve proceeds (see hdf5::Checkpointer).
    pub fn set_checkpoint(&mut self, checkpoint: Checkpointer) {
        match self {
            FockBuilderState::Restricted(s) => s.set_checkpoint(checkpoint),
            FockBuilderState::Unrestricted(s) => s.set_checkpoint(checkpoint),
        }
    }

    /// With a point group: how much the Fock averaging removed, and the check that the converged densities are totally
    /// symmetric (an error when they are not; see scf/symmetry.rs). `None` without one.
    pub fn symmetry_outcome(&self) -> Result<Option<FockSymmetrisation>, String> {
        let density = |c: &Matrix<f64>, occ: &[f64]| {
            let mut c_scaled = Matrix::<f64>::new(c.rows(), c.cols());
            let mut c_t = Matrix::<f64>::new(c.cols(), c.rows());
            let mut p = Matrix::<f64>::new(c.rows(), c.rows());
            orbitals::density_from_coefficients_into(c, occ, &mut c_scaled, &mut c_t, &mut p);
            p
        };
        let outcome = |symmetry: &FockSymmetry<'_>, densities: &[(&Matrix<f64>, &[f64], &str)]| -> Result<FockSymmetrisation, String> {
            let mut density_asymmetry = 0.0f64;
            for (c, occ, what) in densities {
                density_asymmetry = density_asymmetry.max(symmetry.check_density(&density(c, occ), what)?);
            }
            Ok(FockSymmetrisation { largest_change: symmetry.largest_change(), density_asymmetry })
        };
        match self {
            FockBuilderState::Restricted(s) => s
                .symmetry()
                .map(|symmetry| outcome(symmetry, &[(&s.converged_orbitals_ao, &s.converged_occupations, "")]))
                .transpose(),
            FockBuilderState::Unrestricted(s) => s
                .symmetry()
                .map(|symmetry| {
                    outcome(symmetry, &[
                        (&s.converged_orbitals_ao, &s.converged_occupations, "alpha "),
                        (&s.converged_orbitals_beta_ao, &s.converged_occupations_beta, "beta "),
                    ])
                })
                .transpose(),
        }
    }

    /// With polarizable embedding, the induced dipoles of the last build (the converged density's, after a solve) held
    /// fixed: their operator, averaged over the point group as the Fock matrices are, and their energy. `None`
    /// without polarizable embedding.
    pub fn frozen_environment(&self) -> Result<Option<integrals::FrozenEnvironment>, String> {
        let (last, symmetry) = match self {
            FockBuilderState::Restricted(s) => (s.last_induction(), s.symmetry()),
            FockBuilderState::Unrestricted(s) => (s.last_induction(), s.symmetry()),
        };
        let Some((operator, energy)) = last else { return Ok(None) };
        let mut operator = operator.clone();
        if let Some(symmetry) = symmetry {
            symmetry.average(&mut operator)?;
        }
        Ok(Some(integrals::FrozenEnvironment { operator, energy }))
    }

    /// Whether the Fock builds are incremental (scf/incremental.rs).
    pub fn is_incremental(&self) -> bool {
        match self {
            FockBuilderState::Restricted(s) => s.is_incremental(),
            FockBuilderState::Unrestricted(s) => s.is_incremental(),
        }
    }

    /// Why a build refused its density, if one did (the solve then failed).
    pub fn symmetry_failure(&self) -> Option<&str> {
        match self {
            FockBuilderState::Restricted(s) => s.symmetry().and_then(FockSymmetry::failure),
            FockBuilderState::Unrestricted(s) => s.symmetry().and_then(FockSymmetry::failure),
        }
    }

    /// Consumes the state and hands back the converged (AO-basis) orbitals, occupations and orbital energies of its
    /// last build. The second element is the beta block and the third the natural orbitals of the total density, both
    /// present only for an unrestricted solve.
    pub fn into_converged(self) -> (SpinOrbitals, Option<SpinOrbitals>, Option<SpinOrbitals>) {
        match self {
            // Restricted and unrestricted orbitals come out canonical (each spin's Fock matrix
            // diagonal within each occupation group, occupied first); the unrestricted natural
            // orbitals stay natural.
            FockBuilderState::Restricted(s) => {
                // With a point group, call_scf adapts and labels these sets afterwards (canonical and natural orbitals
                // come from diagonalizations, which can mix degenerate orbitals across irreps).
                let (orbitals, energies, occupations) = canonical_orbitals(&s.converged_orbitals_ao, &s.converged_occupations, s.fock_ao());
                (SpinOrbitals { orbitals, occupations, energies, labels: None }, None, None)
            }
            FockBuilderState::Unrestricted(mut s) => {
                let natural = s.natural_orbitals();
                let (alpha, alpha_energies, alpha_occupations) = canonical_orbitals(&s.converged_orbitals_ao, &s.converged_occupations, s.fock_alpha_ao());
                let (beta, beta_energies, beta_occupations) = canonical_orbitals(&s.converged_orbitals_beta_ao, &s.converged_occupations_beta, s.fock_beta_ao());
                (
                    SpinOrbitals { orbitals: alpha, occupations: alpha_occupations, energies: alpha_energies, labels: None },
                    Some(SpinOrbitals { orbitals: beta, occupations: beta_occupations, energies: beta_energies, labels: None }),
                    Some(natural),
                )
            }
        }
    }
}

impl FockBuild for FockBuilderState<'_> {
    fn build(&mut self, orbitals: &[Matrix<f64>], occupations: &[Vec<f64>], fock: &mut [Matrix<f64>]) -> f64 {
        match self {
            FockBuilderState::Restricted(s) => restricted_fock_build(s, &orbitals[0], &occupations[0], &mut fock[0]),
            FockBuilderState::Unrestricted(s) => unrestricted_fock_build(s, orbitals, occupations, fock),
        }
    }

    fn restart(&mut self) {
        match self {
            FockBuilderState::Restricted(s) => s.request_full_build(),
            FockBuilderState::Unrestricted(s) => s.request_full_build(),
        }
    }

    fn exact(&self) -> bool {
        match self {
            FockBuilderState::Restricted(s) => s.last_build_exact(),
            FockBuilderState::Unrestricted(s) => s.last_build_exact(),
        }
    }

    fn exact_from_next(&self) -> bool {
        match self {
            FockBuilderState::Restricted(s) => s.exact_from_next(),
            FockBuilderState::Unrestricted(s) => s.exact_from_next(),
        }
    }

    fn request_exact(&mut self) {
        match self {
            FockBuilderState::Restricted(s) => s.request_exact(),
            FockBuilderState::Unrestricted(s) => s.request_exact(),
        }
    }

    fn allow_inexact(&mut self) {
        match self {
            FockBuilderState::Restricted(s) => s.allow_incremental(),
            FockBuilderState::Unrestricted(s) => s.allow_incremental(),
        }
    }

    fn request_exact_next(&mut self) {
        match self {
            FockBuilderState::Restricted(s) => s.request_exact_next(),
            FockBuilderState::Unrestricted(s) => s.request_exact_next(),
        }
    }

    fn induces_dipoles(&self) -> bool {
        match self {
            FockBuilderState::Restricted(s) => s.induction().is_some(),
            FockBuilderState::Unrestricted(s) => s.induction().is_some(),
        }
    }

    fn guide_induction(&mut self, largest: f64) {
        let induction = match self {
            FockBuilderState::Restricted(s) => s.induction_mut(),
            FockBuilderState::Unrestricted(s) => s.induction_mut(),
        };
        if let Some(induction) = induction {
            // Every rank solves to rank 0's threshold: the dipole solver's steps are rank 0's.
            let mut largest = [largest];
            runtime::communicator::world().broadcast(&mut largest, 0).expect("a value from rank 0");
            induction.guide(largest[0]);
        }
    }

    fn dipole_solve(&self) -> Option<DipoleSolve> {
        match self {
            FockBuilderState::Restricted(s) => s.induction().and_then(Induction::last),
            FockBuilderState::Unrestricted(s) => s.induction().and_then(Induction::last),
        }
    }

    fn incremental(&self) -> bool {
        self.is_incremental()
    }

    fn screening_step(&mut self, measure: f64, convergence: f64, k: f64) -> Option<(f64, f64)> {
        match self {
            FockBuilderState::Restricted(s) => s.screening_step(measure, convergence, k),
            FockBuilderState::Unrestricted(s) => s.screening_step(measure, convergence, k),
        }
    }

    fn screening_probe(&mut self) -> Option<f64> {
        match self {
            FockBuilderState::Restricted(s) => s.screening_probe(),
            FockBuilderState::Unrestricted(s) => s.screening_probe(),
        }
    }

    fn screening_return(&mut self, level: f64) {
        match self {
            FockBuilderState::Restricted(s) => s.screening_return(level),
            FockBuilderState::Unrestricted(s) => s.screening_return(level),
        }
    }

    fn agreed(&self, value: f64) -> f64 {
        let mut value = [value];
        runtime::communicator::world().broadcast(&mut value, 0).expect("a value from rank 0");
        value[0]
    }

    fn at_final_screening(&self) -> bool {
        match self {
            FockBuilderState::Restricted(s) => s.at_final_screening(),
            FockBuilderState::Unrestricted(s) => s.at_final_screening(),
        }
    }
}
