// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// A converged environment held fixed for the stages after the one that converged it: the operator of a density term
// (the induced dipoles' potential of polarizable embedding) for that stage's final density, and the term's energy.
//
// And the induced dipoles' threshold of an iterative method that converges its density and the dipoles together (an
// SCF, a CASSCF): each solve only as far as the method is converged, `DIPOLES_PER_ERROR` times its largest gradient
// element, between the final threshold and `LOOSEST_DIPOLES`, as the inner solves of an inexact Newton method are
// (R. S. Dembo, S. C. Eisenstat, T. Steihaug, SIAM J. Numer. Anal. 19, 400-408 (1982)). The method converges only on
// a solve at the final threshold. The energy is the dipoles' variational functional, its error second order in the
// residual.

use aedelsten::arrays::matrix::{Matrix, MatrixMathMut};
use instrumentation::{cite, Citation};

/// The operator `V` (AO, n x n, symmetric) a converged SCF's or CASSCF's environment holds for its final density, and
/// the environment's energy `E(D)` there, already in that stage's energy. A stage after it that keeps the environment
/// fixed adds `V` to h1 (`polarized_h1`).
#[derive(Debug, Clone)]
pub struct FrozenEnvironment {
    /// `V`, AO, n x n, symmetric.
    pub operator: Matrix<f64>,
    /// `E(D)` at the final density.
    pub energy: f64,
}

impl FrozenEnvironment {
    /// `h1 + V`.
    pub fn polarized_h1(&self, h1: &Matrix<f64>) -> Matrix<f64> {
        let mut out = h1.clone();
        out.add_in_place(&self.operator);
        out
    }
}

/// The dipoles' threshold per unit of the method's largest gradient element.
pub const DIPOLES_PER_ERROR: f64 = 1e-2;
/// The loosest threshold of a solve.
pub const LOOSEST_DIPOLES: f64 = 1e-3;

/// The threshold a converged method's dipoles are solved to: the polarization setup's.
pub fn final_dipole_threshold() -> f64 {
    aedelsten::SolverOptions::default().threshold
}

/// The dipoles' threshold after a largest gradient element `largest` (the final one when it is not finite).
pub fn dipole_threshold(largest: f64) -> f64 {
    let last = final_dipole_threshold();
    if largest.is_finite() { (DIPOLES_PER_ERROR * largest).clamp(last, LOOSEST_DIPOLES.max(last)) } else { last }
}

/// The rule for a setup block, the dipoles' threshold `per_gradient` times the largest orbital-gradient element.
pub fn dipole_threshold_rule(per_gradient: f64) -> String {
    format!(
        "solved in each iteration to {per_gradient} times the largest orbital-gradient element, between {:.0e} and {LOOSEST_DIPOLES:.0e}; converged only at {:.0e}",
        final_dipole_threshold(),
        final_dipole_threshold()
    )
}

static DEMBO_EISENSTAT_STEIHAUG_1982: Citation = Citation {
    authors: "R. S. Dembo, S. C. Eisenstat, T. Steihaug",
    title: "Inexact Newton methods",
    journal: "SIAM J. Numer. Anal.",
    volume: "19",
    pages: "400-408",
    year: 1982,
    doi: "10.1137/0719025",
};

/// Cites the inexact solves of the dipoles under `topic`, for a method whose solves followed its error.
pub fn cite_inexact_dipoles(topic: &'static str) {
    cite(topic, &DEMBO_EISENSTAT_STEIHAUG_1982);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dipoles_follow_the_error_between_the_final_threshold_and_the_loosest() {
        assert_eq!(dipole_threshold(1.0), LOOSEST_DIPOLES);
        assert_eq!(dipole_threshold(1e-4), DIPOLES_PER_ERROR * 1e-4);
        assert_eq!(dipole_threshold(1e-12), final_dipole_threshold());
        assert_eq!(dipole_threshold(f64::NAN), final_dipole_threshold());
        cite_inexact_dipoles("test");
        assert!(instrumentation::citations().iter().any(|r| r.reference.doi() == Some(DEMBO_EISENSTAT_STEIHAUG_1982.doi)));
    }
}
