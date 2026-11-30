// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// One-electron terms of the Hamiltonian that depend on the density, with an energy that is not linear in it
// (polarizable embedding; the short-range functional of MC-srDFT would be another). A method asks a term for the
// operator `V = dE/dD` and the energy `E(D)` of an AO density; it adds V to h1 and corrects the energy for the
// non-linearity,
//
//   E = E_CI[h1 + V(D)] - tr(D V(D)) + E(D)          (at self-consistency)
//
// so a term needs nothing from the method beyond densities, and the method nothing from the term beyond this trait.

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};
use aedelsten::AedelstenContext;

/// A one-electron term that depends on the density (module comment).
pub trait DensityTerm {
    /// For the spin-summed AO density `density` (n x n), the operator `dE/dD` into `operator` (n x n, overwritten),
    /// and the energy `E(D)`.
    fn evaluate(&mut self, density: &Matrix<f64>, operator: &mut Matrix<f64>) -> Result<f64, String>;

    /// `evaluate` for several states at once, each with its own state in the term (warm starts), so the states must
    /// come in the same order every call: densities and operators `(n, n, n_states)`, one slab per state, and one
    /// energy per state. For state-specific polarization.
    fn evaluate_states(&mut self, densities: &Array3D<f64>, operators: &mut Array3D<f64>, energies: &mut [f64]) -> Result<(), String>;

    /// For the report.
    fn name(&self) -> &'static str;

    /// The accuracy of the evaluations from the next on: after a largest gradient element `largest`
    /// (`integrals::dipole_threshold`), the final one for `None`. Collective under MPI. A term evaluated exactly
    /// ignores it.
    fn guide(&mut self, _largest: Option<f64>) {}

    /// Whether the last evaluation was at the final accuracy (a method converges only on such).
    fn last_exact(&self) -> bool {
        true
    }

    /// The accuracy of the last evaluation, for the report (`None` for a term evaluated exactly).
    fn last_accuracy(&self) -> Option<f64> {
        None
    }
}

/// Polarizable embedding: the induced dipoles of the polarizable sites for the density, `E_ind = -1/2 mu . F`, and
/// the induction operator (aedelsten's `compute_induction`, the call the SCF makes every iteration; the dipoles are
/// warm-started from the previous call), solved to the threshold `guide` sets (the final one until it does). The
/// context must have its polarization set, with as many state slots as `evaluate_states` is called with states.
pub struct Induction<'a> {
    ctx: &'a AedelstenContext,
    symmetry: Option<orbitals::PointGroup<'a>>,
    // The threshold of the next evaluations, and the last one's.
    threshold: f64,
    last: Option<f64>,
}

impl<'a> Induction<'a> {
    /// `None` if the context has no polarizable sites.
    pub fn of(ctx: &'a AedelstenContext) -> Option<Induction<'a>> {
        ctx.has_polarization().then(|| Induction { ctx, symmetry: orbitals::PointGroup::of(ctx), threshold: integrals::final_dipole_threshold(), last: None })
    }

    /// Whether the evaluations from the next on are solved looser than the final threshold.
    fn loose(&self) -> bool {
        self.threshold > integrals::final_dipole_threshold()
    }

    /// With a point group: the operator of a totally symmetric density averaged over it (the polarizable sites need not
    /// be symmetric; averaging replaces them by the average of their images, as aedelsten does for a static
    /// environment). A density that is not totally symmetric (one component of a degenerate state, state-specific)
    /// keeps its own response. The energy is left as computed.
    fn average(&self, density: &[f64], operator: &mut [f64]) -> Result<(), String> {
        if let Some(group) = self.symmetry {
            if group.asymmetry_data(density)? <= orbitals::ITERATION_ASYMMETRY_TOLERANCE {
                group.average_data(operator)?;
            }
        }
        Ok(())
    }
}

impl DensityTerm for Induction<'_> {
    fn evaluate(&mut self, density: &Matrix<f64>, operator: &mut Matrix<f64>) -> Result<f64, String> {
        let report = if self.loose() {
            self.ctx.compute_induction_within(density.get_data(), operator.get_data_mut(), self.threshold)
        } else {
            self.ctx.compute_induction(density.get_data(), operator.get_data_mut())
        }
        .map_err(|e| format!("induced dipoles: {e}"))?;
        self.last = Some(self.threshold);
        self.average(density.get_data(), operator.get_data_mut())?;
        Ok(report.energy)
    }

    fn evaluate_states(&mut self, densities: &Array3D<f64>, operators: &mut Array3D<f64>, energies: &mut [f64]) -> Result<(), String> {
        let n_states = densities.dim2();
        if self.loose() {
            self.ctx.compute_induction_states_within(densities.get_data(), n_states, operators.get_data_mut(), energies, self.threshold)
        } else {
            self.ctx.compute_induction_states(densities.get_data(), n_states, operators.get_data_mut(), energies)
        }
        .map_err(|e| format!("induced dipoles of {n_states} states: {e}"))?;
        self.last = Some(self.threshold);
        // Each state's operator on its own (see `average`).
        let slab = densities.get_data().len() / n_states.max(1);
        for (density, operator) in densities.get_data().chunks_exact(slab).zip(operators.get_data_mut().chunks_exact_mut(slab)) {
            self.average(density, operator)?;
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "polarizable embedding (induced dipoles)"
    }

    fn guide(&mut self, largest: Option<f64>) {
        self.threshold = match largest {
            Some(largest) => {
                // Every rank solves to rank 0's threshold: the dipole solver's steps are rank 0's.
                let mut largest = [largest];
                runtime::communicator::world().broadcast(&mut largest, 0).expect("a value from rank 0");
                integrals::dipole_threshold(largest[0])
            }
            None => integrals::final_dipole_threshold(),
        };
    }

    fn last_exact(&self) -> bool {
        self.last.is_none_or(|threshold| threshold <= integrals::final_dipole_threshold())
    }

    fn last_accuracy(&self) -> Option<f64> {
        self.last
    }
}
