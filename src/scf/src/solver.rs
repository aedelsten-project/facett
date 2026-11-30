// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The SCF iterations: Roothaan-Hall steps from an extrapolated Fock matrix, in the orthonormal basis, for one block
// (restricted) or two (alpha and beta).
//
// Every Fock build enters a history of at most `HISTORY` entries: per block the density D, the Fock matrix F and the
// error F D - D F (zero at self-consistency), and the entry's energy. The pairwise quantities the extrapolations need
// are kept as tables, filled once per entry: the error overlaps B_ij = sum_blocks <e_i, e_j> and the traces
// T_ij = sum_blocks tr(D_i F_j).
//
// The next Fock matrix is sum_i w_i F_i, diagonalized and occupied aufbau, with weights from
// - DIIS (P. Pulay, Chem. Phys. Lett. 73, 393 (1980); J. Comput. Chem. 3, 556 (1982)): the combination of least
//   error norm, sum_i w_i = 1, over the entries whose error is not far above the best one's (C. Chupin, M.-S. Dupuy,
//   G. Legendre, E. Séré, ESAIM: M2AN 55, 2785 (2021)); solved through the pseudo-inverse of B scaled to a unit
//   diagonal;
// - EDIIS (K. N. Kudin, G. E. Scuseria, E. Cancès, J. Chem. Phys. 116, 8255 (2002)): the convex combination that
//   minimizes sum_i w_i E_i - 1/4 sum_ij w_i w_j tr((D_i - D_j)(F_i - F_j)), the Hartree-Fock energy of the averaged
//   density, exactly;
// - ADIIS (X. Hu, W. Yang, J. Chem. Phys. 132, 054109 (2010)): the convex combination that minimizes the second-order
//   model about the best entry r, tr(F_r dD) + 1/2 tr(dD dF), dD = sum_i w_i (D_i - D_r); used in place of EDIIS when
//   the energy is not quadratic in the density (exchange-correlation, induced dipoles);
// blended by the largest element of the best entry's error (A. J. Garza, G. E. Scuseria, J. Chem. Phys. 137, 054110
// (2012)): EDIIS or ADIIS alone above `PURE_MODEL_ERROR`, DIIS alone below `PURE_DIIS_ERROR`, linearly in between.
//
// A step is accepted when it lowers the energy, or when it lowers the error with the energy up by no more than its
// noise: its rounding (`NOISE_ULPS` ulp: the sums over integrals and grid points that make the energy round beyond its
// last bit), or the builds' own error where they are inexact (incremental, or at a coarser Schwarz level), measured as
// the largest change of a density's energy when it is built again exactly or at a finer level. The error falls with
// every such step, so they cannot cycle. After a rejected step the next is an optimal
// damping line search (E. Cancès, C. Le Bris, Int. J. Quantum Chem. 79, 82 (2000)) between the best density and the
// rejected one: D(l) = (1 - l) D_0 + l D_1, the energy along it the cubic through both ends' energies and slopes
// tr(F (D_1 - D_0)) (exact for Hartree-Fock, where it is quadratic). The mixed density is built from its natural
// orbitals with their fractional occupations; convergence is declared only on an aufbau (integer) occupation. Where
// the energy is quadratic in the density (EDIIS) the line search needs no Fock build: F is linear in D, so the mixed
// density's Fock matrix is (1 - l) F_0 + l F_1 and its energy the parabola's value at l, as in optimal damping. The
// rejected entry leaves the history once the line search is built, so the extrapolations combine accepted entries
// only: a rejected trial near another, higher stationary point has a small error and would otherwise draw DIIS back to
// it. After `REJECTIONS_BEFORE_RESET` rejected trials with no accepted extrapolation among them, the history is cleared
// down to the best entry.
//
// Once the best entry is an aufbau density whose largest error is at most `quasi_newton_error`, the steps are
// quasi-Newton steps on the orbital rotations instead (a direct minimization of the energy, as in G. Chaban, M. W.
// Schmidt, M. S. Gordon, Theor. Chem. Acc. 97, 88 (1997)): the occupied orbitals C rotate into the virtual ones,
// C <- C exp(kappa), kappa antisymmetric with its occupied-virtual block the parameters, the gradient
// dE/dkappa_ai = 2 n_max (C^T F C)_ai (n_max the occupation of an occupied orbital), the step -H^-1 g by limited-memory
// BFGS (`orbitals::QuasiNewton`) from the diagonal Hessian 2 n_max (F_aa - F_ii), its orbital-energy differences at
// least `ORBITAL_GAP_FLOOR`, and scaled down to rotations of at most `MAX_ROTATION`. One build a step, and every step
// accepted only when it lowers the energy, so the steps go downhill along a mode of negative curvature where the
// extrapolations, which solve for a zero error, go back to the saddle point. A rejected step is followed by a search
// along the same rotation: the energy along l kappa is the cubic through both ends' energies and slopes (the slope at
// the trial is its own gradient along kappa, exactly, since kappa commutes with exp(l kappa)), its minimum held between
// `SEARCH_SHORTEST` and `SEARCH_LONGEST` of the step. After `REJECTIONS_BEFORE_RESET` rejected steps in a row the
// extrapolations take over again for the rest of the run.
//
// A builder may compute some builds inexactly (incremental Fock builds, whose energies carry the screening's error,
// accumulated since the last exact build): convergence is declared only on an exact build. The builds stay inexact
// until the best entry would be converged, or its error is below what the energy resolves; then they are exact for
// good and the next build is of the best density again, so that its energy is compared with exact ones from then on.
// An exact build rejected against an inexact best entry is followed by an exact build of the best density, whose
// energy may be too low by the accumulated error; if the best entry's error is within the threshold by then, the
// inexact energies no longer resolve what is left to converge, and the builds are exact for good.
//
// With `stability`, a converged solution is checked for being a minimum (`crate::stability`): the lowest eigenvalue
// of the energy's Hessian in the rotations, its products by finite differences of the rotation gradient, one exact
// build each, H v = (g(C exp(e v)) - g(C)) / e over a rotation of norm `FINITE_DIFFERENCE_ROTATION` (the gradient
// at the solution vanishes to the threshold, so its frame's change along the rotation adds nothing of that order).
// Its starting directions are the last quasi-Newton step and the rotation of least diagonal Hessian (which, in one
// block only, breaks a symmetry between the alpha and beta orbitals). At a saddle point the iterations go on from the
// orbitals rotated along the eigenvector, its largest rotation `ESCAPE_ROTATION`, as quasi-Newton steps from a
// cleared history (a rejected step searched along its rotation like any other), and are not judged converged while
// the saddle point is still the best entry; at most `STABILITY_CHECKS` checks a run.

use std::time::Instant;

use aedelsten::arrays::matrix::{eigenvectors_work_len, ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;
use orbitals::{OrbitalRotation, QuasiNewton};

use crate::induction::DipoleSolve;
use crate::simplex::SimplexMinimizer;
use crate::stability::{LowestEigenvalue, Verdict};

/// Entries kept for the extrapolations.
pub(crate) const HISTORY: usize = 10;

/// The orbital gradient against the error F D - D F (orthonormal basis): with occupations n (2 restricted, 1 per spin
/// unrestricted), an occupied-virtual element of the error is n F_ia and of the gradient dE/dkappa_ai 2 n F_ia, in
/// either case twice. What the user sets and reads is the gradient, as in the MCSCF; the solver works on the error.
pub(crate) const GRADIENT_PER_ERROR: f64 = 2.0;

/// Above this largest error element the step is EDIIS or ADIIS alone; below `PURE_DIIS_ERROR` DIIS alone.
const PURE_MODEL_ERROR: f64 = 1e-1;
const PURE_DIIS_ERROR: f64 = 1e-4;

/// DIIS leaves out entries whose squared error norm is more than this times the best one's.
const DIIS_RESIDUAL_RATIO: f64 = 1e4;

/// Eigenvalues of the scaled DIIS matrix below this fraction of the largest are rounding: left out of its inverse.
const DIIS_PSEUDO_INVERSE_THRESHOLD: f64 = 1e-12;

/// An energy rise up to this many ulp of the energy is rounding noise: a step within it that lowers the error is
/// accepted. Kohn-Sham energies show rises of 10 ulp.
const NOISE_ULPS: f64 = 100.0;

/// Rejected steps since the last accepted extrapolation after which the history is cleared down to the best entry
/// (accepted line searches and Roothaan steps in between do not end the count).
const REJECTIONS_BEFORE_RESET: usize = 5;

/// The least orbital-energy difference F_aa - F_ii (Eh) in the quasi-Newton step's diagonal Hessian: a pair closer than
/// this, or in the wrong order, is not modelled by its difference, and a step of g / difference would be unbounded.
/// Below the gaps of closed-shell molecules (a few tenths of an Eh).
const ORBITAL_GAP_FLOOR: f64 = 0.05;

/// The largest rotation angle (radians) of a quasi-Newton step; a longer step is scaled down to it.
const MAX_ROTATION: f64 = 0.5;

/// The norm of the rotation (rad) over which the stability check differentiates the gradient: far above the
/// gradient's rounding relative to it, and small enough that the product's error, of its order relative, stays an
/// order below the curvature it resolves (`stability::NEGATIVE_CURVATURE`).
const FINITE_DIFFERENCE_ROTATION: f64 = 1e-4;

/// A Schwarz level is probed once the best entry's largest error is below this many times the threshold: its build
/// again at the final level measures the screening's error in the largest error, `delta`, and the levels step at `k`
/// times the level, `k = SCREENING_MARGIN delta / level`.
const SCREENING_PROBE: f64 = 100.0;
const SCREENING_MARGIN: f64 = 10.0;

/// A probe whose `delta` is at least this fraction of the largest error ends at the final level (the current one no
/// longer resolves the error); so does one whose energy to go is below `SCREENING_MARGIN` times the difference between
/// the best density's energies at the two levels (the coarser one no longer resolves the energy's steps).
const SCREENING_NOISE: f64 = 0.1;

/// A largest error this many times the one before a level's step: the history, made at the coarser level, is cleared.
const SCREENING_JUMP: f64 = 3.0;

/// The largest rotation (rad) of the step along an unstable mode: a fifth of `MAX_ROTATION`, within the reach of the
/// quadratic model the mode came from.
const ESCAPE_ROTATION: f64 = 0.1;

/// Stability checks at most a run (each after a convergence).
const STABILITY_CHECKS: usize = 3;

/// A rotation search goes to between these fractions of the rejected step (the cubic's minimum, safeguarded).
const SEARCH_SHORTEST: f64 = 0.1;
const SEARCH_LONGEST: f64 = 0.5;

/// The energy and the Fock matrices of a density given by orbitals and occupations, per block, all in the
/// orthonormal basis (`ndim x ndim`; `ndim` occupations a block). Implemented by the restricted and unrestricted
/// builders.
pub(crate) trait FockBuild {
    fn build(&mut self, orbitals: &[Matrix<f64>], occupations: &[Vec<f64>], fock: &mut [Matrix<f64>]) -> f64;

    /// The solver has cleared its history: a builder that reuses earlier builds computes the next one afresh.
    fn restart(&mut self) {}

    /// Whether the last build was exact (not incremental).
    fn exact(&self) -> bool {
        true
    }

    /// Whether every build from the next on is exact.
    fn exact_from_next(&self) -> bool {
        true
    }

    /// Every build from the next on is exact.
    fn request_exact(&mut self) {}

    /// The next build is exact.
    fn request_exact_next(&mut self) {}

    /// Builds may be inexact again (after `request_exact`), the next one exact.
    fn allow_inexact(&mut self) {}

    /// Whether the builds may be inexact (incremental), so that the table marks the exact ones.
    fn incremental(&self) -> bool {
        false
    }

    /// The Schwarz level of the builds after a best entry of largest error `measure`, the solver's threshold
    /// `convergence` (`integrals::next_screening_level` with `k`): `Some((from, to))` when it moved, the next build
    /// then exact.
    fn screening_step(&mut self, _measure: f64, _convergence: f64, _k: f64) -> Option<(f64, f64)> {
        None
    }

    /// The builds at the final Schwarz level for a probe, the next one exact: the level left, `None` when already
    /// there.
    fn screening_probe(&mut self) -> Option<f64> {
        None
    }

    /// The builds back at the Schwarz `level` after a probe, the next one exact.
    fn screening_return(&mut self, _level: f64) {}

    /// `value` as rank 0 has it (the run's decisions are rank 0's).
    fn agreed(&self, value: f64) -> f64 {
        value
    }

    /// Whether the builds screen at the final Schwarz level, the only one the solver converges at.
    fn at_final_screening(&self) -> bool {
        true
    }

    /// Whether the builds solve induced dipoles (scf/induction.rs).
    fn induces_dipoles(&self) -> bool {
        false
    }

    /// The induced dipoles' threshold of the builds after a best entry of largest error `largest`; a build solved
    /// looser than the final threshold is inexact. Collective under MPI; nothing without induced dipoles.
    fn guide_induction(&mut self, _largest: f64) {}

    /// The last build's dipole solve, `None` without induced dipoles.
    fn dipole_solve(&self) -> Option<DipoleSolve> {
        None
    }
}

/// Which model of the energy the interpolating step minimizes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EnergyModel {
    /// EDIIS: exact where the energy is quadratic in the density (Hartree-Fock).
    Ediis,
    /// ADIIS: the second-order model about the best entry (exchange-correlation, induced dipoles).
    Adiis,
}

pub(crate) struct Settings {
    /// Particles per block: `[n]` restricted, `[n_alpha, n_beta]` unrestricted.
    pub particles: Vec<f64>,
    /// The most one orbital of a block holds: 2 restricted, 1 unrestricted.
    pub maximum_occupation: f64,
    /// Converged at a largest error (the largest element of every block's error matrix) at or below this.
    pub threshold: f64,
    /// Fock builds at most.
    pub maximum_iterations: usize,
    /// Which model of the energy the interpolating step minimizes.
    pub model: EnergyModel,
    /// The best entry's largest error at or below which the steps are quasi-Newton steps (0: never).
    pub quasi_newton_error: f64,
    /// The L-BFGS pairs the quasi-Newton steps keep (at least 1).
    pub quasi_newton_pairs: usize,
    /// Whether a converged solution is checked for being a minimum.
    pub stability: bool,
    /// How much the solver prints.
    pub verbosity: i32,
    /// With polarizable sites: converged only once the total density (Frobenius, orthonormal basis) changed by at
    /// most this between the last two accepted entries, so the induced dipoles are self-consistent with it.
    pub density_threshold: Option<f64>,
}

/// Where the iterations start.
pub(crate) enum Start<'a> {
    /// A Fock matrix to diagonalize, the same for every block (orthonormal basis).
    Fock(&'a Matrix<f64>),
    /// Orbitals and occupations per block (orthonormal basis), used as they are for the first build.
    Orbitals(Vec<(Matrix<f64>, Vec<f64>)>),
}

pub(crate) struct Outcome {
    /// The energy of the best entry.
    pub energy: f64,
    /// Whether the solve converged.
    pub converged: bool,
    /// Whether any step was a quasi-Newton step.
    pub quasi_newton: bool,
    /// The last stability check's verdict, `None` without one.
    pub stability: Option<Verdict>,
    /// The Fock builds the solve took.
    pub builds: usize,
}

/// The step that produced a trial.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Step {
    Start,
    Extrapolation { model_share: f64 },
    LineSearch { lambda: f64, interpolated: Option<Interpolated> },
    Roothaan,
    /// A quasi-Newton step on the orbital rotations, from `pairs` pairs of the history.
    QuasiNewton { pairs: usize },
    /// The rejected quasi-Newton step's rotation scaled by `scale`.
    RotationSearch { scale: f64 },
    /// The best density built again, exactly.
    Rebuild,
    /// The best orbitals rotated along an unstable mode.
    Escape,
    Final,
}

/// A line search's entry without a build: its energy, and whether both ends were built exactly.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Interpolated {
    energy: f64,
    exact: bool,
}

/// A step's name in the iteration table, `model` naming the interpolation; formatted without allocating.
struct StepLabel {
    step: Step,
    model: EnergyModel,
    accepted: bool,
    /// A full build among incremental ones (not the start or a rebuild, which are named as such).
    full: bool,
}

impl StepLabel {
    fn write(&self, f: &mut impl std::fmt::Write) -> std::fmt::Result {
        let model = match self.model {
            EnergyModel::Ediis => "EDIIS",
            EnergyModel::Adiis => "ADIIS",
        };
        match self.step {
            Step::Start => f.write_str("start")?,
            Step::Extrapolation { model_share } if model_share >= 1.0 => f.write_str(model)?,
            Step::Extrapolation { model_share } if model_share <= 0.0 => f.write_str("DIIS")?,
            Step::Extrapolation { model_share } => write!(f, "{model}+DIIS ({:.0}%)", 100.0 * model_share)?,
            Step::LineSearch { lambda, interpolated: None } => write!(f, "line search ({lambda:.3})")?,
            Step::LineSearch { lambda, interpolated: Some(_) } => write!(f, "line search ({lambda:.3}), no build")?,
            Step::Roothaan => f.write_str("Roothaan")?,
            Step::QuasiNewton { pairs } => write!(f, "quasi-Newton ({pairs})")?,
            Step::RotationSearch { scale } => write!(f, "rotation search ({scale:.3})")?,
            Step::Rebuild => f.write_str("best density, exact")?,
            Step::Escape => f.write_str("along the unstable mode")?,
            Step::Final => f.write_str("best density")?,
        }
        if self.full {
            f.write_str(", full")?;
        }
        if !self.accepted {
            f.write_str(", rejected")?;
        }
        Ok(())
    }
}

/// Formatted into a buffer on the stack, so that the table's padding applies.
impl std::fmt::Display for StepLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut buffer = StackText { bytes: [0; 64], len: 0 };
        self.write(&mut buffer)?;
        f.pad(std::str::from_utf8(&buffer.bytes[..buffer.len]).unwrap_or(""))
    }
}

struct StackText {
    bytes: [u8; 64],
    len: usize,
}

impl std::fmt::Write for StackText {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let end = self.len + s.len();
        if end > self.bytes.len() {
            return Err(std::fmt::Error);
        }
        self.bytes[self.len..end].copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

/// An energy change, blank when there is none (the first build); formatted without allocating.
struct Change(f64);

impl std::fmt::LowerExp for Change {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_nan() {
            f.pad("")
        } else {
            std::fmt::LowerExp::fmt(&self.0, f)
        }
    }
}

/// One history entry, its matrices allocated once: per block D, F, F D - D F.
struct Entry {
    density: Vec<Matrix<f64>>,
    fock: Vec<Matrix<f64>>,
    error: Vec<Matrix<f64>>,
    energy: f64,
    /// Aufbau occupations (every one 0 or the maximum); false for a line search's mixed density.
    integer: bool,
    /// Built exactly (not incrementally).
    exact: bool,
    /// The iteration that made it, for the age of entries.
    build: usize,
}

/// Orbitals and occupations per block.
struct Orbitals {
    orbitals: Vec<Matrix<f64>>,
    occupations: Vec<Vec<f64>>,
}

impl Orbitals {
    fn new(blocks: usize, ndim: usize) -> Self {
        Orbitals {
            orbitals: (0..blocks).map(|_| Matrix::new(ndim, ndim)).collect(),
            occupations: (0..blocks).map(|_| vec![0.0; ndim]).collect(),
        }
    }

    fn copy_from(&mut self, other: &Orbitals) {
        for (mine, theirs) in self.orbitals.iter_mut().zip(&other.orbitals) {
            mine.get_data_mut().copy_from_slice(theirs.get_data());
        }
        for (mine, theirs) in self.occupations.iter_mut().zip(&other.occupations) {
            mine.copy_from_slice(theirs);
        }
    }
}

/// The convergence decision, once per iteration on the best entry.
///
/// Converged when the largest error (the largest element of the error matrices: size-intensive, where an RMS over all
/// elements is diluted by the system's size) is at most the threshold and so is the energy still to be gained (in Eh),
/// estimated from the last step that advanced the best entry. Near a minimum the iterations converge linearly, the
/// error falling by a ratio q a step, and the energy above the minimum is quadratic in the error, so it falls by q^2 a
/// step; summing the remaining steps, the energy to go after a step that changed the energy by dE is |dE| q^2 / (1 -
/// q^2). Along a soft mode q is close to 1 and that is many times the last change, while the error is already small. A
/// step with q >= 1 gives no estimate (not converged); a change within the energy's rounding noise (`NOISE_ULPS` ulp)
/// gives nothing to extrapolate (converged on the error alone), as does the start, before any step.
///
/// Once the energy has reached its double-precision resolution (a couple of ulp), a step is accepted only when it
/// lowers the error, and the error can stop moving although the solution is exact to everything the energy can
/// express: an error g corresponds to an energy error of about g^2, so an error below sqrt(2 resolution) is beyond
/// what the energy resolves. Such a stall is convergence when both hold: the energy has not changed beyond its
/// resolution for `STAGNATION_ITERATIONS` iterations, and the error is below that floor. A stall with a larger error
/// is not.
#[derive(Default)]
pub(crate) struct ConvergenceMonitor {
    threshold: f64,
    stagnant_iterations: usize,
    /// The estimated energy above the minimum (Eh), from the last step that advanced the best entry.
    pub energy_to_go: f64,
    /// Whether the error is below what the energy resolves.
    pub at_numerical_floor: bool,
}

const STAGNATION_ITERATIONS: usize = 5;

/// Energy changes up to this many ulp of the energy are rounding.
const RESOLUTION_ULPS: f64 = 2.0;

impl ConvergenceMonitor {
    pub(crate) fn new(threshold: f64) -> Self {
        ConvergenceMonitor { threshold, ..Default::default() }
    }

    /// The largest energy change that is rounding: `RESOLUTION_ULPS` ulp of `energy`.
    fn resolution(energy: f64) -> f64 {
        RESOLUTION_ULPS * f64::EPSILON * energy.abs()
    }

    /// A step has advanced the best entry to `energy`, changing it by `change`, its RMS error `error_ratio` times the
    /// previous best's (the rate of the linear convergence, from every element).
    pub(crate) fn advanced(&mut self, energy: f64, change: f64, error_ratio: f64) {
        let q2 = error_ratio * error_ratio;
        self.energy_to_go = if change.abs() <= NOISE_ULPS * f64::EPSILON * energy.abs() {
            0.0
        } else if q2 < 1.0 {
            change.abs() * q2 / (1.0 - q2)
        } else {
            f64::INFINITY
        };
    }

    /// Whether the error is within the threshold while the energy to go is not.
    pub(crate) fn held_by_energy(&self, error: f64) -> bool {
        error <= self.threshold && self.energy_to_go > self.threshold
    }

    /// Whether an entry of `energy` and largest error `error` may be converged once its build is exact: the energy to
    /// go within the threshold, and the error within it or below what the energy resolves (a stall at that floor is
    /// judged on exact energies).
    pub(crate) fn awaits_exact(&self, energy: f64, error: f64) -> bool {
        self.energy_to_go <= self.threshold && error <= self.threshold.max(Self::resolution(energy).sqrt())
    }

    /// `energy` the best energy, `change` its change since the previous iteration, `error` its largest error.
    pub(crate) fn judge(&mut self, energy: f64, change: f64, error: f64) -> bool {
        if error <= self.threshold && self.energy_to_go <= self.threshold {
            return true;
        }
        let resolution = Self::resolution(energy);
        if change.abs() <= resolution {
            self.stagnant_iterations += 1;
        } else {
            self.stagnant_iterations = 0;
        }
        if self.stagnant_iterations >= STAGNATION_ITERATIONS && error <= resolution.sqrt() {
            self.at_numerical_floor = true;
            return true;
        }
        false
    }

    /// The energy's resolution and the error it can resolve, for the report.
    fn floor(energy: f64) -> (f64, f64) {
        (f64::EPSILON * energy.abs(), Self::resolution(energy).sqrt())
    }
}

/// The solver's history and scratch, allocated once for `blocks` blocks of dimension `ndim`. Persistent memory:
/// `bytes(blocks, ndim, quasi_newton)`, about `(3 HISTORY + 4) blocks + 6` matrices of `ndim^2`, and with quasi-Newton
/// steps `5 blocks + 5` more (the L-BFGS pairs and four vectors of at most `ndim^2 / 4` parameters a block, the
/// rotation's exponential).
pub(crate) struct Solver {
    settings: Settings,
    ndim: usize,
    entries: Vec<Entry>,
    /// Slots of `entries` in use.
    used: Vec<usize>,
    /// B_ij and T_ij by slot.
    error_overlap: Matrix<f64>,
    density_fock: Matrix<f64>,
    best: Orbitals,
    trial: Orbitals,
    /// A rejected trial's orbitals, kept through the rebuild of the best that followed it.
    held: Orbitals,
    trial_fock: Vec<Matrix<f64>>,
    // Scratch: the extrapolated Fock matrix (and the mixed density), the eigenvectors, the eigenvalues and LAPACK's
    // work, a product, the density's scaled orbitals and their transpose.
    combined: Matrix<f64>,
    vectors: Matrix<f64>,
    values: Vec<f64>,
    eigen_work: Vec<f64>,
    product: Matrix<f64>,
    scaled: Matrix<f64>,
    transposed: Matrix<f64>,
    // The extrapolations' small systems: weights per slot, the DIIS matrix and its pseudo-inverse, the model's
    // quadratic and linear terms, the minimizer.
    weights: Vec<f64>,
    diis_weights: Vec<f64>,
    model_weights: Vec<f64>,
    diis_slots: Vec<usize>,
    diis_matrix: Matrix<f64>,
    diis_inverse: Matrix<f64>,
    small_values: Vec<f64>,
    small_vectors: Matrix<f64>,
    small_work: Vec<f64>,
    quadratic: Matrix<f64>,
    linear: Vec<f64>,
    minimizer: SimplexMinimizer,
    // The quasi-Newton steps (empty without them): occupied orbitals per block, the L-BFGS history, the gradient and
    // diagonal Hessian at the best entry, the step from it and the scale of the trial along it, the gradient at a
    // rejected trial, and the rotation's exponential (into `vectors`; kappa in `combined`).
    occupied: Vec<usize>,
    quasi_newton: QuasiNewton,
    rotation_gradient: Vec<f64>,
    /// With a density threshold: the total density of the last accepted entry (ndim x ndim; empty without one).
    accepted_density: Matrix<f64>,
    rotation_diagonal: Vec<f64>,
    rotation_step: Vec<f64>,
    rotation_scale: f64,
    trial_gradient: Vec<f64>,
    rotation: OrbitalRotation,
    /// The stability check's eigensolver (`None` without the check).
    stability: Option<LowestEigenvalue>,
    /// The best entry's error at the Schwarz level a probe left, per block.
    probe_error: Vec<Matrix<f64>>,
}

impl Solver {
    /// What `new(settings, ndim)` allocates for `blocks` blocks, in bytes; `quasi_newton_pairs` the L-BFGS pairs,
    /// `None` without rotations (neither quasi-Newton steps nor the stability check), `stability` with the check.
    pub(crate) fn bytes(blocks: usize, ndim: usize, quasi_newton_pairs: Option<usize>, stability: bool) -> usize {
        let history = ((3 * HISTORY + 5) * blocks + 6) * ndim * ndim * size_of::<f64>();
        let parameters = blocks * ndim * ndim / 4;
        let rotations = |pairs| QuasiNewton::bytes(parameters, pairs) + 4 * parameters * size_of::<f64>() + OrbitalRotation::bytes(ndim);
        let check = if stability { LowestEigenvalue::bytes(parameters) } else { 0 };
        history + quasi_newton_pairs.map_or(0, rotations) + check
    }

    pub(crate) fn new(settings: Settings, ndim: usize) -> Self {
        let blocks = settings.particles.len();
        let square = || Matrix::<f64>::new(ndim, ndim);
        let per_block = || (0..blocks).map(|_| square()).collect::<Vec<_>>();
        // Quasi-Newton steps need every block's occupied orbitals filled: a whole number of them.
        let occupied: Option<Vec<usize>> = settings
            .particles
            .iter()
            .map(|&n| {
                let k = n / settings.maximum_occupation;
                (k.fract() == 0.0 && k >= 0.0 && k <= ndim as f64).then_some(k as usize)
            })
            .collect();
        let occupied = occupied.filter(|_| settings.quasi_newton_error > 0.0 || settings.stability).unwrap_or_default();
        let parameters: usize = occupied.iter().map(|&o| o * (ndim - o)).sum();
        let rotation_dimension = if occupied.is_empty() { 0 } else { ndim };
        let quasi_newton = QuasiNewton::new(parameters, settings.quasi_newton_pairs);
        let settings_stability = settings.stability;
        let settings_density = settings.density_threshold.is_some();
        let entries = (0..HISTORY)
            .map(|_| Entry { density: per_block(), fock: per_block(), error: per_block(), energy: 0.0, integer: true, exact: true, build: 0 })
            .collect();
        Solver {
            settings,
            ndim,
            entries,
            used: Vec::with_capacity(HISTORY),
            error_overlap: Matrix::new(HISTORY, HISTORY),
            density_fock: Matrix::new(HISTORY, HISTORY),
            best: Orbitals::new(blocks, ndim),
            trial: Orbitals::new(blocks, ndim),
            held: Orbitals::new(blocks, ndim),
            trial_fock: per_block(),
            combined: square(),
            vectors: square(),
            values: vec![0.0; ndim],
            eigen_work: vec![0.0; eigenvectors_work_len(ndim)],
            product: square(),
            scaled: square(),
            transposed: square(),
            weights: vec![0.0; HISTORY],
            diis_weights: vec![0.0; HISTORY],
            model_weights: vec![0.0; HISTORY],
            diis_slots: Vec::with_capacity(HISTORY),
            diis_matrix: Matrix::new(HISTORY, HISTORY),
            diis_inverse: Matrix::new(HISTORY, HISTORY),
            small_values: vec![0.0; HISTORY],
            small_vectors: Matrix::new(HISTORY, HISTORY),
            small_work: vec![0.0; eigenvectors_work_len(HISTORY)],
            quadratic: Matrix::new(HISTORY, HISTORY),
            linear: vec![0.0; HISTORY],
            minimizer: SimplexMinimizer::new(HISTORY),
            occupied,
            quasi_newton,
            rotation_gradient: vec![0.0; parameters],
            accepted_density: if settings_density { square() } else { Matrix::new(0, 0) },
            rotation_diagonal: vec![0.0; parameters],
            rotation_step: vec![0.0; parameters],
            rotation_scale: 1.0,
            trial_gradient: vec![0.0; parameters],
            rotation: OrbitalRotation::new(rotation_dimension),
            stability: (settings_stability && parameters > 0).then(|| LowestEigenvalue::new(parameters)),
            probe_error: per_block(),
        }
    }

    fn blocks(&self) -> usize {
        self.settings.particles.len()
    }

    /// Runs the iterations; the builder's last build is of the returned (best) density.
    pub(crate) fn run(&mut self, builder: &mut dyn FockBuild, start: Start<'_>) -> Outcome {
        let mut monitor = ConvergenceMonitor::new(self.settings.threshold);
        self.used.clear();
        let from_orbitals = matches!(start, Start::Orbitals(_));
        match start {
            Start::Fock(fock) => {
                for block in 0..self.blocks() {
                    self.combined.get_data_mut().copy_from_slice(fock.get_data());
                    self.diagonalize_into_trial(block);
                }
            }
            Start::Orbitals(blocks) => {
                for ((orbitals, occupations), (trial, trial_occupations)) in
                    blocks.iter().zip(self.trial.orbitals.iter_mut().zip(self.trial.occupations.iter_mut()))
                {
                    trial.get_data_mut().copy_from_slice(orbitals.get_data());
                    trial_occupations.copy_from_slice(occupations);
                }
            }
        }
        let table = self.settings.verbosity >= 1;
        let dipoles = builder.induces_dipoles();
        if table {
            print_header(dipoles);
        }

        // Iterations are the table's rows; builds count the Fock builds (an interpolated line search is a row without
        // one), `last_build` is the iteration of the builder's last build.
        let mut iterations = 0;
        let mut builds = 0;
        let mut last_build = 0;
        let mut best_slot = usize::MAX;
        let mut step = Step::Start;
        let mut rejections = 0;
        // Quasi-Newton steps: taken now, taken at all, given up for the rest of the run; rejections in a row.
        let mut quasi_newton = false;
        let mut quasi_newton_used = false;
        let mut quasi_newton_ended = false;
        let mut rotation_rejections = 0;
        let mut converged = false;
        let mut previous_best_energy = f64::NAN;
        // Stability checks made, the last one's verdict, and the build of the saddle point being left.
        let mut checks = 0;
        let mut stability = None;
        let mut escaping_from = None;
        // A rejected trial kept through the rebuild of the best (its slot, and whether it was a rotation), for the step
        // after the rejection once the rebuild has confirmed it.
        let mut held_rejection: Option<(usize, bool)> = None;
        // The screening steps: k once a probe has measured it, a probe under way (the level it left, the largest error
        // and the energy to go there), and the largest error before the last step.
        let mut screening_k: Option<f64> = None;
        let mut probe: Option<(f64, f64, f64)> = None;
        // The best entry's build when the history was last cleared for want of an accepted step: the same best at the
        // next clearing is a stall.
        let mut cleared_at: Option<usize> = None;
        let mut before_step: Option<f64> = None;
        // The energy's noise in the builds (Eh): the largest difference seen between a density's energy and its build
        // again (exact, or at a finer Schwarz level). A step whose energy rises by no more, and that lowers the error,
        // is not judged by its energy.
        let mut energy_noise = 0.0f64;
        // With a density threshold: the total density's change between the last two accepted entries.
        let mut density_change = f64::INFINITY;
        loop {
            let started = Instant::now();
            iterations += 1;
            let (energy, exact, solve) = match step {
                Step::LineSearch { interpolated: Some(Interpolated { energy, exact }), .. } => (energy, exact, None),
                _ => {
                    let energy = builder.build(&self.trial.orbitals, &self.trial.occupations, &mut self.trial_fock);
                    builds += 1;
                    last_build = iterations;
                    (energy, builder.exact(), builder.dipole_solve())
                }
            };
            let rebuild = step == Step::Rebuild;
            let integer = match step {
                Step::LineSearch { .. } => self.trial_is_integer(),
                Step::Start if from_orbitals => self.trial_is_integer(),
                Step::Rebuild => self.entries[best_slot].integer,
                _ => true,
            };
            let previous = (best_slot != usize::MAX).then(|| (self.entries[best_slot].energy, self.error_overlap[(best_slot, best_slot)]));
            // A rebuild of the best density replaces its entry.
            let replace = rebuild.then_some(best_slot);
            let slot = report::timed(crate::phases::HISTORY, || self.insert(energy, integer, exact, iterations, best_slot, replace));
            if let Some((before, _)) = previous.filter(|_| rebuild) {
                energy_noise = energy_noise.max((energy - before).abs());
            }
            let accepted = match previous {
                None => true,
                Some(_) if rebuild => true,
                Some((best_energy, best_error)) => {
                    let noise = energy_noise.max(NOISE_ULPS * f64::EPSILON * best_energy.abs());
                    energy < best_energy || (energy - best_energy <= noise && self.error_overlap[(slot, slot)] < best_error)
                }
            };
            let change = previous.map_or(f64::NAN, |(best_energy, _)| energy - best_energy);
            let rotated = matches!(step, Step::QuasiNewton { .. } | Step::RotationSearch { .. } | Step::Escape);
            if let Some((_, best_error)) = previous.filter(|_| accepted && !rebuild) {
                monitor.advanced(energy, change, (self.error_overlap[(slot, slot)] / best_error).sqrt());
            }
            if accepted {
                best_slot = slot;
                self.best.copy_from(&self.trial);
                if step == Step::Start && from_orbitals && integer {
                    self.canonical_start(slot);
                }
                if self.settings.density_threshold.is_some() && !rebuild {
                    density_change = self.accepted_density_change(slot);
                }
                if matches!(step, Step::Extrapolation { .. }) {
                    rejections = 0;
                }
                if rotated {
                    // The step taken and the gradient it started from, for the next pair of the history.
                    vector_math::scale_in_place(&mut self.rotation_step, self.rotation_scale);
                    self.quasi_newton.taken(&self.rotation_gradient, &self.rotation_step);
                    rotation_rejections = 0;
                }
            } else {
                rejections += 1;
                if rotated {
                    rotation_rejections += 1;
                }
            }
            if table {
                let full = builder.incremental() && exact && !matches!(step, Step::Start | Step::Rebuild | Step::LineSearch { interpolated: Some(_), .. });
                let label = StepLabel { step, model: self.settings.model, accepted, full };
                print_iteration(iterations, energy, change, self.error_norms(slot), label, dipoles.then_some(solve), started.elapsed().as_secs_f64());
            }
            // After the rebuild that followed a rejection: a trial still above the rebuilt best gets the step a
            // rejection calls for (its orbitals back in the trial); one below it was rejected by the inexact energies'
            // error alone and becomes the best.
            let mut after_rejection = None;
            if let Some((rejected, rotated_rejection)) = held_rejection.take() {
                if self.entries[rejected].energy < self.entries[best_slot].energy {
                    best_slot = rejected;
                    self.best.copy_from(&self.held);
                } else if rotated_rejection || !quasi_newton {
                    self.trial.copy_from(&self.held);
                    after_rejection = Some((rejected, rotated_rejection));
                } else {
                    self.used.retain(|&s| s != rejected);
                }
            }

            let best_energy = self.entries[best_slot].energy;
            let (_, best_largest) = self.error_norms(best_slot);
            let best_change = best_energy - previous_best_energy;
            previous_best_energy = best_energy;
            let best_exact = self.entries[best_slot].exact;
            builder.guide_induction(best_largest);
            let escaping = escaping_from == Some(self.entries[best_slot].build);
            // A tighter Schwarz level once the error no longer resolves the current one: the best density built again,
            // in full, at it, the energies compared from that build on (the history kept).
            let settled = held_rejection.is_none() && after_rejection.is_none() && builds < self.settings.maximum_iterations;
            if let Some(largest_before) = before_step.take().filter(|_| rebuild) {
                if best_largest > SCREENING_JUMP * largest_before {
                    self.used.retain(|&s| s == best_slot);
                    self.quasi_newton.reset();
                    if table {
                        report::say!("  max|g| {:.3e} after the step against {:.3e} before: history cleared to the best entry", GRADIENT_PER_ERROR * best_largest, GRADIENT_PER_ERROR * largest_before);
                    }
                }
            }
            if let Some((from, largest_at, to_go_at)) = probe.take().filter(|_| rebuild) {
                // The probe's build: the error at the final level against the snapshot at the level left.
                let mut largest_difference = 0.0f64;
                for (now, then) in self.entries[best_slot].error.iter().zip(&self.probe_error) {
                    largest_difference = now.get_data().iter().zip(then.get_data()).fold(largest_difference, |m, (a, b)| m.max((a - b).abs()));
                }
                let delta = builder.agreed(largest_difference);
                let k = SCREENING_MARGIN * delta / from;
                screening_k = Some(k);
                // The best density's energy at the level left against the final one's.
                let level_difference = previous.map_or(0.0, |(before, _)| (energy - before).abs());
                let resolves_error = delta < SCREENING_NOISE * largest_at;
                let resolves_energy = to_go_at >= SCREENING_MARGIN * level_difference;
                let stay = !(resolves_error && resolves_energy);
                if table {
                    report::say!(
                        "  Schwarz screening probed at {}: max|g| {:.2e} apart from the final level's, k = {k:.1e}, the energy {level_difference:.1e}; {}",
                        report::short_e(from),
                        GRADIENT_PER_ERROR * delta,
                        if !resolves_error {
                            "the final level from here".to_string()
                        } else if !resolves_energy {
                            format!("the final level from here (the energy to go, {to_go_at:.1e} Eh, within {SCREENING_MARGIN} times that)")
                        } else {
                            "back to the first".to_string()
                        }
                    );
                }
                if stay {
                    if best_largest > SCREENING_JUMP * largest_at {
                        self.used.retain(|&s| s == best_slot);
                        self.quasi_newton.reset();
                        if table {
                            report::say!("  max|g| {:.3e} at the final level against {:.3e}: history cleared to the best entry", GRADIENT_PER_ERROR * best_largest, GRADIENT_PER_ERROR * largest_at);
                        }
                    }
                } else {
                    // Back at the first level, the best density built again there: the energies compared from that
                    // build.
                    builder.screening_return(from);
                    if table {
                        report::say!("  Schwarz screening back at {}: the best density built again, in full, there", report::short_e(from));
                    }
                    monitor = ConvergenceMonitor::new(self.settings.threshold);
                    previous_best_energy = f64::NAN;
                    self.trial.copy_from(&self.best);
                    step = Step::Rebuild;
                    continue;
                }
            } else if self.entries[best_slot].integer && !escaping && settled {
                if screening_k.is_none() && !builder.at_final_screening() && best_largest < SCREENING_PROBE * self.settings.threshold {
                    for (snapshot, error) in self.probe_error.iter_mut().zip(&self.entries[best_slot].error) {
                        snapshot.get_data_mut().copy_from_slice(error.get_data());
                    }
                    let to_go = monitor.energy_to_go;
                    if let Some(from) = builder.screening_probe() {
                        probe = Some((from, best_largest, to_go));
                        if table {
                            report::say!("  Schwarz screening probe: the best density built again, in full, at the final level");
                        }
                        monitor = ConvergenceMonitor::new(self.settings.threshold);
                        previous_best_energy = f64::NAN;
                        self.trial.copy_from(&self.best);
                        step = Step::Rebuild;
                        continue;
                    }
                }
                if let Some((from, to)) = screening_k.and_then(|k| builder.screening_step(best_largest, self.settings.threshold, k)) {
                    before_step = Some(best_largest);
                    if table {
                        report::say!("  Schwarz screening from {} to {}: the best density built again, in full, there", report::short_e(from), report::short_e(to));
                    }
                    monitor = ConvergenceMonitor::new(self.settings.threshold);
                    previous_best_energy = f64::NAN;
                    self.trial.copy_from(&self.best);
                    step = Step::Rebuild;
                    continue;
                }
            }
            let density_settled = self.settings.density_threshold.is_none_or(|t| density_change <= t);
            if self.entries[best_slot].integer && best_exact && !escaping && builder.at_final_screening() && monitor.judge(best_energy, best_change, best_largest) && density_settled {
                if self.stability.is_some() && checks < STABILITY_CHECKS {
                    checks += 1;
                    let (verdict, products) = self.check_stability(builder, best_slot, quasi_newton_used, table);
                    builds += products;
                    // The builder's last build is the check's.
                    last_build = usize::MAX;
                    stability = Some(verdict);
                    if matches!(verdict, Verdict::Unstable { .. }) && builds < self.settings.maximum_iterations {
                        self.escape();
                        self.used.retain(|&s| s == best_slot);
                        self.quasi_newton.reset();
                        quasi_newton = true;
                        quasi_newton_used = true;
                        quasi_newton_ended = false;
                        rotation_rejections = 0;
                        rejections = 0;
                        escaping_from = Some(self.entries[best_slot].build);
                        monitor = ConvergenceMonitor::new(self.settings.threshold);
                        builder.allow_inexact();
                        step = Step::Escape;
                        continue;
                    }
                }
                converged = true;
                if monitor.at_numerical_floor && table {
                    let (resolution, floor) = ConvergenceMonitor::floor(best_energy);
                    report::say!(
                        "The energy has not changed beyond its resolution ({resolution:.1e}) for {STAGNATION_ITERATIONS} \
                         iterations and the largest error ({best_largest:.3e}) is below the {floor:.1e} the energy can resolve, \
                         although above the requested {:.1e}: treating the SCF as converged.",
                        self.settings.threshold
                    );
                }
                break;
            }
            if table && monitor.held_by_energy(best_largest) {
                report::say!("  max|g| within the threshold, energy to go {:.1e} Eh: continuing", monitor.energy_to_go);
            } else if table && !density_settled && best_largest <= self.settings.threshold {
                report::say!("  max|g| within the threshold, density change {density_change:.1e}: continuing (the induced dipoles)");
            }
            if builds >= self.settings.maximum_iterations {
                break;
            }

            if quasi_newton && rotation_rejections >= REJECTIONS_BEFORE_RESET {
                quasi_newton = false;
                quasi_newton_ended = true;
                escaping_from = None;
                if table {
                    report::say!("  {REJECTIONS_BEFORE_RESET} quasi-Newton steps rejected in a row: extrapolations from here");
                }
            }
            if !quasi_newton
                && !quasi_newton_ended
                && !self.occupied.is_empty()
                && self.entries[best_slot].integer
                && best_largest <= self.settings.quasi_newton_error
            {
                quasi_newton = true;
                quasi_newton_used = true;
                self.quasi_newton.reset();
            }
            let reset = !quasi_newton && rejections >= REJECTIONS_BEFORE_RESET;
            if reset {
                self.used.retain(|&s| s == best_slot);
                rejections = 0;
                builder.restart();
                if table {
                    report::say!("  {REJECTIONS_BEFORE_RESET} rejected steps without an accepted extrapolation: history cleared to the best entry");
                }
                // The same best entry at two clearings in a row: no step lowers the energy beyond what the builds
                // resolve. At a coarser Schwarz level the best density is built again at the final one; at the final
                // level the SCF stops with the best entry.
                let build = self.entries[best_slot].build;
                if cleared_at.replace(build) == Some(build) {
                    if !builder.at_final_screening() {
                        if builder.screening_probe().is_some() {
                            if table {
                                report::say!("  The same best entry at two clearings: the final Schwarz level from here, the best density built again, in full, there");
                            }
                            cleared_at = None;
                            monitor = ConvergenceMonitor::new(self.settings.threshold);
                            previous_best_energy = f64::NAN;
                            self.trial.copy_from(&self.best);
                            step = Step::Rebuild;
                            continue;
                        }
                    } else {
                        if table {
                            report::say!(
                                "  The same best entry at two clearings at the final Schwarz level: no step lowers the energy beyond what the builds resolve; stopping at max|g| {:.3e}",
                                GRADIENT_PER_ERROR * best_largest
                            );
                        }
                        break;
                    }
                }
            }
            // An exact build rejected against an inexact best: the best's energy may be too low by the inexact builds'
            // accumulated error, so it is built again exactly before the next comparison.
            let drifted = !accepted && exact && !best_exact;
            // An inexact best entry that would be converged is confirmed by exact builds; so is one whose error is
            // within the threshold when the inexact builds' error has shown itself to exceed the energy's changes.
            if !best_exact && (monitor.awaits_exact(best_energy, best_largest) || (drifted && best_largest <= self.settings.threshold)) {
                builder.request_exact();
            } else if drifted {
                builder.request_exact_next();
            }
            step = if !best_exact && (drifted || builder.exact_from_next()) {
                if !accepted {
                    if drifted {
                        held_rejection = Some((slot, rotated));
                        self.held.copy_from(&self.trial);
                    } else {
                        self.used.retain(|&s| s != slot);
                    }
                }
                self.trial.copy_from(&self.best);
                Step::Rebuild
            } else {
                report::timed(crate::phases::STEP, || {
                    if let Some((rejected, rotated_rejection)) = after_rejection {
                        let step = if rotated_rejection { self.rotation_search(best_slot, rejected) } else { self.line_search(best_slot, rejected) };
                        self.used.retain(|&s| s != rejected);
                        return step;
                    }
                    if quasi_newton {
                        if accepted {
                            self.quasi_newton_step(best_slot)
                        } else if rotated {
                            let step = self.rotation_search(best_slot, slot);
                            self.used.retain(|&s| s != slot);
                            step
                        } else {
                            self.used.retain(|&s| s != slot);
                            self.quasi_newton_step(best_slot)
                        }
                    } else if accepted || reset {
                        self.extrapolate(best_slot, best_largest)
                    } else {
                        let step = self.line_search(best_slot, slot);
                        self.used.retain(|&s| s != slot);
                        step
                    }
                })
            };
        }

        // The builder keeps what its last build was given; the last build was not the best when it was rejected.
        if self.entries[best_slot].build != last_build {
            builder.request_exact();
            self.trial.copy_from(&self.best);
            let started = Instant::now();
            let energy = builder.build(&self.trial.orbitals, &self.trial.occupations, &mut self.trial_fock);
            iterations += 1;
            builds += 1;
            if table {
                let label = StepLabel { step: Step::Final, model: self.settings.model, accepted: true, full: false };
                print_iteration(iterations, energy, f64::NAN, self.error_norms(best_slot), label, dipoles.then(|| builder.dipole_solve()), started.elapsed().as_secs_f64());
            }
        }
        if converged && table {
            report::say!("Converged to energy {:.10}", self.entries[best_slot].energy);
        }
        Outcome { energy: self.entries[best_slot].energy, converged, quasi_newton: quasi_newton_used, stability, builds }
    }

    /// The total density of entry `slot` (every block's) against the last accepted one's (Frobenius norm of the
    /// difference), which it then replaces. Allocates nothing.
    fn accepted_density_change(&mut self, slot: usize) -> f64 {
        for block in &self.entries[slot].density {
            self.accepted_density.add_scaled_in_place(block, -1.0);
        }
        let change = vector_math::norm(self.accepted_density.get_data());
        self.accepted_density.fill(0.0);
        for block in &self.entries[slot].density {
            self.accepted_density.add_in_place(block);
        }
        change
    }

    /// The stability check at the converged best entry (an exact aufbau density): the gradient and diagonal Hessian
    /// there, the lowest eigenvalue from the last quasi-Newton step (when there was one) and the rotation of least
    /// diagonal, one exact build per product. Returns the verdict and the builds; the eigenvector stays in the check.
    fn check_stability(&mut self, builder: &mut dyn FockBuild, best: usize, quasi_newton_used: bool, table: bool) -> (Verdict, usize) {
        rotation_gradient_into(
            &self.best.orbitals,
            &self.entries[best].fock,
            &self.occupied,
            self.settings.maximum_occupation,
            (&mut self.product, &mut self.scaled),
            &mut self.rotation_gradient,
            Some(&mut self.rotation_diagonal),
        );
        let mut check = self.stability.take().expect("the stability check's buffers");
        check.clear();
        if quasi_newton_used {
            check.add_start(&self.rotation_step);
        }
        let least = self.rotation_diagonal.iter().enumerate().fold(0, |k, (i, &d)| if d < self.rotation_diagonal[k] { i } else { k });
        check.add_unit_start(least);
        // Out of `self` while the products borrow it; `take` leaves an empty vector, no allocation.
        let diagonal = std::mem::take(&mut self.rotation_diagonal);
        let verbose = self.settings.verbosity >= 5;
        let (verdict, products) = check.solve(
            &diagonal,
            |v, out| self.hessian_product(builder, v, out),
            |k, theta, residual| {
                if verbose {
                    report::say!("  stability check, {k} builds: lowest curvature {theta:.4e}, residual {residual:.2e}");
                }
            },
        );
        self.rotation_diagonal = diagonal;
        self.stability = Some(check);
        if table {
            match verdict {
                Verdict::Stable { lowest, residual } => {
                    report::say!("  Stability: lowest curvature {lowest:.3e} (residual {residual:.1e}) after {products} builds: a minimum")
                }
                Verdict::Unstable { curvature, .. } => {
                    report::say!("  Stability: a curvature of {curvature:.3e} after {products} builds: a saddle point, continuing along its mode")
                }
                Verdict::Undecided { lowest, residual } => report::say!(
                    "  Stability: lowest curvature {lowest:.3e} (residual {residual:.1e}) after {products} builds: undecided"
                ),
            }
        }
        (verdict, products)
    }

    /// The Hessian of the energy in the rotations times `v`: the change of the rotation gradient over a rotation of
    /// norm `FINITE_DIFFERENCE_ROTATION` along `v` from the best orbitals (whose gradient is `rotation_gradient`),
    /// through one exact build.
    fn hessian_product(&mut self, builder: &mut dyn FockBuild, v: &[f64], out: &mut [f64]) {
        let length = FINITE_DIFFERENCE_ROTATION / vector_math::dot(v, v).sqrt();
        for (s, &x) in self.rotation_step.iter_mut().zip(v) {
            *s = length * x;
        }
        self.rotation_scale = 1.0;
        self.rotate_into_trial();
        builder.request_exact_next();
        builder.build(&self.trial.orbitals, &self.trial.occupations, &mut self.trial_fock);
        rotation_gradient_into(
            &self.trial.orbitals,
            &self.trial_fock,
            &self.occupied,
            self.settings.maximum_occupation,
            (&mut self.product, &mut self.scaled),
            &mut self.trial_gradient,
            None,
        );
        for ((o, &g), &g0) in out.iter_mut().zip(&self.trial_gradient).zip(&self.rotation_gradient) {
            *o = (g - g0) / length;
        }
    }

    /// The trial: the best orbitals rotated along the stability check's eigenvector, its largest rotation
    /// `ESCAPE_ROTATION` (the gradient at the best orbitals stays in `rotation_gradient`, for a search along it).
    fn escape(&mut self) {
        let vector = &self.stability.as_ref().expect("the stability check's buffers").vector;
        let largest = vector.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (s, &x) in self.rotation_step.iter_mut().zip(vector) {
            *s = ESCAPE_ROTATION / largest * x;
        }
        self.rotation_scale = 1.0;
        self.rotate_into_trial();
    }

    /// Puts the trial (its orbitals, Fock matrices and `energy`) into the history, in slot `replace`, else in a free
    /// slot or that of the oldest entry other than `keep`, and fills its rows of the tables. Returns the slot.
    fn insert(&mut self, energy: f64, integer: bool, exact: bool, build: usize, keep: usize, replace: Option<usize>) -> usize {
        let slot = if let Some(slot) = replace {
            slot
        } else if self.used.len() < HISTORY {
            let free = (0..HISTORY).find(|s| !self.used.contains(s)).expect("a free slot");
            self.used.push(free);
            free
        } else {
            let (position, &oldest) = self
                .used
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s != keep)
                .min_by_key(|&(_, &s)| self.entries[s].build)
                .expect("an entry other than the best");
            self.used[position] = oldest;
            oldest
        };

        let entry = &mut self.entries[slot];
        entry.energy = energy;
        entry.integer = integer;
        entry.exact = exact;
        entry.build = build;
        for block in 0..self.trial.orbitals.len() {
            orbitals::density_from_coefficients_into(
                &self.trial.orbitals[block],
                &self.trial.occupations[block],
                &mut self.scaled,
                &mut self.transposed,
                &mut entry.density[block],
            );
            entry.fock[block].get_data_mut().copy_from_slice(self.trial_fock[block].get_data());
            // F and D are symmetric, so D F = (F D)^T and the error is F D - (F D)^T.
            entry.fock[block].matmul_prealloc(&entry.density[block], &mut self.product);
            self.product.transpose_prealloc(&mut entry.error[block]);
            entry.error[block].scale_in_place(-1.0);
            entry.error[block].add_in_place(&self.product);
        }

        for &other in &self.used {
            let (mut overlap, mut trace_new_other, mut trace_other_new) = (0.0, 0.0, 0.0);
            let (new, old) = (&self.entries[slot], &self.entries[other]);
            for block in 0..new.density.len() {
                overlap += new.error[block].frobenius_inner(&old.error[block]);
                trace_new_other += new.density[block].frobenius_inner(&old.fock[block]);
                trace_other_new += old.density[block].frobenius_inner(&new.fock[block]);
            }
            self.error_overlap[(slot, other)] = overlap;
            self.error_overlap[(other, slot)] = overlap;
            self.density_fock[(slot, other)] = trace_new_other;
            self.density_fock[(other, slot)] = trace_other_new;
        }
        slot
    }

    /// The RMS (over every element of every block) and the largest element of an entry's error.
    fn error_norms(&self, slot: usize) -> (f64, f64) {
        let elements = (self.blocks() * self.ndim * self.ndim) as f64;
        let largest = self.entries[slot]
            .error
            .iter()
            .flat_map(|e| e.get_data().iter())
            .fold(0.0f64, |m, v| m.max(v.abs()));
        ((self.error_overlap[(slot, slot)] / elements).sqrt(), largest)
    }

    /// A start from orbitals (a restart, another stage's) made canonical in its build's Fock matrix within the occupied
    /// and within the virtual orbitals (`orbitals::canonical_orbitals`, occupied first as an aufbau entry's): the same
    /// density and energy, in orbitals adapted to the point group and diagonal in the Fock matrix within each space, as
    /// the quasi-Newton step's diagonal Hessian (F_aa - F_ii) and its occupied-virtual rotations assume. The virtual
    /// orbitals of a start are otherwise an arbitrary complement of the occupied ones (`hdf5::initial_orbitals`), and
    /// a step in them mixes irreps. Once, at the start; it allocates.
    fn canonical_start(&mut self, slot: usize) {
        let blocks = self.best.orbitals.iter_mut().zip(self.best.occupations.iter_mut()).zip(&self.entries[slot].fock);
        for ((orbitals, occupations), fock) in blocks {
            let (canonical, _, sorted) = orbitals::canonical_orbitals(orbitals, occupations, fock);
            orbitals.get_data_mut().copy_from_slice(canonical.get_data());
            occupations.copy_from_slice(&sorted);
        }
    }

    fn trial_is_integer(&self) -> bool {
        let max = self.settings.maximum_occupation;
        self.trial.occupations.iter().flatten().all(|&n| n == 0.0 || n == max)
    }

    /// The trial from sum_i w_i F_i, w the blend of DIIS and the energy model by the best entry's largest error.
    fn extrapolate(&mut self, best: usize, largest_error: f64) -> Step {
        let model_share = ((largest_error - PURE_DIIS_ERROR) / (PURE_MODEL_ERROR - PURE_DIIS_ERROR)).clamp(0.0, 1.0);
        let n = self.used.len();
        self.weights[..n].fill(0.0);
        if model_share < 1.0 {
            self.diis(best);
            for (w, &d) in self.weights[..n].iter_mut().zip(&self.diis_weights[..n]) {
                *w += (1.0 - model_share) * d;
            }
        }
        if model_share > 0.0 {
            self.energy_model(best);
            for (w, &m) in self.weights[..n].iter_mut().zip(&self.model_weights[..n]) {
                *w += model_share * m;
            }
        }
        if self.settings.verbosity >= 5 {
            report::say!("  weights by build: {}", self.describe_weights());
        }
        for block in 0..self.blocks() {
            self.combined.get_data_mut().fill(0.0);
            for (&slot, &w) in self.used.iter().zip(&self.weights[..n]) {
                if w != 0.0 {
                    self.combined.add_scaled_in_place(&self.entries[slot].fock[block], w);
                }
            }
            self.diagonalize_into_trial(block);
        }
        if self.settings.verbosity >= 5 {
            report::say!("  slope toward the trial: {:.4e}", self.slope_toward_trial(best));
        }
        Step::Extrapolation { model_share }
    }

    /// The energy's slope at the best entry toward the trial, sum_blocks tr(F_best (D_trial - D_best)), before the
    /// trial is built: the line search's slope at its start. A trial with a slope not below zero lies uphill to first
    /// order.
    fn slope_toward_trial(&mut self, best: usize) -> f64 {
        let mut slope = -self.density_fock[(best, best)];
        for block in 0..self.blocks() {
            orbitals::density_from_coefficients_into(
                &self.trial.orbitals[block],
                &self.trial.occupations[block],
                &mut self.scaled,
                &mut self.transposed,
                &mut self.combined,
            );
            slope += self.combined.frobenius_inner(&self.entries[best].fock[block]);
        }
        slope
    }

    fn describe_weights(&self) -> String {
        self.used
            .iter()
            .zip(&self.weights)
            .map(|(&s, w)| format!("{}: {w:.4}", self.entries[s].build))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// DIIS weights over `used` into `diis_weights`: least error norm of sum_i w_i e_i with sum_i w_i = 1, over the
    /// entries whose squared error is at most `DIIS_RESIDUAL_RATIO` times the best's. With B scaled to a unit diagonal,
    /// B~ = S B S (S = diag(B_ii^-1/2)), w = S B~^+ S 1 / (1^T S B~^+ S 1).
    fn diis(&mut self, best: usize) {
        let n = self.used.len();
        self.diis_weights[..n].fill(0.0);
        let smallest = self.used.iter().map(|&s| self.error_overlap[(s, s)]).fold(f64::INFINITY, f64::min);
        self.diis_slots.clear();
        for (position, &s) in self.used.iter().enumerate() {
            let residual = self.error_overlap[(s, s)];
            if residual > 0.0 && residual <= DIIS_RESIDUAL_RATIO * smallest {
                self.diis_slots.push(position);
            }
        }
        let k = self.diis_slots.len();
        let best_position = self.used.iter().position(|&s| s == best).expect("the best entry is in the history");
        if k < 2 {
            self.diis_weights[best_position] = 1.0;
            return;
        }
        let mut scaled = MatrixViewMut::new(k, k, &mut self.diis_matrix.get_data_mut()[..k * k]);
        for (column, &pj) in scaled.iter_mut().zip(&self.diis_slots) {
            let sj = self.used[pj];
            for (entry, &pi) in column.iter_mut().zip(&self.diis_slots) {
                let si = self.used[pi];
                *entry = self.error_overlap[(si, sj)] / (self.error_overlap[(si, si)] * self.error_overlap[(sj, sj)]).sqrt();
            }
        }
        let mut inverse = MatrixViewMut::new(k, k, &mut self.diis_inverse.get_data_mut()[..k * k]);
        let mut vectors = MatrixViewMut::new(k, k, &mut self.small_vectors.get_data_mut()[..k * k]);
        let solved = scaled.symmetric_pseudo_inverse_prealloc(
            DIIS_PSEUDO_INVERSE_THRESHOLD,
            &mut inverse,
            &mut self.small_values[..k],
            &mut vectors,
            &mut self.small_work,
        );
        let mut total = 0.0;
        if solved {
            for (column, &pj) in inverse.iter().zip(&self.diis_slots) {
                let sj = self.used[pj];
                let scale_j = self.error_overlap[(sj, sj)].sqrt().recip();
                for (&value, &pi) in column.iter().zip(&self.diis_slots) {
                    let si = self.used[pi];
                    let w = value * scale_j * self.error_overlap[(si, si)].sqrt().recip();
                    self.diis_weights[pi] += w;
                    total += w;
                }
            }
        }
        if !solved || !total.is_finite() || total.abs() < f64::MIN_POSITIVE {
            self.diis_weights[..n].fill(0.0);
            self.diis_weights[best_position] = 1.0;
            return;
        }
        vector_math::scale_in_place(&mut self.diis_weights[..n], total.recip());
    }

    /// EDIIS or ADIIS weights over `used` into `model_weights`: the minimum of the model over the simplex.
    fn energy_model(&mut self, best: usize) {
        let n = self.used.len();
        let t = &self.density_fock;
        let r = best;
        let mut a = MatrixViewMut::new(n, n, &mut self.quadratic.get_data_mut()[..n * n]);
        for (column, &j) in a.iter_mut().zip(&self.used) {
            for (entry, &i) in column.iter_mut().zip(&self.used) {
                *entry = match self.settings.model {
                    // -1/2 tr((D_i - D_j)(F_i - F_j)), as 1/2 c^T A c.
                    EnergyModel::Ediis => -0.5 * (t[(i, i)] + t[(j, j)] - t[(i, j)] - t[(j, i)]),
                    // The symmetric part of tr((D_i - D_r)(F_j - F_r)).
                    EnergyModel::Adiis => {
                        let q_ij = t[(i, j)] - t[(i, r)] - t[(r, j)] + t[(r, r)];
                        let q_ji = t[(j, i)] - t[(j, r)] - t[(r, i)] + t[(r, r)];
                        0.5 * (q_ij + q_ji)
                    }
                };
            }
        }
        for (b, &i) in self.linear.iter_mut().zip(&self.used) {
            *b = match self.settings.model {
                EnergyModel::Ediis => self.entries[i].energy,
                // tr(F_r (D_i - D_r)).
                EnergyModel::Adiis => t[(i, r)] - t[(r, r)],
            };
        }
        let a = MatrixView::new(n, n, &self.quadratic.get_data()[..n * n]);
        self.minimizer.minimize(&a, &self.linear[..n], &mut self.model_weights[..n]);
    }

    /// The optimal-damping step between the best entry and the rejected one: the trial is the mixed density at the
    /// minimum of the cubic along the line. A Roothaan step from the best Fock matrix instead when the rejected
    /// density does not lie downhill (its slope at the best density is not negative). With a quadratic energy (EDIIS)
    /// the trial's Fock matrices go into `trial_fock`, interpolated, and the step carries their energy: no build.
    fn line_search(&mut self, best: usize, rejected: usize) -> Step {
        let t = &self.density_fock;
        let (e0, e1) = (self.entries[best].energy, self.entries[rejected].energy);
        let slope0 = t[(rejected, best)] - t[(best, best)];
        let slope1 = t[(rejected, rejected)] - t[(best, rejected)];
        if !(slope0 < 0.0) {
            for block in 0..self.blocks() {
                self.combined.get_data_mut().copy_from_slice(self.entries[best].fock[block].get_data());
                self.diagonalize_into_trial(block);
            }
            return Step::Roothaan;
        }
        let lambda = cubic_minimum(e0, slope0, e1, slope1);
        let quadratic = self.settings.model == EnergyModel::Ediis;
        for block in 0..self.blocks() {
            self.combined.get_data_mut().copy_from_slice(self.entries[best].density[block].get_data());
            self.combined.scale_in_place(1.0 - lambda);
            self.combined.add_scaled_in_place(&self.entries[rejected].density[block], lambda);
            self.natural_orbitals_into_trial(block);
            if quadratic {
                let fock = &mut self.trial_fock[block];
                fock.get_data_mut().copy_from_slice(self.entries[best].fock[block].get_data());
                fock.scale_in_place(1.0 - lambda);
                fock.add_scaled_in_place(&self.entries[rejected].fock[block], lambda);
            }
        }
        let interpolated = quadratic.then(|| Interpolated {
            energy: cubic_value(e0, slope0, e1, slope1, lambda),
            exact: self.entries[best].exact && self.entries[rejected].exact,
        });
        Step::LineSearch { lambda, interpolated }
    }

    /// The quasi-Newton step from the best entry (an aufbau density): its gradient and diagonal Hessian, the L-BFGS
    /// step (a diagonal step instead, the history forgotten, when that does not go downhill), scaled down to
    /// `MAX_ROTATION`, and the trial orbitals rotated by it.
    fn quasi_newton_step(&mut self, best: usize) -> Step {
        rotation_gradient_into(
            &self.best.orbitals,
            &self.entries[best].fock,
            &self.occupied,
            self.settings.maximum_occupation,
            (&mut self.product, &mut self.scaled),
            &mut self.rotation_gradient,
            Some(&mut self.rotation_diagonal),
        );
        let diagonal = &self.rotation_diagonal;
        // The diagonal's curvature along the last step taken (still in `rotation_step`), for the report.
        let diagonal_curvature = self
            .rotation_step
            .iter()
            .zip(diagonal)
            .map(|(&s, &h)| s * s * h)
            .sum::<f64>()
            / vector_math::dot(&self.rotation_step, &self.rotation_step);
        let inverse = |q: &[f64], out: &mut [f64]| {
            for ((o, &q), &h) in out.iter_mut().zip(q).zip(diagonal) {
                *o = q / h;
            }
        };
        self.quasi_newton.step(&self.rotation_gradient, inverse, &mut self.rotation_step);
        let newest = self.quasi_newton.newest_pair();
        if !(vector_math::dot(&self.rotation_gradient, &self.rotation_step) < 0.0) {
            self.quasi_newton.reset();
            self.quasi_newton.step(&self.rotation_gradient, inverse, &mut self.rotation_step);
        }
        let pairs = self.quasi_newton.pairs();
        let largest = self.rotation_step.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        // The model's change along the step: g.s / 2 for the full step, g.s (1 - a / 2) for one scaled by a.
        let mut capped = 1.0;
        if largest > MAX_ROTATION {
            capped = MAX_ROTATION / largest;
            vector_math::scale_in_place(&mut self.rotation_step, capped);
        }
        if self.settings.verbosity >= 5 {
            if let Some((sy, ss, kept)) = newest {
                report::say!(
                    "  curvature along the last step: {:.4e}, the diagonal's {diagonal_curvature:.4e}{}",
                    sy / ss,
                    if kept { "" } else { ", pair not kept" }
                );
            }
            let slope = vector_math::dot(&self.rotation_gradient, &self.rotation_step);
            report::say!("  slope {slope:.4e}, model change {:.4e}, largest rotation {:.3e}", slope * (1.0 - capped / 2.0), largest.min(MAX_ROTATION));
        }
        self.rotation_scale = 1.0;
        self.rotate_into_trial();
        Step::QuasiNewton { pairs }
    }

    /// After a rejected quasi-Newton step or rotation search (the trial still holds its orbitals): the minimum of the
    /// cubic along the rotation through the best entry and the rejected one, safeguarded, as the next trial. The
    /// history stays: the step accepted from the search is a pair of it like any other, and measures the curvature
    /// the step misjudged.
    fn rotation_search(&mut self, best: usize, rejected: usize) -> Step {
        rotation_gradient_into(
            &self.trial.orbitals,
            &self.entries[rejected].fock,
            &self.occupied,
            self.settings.maximum_occupation,
            (&mut self.product, &mut self.scaled),
            &mut self.trial_gradient,
            None,
        );
        // Slopes per unit of the rejected trial's scale.
        let scale = self.rotation_scale;
        let slope0 = scale * vector_math::dot(&self.rotation_gradient, &self.rotation_step);
        let slope1 = scale * vector_math::dot(&self.trial_gradient, &self.rotation_step);
        let (e0, e1) = (self.entries[best].energy, self.entries[rejected].energy);
        let fraction = cubic_minimum(e0, slope0, e1, slope1).clamp(SEARCH_SHORTEST, SEARCH_LONGEST);
        self.rotation_scale = fraction * scale;
        self.rotate_into_trial();
        Step::RotationSearch { scale: self.rotation_scale }
    }

    /// The trial orbitals: the best ones rotated by `rotation_scale` times the step, `C exp(kappa)` per block, with the
    /// best occupations.
    fn rotate_into_trial(&mut self) {
        let mut parameters = self.rotation_step.as_slice();
        for block in 0..self.blocks() {
            let occupied = self.occupied[block];
            let virtual_ = self.ndim - occupied;
            let (block_step, rest) = parameters.split_at(occupied * virtual_);
            parameters = rest;
            // kappa: the step in the occupied columns' virtual rows, its negative transposed.
            self.combined.get_data_mut().fill(0.0);
            for (i, step) in block_step.chunks_exact(virtual_.max(1)).enumerate() {
                for (target, &x) in self.combined.get_col_mut(i)[occupied..].iter_mut().zip(step) {
                    *target = self.rotation_scale * x;
                }
                for (a, &x) in (occupied..self.ndim).zip(step) {
                    self.combined[(i, a)] = -self.rotation_scale * x;
                }
            }
            self.rotation.exp_into(&self.combined, &mut self.vectors).expect("the orbital rotation");
            self.best.orbitals[block].matmul_prealloc(&self.vectors, &mut self.trial.orbitals[block]);
            self.trial.occupations[block].copy_from_slice(&self.best.occupations[block]);
        }
    }

    /// Diagonalizes `combined` (a Fock matrix) into the trial orbitals of `block`, occupied aufbau.
    fn diagonalize_into_trial(&mut self, block: usize) {
        let ok = self.combined.eigenvectors_prealloc(&mut self.values, &mut self.trial.orbitals[block], &mut self.eigen_work);
        assert!(ok, "the Fock matrix could not be diagonalized");
        let max = self.settings.maximum_occupation;
        let mut left = self.settings.particles[block];
        for occupation in self.trial.occupations[block].iter_mut() {
            let fill = max.min(left).max(0.0);
            *occupation = fill;
            left -= fill;
            if left <= 10.0 * f64::EPSILON * self.settings.particles[block].max(1.0) {
                left = 0.0;
            }
        }
    }

    /// Diagonalizes `combined` (a mixed density) into natural orbitals of `block`, most occupied first, with their
    /// occupations (rounding below zero or above the maximum clamped, near-zero ones zero).
    fn natural_orbitals_into_trial(&mut self, block: usize) {
        let ok = self.combined.eigenvectors_prealloc(&mut self.values, &mut self.vectors, &mut self.eigen_work);
        assert!(ok, "the mixed density could not be diagonalized");
        let max = self.settings.maximum_occupation;
        let tiny = 10.0 * f64::EPSILON * max;
        for ((target, occupation), (source, &value)) in self.trial.orbitals[block]
            .iter_mut()
            .zip(self.trial.occupations[block].iter_mut())
            .zip(self.vectors.iter().zip(&self.values).rev())
        {
            target.copy_from_slice(source);
            *occupation = if value.abs() <= tiny { 0.0 } else if (value - max).abs() <= tiny { max } else { value.clamp(0.0, max) };
        }
    }
}

/// The energy's gradient on the occupied-virtual rotations of every block, for `orbitals` (occupied first, `occupied`
/// of them a block) and their Fock matrices: dE/dkappa_ai = 2 n_max (C^T F C)_ai for C <- C exp(kappa), packed block
/// by block, occupied orbital by occupied orbital. With `diagonal`, also the diagonal Hessian in that frame,
/// 2 n_max max(F_aa - F_ii, `ORBITAL_GAP_FLOOR`). `scratch` holds F C and C^T F C.
fn rotation_gradient_into(
    orbitals: &[Matrix<f64>],
    fock: &[Matrix<f64>],
    occupied: &[usize],
    maximum_occupation: f64,
    (product, mo): (&mut Matrix<f64>, &mut Matrix<f64>),
    gradient: &mut [f64],
    mut diagonal: Option<&mut [f64]>,
) {
    let mut offset = 0;
    for ((c, f), &occupied) in orbitals.iter().zip(fock).zip(occupied) {
        f.matmul_prealloc(c, product);
        c.view_transposed().matmul_prealloc(&*product, mo);
        let n = c.cols();
        let virtual_ = n - occupied;
        let range = offset..offset + occupied * virtual_;
        offset = range.end;
        if virtual_ == 0 {
            continue;
        }
        for (i, (g, column)) in gradient[range.clone()].chunks_exact_mut(virtual_).zip(mo.iter()).enumerate() {
            for (g, &f_ai) in g.iter_mut().zip(&column[occupied..]) {
                *g = 2.0 * maximum_occupation * f_ai;
            }
            if let Some(diagonal) = diagonal.as_deref_mut() {
                let f_ii = mo[(i, i)];
                let h = &mut diagonal[range.start + i * virtual_..range.start + (i + 1) * virtual_];
                for (h, a) in h.iter_mut().zip(occupied..n) {
                    *h = 2.0 * maximum_occupation * (mo[(a, a)] - f_ii).max(ORBITAL_GAP_FLOOR);
                }
            }
        }
    }
}

/// The cubic e(l) = e0 + s0 l + b l^2 + a l^3 with value `e0` and slope `s0` at 0, `e1` and `s1` at 1: (a, b).
fn cubic_coefficients(e0: f64, s0: f64, e1: f64, s1: f64) -> (f64, f64) {
    (s0 + s1 - 2.0 * (e1 - e0), 3.0 * (e1 - e0) - 2.0 * s0 - s1)
}

/// That cubic's value at `l`.
fn cubic_value(e0: f64, s0: f64, e1: f64, s1: f64, l: f64) -> f64 {
    let (a, b) = cubic_coefficients(e0, s0, e1, s1);
    e0 + l * (s0 + l * (b + l * a))
}

/// The minimum on [0, 1] of the cubic with value `e0` and slope `s0` (negative) at 0, `e1` and `s1` at 1.
fn cubic_minimum(e0: f64, s0: f64, e1: f64, s1: f64) -> f64 {
    let (a, b) = cubic_coefficients(e0, s0, e1, s1);
    let value = |l: f64| cubic_value(e0, s0, e1, s1, l);
    // e'(l) = s0 + 2 b l + 3 a l^2.
    let mut candidates = [1.0, f64::NAN, f64::NAN];
    if a.abs() < 1e-14 * (b.abs() + s0.abs()) {
        if b > 0.0 {
            candidates[1] = -s0 / (2.0 * b);
        }
    } else {
        let discriminant = b * b - 3.0 * a * s0;
        if discriminant >= 0.0 {
            let root = discriminant.sqrt();
            candidates[1] = (-b + root) / (3.0 * a);
            candidates[2] = (-b - root) / (3.0 * a);
        }
    }
    candidates
        .into_iter()
        .filter(|l| l.is_finite() && *l > 0.0 && *l <= 1.0)
        .min_by(|x, y| value(*x).total_cmp(&value(*y)))
        .unwrap_or(1.0)
}

/// With induced dipoles, a column of each build's solve: the solver's iterations and the threshold they reached.
fn print_header(dipoles: bool) {
    let column = if dipoles { format!("  {:>14}", "dipoles (to)") } else { String::new() };
    report::say!("  {:>4}  {:>20}  {:>12}  {:>10}  {:>10}  {:<30}{column}  {:>9}", "iter", "energy (Eh)", "change", "RMS|g|", "max|g|", "step", "time (s)");
}

/// `dipoles`: `Some` with induced dipoles, the build's solve (`None` for a row without a build); `rms` and `largest` of
/// the error, printed as the gradient's.
#[allow(clippy::too_many_arguments)]
fn print_iteration(iteration: usize, energy: f64, change: f64, (rms, largest): (f64, f64), step: StepLabel, dipoles: Option<Option<DipoleSolve>>, seconds: f64) {
    let column = match dipoles {
        None => String::new(),
        Some(None) => format!("  {:>14}", ""),
        Some(Some(solve)) => format!("  {:>14}", format!("{:>3} ({:.0e})", solve.iterations, solve.threshold)),
    };
    let (rms, largest) = (GRADIENT_PER_ERROR * rms, GRADIENT_PER_ERROR * largest);
    report::say!("  {iteration:>4}  {energy:>20.10}  {:>12.4e}  {rms:>10.3e}  {largest:>10.3e}  {step:<30}{column}  {seconds:>9.2}", Change(change));
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixTraitMut;

    /// A model with the structure of unrestricted Hartree-Fock: per block F_s = h + g A D A - k A D_s A, the gradient
    /// of E = tr(h D) + g/2 tr(D A D A) - k/2 sum_s tr(D_s A D_s A), D = D_a + D_b, with A symmetric and not commuting
    /// with h. Quadratic in the densities, so EDIIS's model is exact for it. One block is the restricted analogue.
    struct Model {
        h: Matrix<f64>,
        a: Matrix<f64>,
        g: f64,
        k: f64,
        densities: Vec<Matrix<f64>>,
        total: Matrix<f64>,
        scaled: Matrix<f64>,
        transposed: Matrix<f64>,
        product: Matrix<f64>,
        sandwich: Matrix<f64>,
        builds: usize,
    }

    impl Model {
        fn new(ndim: usize, blocks: usize, g: f64, k: f64) -> Self {
            let mut h = Matrix::<f64>::new(ndim, ndim);
            for (j, column) in h.iter_mut().enumerate() {
                for (i, v) in column.iter_mut().enumerate() {
                    *v = if i == j { i as f64 * 0.7 - 1.0 } else { 0.3 / (1.0 + (i as f64 - j as f64).abs()) };
                }
            }
            let mut a = Matrix::<f64>::new(ndim, ndim);
            for (j, column) in a.iter_mut().enumerate() {
                for (i, v) in column.iter_mut().enumerate() {
                    *v = 1.0 / (1.0 + i as f64 + j as f64) + if i == j { 0.5 } else { 0.0 };
                }
            }
            let square = || Matrix::<f64>::new(ndim, ndim);
            Model {
                h,
                a,
                g,
                k,
                densities: (0..blocks).map(|_| square()).collect(),
                total: square(),
                scaled: square(),
                transposed: square(),
                product: square(),
                sandwich: square(),
                builds: 0,
            }
        }

        /// `sandwich = A x A`.
        fn sandwich(a: &Matrix<f64>, x: &Matrix<f64>, product: &mut Matrix<f64>, sandwich: &mut Matrix<f64>) {
            a.matmul_prealloc(x, product);
            product.matmul_prealloc(a, sandwich);
        }

        /// A start that is not self-consistent: the diagonal of h, the levels a little apart.
        fn guess(&self) -> Matrix<f64> {
            let mut guess = Matrix::<f64>::new(self.h.rows(), self.h.cols());
            for (j, column) in guess.iter_mut().enumerate() {
                column[j] = self.h[(j, j)];
            }
            guess
        }
    }

    impl FockBuild for Model {
        fn build(&mut self, orbitals: &[Matrix<f64>], occupations: &[Vec<f64>], fock: &mut [Matrix<f64>]) -> f64 {
            self.builds += 1;
            self.total.get_data_mut().fill(0.0);
            for ((c, n), d) in orbitals.iter().zip(occupations).zip(self.densities.iter_mut()) {
                orbitals::density_from_coefficients_into(c, n, &mut self.scaled, &mut self.transposed, d);
                self.total.add_in_place(d);
            }
            Self::sandwich(&self.a, &self.total, &mut self.product, &mut self.sandwich);
            let mut energy = self.h.frobenius_inner(&self.total) + 0.5 * self.g * self.total.frobenius_inner(&self.sandwich);
            for f in fock.iter_mut() {
                f.get_data_mut().copy_from_slice(self.h.get_data());
                f.add_scaled_in_place(&self.sandwich, self.g);
            }
            for (d, f) in self.densities.iter().zip(fock.iter_mut()) {
                Self::sandwich(&self.a, d, &mut self.product, &mut self.sandwich);
                energy -= 0.5 * self.k * d.frobenius_inner(&self.sandwich);
                f.add_scaled_in_place(&self.sandwich, -self.k);
            }
            energy
        }
    }

    /// The threshold well above what an energy near 1 resolves (about 2e-8), so convergence is by it, not the floor.
    fn settings(particles: Vec<f64>, maximum_occupation: f64, model: EnergyModel) -> Settings {
        Settings {
            particles,
            maximum_occupation,
            threshold: 1e-7,
            maximum_iterations: 200,
            model,
            quasi_newton_error: 0.0,
            quasi_newton_pairs: orbitals::DEFAULT_QUASI_NEWTON_PAIRS,
            stability: false,
            verbosity: 0,
            density_threshold: None,
        }
    }

    /// The largest element of F D - D F of every block for the model's last build.
    fn commutator(model: &mut Model, solver: &Solver) -> f64 {
        let mut fock: Vec<Matrix<f64>> = (0..model.densities.len()).map(|_| Matrix::new(solver.ndim, solver.ndim)).collect();
        model.build(&solver.best.orbitals, &solver.best.occupations, &mut fock);
        let mut largest = 0.0f64;
        for (f, d) in fock.iter().zip(&model.densities) {
            let (fd, df) = (f.matmul(d), d.matmul(f));
            for (a, b) in fd.get_data().iter().zip(df.get_data()) {
                largest = largest.max((a - b).abs());
            }
        }
        largest
    }

    #[test]
    fn a_restricted_model_converges_to_a_self_consistent_aufbau_density() {
        for energy_model in [EnergyModel::Ediis, EnergyModel::Adiis] {
            let mut model = Model::new(8, 1, 0.8, 0.4);
            let mut solver = Solver::new(settings(vec![6.0], 2.0, energy_model), 8);
            let h = model.guess();
            let outcome = solver.run(&mut model, Start::Fock(&h));
            assert!(outcome.converged, "{energy_model:?}");
            assert!(model.builds > 3, "{energy_model:?}: the start is not self-consistent ({} builds)", model.builds);
            assert!(commutator(&mut model, &solver) < 1e-6, "{energy_model:?}");
            assert_eq!(solver.best.occupations[0][..4], [2.0, 2.0, 2.0, 0.0]);
        }
    }

    /// A density threshold holds the convergence until the accepted densities settle: a loose one changes nothing (the
    /// same builds and energy as without), one below what the density can resolve keeps the run going to its build cap.
    #[test]
    fn a_density_threshold_holds_convergence_until_the_density_settles() {
        let run = |density_threshold: Option<f64>| {
            let mut model = Model::new(8, 1, 0.8, 0.4);
            let mut solver = Solver::new(Settings { density_threshold, maximum_iterations: 60, ..settings(vec![6.0], 2.0, EnergyModel::Adiis) }, 8);
            let h = model.guess();
            let outcome = solver.run(&mut model, Start::Fock(&h));
            (outcome.converged, outcome.energy, model.builds)
        };
        let plain = run(None);
        assert!(plain.0);
        assert_eq!(run(Some(1.0)), plain);
        // A density that never settles holds convergence: unconverged, at the latest at the cap (61 builds, the start's
        // included). Whether the stall (the same best entry at two clearings) stops it earlier depends on whether a
        // step still lowers the energy by rounding, which the BLAS decides.
        let held = run(Some(1e-30));
        assert!(!held.0 && held.2 <= 61, "held, then stopped at the stall or the cap: {held:?}");
    }

    /// The unrestricted model from the same start for both spins: converged, and every accepted step lowered the
    /// energy (the reported energy is the lowest built).
    #[test]
    fn an_unrestricted_model_converges() {
        let mut model = Model::new(8, 2, 0.8, 0.9);
        let mut solver = Solver::new(settings(vec![4.0, 3.0], 1.0, EnergyModel::Ediis), 8);
        let h = model.guess();
        let outcome = solver.run(&mut model, Start::Fock(&h));
        assert!(outcome.converged);
        assert!(commutator(&mut model, &solver) < 1e-6);
    }

    /// The last build is of the result, also when the run stops at its limit after a rejected step.
    #[test]
    fn the_builder_ends_on_the_best_density() {
        let mut model = Model::new(8, 2, 0.8, 0.9);
        let mut solver = Solver::new(Settings { maximum_iterations: 3, ..settings(vec![4.0, 3.0], 1.0, EnergyModel::Ediis) }, 8);
        let h = model.guess();
        let outcome = solver.run(&mut model, Start::Fock(&h));
        let mut fock: Vec<Matrix<f64>> = (0..2).map(|_| Matrix::new(8, 8)).collect();
        let last_density = model.densities[0].clone();
        let energy = model.build(&solver.best.orbitals, &solver.best.occupations, &mut fock);
        assert_eq!(energy, outcome.energy);
        assert_eq!(model.densities[0].get_data(), last_density.get_data());
    }

    /// The model with `penalty` Eh added to the energy of the builds `penalized` picks (by build number), so that those
    /// trials are rejected whatever step made them.
    struct Penalized {
        model: Model,
        penalized: fn(usize) -> bool,
        penalty: f64,
    }

    impl FockBuild for Penalized {
        fn build(&mut self, orbitals: &[Matrix<f64>], occupations: &[Vec<f64>], fock: &mut [Matrix<f64>]) -> f64 {
            let energy = self.model.build(orbitals, occupations, fock);
            if (self.penalized)(self.model.builds) { energy + self.penalty } else { energy }
        }
    }

    /// The model with every energy reported as 0, as if every change were below the energy's resolution: no step lowers
    /// the energy, so only steps that lower the error can be accepted. Zero's resolution is zero, so the run cannot end
    /// on the floor: it converges on the threshold, through those steps.
    struct Flat {
        model: Model,
    }

    impl FockBuild for Flat {
        fn build(&mut self, orbitals: &[Matrix<f64>], occupations: &[Vec<f64>], fock: &mut [Matrix<f64>]) -> f64 {
            self.model.build(orbitals, occupations, fock);
            0.0
        }
    }

    #[test]
    fn with_the_energy_flat_a_step_that_lowers_the_error_is_accepted() {
        let mut builder = Flat { model: Model::new(8, 2, 0.8, 0.9) };
        let mut solver = Solver::new(settings(vec![4.0, 3.0], 1.0, EnergyModel::Adiis), 8);
        let h = builder.model.guess();
        let outcome = solver.run(&mut builder, Start::Fock(&h));
        assert!(outcome.converged);
        let (rms, _) = solver.error_norms(solver.used.iter().copied().max_by_key(|&s| solver.entries[s].build).unwrap());
        assert!(rms <= 1e-7, "converged on the threshold, not the floor ({rms:e})");
    }

    /// The model with its first `inexact` builds inexact and 1 mEh too low, every later one exact: without the best
    /// density rebuilt exactly, no exact build could beat the spurious best energy.
    struct Inexact {
        model: Model,
        inexact: usize,
    }

    impl FockBuild for Inexact {
        fn build(&mut self, orbitals: &[Matrix<f64>], occupations: &[Vec<f64>], fock: &mut [Matrix<f64>]) -> f64 {
            let energy = self.model.build(orbitals, occupations, fock);
            if self.exact() { energy } else { energy - 1e-3 }
        }

        fn exact(&self) -> bool {
            self.model.builds > self.inexact
        }

        fn exact_from_next(&self) -> bool {
            self.model.builds >= self.inexact
        }

        fn request_exact(&mut self) {
            self.inexact = self.inexact.min(self.model.builds);
        }
    }

    #[test]
    fn inexact_builds_end_on_an_exact_one_through_a_rebuild_of_the_best() {
        let mut builder = Inexact { model: Model::new(8, 2, 0.8, 0.9), inexact: 6 };
        let mut solver = Solver::new(settings(vec![4.0, 3.0], 1.0, EnergyModel::Ediis), 8);
        let h = builder.model.guess();
        let outcome = solver.run(&mut builder, Start::Fock(&h));
        assert!(outcome.converged);
        let mut fock: Vec<Matrix<f64>> = (0..2).map(|_| Matrix::new(8, 8)).collect();
        let exact = builder.model.build(&solver.best.orbitals, &solver.best.occupations, &mut fock);
        assert_eq!(outcome.energy, exact, "the reported energy is of an exact build");
        assert!(commutator(&mut builder.model, &solver) < 1e-6);
    }

    /// The model built as incremental builds are: every `interval`-th build exact (and the next one when asked), the
    /// others too low by `drift` times the builds since the last exact one, until asked for exact builds for good.
    struct Drifting {
        model: Model,
        interval: usize,
        drift: f64,
        since_exact: usize,
        exact_next: bool,
        exact_only: bool,
        last_exact: bool,
        /// The build after which exact builds were asked for good, and whether each request (for good or for the next
        /// build) followed an exact build.
        exact_only_from: Option<usize>,
        requests_after_exact: Vec<bool>,
        /// The model's (exact) energy of every build.
        energies: Vec<f64>,
    }

    impl Drifting {
        fn new(interval: usize, drift: f64) -> Self {
            Drifting {
                model: Model::new(8, 2, 0.8, 0.9),
                interval,
                drift,
                since_exact: 0,
                exact_next: true,
                exact_only: false,
                last_exact: true,
                exact_only_from: None,
                requests_after_exact: Vec::new(),
                energies: Vec::new(),
            }
        }
    }

    impl FockBuild for Drifting {
        fn build(&mut self, orbitals: &[Matrix<f64>], occupations: &[Vec<f64>], fock: &mut [Matrix<f64>]) -> f64 {
            let energy = self.model.build(orbitals, occupations, fock);
            self.energies.push(energy);
            self.last_exact = self.exact_only || self.exact_next || self.since_exact + 1 >= self.interval;
            self.exact_next = false;
            if self.last_exact {
                self.since_exact = 0;
                energy
            } else {
                self.since_exact += 1;
                energy - self.drift * self.since_exact as f64
            }
        }

        fn exact(&self) -> bool {
            self.last_exact
        }

        fn exact_from_next(&self) -> bool {
            self.exact_only
        }

        fn request_exact(&mut self) {
            if !self.exact_only {
                self.exact_only = true;
                self.exact_only_from = Some(self.model.builds);
                self.requests_after_exact.push(self.last_exact);
            }
        }

        fn request_exact_next(&mut self) {
            self.exact_next = true;
            self.requests_after_exact.push(self.last_exact);
        }
    }

    fn drifting_run(drift: f64, quasi_newton: bool) -> (Drifting, Solver, Outcome) {
        let mut builder = Drifting::new(4, drift);
        let settings = settings(vec![4.0, 3.0], 1.0, EnergyModel::Ediis);
        let settings = if quasi_newton { Settings { quasi_newton_error: 1e3, ..settings } } else { settings };
        let mut solver = Solver::new(settings, 8);
        let h = builder.model.guess();
        let outcome = solver.run(&mut builder, Start::Fock(&h));
        let mut fock: Vec<Matrix<f64>> = (0..2).map(|_| Matrix::new(8, 8)).collect();
        let exact = builder.model.build(&solver.best.orbitals, &solver.best.occupations, &mut fock);
        assert!(outcome.converged, "drift {drift:e}, quasi-Newton {quasi_newton}");
        // Of an exact build: equal to rounding (the BLAS may round the two builds differently), far below the drift of
        // an inexact one (1e-12 at the least).
        assert!((outcome.energy - exact).abs() < 1e-14, "drift {drift:e}, quasi-Newton {quasi_newton}: the energy {} is not of an exact build ({exact})", outcome.energy);
        (builder, solver, outcome)
    }

    /// Inexact builds whose error is well below the energy's changes go on until the best entry would be converged:
    /// the exact builds for good are the rebuild of the best and at most the one confirming it.
    #[test]
    fn inexact_builds_last_until_the_best_entry_would_be_converged() {
        for quasi_newton in [false, true] {
            let (builder, _, _) = drifting_run(1e-12, quasi_newton);
            let builds = builder.model.builds - 1;
            let from = builder.exact_only_from.expect("exact builds asked for at the end");
            assert!(builds - from <= 2, "quasi-Newton {quasi_newton}: exact builds for good from build {from} of {builds}");
        }
    }

    /// Inexact builds whose error exceeds the energy's changes near convergence: an exact build is rejected against an
    /// inexact best, which is built again exactly (and the builds are exact for good once the error is within the
    /// threshold), so the run converges, on an exact energy.
    #[test]
    fn a_rejected_exact_build_against_an_inexact_best_rebuilds_the_best() {
        for quasi_newton in [false, true] {
            let (builder, _, _) = drifting_run(1e-4, quasi_newton);
            assert!(builder.requests_after_exact.len() >= 2, "quasi-Newton {quasi_newton}: {:?}", builder.requests_after_exact);
            assert!(builder.requests_after_exact.iter().all(|&after_exact| after_exact), "{:?}", builder.requests_after_exact);
            // The step after a rejection and the rebuild of the best is not the rejected trial again: no build
            // repeats the one before a rebuild (a middle build whose density was built before); the best built again
            // after a new trial is the rebuild itself.
            for (j, window) in builder.energies.windows(3).enumerate() {
                let middle_built_before = builder.energies[..j].contains(&window[1]);
                assert!(!(window[2] == window[0] && middle_built_before), "quasi-Newton {quasi_newton}: build {} repeats build {}", j + 3, j + 1);
            }
        }
    }

    fn history_builds(solver: &Solver) -> Vec<usize> {
        let mut builds: Vec<usize> = solver.used.iter().map(|&s| solver.entries[s].build).collect();
        builds.sort_unstable();
        builds
    }

    /// A rejected trial serves the line search after it and then leaves the history. ADIIS, so that the line search is
    /// a build and the penalties (by build) fall on the steps they name.
    #[test]
    fn a_rejected_trial_leaves_the_history_after_its_line_search() {
        let mut builder = Penalized { model: Model::new(8, 2, 0.8, 0.9), penalized: |build| build == 3, penalty: 1.0 };
        let mut solver = Solver::new(Settings { maximum_iterations: 4, ..settings(vec![4.0, 3.0], 1.0, EnergyModel::Adiis) }, 8);
        let h = builder.model.guess();
        solver.run(&mut builder, Start::Fock(&h));
        assert_eq!(history_builds(&solver), [1, 2, 4]);
    }

    /// With the energy quadratic in the density (EDIIS), the line search's interpolated Fock matrices and energy are
    /// those of a build of its mixed density, from both blocks of an unrestricted model.
    #[test]
    fn an_interpolated_line_search_is_the_build_of_its_mixed_density() {
        let mut model = Model::new(8, 2, 0.8, 0.9);
        let mut solver = Solver::new(Settings { maximum_iterations: 2, ..settings(vec![4.0, 3.0], 1.0, EnergyModel::Ediis) }, 8);
        let h = model.guess();
        solver.run(&mut model, Start::Fock(&h));
        let (first, second) = (solver.used[0], solver.used[1]);
        let Step::LineSearch { lambda, interpolated: Some(interpolated) } = solver.line_search(first, second) else {
            panic!("an interpolated line search")
        };
        assert!(lambda > 0.0 && lambda < 1.0, "{lambda}");
        let mut fock: Vec<Matrix<f64>> = (0..2).map(|_| Matrix::new(8, 8)).collect();
        let energy = model.build(&solver.trial.orbitals, &solver.trial.occupations, &mut fock);
        assert!((energy - interpolated.energy).abs() < 1e-12 * energy.abs().max(1.0), "{energy} against {}", interpolated.energy);
        for (built, interpolated) in fock.iter().zip(&solver.trial_fock) {
            let difference = built.get_data().iter().zip(interpolated.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(difference < 1e-12, "{difference}");
        }
    }

    /// In a run, the line search after a rejected trial is an iteration without a build, its mixed density an entry of
    /// the history.
    #[test]
    fn a_hartree_fock_line_search_builds_nothing() {
        let mut builder = Penalized { model: Model::new(8, 2, 0.8, 0.9), penalized: |build| build == 3, penalty: 1.0 };
        let mut solver = Solver::new(Settings { maximum_iterations: 4, ..settings(vec![4.0, 3.0], 1.0, EnergyModel::Ediis) }, 8);
        let h = builder.model.guess();
        solver.run(&mut builder, Start::Fock(&h));
        assert_eq!(history_builds(&solver), [1, 2, 4, 5]);
        let line_search = *solver.used.iter().find(|&&s| solver.entries[s].build == 4).unwrap();
        assert!(!solver.entries[line_search].integer);
        // Four builds for five iterations, and the final build of the best density if that was not the last.
        let best = *solver.used.iter().min_by(|&&a, &&b| solver.entries[a].energy.total_cmp(&solver.entries[b].energy)).unwrap();
        assert_eq!(builder.model.builds, if solver.entries[best].build == 5 { 4 } else { 5 });
    }

    /// The slope toward an extrapolated trial, from its orbitals before the build, is the one the tables give once it
    /// is built.
    #[test]
    fn the_slope_toward_a_trial_is_known_before_its_build() {
        let mut model = Model::new(8, 2, 0.8, 0.9);
        let mut solver = Solver::new(Settings { maximum_iterations: 3, ..settings(vec![4.0, 3.0], 1.0, EnergyModel::Ediis) }, 8);
        let h = model.guess();
        solver.run(&mut model, Start::Fock(&h));
        let best = *solver.used.iter().min_by(|&&a, &&b| solver.entries[a].energy.total_cmp(&solver.entries[b].energy)).unwrap();
        let (_, largest) = solver.error_norms(best);
        solver.extrapolate(best, largest);
        let before = solver.slope_toward_trial(best);
        let energy = model.build(&solver.trial.orbitals, &solver.trial.occupations, &mut solver.trial_fock);
        let slot = solver.insert(energy, true, true, 4, best, None);
        let after = solver.density_fock[(slot, best)] - solver.density_fock[(best, best)];
        assert!(before != 0.0);
        assert!((before - after).abs() <= 1e-12 * after.abs().max(1.0), "{before} against {after}");
    }

    /// Every extrapolation rejected, every line search or Roothaan step after it accepted: the rejections add up across
    /// the accepted steps, and the fifth clears the history to the best entry. ADIIS, so that every line search is a
    /// build and the odd builds are the extrapolations.
    #[test]
    fn rejected_extrapolations_between_accepted_steps_reset_the_history() {
        let mut builder = Penalized { model: Model::new(8, 2, 0.8, 0.9), penalized: |build| build >= 3 && build % 2 == 1, penalty: 1.0 };
        let mut solver = Solver::new(Settings { maximum_iterations: 12, ..settings(vec![4.0, 3.0], 1.0, EnergyModel::Adiis) }, 8);
        let h = builder.model.guess();
        solver.run(&mut builder, Start::Fock(&h));
        assert_eq!(history_builds(&solver), [10, 12]);
    }

    /// A second run on the same solver (its history and scratch allocated) allocates nothing.
    #[test]
    fn the_iterations_allocate_nothing() {
        let mut model = Model::new(8, 2, 0.8, 0.9);
        let mut solver = Solver::new(settings(vec![4.0, 3.0], 1.0, EnergyModel::Ediis), 8);
        let h = model.guess();
        solver.run(&mut model, Start::Fock(&h));
        let before = instrumentation::memory::thread_allocations();
        let outcome = solver.run(&mut model, Start::Fock(&h));
        assert_eq!(instrumentation::memory::thread_allocations(), before);
        assert!(outcome.converged);
    }

    /// Settings whose steps are quasi-Newton steps from the first aufbau density on.
    fn quasi_newton_settings(particles: Vec<f64>, maximum_occupation: f64) -> Settings {
        Settings { quasi_newton_error: 1e3, ..settings(particles, maximum_occupation, EnergyModel::Ediis) }
    }

    /// The rotation gradient is the energy's derivative: central differences of the model's energy along each of a few
    /// rotations of an unrestricted aufbau density, and the derivative along the step those predict.
    #[test]
    fn the_rotation_gradient_is_the_derivative_of_the_energy() {
        let mut model = Model::new(8, 2, 0.8, 0.9);
        let mut solver = Solver::new(quasi_newton_settings(vec![4.0, 3.0], 1.0), 8);
        let h = model.guess();
        for block in 0..2 {
            solver.combined.get_data_mut().copy_from_slice(h.get_data());
            solver.diagonalize_into_trial(block);
        }
        solver.best.copy_from(&solver.trial);
        let mut fock: Vec<Matrix<f64>> = (0..2).map(|_| Matrix::new(8, 8)).collect();
        model.build(&solver.best.orbitals, &solver.best.occupations, &mut fock);
        rotation_gradient_into(&solver.best.orbitals, &fock, &solver.occupied, 1.0, (&mut solver.product, &mut solver.scaled), &mut solver.rotation_gradient, None);
        let parameters = solver.rotation_step.len();
        assert_eq!(parameters, 4 * 4 + 3 * 5);
        let delta = 1e-5;
        let mut energy_at = |solver: &mut Solver, step: &[f64], scale: f64| {
            solver.rotation_step.copy_from_slice(step);
            solver.rotation_scale = scale;
            solver.rotate_into_trial();
            model.build(&solver.trial.orbitals, &solver.trial.occupations, &mut fock)
        };
        for k in [0, 5, 17, 30] {
            let mut unit = vec![0.0; parameters];
            unit[k] = 1.0;
            let derivative = (energy_at(&mut solver, &unit, delta) - energy_at(&mut solver, &unit, -delta)) / (2.0 * delta);
            let g = solver.rotation_gradient[k];
            assert!((derivative - g).abs() < 1e-7 * g.abs().max(1.0), "parameter {k}: {derivative} against {g}");
        }
    }

    /// From the model's guess, quasi-Newton steps alone (after the start) converge, restricted and unrestricted, and
    /// the outcome says they were taken.
    #[test]
    fn quasi_newton_steps_converge_to_a_self_consistent_density() {
        for (particles, maximum, blocks) in [(vec![6.0], 2.0, 1), (vec![4.0, 3.0], 1.0, 2)] {
            let mut model = Model::new(8, blocks, 0.8, if blocks == 1 { 0.4 } else { 0.9 });
            let mut solver = Solver::new(quasi_newton_settings(particles, maximum), 8);
            let h = model.guess();
            let outcome = solver.run(&mut model, Start::Fock(&h));
            assert!(outcome.converged && outcome.quasi_newton, "{blocks} blocks");
            assert!(commutator(&mut model, &solver) < 1e-6, "{blocks} blocks");
        }
    }

    /// A rejected quasi-Newton step is followed by a search along its rotation, to between `SEARCH_SHORTEST` and
    /// `SEARCH_LONGEST` of it, and the rejected trial leaves the history.
    #[test]
    fn a_rejected_quasi_newton_step_is_followed_by_a_rotation_search() {
        let mut builder = Penalized { model: Model::new(8, 2, 0.8, 0.9), penalized: |build| build == 2, penalty: 100.0 };
        let mut solver = Solver::new(Settings { maximum_iterations: 3, ..quasi_newton_settings(vec![4.0, 3.0], 1.0) }, 8);
        let h = builder.model.guess();
        solver.run(&mut builder, Start::Fock(&h));
        assert!((SEARCH_SHORTEST..=SEARCH_LONGEST).contains(&solver.rotation_scale), "{}", solver.rotation_scale);
        assert_eq!(history_builds(&solver), [1, 3]);
    }

    /// With every quasi-Newton step rejected, the extrapolations take over after `REJECTIONS_BEFORE_RESET` of them and
    /// the run still converges.
    #[test]
    fn rejected_quasi_newton_steps_hand_back_to_the_extrapolations() {
        let mut builder = Penalized { model: Model::new(8, 2, 0.8, 0.9), penalized: |build| (2..=6).contains(&build), penalty: 100.0 };
        let mut solver = Solver::new(quasi_newton_settings(vec![4.0, 3.0], 1.0), 8);
        let h = builder.model.guess();
        let outcome = solver.run(&mut builder, Start::Fock(&h));
        assert!(outcome.converged);
        assert!(commutator(&mut builder.model, &solver) < 1e-6);
    }

    /// A second run with quasi-Newton steps allocates nothing.
    #[test]
    fn quasi_newton_iterations_allocate_nothing() {
        let mut model = Model::new(8, 2, 0.8, 0.9);
        let mut solver = Solver::new(quasi_newton_settings(vec![4.0, 3.0], 1.0), 8);
        let h = model.guess();
        solver.run(&mut model, Start::Fock(&h));
        let before = instrumentation::memory::thread_allocations();
        let outcome = solver.run(&mut model, Start::Fock(&h));
        assert_eq!(instrumentation::memory::thread_allocations(), before);
        assert!(outcome.converged && outcome.quasi_newton);
    }

    /// What quasi-Newton steps and the stability check add to `bytes` covers what they add to `new`'s allocations.
    #[test]
    fn the_quasi_newton_steps_and_the_stability_check_allocate_at_most_their_bytes() {
        let ndim = 60;
        let made = |settings: Settings| {
            let before = instrumentation::memory::thread_allocated_bytes();
            let solver = Solver::new(settings, ndim);
            let made = instrumentation::memory::thread_allocated_bytes() - before;
            drop(solver);
            made
        };
        let plain = made(settings(vec![20.0, 17.0], 1.0, EnergyModel::Ediis));
        let added = made(quasi_newton_settings(vec![20.0, 17.0], 1.0)) - plain;
        let planned = Solver::bytes(2, ndim, Some(orbitals::DEFAULT_QUASI_NEWTON_PAIRS), false) - Solver::bytes(2, ndim, None, false);
        assert!(added <= planned, "added {added}, planned {planned}");
        let added = made(Settings { stability: true, ..quasi_newton_settings(vec![20.0, 17.0], 1.0) }) - plain;
        let planned = Solver::bytes(2, ndim, Some(orbitals::DEFAULT_QUASI_NEWTON_PAIRS), true) - Solver::bytes(2, ndim, None, false);
        assert!(added <= planned, "with the stability check: added {added}, planned {planned}");
    }

    /// The largest difference between the alpha and beta densities of the best entry.
    fn spin_polarization(solver: &Solver) -> f64 {
        let best = solver.used.iter().copied().min_by(|&a, &b| solver.entries[a].energy.total_cmp(&solver.entries[b].energy)).expect("an entry");
        let (alpha, beta) = (&solver.entries[best].density[0], &solver.entries[best].density[1]);
        alpha.get_data().iter().zip(beta.get_data()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
    }

    /// The model's open-shell singlet from a start the same for both blocks, with the stability check or without.
    fn singlet_run(k: f64, quasi_newton: bool, stability: bool) -> (Model, Solver, Outcome) {
        let settings = quasi_newton_settings(vec![4.0, 4.0], 1.0);
        let settings = Settings { stability, quasi_newton_error: if quasi_newton { settings.quasi_newton_error } else { 0.0 }, ..settings };
        let mut model = Model::new(8, 2, 0.8, k);
        let mut solver = Solver::new(settings, 8);
        let h = model.guess();
        let outcome = solver.run(&mut model, Start::Fock(&h));
        (model, solver, outcome)
    }

    /// With weak exchange (k = 0.9) the spin-unpolarized solution the iterations reach from a spin-unpolarized start is
    /// a saddle point; the check finds its negative curvature, the iterations leave it along the mode (with
    /// quasi-Newton steps also when the run had none) to a lower, polarized solution, which passes the check, on an
    /// exact energy.
    #[test]
    fn a_saddle_point_is_left_along_its_unstable_mode() {
        for quasi_newton in [true, false] {
            let (_, plain_solver, plain) = singlet_run(0.9, quasi_newton, false);
            assert!(plain.converged && plain.stability.is_none());
            assert!(spin_polarization(&plain_solver) < 1e-12, "the plain run stays unpolarized");
            let (mut model, solver, checked) = singlet_run(0.9, quasi_newton, true);
            assert!(checked.converged, "quasi-Newton {quasi_newton}");
            assert!(matches!(checked.stability, Some(Verdict::Stable { .. })), "{:?}", checked.stability);
            assert!(checked.energy < plain.energy - 0.1, "{} against {}", checked.energy, plain.energy);
            assert!(spin_polarization(&solver) > 0.1);
            assert!(commutator(&mut model, &solver) < 1e-6);
            let mut fock: Vec<Matrix<f64>> = (0..2).map(|_| Matrix::new(8, 8)).collect();
            assert_eq!(model.build(&solver.best.orbitals, &solver.best.occupations, &mut fock), checked.energy);
        }
    }

    /// With strong exchange (k = 3) the unpolarized solution is a minimum: the check passes it and the result is the
    /// run's without the check.
    #[test]
    fn a_minimum_passes_the_stability_check_unchanged() {
        let (_, _, plain) = singlet_run(3.0, true, false);
        let (_, _, checked) = singlet_run(3.0, true, true);
        assert!(matches!(checked.stability, Some(Verdict::Stable { lowest, .. }) if lowest > 0.1), "{:?}", checked.stability);
        assert_eq!(checked.energy, plain.energy);
    }

    /// A second run with the check and the escape from the saddle point allocates nothing.
    #[test]
    fn the_stability_check_allocates_nothing() {
        let settings = Settings { stability: true, ..quasi_newton_settings(vec![4.0, 4.0], 1.0) };
        let mut model = Model::new(8, 2, 0.8, 0.9);
        let mut solver = Solver::new(settings, 8);
        let h = model.guess();
        solver.run(&mut model, Start::Fock(&h));
        let before = instrumentation::memory::thread_allocations();
        let outcome = solver.run(&mut model, Start::Fock(&h));
        assert_eq!(instrumentation::memory::thread_allocations(), before);
        assert!(outcome.converged && matches!(outcome.stability, Some(Verdict::Stable { .. })));
    }

    #[test]
    fn the_cubic_minimum_of_a_parabola_is_its_vertex() {
        // e(l) = (l - 0.3)^2: e0 = 0.09, s0 = -0.6, e1 = 0.49, s1 = 1.4.
        assert!((cubic_minimum(0.09, -0.6, 0.49, 1.4) - 0.3).abs() < 1e-12);
    }

    #[test]
    fn the_cubic_minimum_stays_in_the_interval() {
        // Still going down at 1: the whole step.
        assert_eq!(cubic_minimum(0.0, -1.0, -0.5, -0.1), 1.0);
        // A genuine cubic with its minimum inside.
        let l = cubic_minimum(0.0, -1.0, 0.5, 3.0);
        assert!(l > 0.0 && l < 1.0, "{l}");
    }

    const E: f64 = -74.9630231630; // water: ulp ~ 1.7e-14, floor sqrt(2 * ulp) ~ 1.8e-7

    fn ulp(energy: f64) -> f64 {
        f64::EPSILON * energy.abs()
    }

    #[test]
    fn below_the_threshold_converges_at_once_and_not_by_the_floor() {
        let mut m = ConvergenceMonitor::new(1e-7);
        assert!(m.judge(E, -1e-3, 5e-8));
        assert!(!m.at_numerical_floor);
    }

    /// The end of a run along a soft mode (the error falling by 0.85 a step): within the threshold on the error, but
    /// with |dE| q^2 / (1 - q^2) = 3.9e-6 * 0.7225 / 0.2775 = 1.0e-5 Eh to go, not converged; converged once the
    /// estimate is within the threshold.
    #[test]
    fn a_slow_tail_within_the_error_threshold_is_not_converged() {
        let mut m = ConvergenceMonitor::new(1e-6);
        m.advanced(-4262.9374016, -3.95e-6, 0.85);
        assert!((m.energy_to_go - 1.03e-5).abs() < 1e-7, "{}", m.energy_to_go);
        assert!(m.held_by_energy(9.6e-7));
        assert!(!m.judge(-4262.9374016, -3.95e-6, 9.6e-7));
        m.advanced(-4262.9374100, -2.0e-7, 0.85);
        assert!(m.judge(-4262.9374100, -2.0e-7, 8.2e-7));
    }

    /// A fast end (q = 0.1) needs nothing beyond the error threshold; a step that raised the error gives no estimate;
    /// an energy change within the rounding noise nothing to extrapolate.
    #[test]
    fn the_energy_to_go_after_fast_rising_and_unresolved_steps() {
        let mut m = ConvergenceMonitor::new(1e-8);
        m.advanced(E, -1e-7, 0.1);
        assert!(m.judge(E, -1e-7, 5e-9));
        m.advanced(E, -1e-9, 1.2);
        assert!(m.energy_to_go.is_infinite() && !m.judge(E, -1e-9, 5e-9));
        m.advanced(E, -10.0 * ulp(E), 0.999);
        assert!(m.judge(E, -10.0 * ulp(E), 5e-9));
    }

    #[test]
    fn progress_is_not_convergence() {
        let mut m = ConvergenceMonitor::new(1e-9);
        for i in 0..40 {
            assert!(!m.judge(E, -1e-6 * 0.9f64.powi(i), 1e-2 * 0.8f64.powi(i)));
        }
    }

    /// The case that must keep failing: the energy stuck, the error far above the floor (an oscillation).
    #[test]
    fn a_stall_with_a_large_error_is_not_convergence() {
        let mut m = ConvergenceMonitor::new(1e-9);
        for _ in 0..200 {
            assert!(!m.judge(E, 0.0, 1e-4));
        }
        assert!(!m.at_numerical_floor);
    }

    /// Energy stable to its resolution, the error above the threshold but below the floor: converged on the fifth
    /// stagnant iteration, by the floor.
    #[test]
    fn a_stall_below_the_floor_converges_on_the_fifth_stagnant_iteration() {
        let mut m = ConvergenceMonitor::new(1e-9);
        for _ in 1..=4 {
            assert!(!m.judge(E, 0.0, 2.163171e-9));
        }
        assert!(m.judge(E, 0.0, 2.163171e-9));
        assert!(m.at_numerical_floor);
    }

    #[test]
    fn a_real_energy_change_restarts_the_count() {
        let mut m = ConvergenceMonitor::new(1e-9);
        for _ in 0..4 {
            m.judge(E, 0.0, 2e-9);
        }
        assert!(!m.judge(E, -1e-10, 2e-9));
        for _ in 0..4 {
            assert!(!m.judge(E, 0.0, 2e-9));
        }
        assert!(m.judge(E, 0.0, 2e-9));
    }

    #[test]
    fn stagnant_means_a_couple_of_ulp_not_ten() {
        let mut m = ConvergenceMonitor::new(1e-9);
        let mut converged = false;
        for _ in 0..5 {
            converged = m.judge(E, -10.0 * ulp(E), 2e-9);
        }
        assert!(!converged, "ten ulp per iteration is still movement");
        let mut m = ConvergenceMonitor::new(1e-9);
        for _ in 0..5 {
            converged = m.judge(E, -2.0 * ulp(E), 2e-9);
        }
        assert!(converged, "two ulp per iteration is stagnation");
    }

    /// The floor scales with the energy: 5e-7 is beyond what 75 Eh resolves but within what 1500 Eh does.
    #[test]
    fn the_floor_scales_with_the_energy() {
        let (mut light, mut heavy) = (ConvergenceMonitor::new(1e-9), ConvergenceMonitor::new(1e-9));
        let (mut light_done, mut heavy_done) = (false, false);
        for _ in 0..10 {
            light_done = light.judge(-75.0, 0.0, 5e-7);
            heavy_done = heavy.judge(-1500.0, 0.0, 5e-7);
        }
        assert!(!light_done && heavy_done);
    }

    #[test]
    fn the_signs_of_the_energy_and_its_change_do_not_matter() {
        let mut m = ConvergenceMonitor::new(1e-9);
        let mut converged = false;
        for _ in 0..5 {
            converged = m.judge(75.0, ulp(75.0), 2e-9);
        }
        assert!(converged);
    }
}
