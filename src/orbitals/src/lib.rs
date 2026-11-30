// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Orbitals as every method hands them on: the coefficient, occupation and energy sets (`SpinOrbitals`), and the
// orbital-space linear algebra several crates share (the orthonormal basis of the AO overlap, densities from orbitals,
// canonicalization within occupation groups, orbital rotations and their quasi-Newton steps), and the frozen and
// deleted orbital policies with the core shells per element (`core`). Plain data and pure functions; it knows no
// method.

use aedelsten::arrays::matrix::Matrix;

/// Frozen and deleted orbitals: the policies and the atomic frozen core.
pub mod core;
mod math;
mod quasi_newton;
mod symmetry;

/// Overlap eigenvalues at or below this are linear dependencies, dropped from the orthonormal basis
/// (`form_orthonormal_basis`): the SCF's default, and what a stage without an SCF uses.
pub const LINEAR_DEPENDENCY_THRESHOLD: f64 = 1e-7;

pub use quasi_newton::{QuasiNewton, DEFAULT_PAIRS as DEFAULT_QUASI_NEWTON_PAIRS};
pub use symmetry::{PointGroup, CONVERGED_ASYMMETRY_TOLERANCE, ITERATION_ASYMMETRY_TOLERANCE, ORBITAL_PROJECTION_TOLERANCE};
pub use math::{pseudo_canonical_within_degenerate, DEGENERATE_EIGENVALUES, canonical_orbitals, column_dot_products, density_from_coefficients_into, form_orthonormal_basis, guess_orbitals, project_orbital_spaces, OrbitalRotation, Orthonormalizer, ProjectedOrbitals};

/// The guess Fock matrix a run diagonalizes when it starts without orbitals: the model Fockian (projected from an
/// ANO-RCC reference basis; the default), the core Hamiltonian alone, or the core Hamiltonian plus the superposition of
/// atomic potentials' screening, the atoms' electrons as fitted Gaussian charges (S. Lehtola, J. Chem. Theory Comput.
/// 15, 1593 (2019); S. Lehtola, L. Visscher, E. Engel, J. Chem. Phys. 152, 144105 (2020)). A variational stage's
/// `start` when it names a guess (`StartFrom`), and the `guess` stage's `--guess`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GuessFock {
    #[default]
    Model,
    Core,
    Sap,
}

impl GuessFock {
    /// `model` (or `model-fockian`), `core` (or `hcore`) and `sap`, in any case.
    pub fn parse(value: &str) -> Option<GuessFock> {
        match value.to_lowercase().as_str() {
            "model" | "model-fockian" => Some(GuessFock::Model),
            "core" | "hcore" => Some(GuessFock::Core),
            "sap" => Some(GuessFock::Sap),
            _ => None,
        }
    }

    /// The guess's name, for the output.
    pub fn describe(self) -> &'static str {
        match self {
            GuessFock::Model => "model Fockian",
            GuessFock::Core => "core Hamiltonian",
            GuessFock::Sap => "superposition of atomic potentials",
        }
    }
}

/// Where a variational stage (SCF, CASCI, CASSCF) starts: the orbitals of a guess Fock matrix, or those of a file (a
/// final orbital file, or a raw restart file a run left behind). Its `start` key: a guess's name, else a file's path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartFrom {
    Guess(GuessFock),
    File(String),
}

impl StartFrom {
    /// A guess's name (`GuessFock::parse`: `model`, `core`, `sap`), else a file's path.
    pub fn parse(value: &str) -> StartFrom {
        GuessFock::parse(value).map_or_else(|| StartFrom::File(value.to_string()), StartFrom::Guess)
    }

    /// The file, if the start is one.
    pub fn file(&self) -> Option<&str> {
        match self {
            StartFrom::File(path) => Some(path),
            StartFrom::Guess(_) => None,
        }
    }
}

/// One set of orbitals: `orbitals` is `n x ndim` (AO x MO, column-major), with an occupation and an
/// energy per orbital. `ndim` (the orthonormal basis dimension) equals `n` unless linear dependency
/// in the AO basis removed directions. The SCF hands these on canonical (`canonical_orbitals`):
/// most occupied first, each occupation group in ascending energy, the energies the eigenvalues of
/// the final Fock matrix within each group. Natural orbitals use the same type, with their own
/// meaning of `energies` (see where they are made).
pub struct SpinOrbitals {
    /// The coefficients, AO x ndim, one orbital per column.
    pub orbitals: Matrix<f64>,
    /// The occupation of each orbital.
    pub occupations: Box<[f64]>,
    /// The energy of each orbital (for natural orbitals, see where they are made).
    pub energies: Box<[f64]>,
    /// Supersymmetry labels, one per orbital (orbitals of different labels never mix): with a point group, the
    /// orbitals' irreps (`PointGroup::label_id`); `None` without.
    pub labels: Option<Box<[i32]>>,
}


