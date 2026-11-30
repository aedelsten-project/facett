// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

use aedelsten::AedelstenError;

/// Why an AIMP could not be made.
#[derive(Debug)]
pub enum AimpError {
    /// Ädelsten refused a call.
    Aedelsten(AedelstenError),
    /// An AIMP is made for a single ion: every basis function must be on the first centre.
    NotSingleCentre,
    /// A Cartesian shell from d on (its l, as Ädelsten labels it, negative): the shells are averaged over spherical
    /// components, which only for s and p are the Cartesian ones.
    CartesianShell(i32),
    /// A basis function that is not a single primitive: the ion's basis must be uncontracted.
    Contracted { l: usize, shell: usize },
    /// An orbital set whose rows are not the basis functions.
    OrbitalRows { expected: usize, found: usize },
    /// A radial shell whose occupation is not close to a whole number of electrons (`spherical::spherical_shells`).
    FractionalOccupation { l: usize, occupation: f64 },
    /// A radial shell whose electrons are not bound (mean orbital energy at or above zero): its projection constant
    /// `-2 eps` would make the projector attract the cluster's electrons into the ion's occupied shell.
    UnboundShell { l: usize, energy: f64 },
    /// An l below the AIMP's highest without projection shells (the library format has no empty shell).
    MissingShells(usize),
    /// A shell occupation that is not a whole number of electrons: the library format holds them as integers.
    NotWholeOccupation { l: usize, occupation: f64 },
    /// An AIMP of charge zero: the library format stores the screened Coulomb coefficients relative to the charge.
    NeutralAimp,
}

impl std::fmt::Display for AimpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AimpError::Aedelsten(e) => write!(f, "Ädelsten: {e}"),
            AimpError::NotSingleCentre => write!(f, "an AIMP is made for one ion: every basis function must be on its centre"),
            AimpError::CartesianShell(l) => write!(f, "the ion's basis has a Cartesian shell (l = {}): spherical functions only", -l),
            AimpError::Contracted { l, shell } => {
                write!(f, "the ion's basis is contracted (function {shell} of l = {l} has several primitives): run it uncontracted")
            }
            AimpError::OrbitalRows { expected, found } => write!(f, "orbitals with {found} rows for {expected} basis functions"),
            AimpError::FractionalOccupation { l, occupation } => {
                write!(f, "a radial shell of l = {l} holds {occupation} electrons, more than a quarter from a whole number: not a whole shell")
            }
            AimpError::UnboundShell { l, energy } => write!(
                f,
                "a radial shell of l = {l} has the mean orbital energy {energy} Eh, not below zero: its electrons are not bound, \
                 and its projector would attract instead of repel (is the ion's environment, its charges and AIMPs, there?)"
            ),
            AimpError::MissingShells(l) => write!(f, "the AIMP has no projection shells of l = {l}, below its highest l"),
            AimpError::NotWholeOccupation { l, occupation } => {
                write!(f, "a shell of l = {l} holds {occupation} electrons: the library format holds whole numbers of electrons only")
            }
            AimpError::NeutralAimp => write!(f, "an AIMP of charge zero cannot be written: the library format scales its screened Coulomb terms by the charge"),
        }
    }
}

impl std::error::Error for AimpError {}

impl From<AedelstenError> for AimpError {
    fn from(e: AedelstenError) -> Self {
        AimpError::Aedelsten(e)
    }
}
