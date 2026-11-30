// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! Embedding AIMPs (ab initio model potentials) from the SCF orbitals of an ion in its crystal environment, one step of
//! the self-consistent embedded-ion (SCEI) cycle (Z. Barandiarán, L. Seijo, J. Chem. Phys. 89, 5739 (1988)). The
//! operator is that of the AIMP method (S. Huzinaga, L. Seijo, Z. Barandiarán, M. Klobukowski, J. Chem. Phys. 86, 2132
//! (1987)): a screened Coulomb potential, the frozen orbitals' exchange (computed by Ädelsten from the projection
//! shells), and the projection operator onto the frozen orbitals (S. Huzinaga, A. A. Cantu, J. Chem. Phys. 55, 5543
//! (1971)). The SCEI program system it belongs to: E. D. Larsson, M. Krośnicki, V. Veryazov, Chem. Phys. 562, 111549
//! (2022).
//!
//! Per ion and cycle:
//!
//! - [`spherical::spherical_shells`]: the projection shells, from the spherically averaged occupation- and
//!   energy-weighted densities of each l, and those averaged densities themselves (what the cycle converges on);
//! - [`screened_coulomb::ScreenedCoulombFit`]: the screened Coulomb terms fitted to the shells' potential,
//!   even-tempered, warm-started from the previous cycle; the free-exponent reduction once the cycle has converged;
//! - [`writer::library_entry`]: the AIMP as a library entry for Ädelsten's basis parser.
//!
//! The ion is computed alone on its centre, in an uncontracted basis of spherical functions ([`basis::IonBasis`]).

/// The ion's basis as the spherical average needs it.
pub mod basis;
mod citations;
/// Why an AIMP could not be made.
pub mod error;
pub mod screened_coulomb;
pub mod spherical;
/// The AIMP and its parts.
pub mod types;
pub mod writer;

pub use basis::IonBasis;
pub use error::AimpError;
pub use screened_coulomb::{ScreenedCoulombFit, ScreenedCoulombSettings};
pub use spherical::{SphericalDensity, SphericalShells, shells_of, spherical_density, spherical_shells};
pub use types::{Aimp, AimpShell, ScreenedCoulomb};
pub use writer::library_entry;

use orbitals::SpinOrbitals;

/// How a cycle fits an ion's screened Coulomb terms.
#[derive(Clone, Copy, Debug)]
pub enum CoulombFit<'a> {
    /// Even-tempered with this many terms, from a scan of the shells' range (the ion's first fit).
    Scan(usize),
    /// Even-tempered with this many terms, from the ion's fit of the cycle before (re-spaced over its range when it
    /// has another number of terms).
    From(&'a ScreenedCoulomb, usize),
    /// The coefficients alone, with these exponents (once the ion's density has settled).
    Coefficients(&'a ScreenedCoulomb),
}

/// What `ion_aimp` makes of one ion's SCF.
#[derive(Clone, Debug)]
pub struct IonAimp {
    /// The AIMP.
    pub aimp: Aimp,
    /// The averaged density the AIMP was made from (mixed with the previous one when asked), which the next cycle
    /// mixes with and compares against.
    pub density: SphericalDensity,
    /// The largest change of this cycle's averaged density, before any mixing, from `previous`.
    pub change: Option<f64>,
    /// The largest amount a shell's electrons were rounded by (`SphericalShells::rounded`).
    pub rounded: f64,
}

/// One ion's AIMP of one SCEI cycle: the shells of its occupied orbitals (`spin_sets`: one set after a restricted
/// SCF, alpha and beta after an unrestricted one) in `basis`, and the screened Coulomb terms fitted to them as `how`
/// says. `charge` is the charge the AIMP carries. With `previous` (the averaged density the ion's last AIMP was made
/// from), the change is measured against it, and the shells come from `mixing` of the new density and `1 - mixing`
/// of `previous` (1: the new alone).
pub fn ion_aimp(
    basis: &IonBasis,
    spin_sets: &[&SpinOrbitals],
    charge: f64,
    fit: &ScreenedCoulombFit,
    how: CoulombFit<'_>,
    previous: Option<&SphericalDensity>,
    mixing: f64,
) -> Result<IonAimp, AimpError> {
    let new = spherical_density(basis, spin_sets)?;
    let change = previous.map(|p| new.max_difference(p));
    let used = match previous {
        Some(previous) if mixing < 1.0 => new.mixed(previous, mixing),
        _ => new,
    };
    let SphericalShells { shells, density, n_electrons, rounded } = shells_of(basis, used)?;
    let n_electrons = n_electrons.round() as usize;
    let screened_coulomb = match how {
        CoulombFit::Scan(n_terms) => fit.fit(&shells, n_electrons, None, n_terms),
        CoulombFit::From(previous, n_terms) => fit.fit(&shells, n_electrons, Some(previous), n_terms),
        CoulombFit::Coefficients(previous) => fit.refit_coefficients(&shells, n_electrons, previous),
    };
    citations::cite_aimp();
    Ok(IonAimp { aimp: Aimp { charge, screened_coulomb, shells }, density, change, rounded })
}

/// `aimp` with all its screened Coulomb exponents optimized freely (`ScreenedCoulombFit::free`), refitted to its own
/// shells: what its terms can reach, whose RMSD decides whether a converged site needs more.
pub fn with_free_exponents(aimp: &Aimp, fit: &ScreenedCoulombFit) -> Aimp {
    let n_electrons = aimp.shells.iter().flat_map(|shell| shell.occupations.iter()).sum::<f64>().round() as usize;
    Aimp { screened_coulomb: fit.free(&aimp.shells, n_electrons, &aimp.screened_coulomb), ..aimp.clone() }
}

/// `aimp` with its screened Coulomb terms reduced in number (`ScreenedCoulombFit::reduce`), refitted to its own
/// shells: once the cycle has converged.
pub fn reduced(aimp: &Aimp, fit: &ScreenedCoulombFit) -> Aimp {
    let n_electrons = aimp.shells.iter().flat_map(|shell| shell.occupations.iter()).sum::<f64>().round() as usize;
    Aimp { screened_coulomb: fit.reduce(&aimp.shells, n_electrons, &aimp.screened_coulomb), ..aimp.clone() }
}
