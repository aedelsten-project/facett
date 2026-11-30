// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The integrals as the SCF and later methods see them: IntegralInput (one-electron matrices and the
// stored ERIs, computed through aedelsten), the ERI storage choice (stored or Direct) and how it
// is made automatically from the memory budget, the ERI backends the Fock builds read, Schwarz screening,
// and the MO integrals of an inactive/active partition (transform.rs).

mod environment;
mod eri_source;
mod input;
mod mem_budget;
mod picture_change;
mod screening;
/// The MO integrals: the four-index transformation and the active-space integrals.
pub mod transform;
mod sizes;

pub use environment::{cite_inexact_dipoles, dipole_threshold, dipole_threshold_rule, final_dipole_threshold, FrozenEnvironment, DIPOLES_PER_ERROR, LOOSEST_DIPOLES};
pub use eri_source::{DirectEriSource, EriBackend, EriSource, EriStorage};
pub use input::{IntegralInput, X2COptions};
pub use picture_change::{picture_changed_position, PictureChangedPosition};
pub use mem_budget::{choose_eri_storage, detect_budget_bytes, stored_size_bytes};
pub use screening::{next_screening_level, SchwarzLevels, Screening};
pub use sizes::{bytes_of, size_of_bytes, POLARIZATION_CHUNK, POLARIZATION_RESPONSE_BATCH};

/// The integrals' timed phases: the labels of their spans.
pub mod phases {
    pub const OVERLAP: &str = "Overlap integrals";
    pub const KINETIC: &str = "Kinetic energy integrals";
    pub const NUCLEAR_ATTRACTION: &str = "Nuclear attraction integrals";
    pub const NUCLEAR_ATTRACTION_PVP: &str = "Nuclear attraction integrals picture change";
    pub const CORE_AIMP_COULOMB: &str = "Core AIMP Coulomb";
    pub const CORE_AIMP_EXCHANGE: &str = "Core AIMP exchange";
    pub const CORE_AIMP_COULOMB_PVP: &str = "Core AIMP Coulomb picture change";
    pub const CORE_AIMP_EXCHANGE_PVP: &str = "Core AIMP exchange picture change";
    pub const EMBEDDING_AIMP_COULOMB: &str = "Embedding AIMP Coulomb";
    pub const EMBEDDING_AIMP_EXCHANGE: &str = "Embedding AIMP exchange";
    pub const EMBEDDING_AIMP_COULOMB_PVP: &str = "Embedding AIMP Coulomb picture change";
    pub const EMBEDDING_AIMP_EXCHANGE_PVP: &str = "Embedding AIMP exchange picture change";
    pub const POINT_CHARGES: &str = "Point charges / multipoles";
    pub const POINT_CHARGES_PVP: &str = "Point charges / multipoles picture change";
    pub const X2C: &str = "X2C one-electron integrals";
    pub const SPIN_ORBIT: &str = "Spin-orbit integrals (X2C picture change)";
    pub const AMFI: &str = "AMFI spin-orbit integrals";
    pub const STORED_ERIS: &str = "Stored ERIs";
    pub const DIRECT_FOCK_FULL: &str = "Direct Fock (full range)";
    pub const DIRECT_FOCK_LONG: &str = "Direct Fock (long range)";
    pub const ACTIVE_SPACE_INTEGRALS: &str = "Active-space J/K and transformation";
}
