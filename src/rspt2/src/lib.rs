// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Second-order Rayleigh-Schrödinger perturbation theory: CASPT2 (K. Andersson, P.-Å. Malmqvist, B. O. Roos, A. J.
// Sadlej, K. Wolinski, J. Phys. Chem. 94, 5483 (1990); K. Andersson, P.-Å. Malmqvist, B. O. Roos, J. Chem. Phys. 96,
// 1218 (1992)) and PC/SC-NEVPT2 (C. Angeli et al., J. Chem. Phys. 114, 10252 (2001)) on one code; closed-shell MP2 (C.
// Møller, M. S. Plesset, Phys. Rev. 46, 618 (1934)) on the same direct walk.
//
// The multireference reference is seen only through its densities (`densities`, the reference interface: plain arrays
// per bra and ket, never a CI vector), so a CI or a DMRG reference serve alike. The layers, bottom up:
//
// spaces.rs     the orbital spaces (frozen, inactive, active, secondary)
// densities.rs  the active-space densities of one (bra, ket) pair, and their rotation (pseudocanonical orbitals)
// cases.rs      the excitation cases (OpenMolcas's A to H, singlet and triplet apart) and their active-index layouts
// overlap.rs    the metric S of each case from the densities
// orthonormal.rs  the orthonormal basis of each case (S^-1/2, linear dependencies dropped as OpenMolcas does)
// integrals.rs  the MO integral classes by index spaces and the inactive Fock matrix
// pair_store.rs (ai|bj) by secondary pairs, in memory or on disk: case H's, and MP2's (ia|jb)
// rhs.rs        the right-hand side V of each case
// pseudocanonical.rs  the rotation to pseudocanonical orbitals (Fock blocks diagonal)
// fock_block.rs the zeroth-order Hamiltonian (Fock operator) within each case
// diagonal.rs   E2[DIAGONAL]: CASPT2 without the couplings between cases
// couplings.rs  the couplings between cases (F's elements between the spaces)
// dyall.rs      Dyall's zeroth-order Hamiltonian within each case (NEVPT2)
// citations.rs  the references of CASPT2 and NEVPT2, cited by the stage
// caspt2.rs     SS-CASPT2: the first-order equation with the couplings, by preconditioned conjugate gradients
// nevpt2.rs     PC- and SC-NEVPT2 per case with Dyall's H0
// second_order.rs  the within-space blocks of a root's second-order density from its first-order amplitudes
// groups.rs     the stage's ranks in groups over the roots, and what a group's roots give every rank
// stage.rs      the CASPT2 stage: a CASSCF's orbitals and CI (in memory or from its file) to E2 per root
// mp2.rs        closed-shell MP2: energy and unrelaxed density from the pair store, regrouped by occupied orbital
// ump2.rs       unrestricted MP2: energy and unrelaxed density per spin from three pair stores
// natural.rs    natural orbitals within orbital spaces (MP2's; those of a perturbed reference), and of an AO density
// mp2_stage.rs  the MP2 stage: an SCF's canonical orbitals (in memory or from its file) to E2 and the density
//
// Every formula is checked against explicit vectors (`ci::ic_reference`, `ci::reference`).

/// The excitation cases and their active-index layouts.
pub mod cases;
/// SS-CASPT2 with the couplings between cases.
pub mod caspt2;
mod citations;
/// The couplings between cases.
pub mod couplings;
/// The active-space densities of one (bra, ket) pair.
pub mod densities;
/// `E2[DIAGONAL]`: CASPT2 without the couplings between cases.
pub mod diagonal;
/// Dyall's zeroth-order Hamiltonian within each case.
pub mod dyall;
/// The zeroth-order Hamiltonian within each case (CASPT2).
pub mod fock_block;
/// The stage's ranks in groups over the roots.
pub mod groups;
/// The MO integral classes by index spaces.
pub mod integrals;
/// Closed-shell MP2.
pub mod mp2;
/// The MP2 stage.
pub mod mp2_stage;
/// Natural orbitals within orbital spaces.
pub mod natural;
/// PC- and SC-NEVPT2.
pub mod nevpt2;
/// The orthonormal basis of each case.
pub mod orthonormal;
/// The metric of each case.
pub mod overlap;
/// (ai|bj) by secondary pairs, in memory or on disk.
pub mod pair_store;
/// The rotation to pseudocanonical orbitals.
pub mod pseudocanonical;
/// The right-hand side of each case.
pub mod rhs;
/// The within-space blocks of a root's second-order density.
pub mod second_order;
/// The orbital spaces.
pub mod spaces;
/// The CASPT2/NEVPT2 stage.
pub mod stage;
/// Unrestricted MP2.
pub mod ump2;
#[cfg(test)]
mod test_support;
