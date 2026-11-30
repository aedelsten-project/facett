// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Linear response of variational references in the paired form: the electronic Hessian E2 and the metric S2 applied
// to Hermitian (+) and anti-Hermitian (-) trial vectors, `E+ = A + B`, `E- = A - B` (T. Saue, H. J. Aa. Jensen, J.
// Chem. Phys. 118, 522 (2003); B. Helmich-Paris, J. Chem. Phys. 150, 174121 (2019)).
//
// solver.rs        the paired subspace solvers: excitations and linear equations, on any `PairedProducts`
// scf_products.rs  the E2 products of an SCF reference (restricted and unrestricted), one general Fock build per spin
// cas_products.rs  the E2 and S2 products of a single-state CASSCF reference, over any CI engine
// stage.rs         the response stage of an SCF or CASSCF reference: excitations, transition moments, alpha(w)
// symmetry.rs      the irrep of each level's transitions, from the group's operations on the orbital parts
// citations.rs     the references, cited by the stage

mod cas_products;
mod citations;
#[cfg(test)]
mod oracle;
mod scf_products;
mod solver;
pub mod stage;
mod symmetry;

pub use cas_products::{CasProducts, CasReference};
pub use scf_products::{Exchange, ScfProducts, SpinReference};
pub use solver::{Excitations, Iteration, LinearEquations, Outcome, PairedProducts, Settings, Shape, Walks};

/// The timed phases of this crate: the labels of their spans.
pub mod phases {
    pub const SCF_PRODUCTS: &str = "Response E2 products (SCF)";
    pub const CAS_PRODUCTS: &str = "Response E2 products (CASSCF)";
    pub const EXCITATIONS: &str = "Response excitations";
    pub const POLARIZABILITY: &str = "Response polarizability";
}
