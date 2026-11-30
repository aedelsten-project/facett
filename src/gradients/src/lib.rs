// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Nuclear gradients of SCF references, with only the QM atoms moving in a fixed environment, and the
// stages built on them.
//
// frozen.rs   which coordinates move: the `frozen` key's atoms and components, the library's centre mask, the
//             zeroing of frozen components
// scf.rs      the Hartree-Fock and Kohn-Sham gradient (restricted, unrestricted) in the embedding
// stage.rs    the parameters of the stages that move atoms
// model_hessian.rs the model Hessian a geometry optimization starts from
// optimizer.rs the geometry optimization's steps: the coordinates that move, the restricted rational function step,
//             the BFGS update, the trust radius, the convergence criteria
// citations.rs the references, cited once a gradient is done or an optimization starts

mod citations;
/// Which coordinates move.
pub mod frozen;
/// The model Hessian a geometry optimization starts from.
pub mod model_hessian;
/// The geometry optimization's steps.
pub mod optimizer;
/// The Hartree-Fock and Kohn-Sham gradient.
pub mod scf;
/// The parameters of the stages that move atoms.
pub mod stage;
/// The point group acting on the centres' displacements.
pub mod symmetry;
#[cfg(test)]
mod tests;

pub use frozen::{FrozenCoordinates, FrozenSpec};
pub use scf::{scf_gradient, Contribution, KohnSham, ScfGradient, ScfReference, X2cGradient};
pub use optimizer::{Convergence, Judgement, Next, Optimizer, StepReport};
pub use stage::{GradientParameters, OptimizeParameters, RigidMotions};
pub use symmetry::CentreOperation;
pub use citations::geometry_optimization as cite_geometry_optimization;
