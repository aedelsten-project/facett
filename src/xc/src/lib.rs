// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Exchange-correlation: the functional selection (libxc ids and the built-in presets), the integration grid, the
// restricted/unrestricted Vxc builders the SCF's Fock builds call, and the derivatives of the exchange-correlation
// energy with respect to the centres for nuclear gradients. libxc itself is behind ffi.rs; nothing outside this module
// talks to it.

mod atomic_grid;
mod block;
mod ffi;
mod grid;
mod kernel;
mod molecular_grid;
mod nuclear_gradient;
mod restricted;
mod selection;
mod unrestricted;

pub use atomic_grid::Pruning;
pub use ffi::ExchangeMixing;
pub use grid::{GridSizes, GridSpec};
pub use kernel::XcKernel;
pub use nuclear_gradient::{nuclear_gradient, XcDensities, XcNuclearGradient, XC_GRADIENT_SPAN};
pub use restricted::RestrictedXc;
pub use selection::XcSelection;
pub use unrestricted::UnrestrictedXc;
