// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// This crate's tests link the SCF's shared libraries: the C++ shim in the workspace's lib/ and
// HDF5. Link arguments do not pass from a dependency's build script to dependents, so the run-time
// search path to lib/ (and HDF5's, where it needs one) is given here too.
#[path = "../../build_support/fetch.rs"]
mod fetch;
#[path = "../../build_support/hdf5.rs"]
mod hdf5;

fn main() {
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", fetch::workspace_root().join("lib").display());
    hdf5::link();
}
