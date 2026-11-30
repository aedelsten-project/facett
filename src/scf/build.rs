// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Links HDF5 for this crate's own tests (link arguments do not pass to dependents; the orbital files are written
// through the hdf5 crate).
#[path = "../../build_support/hdf5.rs"]
mod hdf5;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../build_support/hdf5.rs");
    for v in hdf5::ENV_VARS.iter() {
        println!("cargo:rerun-if-env-changed={v}");
    }
    hdf5::link();
}
