// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Links libhdf5 (build_support/hdf5.rs).
#[path = "../../build_support/hdf5.rs"]
mod hdf5;

fn main() {
    println!("cargo:rerun-if-changed=../../build_support/hdf5.rs");
    for v in hdf5::ENV_VARS {
        println!("cargo:rerun-if-env-changed={v}");
    }
    hdf5::link();
}
