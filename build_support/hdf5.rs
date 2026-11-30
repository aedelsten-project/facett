// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Shared by several build scripts, each of which uses only part of it.
#![allow(dead_code)]

// HDF5 (https://www.hdfgroup.org/solutions/hdf5/), for src/hdf5/ffi.rs -- the thin hand-written C
// binding this driver writes its orbital files with. Like BLAS it is expected to be
// provided by the system rather than built here: it is a stable, ubiquitous standard, and the
// files it writes are readable by any HDF5 version, so which one was linked has no bearing on the
// numbers (unlike libxc, see libxc.rs). No Rust HDF5 crate is used; only libhdf5 itself is linked.
//
// Found via HDF5_DIR (an install prefix containing lib/libhdf5.*), else pkg-config.

use std::{env, path::Path, process::Command};

const HDF5_DIR_ENV: &str = "HDF5_DIR";

pub const ENV_VARS: [&str; 2] = [HDF5_DIR_ENV, "PKG_CONFIG_PATH"];

pub fn link() {
    if let Ok(root) = env::var(HDF5_DIR_ENV) {
        let lib = Path::new(&root).join("lib");
        if !lib.exists() {
            panic!("{HDF5_DIR_ENV} is set to '{}', which has no lib/ directory", root);
        }
        emit_search_dir(&lib);
        println!("cargo:rustc-link-lib=dylib=hdf5");
        return;
    }

    if let Ok(out) = Command::new("pkg-config").arg("--libs").arg("hdf5").output() {
        if out.status.success() {
            let mut saw_lib = false;
            for tok in String::from_utf8_lossy(&out.stdout).split_whitespace() {
                if let Some(dir) = tok.strip_prefix("-L") {
                    emit_search_dir(Path::new(dir));
                } else if tok == "-lhdf5" {
                    println!("cargo:rustc-link-lib=dylib=hdf5");
                    saw_lib = true;
                }
            }
            if saw_lib {
                return;
            }
        }
    }

    panic!(
        "Could not find HDF5.\n\
         - Install it (e.g. `brew install hdf5` on macOS, `apt install libhdf5-dev` on Debian/Ubuntu,\n\
           or your cluster's hdf5 module) and make sure pkg-config can find it, or\n\
         - Set {HDF5_DIR_ENV} to its install prefix (containing lib/libhdf5.*)."
    );
}

fn emit_search_dir(lib: &Path) {
    println!("cargo:rustc-link-search=native={}", lib.display());
    // macOS libraries carry an absolute install name; elsewhere the loader has to be told.
    if !cfg!(target_os = "macos") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    }
}
