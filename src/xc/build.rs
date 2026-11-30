// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Builds (once, cached in the workspace's lib/deps) and links libxc (build_support/libxc.rs) and the C wrapper over
// IntegratorXX in grid_interface/ (build_support/integratorxx.rs).
#[path = "../../build_support/fetch.rs"]
mod fetch;
#[path = "../../build_support/integratorxx.rs"]
mod integratorxx;
#[path = "../../build_support/libxc.rs"]
mod libxc;

fn main() {
    let root = fetch::workspace_root();
    println!("cargo:rerun-if-changed=../../build_support/libxc.rs");
    println!("cargo:rerun-if-changed=../../build_support/integratorxx.rs");
    println!("cargo:rerun-if-changed=../../build_support/fetch.rs");
    for s in integratorxx::SOURCES {
        println!("cargo:rerun-if-changed={}", root.join(s).display());
    }
    for v in fetch::C_ENV.iter().chain(fetch::CXX_ENV.iter()).chain(libxc::ENV_VARS.iter()) {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let deps = root.join("lib").join("deps");
    // Held until the end of main: see fetch::lock_deps.
    let _deps_lock = fetch::lock_deps(&deps);
    libxc::link(&deps);
    integratorxx::link(&root, &deps);
}
