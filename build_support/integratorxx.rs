// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Shared by several build scripts, each of which uses only part of it.
#![allow(dead_code)]

// IntegratorXX (https://github.com/wavefunction91/IntegratorXX), the atomic quadratures of the DFT grid, reached through
// the C wrapper in src/xc/grid_interface. IntegratorXX is used header-only, so only the wrapper's one translation unit is
// compiled, by CMake, into a static library under lib/deps, and only when something it depends on has changed. The
// pinned commit postdates the project's only release tag (v1.0.0) by a year of fixes to the quadratures.

use std::{fs, path::Path, process::Command};

use crate::fetch::{self, Source};

const INTEGRATORXX: Source = Source {
    name: "IntegratorXX",
    version: "2620fbf",
    url: "https://github.com/wavefunction91/IntegratorXX/archive/2620fbf3ec6c1556e28f90113e82017c63e6eafb.tar.gz",
    archive: "IntegratorXX-2620fbf.tar.gz",
    sha256: "7b45dd632837b9c7f0e585168b007200c0dcd18055d118b12bc0056e85a67b9c",
};

/// Files whose content goes into the wrapper's stamp key (relative to the workspace root).
pub const SOURCES: [&str; 3] = [
    "src/xc/grid_interface/CMakeLists.txt",
    "src/xc/grid_interface/grid_interface.cpp",
    "src/xc/grid_interface/grid_interface.h",
];

/// Builds the wrapper unless the cached one matches, and links it and the C++ runtime.
pub fn link(manifest: &Path, deps: &Path) {
    let lib_dir = ensure_built(manifest, deps);
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=grid_interface");
    // macOS's C++ runtime is LLVM's libc++; elsewhere the compiler is taken to be GCC's (libstdc++).
    let runtime = if cfg!(target_os = "macos") { "c++" } else { "stdc++" };
    println!("cargo:rustc-link-lib=dylib={runtime}");
}

/// Returns the directory holding `libgrid_interface.a`, up to date with everything it was built from.
fn ensure_built(manifest: &Path, deps: &Path) -> std::path::PathBuf {
    let root = deps.join("grid_interface");
    let lib_dir = root.join("lib");
    let final_lib = lib_dir.join("libgrid_interface.a");
    let stamp = root.join(".stamp");

    let sources: Vec<_> = SOURCES.iter().map(|s| manifest.join(s)).collect();
    let key = format!(
        "{} | sources={} | {}",
        INTEGRATORXX.key(),
        fetch::hash_files(&sources),
        fetch::env_key(&fetch::CXX_ENV),
    );
    if final_lib.exists() && fetch::stamp_matches(&stamp, &key) {
        return lib_dir;
    }

    println!("cargo:warning=Building the IntegratorXX wrapper (cached in {})", root.display());
    let src = deps.join(format!("{}-{}", INTEGRATORXX.name, INTEGRATORXX.version));
    let src_stamp = src.join(".stamp");
    if !(fetch::stamp_matches(&src_stamp, &INTEGRATORXX.key()) && src.join("include/integratorxx").exists()) {
        INTEGRATORXX.extract(&deps.join("downloads"), &src);
        fetch::write_stamp(&src_stamp, &INTEGRATORXX.key());
    }

    // Always configured from scratch: CMake reads CXX/CXXFLAGS/... from the environment only when it creates a build
    // directory.
    let build = root.join("build");
    if build.exists() {
        fs::remove_dir_all(&build).expect("Failed to clear build directory");
    }
    fs::create_dir_all(&build).expect("Failed to create build directory");
    let _ = fs::remove_file(&stamp);

    fetch::run(
        Command::new("cmake")
            .current_dir(&build)
            .arg(manifest.join("src/xc/grid_interface"))
            .arg("-DCMAKE_BUILD_TYPE=Release")
            .arg(format!("-DINTEGRATORXX_INCLUDE_DIR={}", src.join("include").display())),
    );
    fetch::run(Command::new("cmake").current_dir(&build).args(["--build", ".", "--parallel"]).arg(fetch::jobs()));

    let built = build.join("libgrid_interface.a");
    if !built.exists() {
        panic!("Built library not found at {}", built.display());
    }
    fs::create_dir_all(&lib_dir).expect("Failed to create lib directory");
    fs::copy(&built, &final_lib).expect("Failed to copy library to final location");
    let _ = fs::remove_dir_all(&build);
    fetch::write_stamp(&stamp, &key);
    lib_dir
}
