// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Shared by several build scripts, each of which uses only part of it.
#![allow(dead_code)]

// libxc (https://libxc.gitlab.io), for src/xc/ffi.rs's exchange-correlation functional
// evaluation -- a plain C library, so unlike IntegratorXX it needs no wrapper of its
// own, just building and a linker flag. Kept as an facett-only dependency rather than
// pulled into the `aedelsten` integral library: it's specific to building a DFT Fock matrix, not
// a general integral-evaluation concern, and adding it to `aedelsten` would mean every consumer
// of that crate's cdylib (not just this SCF driver) needs libxc.
//
// By default a pinned libxc is built from source (statically, so the binary needs no libxc at
// run time) and cached in lib/deps: functional definitions and parameters change between libxc
// releases, so the energies this driver prints belong to one specific version. Setting
// LIBXCROOT to an install prefix (containing lib/libxc.*) opts out of that and links that
// installation dynamically instead; use it deliberately, it changes what the numbers mean.

use std::{fs, path::Path, process::Command};

use crate::fetch::{self, Source};

const LIBXC_ROOT_ENV: &str = "LIBXCROOT";

const LIBXC: Source = Source {
    name: "libxc",
    version: "7.0.0",
    url: "https://gitlab.com/libxc/libxc/-/archive/7.0.0/libxc-7.0.0.tar.gz",
    archive: "libxc-7.0.0.tar.gz",
    sha256: "8d4e343041c9cd869833822f57744872076ae709a613c118d70605539fb13a77",
};

const CMAKE_ARGS: [&str; 9] = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
    "-DENABLE_FORTRAN=OFF",
    "-DENABLE_PYTHON=OFF",
    // Native-tuned code would make the cached build depend on the machine that made it.
    "-DENABLE_XHOST=OFF",
    "-DBUILD_TESTING=OFF",
    "-DCMAKE_INSTALL_LIBDIR=lib",
    // libxc 7.0.0 still declares cmake_minimum_required < 3.5, which CMake 4 refuses; older CMake
    // versions just ignore this variable.
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
];

pub const ENV_VARS: [&str; 1] = [LIBXC_ROOT_ENV];

pub fn link(deps: &Path) {
    if let Ok(root) = std::env::var(LIBXC_ROOT_ENV) {
        println!("cargo:rustc-link-search=native={}", Path::new(&root).join("lib").display());
        println!("cargo:rustc-link-lib=dylib=xc");
        return;
    }

    let prefix = ensure_built(deps);
    println!("cargo:rustc-link-search=native={}", prefix.join("lib").display());
    println!("cargo:rustc-link-lib=static=xc");
    println!("cargo:rustc-link-lib=m");
}

/// Builds and installs libxc unless the cached install already matches; returns the install prefix.
fn ensure_built(deps: &Path) -> std::path::PathBuf {
    let root = deps.join(format!("libxc-{}", LIBXC.version));
    let prefix = root.join("install");
    let stamp = root.join(".stamp");
    let key = format!("{} | {} | {}", LIBXC.key(), CMAKE_ARGS.join(" "), fetch::env_key(&fetch::C_ENV));

    if fetch::stamp_matches(&stamp, &key) && prefix.join("lib/libxc.a").exists() {
        return prefix;
    }

    println!("cargo:warning=Building libxc {} (cached in {})", LIBXC.version, root.display());
    let src = root.join("src");
    let build = root.join("build");
    LIBXC.extract(&deps.join("downloads"), &src); // also clears `root/src`
    for stale in [&build, &prefix] {
        if stale.exists() {
            fs::remove_dir_all(stale).expect("Failed to clear stale libxc build");
        }
    }
    let _ = fs::remove_file(&stamp);

    fetch::run(
        Command::new("cmake")
            .arg("-S").arg(&src)
            .arg("-B").arg(&build)
            .arg(format!("-DCMAKE_INSTALL_PREFIX={}", prefix.display()))
            .args(CMAKE_ARGS),
    );
    fetch::run(Command::new("cmake").arg("--build").arg(&build).arg("--parallel").arg(fetch::jobs()));
    fetch::run(Command::new("cmake").arg("--install").arg(&build));

    // The unpacked sources and object files are large and only useful for a rebuild, which starts
    // from the cached tarball anyway.
    let _ = fs::remove_dir_all(&src);
    let _ = fs::remove_dir_all(&build);
    fetch::write_stamp(&stamp, &key);
    prefix
}
