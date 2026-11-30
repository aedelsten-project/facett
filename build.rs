// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The driver's own build: the native libraries are built and linked by the crates that use them
// (hdf5: libhdf5; xc: libxc and the DFT grid's C wrapper to IntegratorXX, in the workspace's lib/), each from
// build_support/. Link arguments do not pass from a dependency's
// build script to the final binary, so the run-time search paths are given here once more. Also the source commit
// for the run header (`FACETT_SOURCE_COMMIT`), when the tree is a git checkout.
#[path = "build_support/fetch.rs"]
mod fetch;
#[path = "build_support/hdf5.rs"]
mod hdf5;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", fetch::workspace_root().join("lib").display());
    hdf5::link();
    source_commit();
}

/// The git commit of the source tree (12 hex digits) into `FACETT_SOURCE_COMMIT`, rebuilt when HEAD or the branch it
/// names moves; nothing for a tree that is no git checkout (an exported release).
fn source_commit() {
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let git_dir = root.join(".git");
    if git_dir.is_dir() {
        let head = git_dir.join("HEAD");
        println!("cargo:rerun-if-changed={}", head.display());
        if let Some(reference) = std::fs::read_to_string(&head).ok().and_then(|h| h.strip_prefix("ref: ").map(|r| r.trim().to_string())) {
            println!("cargo:rerun-if-changed={}", git_dir.join(reference).display());
        }
    }
    let commit = std::process::Command::new("git")
        .args(["-C", &root.to_string_lossy(), "rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|commit| !commit.is_empty());
    if let Some(commit) = commit {
        println!("cargo:rustc-env=FACETT_SOURCE_COMMIT={commit}");
    }
}
