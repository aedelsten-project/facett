// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Shared by several build scripts, each of which uses only part of it.
#![allow(dead_code)]

// Download / extract / "is this already built?" helpers shared by libxc.rs and integratorxx.rs.
//
// Everything third-party this crate builds (libxc, IntegratorXX's headers) comes from a pinned release tarball with a pinned SHA-256, cached under
// lib/deps/downloads. Nothing here touches the network once a tarball is in that cache, so an
// offline machine (e.g. HPC compute nodes) only needs the tarballs copied there beforehand;
// `Source::archive` is the file name to use.
//
// Whether a piece of work needs redoing is decided by a "stamp": a text file next to the output
// holding a key that spells out every input that affects it (versions, hashes, CMake arguments,
// relevant environment, source file contents). Same key -> skip; anything different -> redo.

use std::{
    collections::hash_map::DefaultHasher,
    fs::{self, File},
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    process::Command,
};

pub struct Source {
    pub name: &'static str,
    pub version: &'static str,
    pub url: &'static str,
    /// File name inside the download cache.
    pub archive: &'static str,
    pub sha256: &'static str,
}

impl Source {
    /// Downloads (if not already cached and matching) and returns the path of the tarball.
    pub fn fetch(&self, downloads: &Path) -> PathBuf {
        fs::create_dir_all(downloads).expect("Failed to create download cache directory");
        let path = downloads.join(self.archive);

        if path.exists() {
            if sha256_of(&path) == self.sha256 {
                return path;
            }
            println!(
                "cargo:warning={} does not match the pinned SHA-256; downloading it again",
                path.display()
            );
            fs::remove_file(&path).expect("Failed to remove corrupt download");
        }

        println!("cargo:warning=Downloading {} {} from {}", self.name, self.version, self.url);
        let part = downloads.join(format!("{}.part", self.archive));
        let status = Command::new("curl")
            .args(["--fail", "--location", "--silent", "--show-error", "--retry", "3", "--connect-timeout", "30"])
            .arg("--output")
            .arg(&part)
            .arg(self.url)
            .status();
        if !matches!(status, Ok(s) if s.success()) {
            let _ = fs::remove_file(&part);
            panic!(
                "Could not download {url}.\n\
                 On a machine without network access, fetch it elsewhere and place it at\n  {dest}\n\
                 (expected SHA-256 {sha}).",
                url = self.url,
                dest = path.display(),
                sha = self.sha256
            );
        }

        let got = sha256_of(&part);
        if got != self.sha256 {
            let _ = fs::remove_file(&part);
            panic!(
                "SHA-256 mismatch for {url}: expected {want}, got {got}.\n\
                 If this is a deliberate version bump, update the pinned hash in build_support.",
                url = self.url,
                want = self.sha256
            );
        }
        fs::rename(&part, &path).expect("Failed to move download into place");
        path
    }

    /// Extracts the tarball into `dest` (recreated from scratch), dropping the top-level directory.
    pub fn extract(&self, downloads: &Path, dest: &Path) {
        let archive = self.fetch(downloads);
        if dest.exists() {
            fs::remove_dir_all(dest).expect("Failed to clear extraction directory");
        }
        fs::create_dir_all(dest).expect("Failed to create extraction directory");
        run(Command::new("tar").arg("-xf").arg(&archive).arg("-C").arg(dest).arg("--strip-components=1"));
    }

    /// The part of a stamp key that identifies this source.
    pub fn key(&self) -> String {
        format!("{} {} sha256={}", self.name, self.version, self.sha256)
    }
}

fn sha256_of(path: &Path) -> String {
    // `shasum` ships with macOS (and perl on most Linux); `sha256sum` with coreutils.
    for (tool, args) in [("shasum", &["-a", "256"][..]), ("sha256sum", &[][..])] {
        if let Ok(out) = Command::new(tool).args(args).arg(path).output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                if let Some(hash) = s.split_whitespace().next() {
                    return hash.to_string();
                }
            }
        }
    }
    panic!("Neither `shasum` nor `sha256sum` is available to verify {}", path.display());
}

/// The workspace root, from the build script of a member crate (`src/<crate>/`) or of the root
/// package itself: where lib/ and lib/deps live, shared by every crate's build.
pub fn workspace_root() -> PathBuf {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let mut dir = manifest.as_path();
    while !dir.join("build_support").is_dir() {
        dir = dir.parent().expect("a workspace root containing build_support/ above the crate");
    }
    dir.to_path_buf()
}

/// Takes an exclusive, cross-process lock on `deps` and holds it until the returned file is dropped.
///
/// Several build-script processes can be running at once against the same lib/deps -- typically
/// rust-analyzer's own `cargo check` (its target dir differs, so cargo's build lock doesn't cover
/// it) alongside a `cargo build`. Without this they delete and rewrite each other's sources while
/// the other is compiling them. The second one waits, then finds the stamps up to date and skips.
pub fn lock_deps(deps: &Path) -> File {
    fs::create_dir_all(deps).expect("Failed to create lib/deps");
    let file = File::create(deps.join(".lock")).expect("Failed to create lib/deps/.lock");
    if file.try_lock().is_err() {
        println!("cargo:warning=Waiting for another build to finish using {}", deps.display());
        file.lock().expect("Failed to lock lib/deps");
    }
    file
}

/// Runs a command to completion, panicking (with the command line) if it fails.
pub fn run(cmd: &mut Command) {
    match cmd.status() {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("{cmd:?} failed with {s}"),
        Err(e) => panic!("Failed to run {cmd:?}: {e}"),
    }
}

/// Compiler-related environment variables that a build reads; `C_ENV` for libxc (C only),
/// `CXX_ENV` for the shim (C++ only). Both include the variables that affect linking.
pub const C_ENV: [&str; 5] = ["CC", "CFLAGS", "LDFLAGS", "CMAKE_GENERATOR", "MACOSX_DEPLOYMENT_TARGET"];
pub const CXX_ENV: [&str; 5] = ["CXX", "CXXFLAGS", "LDFLAGS", "CMAKE_GENERATOR", "MACOSX_DEPLOYMENT_TARGET"];

/// Current values of `vars`, for a stamp key: a build that involves compiling must be redone if
/// any of them changed.
pub fn env_key(vars: &[&str]) -> String {
    vars.iter()
        .map(|v| format!("{v}={}", std::env::var(v).unwrap_or_default()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Order-sensitive content hash of a list of files (a change to any of them changes the result).
pub fn hash_files(files: &[PathBuf]) -> String {
    let mut h = DefaultHasher::new();
    for f in files {
        f.file_name().hash(&mut h);
        fs::read(f).unwrap_or_else(|e| panic!("Failed to read {}: {e}", f.display())).hash(&mut h);
    }
    format!("{:016x}", h.finish())
}

pub fn stamp_matches(stamp: &Path, key: &str) -> bool {
    fs::read_to_string(stamp).map(|s| s == key).unwrap_or(false)
}

pub fn write_stamp(stamp: &Path, key: &str) {
    fs::write(stamp, key).unwrap_or_else(|e| panic!("Failed to write {}: {e}", stamp.display()));
}

/// Parallelism for the sub-builds: cargo's own job count if it set one.
pub fn jobs() -> String {
    std::env::var("NUM_JOBS").unwrap_or_else(|_| "4".to_string())
}
