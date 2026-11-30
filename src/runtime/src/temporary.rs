// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Where this driver keeps its working files: the files a stage makes and removes itself (one per rank, named by the
// process), such as the PT2 stage's integrals on disk. Restart files are not temporary: they go next to the input
// (`restart::RestartFile`), so a run that is killed leaves them where the user looks.
//
// The temporary directory: $FACETT_TMPDIR if set, else the system temporary directory ($TMPDIR).

use std::path::PathBuf;

const TMPDIR_ENV: &str = "FACETT_TMPDIR";

/// The temporary directory: `$FACETT_TMPDIR`, else the system temporary directory. For files a stage makes and removes
/// itself (one per rank, named by the process).
pub fn base_dir() -> PathBuf {
    std::env::var_os(TMPDIR_ENV).map(PathBuf::from).unwrap_or_else(std::env::temp_dir)
}
