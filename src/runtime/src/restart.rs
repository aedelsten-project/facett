// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// A stage's restart file: written by its checkpoints next to the input, every so many iterations (each write to a
// temporary name, then renamed into place, so a kill mid-write leaves the previous one), and removed when the stage
// finishes properly. Any other end leaves it where it is: an error, a non-converged stage, a panic, and also a hard
// kill (a batch system's time limit, a node failure), which no code of the run can react to. A run started from it
// (`start`) continues from the last checkpoint.

use std::fs;
use std::path::{Path, PathBuf};

/// The restart file of one stage, on the rank that writes it (the root).
pub struct RestartFile {
    path: PathBuf,
    finished: bool,
}

impl RestartFile {
    /// The restart file belonging to the final file `final_path`: the same name with `.restart.h5` for `.h5`
    /// (`water.scf.h5`: `water.scf.restart.h5`; `Cr2.casscf.2.h5`: `Cr2.casscf.2.restart.h5`).
    pub fn for_final(final_path: &Path) -> RestartFile {
        let name = final_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let stem = name.strip_suffix(".h5").unwrap_or(&name);
        RestartFile { path: final_path.with_file_name(format!("{stem}.restart.h5")), finished: false }
    }

    /// Where the restart file is.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The stage finished properly: its final file holds everything, and the restart file goes.
    pub fn finish(mut self) {
        self.finished = true;
        if let Err(e) = fs::remove_file(&self.path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!("Warning: could not remove the restart file {}: {e}", self.path.display());
        }
    }
}

impl Drop for RestartFile {
    /// Any other end: the file stays, and the run says where it is.
    fn drop(&mut self) {
        if !self.finished && self.path.exists() {
            eprintln!("The stage did not finish properly; its last checkpoint is {}", self.path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("facett_restart_test_{}_{test}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_restart_file_is_named_after_the_final_file() {
        let d = Path::new("/run");
        assert_eq!(RestartFile::for_final(&d.join("water.scf.h5")).path(), d.join("water.scf.restart.h5"));
        assert_eq!(RestartFile::for_final(&d.join("Cr2.casscf.2.h5")).path(), d.join("Cr2.casscf.2.restart.h5"));
    }

    #[test]
    fn a_proper_finish_removes_the_restart_file() {
        let d = dir("finish");
        let restart = RestartFile::for_final(&d.join("water.scf.h5"));
        fs::write(restart.path(), b"checkpoint").unwrap();
        restart.finish();
        assert!(fs::read_dir(&d).unwrap().next().is_none());
    }

    #[test]
    fn any_other_end_keeps_the_restart_file_where_it_is() {
        let d = dir("keep");
        let restart = RestartFile::for_final(&d.join("water.scf.h5"));
        fs::write(restart.path(), b"checkpoint").unwrap();
        drop(restart);
        assert_eq!(fs::read(d.join("water.scf.restart.h5")).unwrap(), b"checkpoint");
    }

    #[test]
    fn a_finish_before_any_checkpoint_is_silent() {
        RestartFile::for_final(&dir("none").join("water.scf.h5")).finish();
    }
}
