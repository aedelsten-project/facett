# Changelog

The changes to Facett a user can notice, release by release. Versions follow Semantic Versioning: the job file, the
command line and the files Facett writes and reads back are versioned; a break of them is marked **Breaking**, with
the old and the new job.

## 0.5.0 (2026-11-30)

### Changed

- The References section names the Ädelsten library, 0.5.0, by its Zenodo DOI (10.5281/zenodo.24585066), under
  "Integral library".
- Every option has one name, the same on the command line (`--key`) and in a job file (`key = ...`), and every stage
  reads its options from a key table, the SCF and the system's options included (`facett help scf`, `facett help
  system`, the manual's `options/`). No short forms or aliases: `--system <file>` names the file of the centres and
  their basis sets (in a job file `system = "..."` under `[system]`); `--multipoles`, `--polarizable-sites` and
  `--pe-potential` the embedding files; `--start-system` the system a start file was written for; `--xc` the
  functional; `--spin-orbit amfi|one-electron` the spin-orbit integrals; `eri-storage` is `auto`, `stored` or
  `direct`. On/off options are switches, bare on the command line (`--x2c`, `--stability`) and booleans in a job file
  (`x2c = true`); one on by default is turned off by its `no-` switch (`--no-eef`, `--no-pure-components`,
  `--no-orbitals`). An unknown option is an error in every stage, the SCF included, and a bad value is never replaced
  by a default.

### Documentation

- Every public item of the crates is documented (`cargo doc`); the READMEs under `tests/` record what each reference
  run checks and how it compares with other programs.

The first release: SCF, CASCI and CASSCF, CASPT2 and NEVPT2, MP2, the state interaction with spin-orbit coupling,
linear response, nuclear gradients and geometry optimization, embedding and X2C (the README lists them). It builds on
Ädelsten 0.5. Before 1.0.0 its interfaces may still change in a minor release.
