# Facett

Facett is a quantum-chemistry program for molecules and for embedded clusters, built on the Ädelsten integral
library. It runs:

- **SCF:** restricted and unrestricted Hartree-Fock and Kohn-Sham (LDA, GGA, meta-GGA, global and range-separated
  hybrids, through libxc), with its own solver and a stability check;
- **multiconfigurational methods:** CASCI and state-averaged CASSCF, in configuration state functions or determinants;
- **perturbation theory:** CASPT2 (with IPEA and imaginary shifts; single- and multi-state), PC- and SC-NEVPT2 (single
  state and quasi-degenerate), and MP2 with its natural orbitals;
- **the state interaction** of CASSCF and PT2 states, with spin-orbit coupling (X2C one-electron terms and the atomic
  mean field) and g-tensors;
- **linear response:** TDHF, TDDFT and the multiconfigurational RPA, excitation energies and polarizabilities, LoProp
  polarizabilities, and natural transition orbitals;
- **nuclear gradients** of SCF energies and geometry optimization;
- **embedding:** point multipoles, polarizable sites, and ab initio model potentials (AIMPs), with the AIMPs of a
  crystal's ions made self-consistently;
- **relativity:** the spin-free X2C Hamiltonian;

with MPI parallelism, a memory plan checked before each stage starts, and the references of the methods used listed
at the end of every run.

## Building

```sh
cargo build --release
```

The binary is `target/release/facett`. `cargo release-fast` builds without the integral library's array bounds checks,
for production once a checked build has run. Like the integral library, the build generates code for the CPU it runs
on, so build on the machine (or a node of the partition) that runs it.

Facett needs Rust (`cargo`), `cmake`, a C and C++ compiler, `curl` and `tar`, a BLAS and LAPACK, and **HDF5** (`brew
install hdf5`, `apt install libhdf5-dev`, or a cluster's module; found through `pkg-config`, or set `HDF5_DIR` to its
install prefix). The build compiles its own **libxc** (statically linked) and the DFT grid's wrapper of
**IntegratorXX**, at pinned versions, into `lib/deps/`, redone only when their inputs change. The first build downloads
their sources (SHA-256-checked) into `lib/deps/downloads/`; on a machine without network access, copy those files
there beforehand (their names are in `build_support/libxc.rs` and `build_support/integratorxx.rs`). To use an
installed libxc instead, set `LIBXCROOT` to its prefix (it is then linked dynamically).

Features (`cargo build --release --features <list>`): `mpi` (needs an MPI installation, `mpicc` on the path or
`MPICC`); the BLAS by default Accelerate on macOS and the system BLAS elsewhere, or `openblas` (`OPENBLASROOT` or
pkg-config) or `mkl` (`MKLROOT`), mutually exclusive. The interface library in `lib/` is rebuilt when the choice
changes, and there is one such file: rebuild a binary made with another choice before running it.

## Quick start

An input file gives the centres and their basis sets (`water.inp`; the basis files in the Molcas library format, from
the Basis Set Exchange, in the working directory):

```
Basis set
    O.ANO-RCC...3s2p1d
    O1   0.000000   0.000000   0.117300  Angstrom
End of Basis
Basis set
    H.ANO-RCC...2s1p
    H1   0.000000   0.757200  -0.469200  Angstrom
    H2   0.000000  -0.757200  -0.469200  Angstrom
End of Basis
```

One stage from the command line, or several in a job file:

```sh
facett --system water.inp --xc pbe0
facett job water.toml
```

```toml
[system]
system = "water.inp"

[[stage]]
method = "scf"

[[stage]]
method = "casscf"
cas = [8, 6]
roots = 2

[[stage]]
method = "caspt2"
```

`facett help` lists the stages, `facett help <stage>` a stage's options. The user manual is in [manual/](manual/).

## Tests

`cargo test --release --workspace` tests every crate of the workspace (the program at the root, its parts in
`src/<name>/`). The tests that run on several MPI ranks are started under `mpirun` by `tools/mpi-ci-tests.sh`.

## Versions

The first line of every run names the version of Facett and of the Ädelsten library it was built with, and their
source commits. A release of Facett builds against a release of Ädelsten, fixed by its tag.

Facett follows [Semantic Versioning 2.0.0](https://semver.org). What it versions is what jobs and scripts depend on:
the job file (its sections, stages, keys, their values and defaults), the command line (subcommands and options), and
the files it writes and reads back (`<stem>.scf.h5`, `<stem>.casscf.h5`, `<stem>.states.h5`, `<stem>.bib`,
`<stem>.opt.xyz`, the AIMP library entries). The printed output is for reading, not parsing, and is not versioned.

- a **major** release for any change a working job or script can notice as a break: a key, stage, option or
  subcommand removed or renamed, a value's meaning or a default changed so that results change, a file of an earlier
  version no longer read, a written file's layout changed incompatibly;
- a **minor** release for additions that leave every existing job running as before;
- a **patch** release for fixes that change no key, default or file layout.

Every release is checked against the previous one before it is published, and its number set by the largest change
found. **Before 1.0.0** (versions 0.y.z, as this one) the interfaces are still settling: a minor release may break
them, each break listed with how to change a job. What changed in each release is in [CHANGELOG.md](CHANGELOG.md).

## Releases, bug reports and contributions

This repository holds released versions of Facett only; it lives on GitLab and is mirrored to GitHub. Development is
internal: each release is an export of the development tree at its tag, without the history between releases.

Facett is provided as is, without warranty of any kind, including as to the accuracy or correctness of its results (see
[LICENSE](LICENSE)). Check results that matter against independent references.

Bug reports are welcome, as issues on GitLab, at <https://gitlab.com/aedelsten/facett/-/issues> (also for the GitHub
mirror): the first line of the run's output (the versions), the job file and input, and what went wrong. Issues are the
only channel for reports and questions.

The project is not looking for collaborators. If you want to add code to it, open an issue first, with a clear plan of
what you want to add and why it belongs in Facett. Otherwise, fork a release and develop it on your own, under the terms
of its licence.

## Credits

Ernst D. Larsson (design, direction and validation), with the implementation largely written by Claude (Anthropic)
under his direction.

The integrals come from the Ädelsten library (Ernst D. Larsson). Exchange-correlation functionals come from libxc,
the DFT grid's atomic quadratures from IntegratorXX (David Williams-Young).

## Licence

MIT, see [LICENSE](LICENSE). Every file's licence is declared in REUSE format (SPDX headers and
[REUSE.toml](REUSE.toml)); check with `reuse lint`. Basis sets are not part of the repository: take them from the
Basis Set Exchange, in the Molcas library format.

The libraries this program builds against keep their own licences: libxc (MPL 2.0), IntegratorXX (BSD-3-Clause),
HDF5 (BSD-style). They are fetched and built from source, or found on the system, at build time; none is included in
this repository.
