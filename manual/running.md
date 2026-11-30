# Running Facett

## One stage from the command line

```sh
facett [stage] --system <file> [options]
```

`--system` names the system file (the centres and their basis sets, see [the system file](system-file.md)) and is always
required.
The stage comes first; without one the run is an SCF. From the command line: `scf`, `casci`, `casscf`, `caspt2`,
`nevpt2`, `mp2`, `si`, `guess` (the start guess's orbitals alone, written to `<name>.guess.h5` to inspect and edit
before an SCF starts from them) and `symmetry` (the point group of the centres and how to ask for it; no integrals).
Both of the last two run alone, not in a job. The options are those of the stage (`facett help <stage>`,
[options/](options/)) and the [system options](options/system.md) every stage takes, written `--key value`, a switch
`--key` alone (`--x2c`). Every option has one name, the same on the command line and in a job file; an option a stage
does not know is an error.

`facett help` lists the stages; `facett help <stage>` gives a stage's options.

## A job: several stages in one run

```sh
facett job <job file>
```

A job file is a small subset of TOML: a `[system]` table of the shared settings, then one `[[stage]]` table per
stage, in the order they run.

```toml
[system]
system = "water.inp"
x2c = true

[[stage]]
method = "scf"

[[stage]]
method = "casscf"
cas = [6, 6]
roots = 3

[[stage]]
method = "caspt2"
```

A key means what the command-line option of that name means: `x2c = true` is `--x2c`, `cas = [6, 6]` is
`--cas 6,6`. Every stage of a job shares the system (its integrals, its embedding); each takes the previous stage's
result (orbitals, states) unless it names a file. The stages are `scf`, `casci`, `casscf`, `caspt2`, `nevpt2`, `mp2`,
`si`, `response`, `nto`, `gradient` and `optimize`; the last four run in a job only. A job of one `guess` stage is
the guess run with the job's `[system]`. The AIMP optimization is a job of its own
([embedding](embedding.md#aimp-optimization-scei)).

The subset of TOML: comments (`#` to the end of a line), bare keys (letters, digits, `_`, `-`), the tables
`[system]` and `[[stage]]`, and values that are strings in double quotes, integers, numbers, `true`/`false`, or
one-line arrays of them. Anything else (dotted keys, inline tables, other tables, a key twice) is an error with its
line number, never misread.

A job reads the files it names (`start`, `from`, `runs`) before its first stage, so it may not name a file it writes
itself: an earlier stage's result is taken by order. A job whose SCF uses a range-separated functional (`hse06`)
refuses a CASCI, CASSCF, CASPT2, NEVPT2 or MP2 stage: the job's two-electron integrals serve every stage, and those
stages need the full-range ones. Run them as a second job from the SCF's orbital file.

## Files

A stage writes its results next to where the run was started, named after the system file: `<name>.scf.h5`,
`<name>.casscf.h5`, `<name>.mp2.h5`, `<name>.states.h5` and others ([output](output.md)). The orbital files are in
Molcas's HDF5 layout, so Pegamoid and other Molcas tools read them.

Files a stage makes and removes itself (one per rank, such as a PT2 stage's integrals) go into the **temporary
directory**: `$FACETT_TMPDIR` if set, otherwise the system's (`$TMPDIR`), printed at the start of the run.

## Where a stage starts, and restarts

`--start` (`start` in a job) says where an SCF, a CASCI or a CASSCF starts: a guess by name (`model`, the model
Fockian, the default; `core`; `sap`), or a file: a previous run's final orbital file, or a restart file left by a run
that did not finish. Charge, multiplicity, functional and geometry may all differ from the run that wrote it. If the
basis differs too, name the system file the file was written for with `--start-system`: the occupied
orbitals are then projected onto this calculation's basis (basis set, contraction, Cartesian or spherical may all
differ). Without it the basis must be the same, which is checked.

The file's occupations are used only if they hold exactly this run's electron count; otherwise the orbitals are
occupied from the bottom, so a neutral molecule's orbitals can start a cation or an anion. A restricted file can
start an unrestricted run; an unrestricted file cannot start a restricted one.

While it runs, an SCF writes its state to `<name>.scf.restart.h5` every `--checkpoint` Fock builds (default 10; 0:
none), a CASSCF to `<name>.casscf.restart.h5` every `checkpoint` macro-iterations (default 1). Each write goes to a
temporary name and is then renamed, so a kill during a write leaves the previous one. A stage that finishes removes
its restart file; any other end (an error, a batch system's time limit, a node failure) leaves it, and `--start` on it
continues from the last checkpoint.

## MPI and threads

Built with MPI (the `mpi` feature), Facett runs under `mpirun` (or the batch system's launcher) and divides each
stage's work over the ranks; only rank 0 prints, so a parallel run's output reads like a serial one. A binary built
without MPI refuses to start under `mpirun`, since every process would run the whole calculation.

`--threads` (`threads` under `[system]`) sets the BLAS threads per rank in the large products (the CI sigma, the
reduced density matrices, the perturbation theories' intermediates); elsewhere the BLAS runs one thread. `auto`, the
default, takes the cores a launcher bound the rank to, else the node's cores (on macOS its performance cores) divided
by the ranks on the node. Accelerate (macOS) can only be switched on or off and gained nothing measured, so `auto`
leaves it off; a number switches it on. A count above the cores the rank is bound to is refused. The output's
*Threads* line says where the count came from.

- **Binding on Linux:** give each rank its cores, `mpirun --map-by slot:PE=<k> --bind-to core` (Open MPI) or Slurm's
  `--cpus-per-task=<k>`; `auto` then runs k threads. Open MPI binds to one core by default for 2 or fewer ranks and to
  a socket above that, so say what is wanted. macOS cannot bind.
- **An OpenMP build of OpenBLAS:** also set `OMP_PLACES=cores OMP_PROC_BIND=close` before the program starts, so its
  threads stay on the rank's cores.

## Memory

`--memory <GiB>` (default 2) is the memory budget per rank. The system and each stage plan their large allocations
against it before they start and print the plan (*Memory plan*); a run that does not fit stops there and names the
`--memory` that would. The budget is not detected, so a job uses the same memory on any machine; a warning says when
it exceeds the machine's.

## Errors

A failure is one `Error: <message>` line on stderr and a non-zero exit code; an SCF that does not converge exits
non-zero with `Error: SCF did not converge` (its orbitals are written all the same, to be inspected). Bad option
values are errors: an illegal threshold, an unknown functional (never a silent fallback to Hartree-Fock).
