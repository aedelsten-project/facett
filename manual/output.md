# Output

## What a run prints

Everything goes to standard output from rank 0, so a parallel run reads like a serial one. The blocks, in order:

- **Header:** the version of Facett and of the integral library (with their git commits), how the binary was built
  (MPI and ranks, the BLAS and its threads, unchecked arrays).
- **Calculation:** the input, basis size, method, charge and multiplicity, electrons, environment, start, the storage
  of the two-electron integrals, the screening thresholds and the temporary directory, with every default resolved.
- **Integral scratch** and **Memory plan:** the integral library's scratch (its size, the operation and item that set
  it) and each stage's planned memory against `--memory`.
- **Each stage's own blocks:** its setup, an iteration table (the SCF: one line per Fock build, with its energy, the
  change against the best so far, the largest orbital-gradient element, the step that made it and its time), and its
  results.
- **Timing:** a breakdown by phase (the integral setup, each integral kind, each stage's parts) with the call count
  and one column per rank, plus the imbalance `max/mean`: 1.00 is evenly spread work, the number of ranks is work done
  by rank 0 alone. Beyond 12 ranks the columns become min / mean / max.
- **Memory, whole run:** the peak resident size from the operating system, the peak of the program's own heap, and the
  difference (the C libraries and the program itself).
- **References:** the literature of the methods the run used; also written as `<name>.bib`.
- **Warnings:** every warning of the run, repeated at the end (they also go to standard error as they happen).

## Files

Written next to where the run was started, named after the system file (`<name>`); a job's second stage of a kind adds
a count (`<name>.casscf.2.h5`):

| File | Written by |
|---|---|
| `<name>.scf.h5` | the SCF (always, also if it did not converge, to be inspected) |
| `<name>.guess.h5` | the `guess` stage |
| `<name>.casscf.h5` | a CASSCF |
| `<name>.pt2.h5` | a CASPT2 or NEVPT2 stage: its reference's orbitals with the PT2 energies, for a state interaction's `runs` |
| `<name>.caspt2.nat.h5`, `<name>.nevpt2.nat.h5` | a PT2 stage with `natural-orbitals` |
| `<name>.mp2.h5` | MP2's natural orbitals |
| `<name>.states.h5` | a state interaction or a response |
| `<name>.nto.h5` | the NTO stage |
| `<name>.opt.xyz` | a geometry optimization's trajectory |
| `<name>.bib` | the references, in BibTeX |
| `<name>.scf.restart.h5`, `<name>.casscf.restart.h5` | while an SCF or a CASSCF runs; removed when it finishes |

### The orbital files

The orbital files are HDF5 in Molcas's layout, so Pegamoid opens them directly (which is how an active space is chosen
from the orbitals):

- **Restricted:** `MO_ENERGIES`, `MO_OCCUPATIONS`, `MO_VECTORS`, `MO_TYPEINDICES`, sorted by energy. The type indices
  use Molcas's letters: `I` for a fully occupied orbital, `S` for an empty one, `2` (active) for anything between
  (within 1e-4 of full or empty counts as full or empty).
- **Unrestricted:** in one file, `MO_*` are the natural orbitals of the total density (occupations 0 to 2, the set to
  choose an active space from: inactive by energy, then active by occupation, then virtual by energy), `MO_ALPHA_*`
  and `MO_BETA_*` the spin orbitals.
- **Centres** are labelled as in Molcas (`H1`, `O1`, ...). A ghost centre is `X1`, `X2`, ...; an orthogonality ghost
  carries its parent element. Both kinds of ghost have atomic number 0 in `CENTER_ATNUMS`. Embedding point charges
  and AIMPs are not written.
- **Coefficients** are in Molcas's AO normalization (it differs only for Cartesian d and higher shells), so one file
  serves Pegamoid and a restart alike.
