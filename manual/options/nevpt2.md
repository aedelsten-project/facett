<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `nevpt2`

The n-electron valence-state PT2 on CASSCF states (single- or quasi-degenerate); the caspt2 keys. On the command line `--key value`, a switch `--key` alone; in a job file's stage `key = value`, a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `from` | text | the previous stage | a CASSCF's .casscf.h5 to take the reference from (a separate run) |
| `roots` | text | all | the roots to treat, from 1 (e.g. 1,3) |
| `multistate` | text | none | none (SS-CASPT2 per root) or ms (MS-CASPT2 over the roots treated) |
| `linear-dependence` | number | 1e-8 | eigenvalues of the diagonally scaled metric below this are dropped (OpenMolcas's THRSHS) |
| `small-norm` | number | 1e-10 | functions whose metric diagonal is at or below this are dropped (OpenMolcas's THRSHN) |
| `residual` | number | 1e-6 | residual norm at which the first-order equation is solved |
| `max-iterations` | integer | 200 | conjugate-gradient iteration limit |
| `ipea` | text | 0 | the IPEA shift of CASPT2's zeroth-order Hamiltonian, Eh (OpenMolcas's IPEA); a list runs each |
| `imaginary-shift` | text | 0 | CASPT2's imaginary level shift, Eh (OpenMolcas's IMAGINARY), E2 corrected for it; a list runs each |
| `frozen` | text | none | orbitals not correlated beyond the file's F: none, a number (the lowest doubly occupied by energy) or atomic (the atomic cores by overlap) |
| `core` | text | semi-core correlated | with frozen = atomic, the core per element in electrons (e.g. Ni:18, O:0) |
| `deleted` | integer | 0 | the highest secondary orbitals by energy left out, beyond the file's D |
| `x-batch` | integer | as the memory allows | at most this many basis functions of sigma per batch of the half-transformed ERIs (whole shells, at least one; fewer than all: batches of sigma instead of one symmetric walk) |
| `natural-orbitals` | switch | off | the natural orbitals within the inactive and the secondary orbitals of the second-order density averaged over the roots treated (whether to enlarge the active space), written to <stem>.caspt2.nat.h5 or <stem>.nevpt2.nat.h5 (PC-NEVPT2's) |
| `aibj-on-disk` | switch | when the memory budget does not hold them | the (ai\|bj) integrals (case H) in a file of each rank's in the temporary directory, whatever the memory budget |
| `root-groups` | text | 1 | the ranks in this many groups of equal size, or nodes (a group per node), each group its share of the roots over its own ranks; 1: every rank on each root in turn. A group is part of one node or whole nodes |
| `symmetrize` | switch | off | with a point group: each root's Fock operator, and so H0, projected onto the group's totally symmetric part (one H0 for the components of a degenerate level); off, each root's own (the CASSCF's pure components make a level of partners that are images of each other degenerate) |
| `deleted-above` | number | none | secondary orbitals above this energy (Eh) left out, beyond the file's D |
