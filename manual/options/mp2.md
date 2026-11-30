<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `mp2`

Second-order Moller-Plesset energy and natural orbitals of an SCF. On the command line `--key value`, a switch `--key` alone; in a job file's stage `key = value`, a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `from` | text | the previous stage | an SCF's .scf.h5 to take the reference from (a separate run) |
| `frozen` | text | none | orbitals not correlated beyond the file's F: none, a number (the lowest occupied by energy) or atomic (the atomic cores by overlap) |
| `core` | text | semi-core correlated | with frozen = atomic, the core per element in electrons (e.g. Ni:18, O:0) |
| `deleted` | integer | 0 | the highest secondary orbitals by energy left out, beyond the file's D |
| `deleted-above` | number | none | secondary orbitals above this energy (Eh) left out, beyond the file's D |
| `imaginary-shift` | number | 0 | MP2's imaginary level shift, Eh, E2 corrected for it (as CASPT2's; one value) |
| `x-batch` | integer | as the memory allows | at most this many basis functions of sigma per batch of the half-transformed ERIs (whole shells, at least one; fewer than all: batches of sigma instead of one symmetric walk) |
| `aibj-on-disk` | switch | when the memory budget does not hold them | the (ia\|jb) = (ai\|bj) integrals in a file of each rank's in the temporary directory, whatever the memory budget |
