<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `si`

The state interaction of CASSCF or PT2 states, with spin-orbit coupling. On the command line `--key value`, a switch `--key` alone; in a job file's stage `key = value`, a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `min-oscillator-strength` | number | 1e-5 | oscillator strengths from this size up are printed |
| `degeneracy` | number | 1e-5 | roots within this energy (Eh) of a level's lowest are one level |
| `linear-dependence` | number | 1e-6 | states of several runs: overlap eigenvalues below this are dropped |
| `energies` | text | casscf | the spin-free energies: casscf, caspt2, pc-nevpt2 or sc-nevpt2 (each run's caspt2 or nevpt2 stage; overlap coupling between runs, as OpenMolcas's EJOB) |
| `runs` | text |  | runs from files, after the job's casscf stages: .casscf.h5, or a caspt2 or nevpt2 stage's .pt2.h5 (comma-separated) |
