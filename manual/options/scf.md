<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `scf`

Hartree-Fock and Kohn-Sham, restricted or unrestricted (the default stage). On the command line `--key value`, a switch `--key` alone; in a job file's stage `key = value`, a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `charge` | number | 0 | The total charge. |
| `multiplicity` | integer | 1 | The spin multiplicity (2S+1). Above 1 the SCF is unrestricted. |
| `unrestricted` | switch | off | Unrestricted even at multiplicity 1. |
| `xc` | text | none: Hartree-Fock | The exchange-correlation functional: a built-in name (pbe, b3lyp, ...) or libxc functionals by name or number, comma-separated (the manual's SCF chapter). |
| `grid` | text | by row | The DFT grid of every atom, `<radial>,<angular>` (the manual's SCF chapter). |
| `pruning` | switch | off | Fewer angular points on the inner radial shells. |
| `max-orbital-gradient` | number | 2e-6 | Converged once the largest orbital-gradient element is at most this. |
| `max-fock-builds` | integer | 128 | Fock builds at most. |
| `polarization-density-change` | number | 5 x max-orbital-gradient | With polarizable sites: converged only once the density (Frobenius norm, orthonormal basis) changes by at most this between accepted iterations. |
| `full-fock-interval` | integer | 10 | With integral-direct builds, every n-th Fock build is full and the others incremental (the J and K of the density's change since the last build, cheaper as the SCF converges). The builds are full after a solver restart and for good once the SCF would converge on an incremental one; the best density is then built again exactly (`best density, exact` in the table). `1`: every build full. |
| `incremental-schwarz-factor` | number | 0.1 | The density screening of an incremental build at this times the Schwarz threshold (above 0, at most 1). |
| `quasi-newton-gradient` | number | 2e-2 | Once the best density is aufbau and its largest orbital-gradient element is at most this, the steps are quasi-Newton steps on the orbital rotations (limited-memory BFGS from the orbital-energy differences), each accepted only if it lowers the energy. A rejected step is followed by a search along its rotation; after 5 rejected in a row the extrapolations take over again. `0`: never. |
| `quasi-newton-pairs` | integer | 8 | The pairs of steps and gradient changes the quasi-Newton steps keep. |
| `stability` | switch | off | Once converged, checks that the solution is a minimum (the manual's SCF chapter). |
| `linear-dependence` | number | 1e-7 | Overlap eigenvalues at or below this are linear dependencies, dropped from the orthonormal basis; the output says how many functions remain. |
| `verbosity` | integer | 1 | `0`: no iteration table; `1`: a line per iteration; `5`: also the extrapolation weights; `10`: also each Fock build's energy terms. |
| `start` | text | model | Where the SCF starts: `model` (the model Fockian, projected from an ANO-RCC reference basis), `core` (the one-electron Hamiltonian), `sap` (the one-electron Hamiltonian plus a superposition of atomic potentials; all-electron only), or an orbital file (a `.scf.h5` or a restart file). |
| `start-system` | text | none | The system file the start file was written for, when it differs from this one: the orbitals are projected onto this basis. |
| `checkpoint` | integer | 10 | Fock builds between writes of the restart file (0: none). |
