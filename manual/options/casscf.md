<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `casscf`

The CI and its orbitals optimized together, state-averaged over the roots. On the command line `--key value`, a switch `--key` alone; in a job file's stage `key = value`, a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `max-iterations` | integer | 100 | macro-iterations of the orbital optimization |
| `energy-change` | number | 1e-9 | energy change at convergence |
| `max-orbital-gradient` | number | 1e-5 | largest orbital-gradient element at convergence |
| `max-rotation` | number | 0.5 | largest element of an orbital step (radians) |
| `ci-early` | text | loose | the CI after the first macro-iteration: tight (always to ci-residual) or loose (sqrt(1e-3 \|dE\|), at most 12 n Davidson iterations; tight before convergence) |
| `labels` | text | none | without --symmetry: none, or file (keep the orbital file's symmetry labels) |
| `checkpoint` | integer | 1 | macro-iterations between writes of the restart file next to the input (the orbitals, to start from; 0: none) |
| `start` | text | in a job, the previous stage's orbitals | an orbital file (a .scf.h5, unrestricted: its natural orbitals; a .casscf.h5), or a guess Fock matrix's orbitals: model, core or sap (needs cas) |
| `start-system` | text | (none) | the system file the start file was written for, if not this one: the orbitals projected onto this basis |
| `cas` | text | type indices | n_el,n_orb: active space around the Fermi level (overrides the file's type indices) |
| `roots` | integer | 1 | number of CI roots |
| `multiplicity` | integer | lowest | 2S+1 of the roots (default: 1 or 2, by the active electron count) |
| `ms` | number | S | M_s of the determinant sector, -S..S (e.g. 0, -1, 0.5) |
| `ci-basis` | text | csf | csf or determinants |
| `charge` | integer | 0 | total charge |
| `ci-residual` | number | 1e-7 | Davidson residual norm at convergence |
| `ci-max-iterations` | integer | 200 | Davidson iteration limit |
| `ci-subspace` | integer | 8 | Davidson vectors per root solved for (extra roots included) before collapsing |
| `ci-guess-size` | integer | 400 | basis functions of the explicit subspace the guess diagonalizes (0: unit vectors) |
| `ci-extra-roots` | integer | 2 if roots > 1 | roots solved for beyond the wanted ones, against skipped roots |
| `ci-guess-perturbation` | number | 1e-2 | norm of a generic vector added to each guess vector, against a guess orthogonal to a state by symmetry (0: none) |
| `ci-print` | text | summary | summary, or iterations: one line per Davidson iteration (subspace size, each root's energy and residual) |
| `weights` | text | equal | state-averaging weights, one per root, normalized (2,1,1: 50 %, 25 %, 25 %) |
| `polarization` | text | state-averaged | with polarizable sites, several roots: state-averaged (sa) or state-specific (ss) |
| `polarization-density-change` | number | 1e-6 (casscf: 10 x max-orbital-gradient) | change of the AO density (Frobenius) at self-consistency with the environment |
| `polarization-max-iterations` | integer | 50 | self-consistency iterations with the environment |
| `no-pure-components` | switch | off | with a point group: each degenerate level's roots left as the CI found them, not rotated onto pure, aligned components of its irrep (the rotation keeps the state average: a level's roots have equal weights) |
