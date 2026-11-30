<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `guess`

The guess orbitals only, written to an orbital file to inspect or edit. On the command line `--key value`, a switch `--key` alone; in a job file's stage `key = value`, a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `guess` | text | model | The guess Fock matrix: `model` (the model Fockian), `core` (the one-electron Hamiltonian) or `sap` (with a superposition of atomic potentials). |
| `charge` | number | 0 | The total charge the aufbau occupations are for. |
| `multiplicity` | integer | lowest | The spin multiplicity the aufbau occupations are for (default: 1 or 2, by the electron count). |
