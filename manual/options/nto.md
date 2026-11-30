<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `nto`

Natural transition orbitals of the transitions in a states file. In a job file's stage, `key = value`; a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `from` | text | the job's last states file | a states file (.states.h5) of a state interaction or a response |
| `initial` | integer | 1 | the initial state, from 1 (a response's file: 1, its reference) |
| `states` | text | every other state | the final states, from 1, comma-separated (ranges as 2-5) |
| `degeneracy` | number | 1e-5 | final states within this energy (Eh) of a level's lowest are one level |
| `pairs` | integer | 3 | hole and particle orbitals printed per level at most (a degenerate set counts once) |
| `active-weight` | number | 0.95 | the cumulative weight of hole and of particle orbitals in the starting orbitals' active space |
| `occupation-window` | number | 0.02 | initial-state natural occupations within this of 0 and 2 are not fractional (not active) |
| `no-orbitals` | switch | off | write no file of starting orbitals (the NTOs as a CASSCF's start) |
