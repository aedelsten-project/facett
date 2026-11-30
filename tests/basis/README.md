# Basis sets of the tests

Test data, not a basis library: the elements the jobs of `tests/` use, as the Basis Set Exchange gives them in Molcas
library format (BSE 0.12). `tests/jobs.rs` copies them into each run's directory. Users take
their basis sets from https://www.basissetexchange.org.

| File | Elements | Source |
|---|---|---|
| `cc-pVDZ` | H, Li, N, O, Cl, Zn | `https://www.basissetexchange.org/api/basis/cc-pvdz/format/molcas_library/?elements=1,3,7,8,17,30` |
| `3-21G` | H, C, O | `https://www.basissetexchange.org/api/basis/3-21g/format/molcas_library/?elements=1,6,8` |

The stored outputs were made with OpenMolcas's copies of the same BSE data. These hold the same numbers; Zn's p shell
lists two of its five contracted functions in the other order (the same space, so the same energies).
