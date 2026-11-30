# MP2 against PySCF

RMP2 and UMP2 (the `mp2` stage) on SCF orbitals converged to 1e-10, against PySCF 2.11's `mp.MP2` and `mp.UMP2` on
its own SCF (conv_tol 1e-12), the same geometry (bohr), basis (cc-pVDZ, spherical) and frozen and deleted orbitals:
`pyscf_reference.py` prints PySCF's side. Facett runs with the point group (C2v); PySCF in C1. The basis file is
`tests/basis/cc-pVDZ`: copy it into the run directory. There, `facett job job.toml` (all electrons), then the frozen
and deleted cases as a separate run from the SCF's file (the command in each `job.toml`'s comment; `tests/jobs.rs`
runs both).

| Case | E2 ours | E2 PySCF | Same spin ours / PySCF | Opposite spin ours / PySCF |
|---|---|---|---|---|
| `water`, all electrons | -0.2040056139 | -0.2040056139 | -0.0515279219 / -0.0515279219 | -0.1524776920 / -0.1524776920 |
| `water`, frozen 1, deleted 2 | -0.1822886653 | -0.1822886653 | -0.0456859442 / -0.0456859442 | -0.1366027211 / -0.1366027211 |
| `water_cation` (UHF), all electrons | -0.1532263087 | -0.1532263087 | -0.0358464914 / -0.0358464914 | -0.1173798173 / -0.1173798173 |
| `water_cation`, frozen 1 | -0.1510402758 | -0.1510402758 | -0.0351379900 / -0.0351379900 | -0.1159022858 / -0.1159022858 |
| `nh2` (UHF, 2B1), all electrons | -0.1456557065 | -0.1456557065 | -0.0325484692 / -0.0325484692 | -0.1131072372 / -0.1131072373 |
| `nh2`, frozen 1 | -0.1434326910 | -0.1434326910 | -0.0318729190 / -0.0318729190 | -0.1115597720 / -0.1115597720 |

Ours prints UMP2's same-spin part as alpha-alpha and beta-beta (their sum above). The density traces (occupied and
secondary, per spin for UMP2) and the natural occupations agree to the 6 printed digits in every case; PySCF's
frozen-core traces include the frozen orbitals (2, or 1 per spin). The SCF energies differ by 4e-10 to 5e-10 (water
-76.0267709338 against -76.0267709334): the integrals and the SCF, not MP2. At the SCF's default threshold (1e-6) E2
is off by about 1e-7 Eh: MP2 is not variational in the orbitals.

The other checks of the stage are in the code's tests (the formulas, the batches, the ranks, the restricted limit of
UMP2, a polarizable SCF) and in `tests/caspt2/README.md` (O2: a CASSCF from UMP2 natural orbitals).
