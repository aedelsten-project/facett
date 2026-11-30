# Spin-orbit state interaction with AMFI, against OpenMolcas

The SO-SI of the `si` stage with `spin-orbit = "amfi"` (the X2C picture change of the one-electron spin-orbit term plus AMFI's
atomic two-electron mean field), on the fine structure of three atoms, against OpenMolcas's SO-RASSI with the same
Hamiltonian: `RX2C`, `AMFI`, a point nucleus, ANO-RCC-VTZP generally contracted, no symmetry. Each directory holds the
Facett job (`job.toml`, the input, `job.out`) and the matched OpenMolcas input (`molcas.input`); `tests/jobs.rs` runs
the Facett jobs and compares the SO states' energies with the stored output.

- `O`: ³P, ¹D and ¹S of 2p⁴. A triplet SA-CASSCF(4,3) over 3 roots and a singlet one over 6, coupled across the two
  runs (biorthonormalized orbitals). Both programs start from the closed-shell RHF, whose CAS(4,3) around the Fermi
  level is the three 2p (from the triplet's UHF natural orbitals the 2s and the doubly occupied 2p are nearly
  degenerate in occupation, and the 2s would be taken).
- `Br`, `I`: ²P of p⁵. A doublet SA-CASSCF(5,3) over 3 roots, from the closed-shell RHF of the anion.

OpenMolcas built from master `848df666f` (its internal LAPACK), run as
`MOLCAS=<build> pymolcas molcas.input`. Levels in cm⁻¹ above the lowest SO state; ours from the SO states' energies
(Eh) and 219474.6313632 cm⁻¹/Eh.

| Atom | Spin-free energy (Eh), ours | OpenMolcas | Level | Ours | OpenMolcas | Difference |
|---|---|---|---|---|---|---|
| O | ³P −74.8612140980 | −74.86121410 | ³P₁ | 149.2477 | 149.2549 | −5e-5 |
| | ¹D −74.7808971043 | −74.78089710 | ³P₀ | 222.5695 | 222.5802 | −5e-5 |
| | | | ¹D₂ | 17703.0868 | 17703.0906 | −2e-7 |
| | | | ¹S₀ | 43882.5650 | 43882.5688 | −9e-8 |
| Br | ²P −2604.4322057852 | −2604.43220579 | ²P₁/₂ | 3406.8346 | 3394.8989 | +0.35 % |
| I | ²P −7112.6602374551 | −7112.66023746 | ²P₁/₂ | 6965.0168 | 6933.3264 | +0.46 % |

The spin-free energies agree to every digit OpenMolcas prints, so the X2C Hamiltonian, the CASSCF and the active spaces
are the same. The splittings differ by an amount that grows with the nuclear charge: 5e-5 on O, a few tenths of a per
cent on Br and I. OpenMolcas's AMFI builds its integrals with the free-particle Douglas-Kroll kinematic factors whenever
a relativistic Hamiltonian is chosen (`RX2C` sets the same switch as `DK2H`; Breit-Pauli only without one), while
Facett's spin-orbit term comes from the X2C picture change; that difference vanishes for light atoms and grows with Z,
as observed. It is the likely cause, not isolated (the one-electron and AMFI parts were not compared separately).

Not checked here: the Landé g factors of whole J levels (the g-tensor's pseudospin takes the lowest 2S+1 SO states
whatever a level's degeneracy, a known limitation).
