# CASPT2 and NEVPT2 against OpenMolcas

Reference runs of the CASPT2 and NEVPT2 stages, and of the state interaction with perturbative energies, with the
values OpenMolcas gives for the same cases. `tests/jobs.rs` reruns every job and staged run here and compares it with
the stored output.

The cases are C1, all electrons correlated unless frozen, IPEA 0 and no shifts unless stated. Each directory holds
Facett's input (`*.inp`, `job.toml`), the basis file both programs read (`tests/basis/cc-pVDZ`, from the Basis Set
Exchange in Molcas format, copied into the working directory), and Facett's outputs; `N2`, `O2` and `N2_sa` also hold
the matched OpenMolcas input (`molcas.input`). The jobs and staged runs converge tightly (SCF 1e-10, CASSCF gradient
1e-8, PT2 residual 1e-10); the tables below are from runs at the defaults, which move the last digits by up to 1e-7.

| Case | Molecule, R (bohr) | Reference |
|---|---|---|
| `N2` | N2/cc-pVDZ, 2.068 | CASSCF(6,6) singlet, 4 inactive |
| `O2` | O2/cc-pVDZ, 2.2819 | CASSCF(8,6) triplet, 4 inactive, from RHF orbitals |
| `N2_sa` | N2/cc-pVDZ, 2.068 | SA-CASSCF(6,6), 2 singlet roots, equal weights; SS-CASPT2 per root |
| `N2_sa_tight` | as `N2_sa` | the same, converged to a CASSCF gradient of 1.9e-9; MS-CASPT2 |
| `LiH_ms` | LiH, 6.0 | SA-2 CASSCF(2,2), Li 1s inactive; MS-CASPT2 (`tight`: gradient 3e-9, NEVPT2 and QD-NEVPT2) |
| `N2_ejob`, `LiH_ejob`, `LiH_heff`, `LiH_nevpt2_si` | | runs of several spins with PT2, then the state interaction |

## Running

    cd N2 && ../../../target/release/facett job job.toml > job.out
    ../../../target/release/facett caspt2 --system N2.inp --eri-storage stored --from N2.casscf.h5 > staged.out

The first runs SCF, CASSCF and CASPT2 in one job; the second is CASPT2 alone from the CASSCF's file (a staged run).
Their CASPT2 blocks are identical. Likewise `O2` (`O2.inp`, `O2.casscf.h5`) and `N2_sa`.

## SS-CASPT2

| Case | Root | E(CASSCF) Facett | E(CASSCF) OpenMolcas | E2 Facett | E2 OpenMolcas (variational) | Weight Facett / OpenMolcas |
|---|---|---|---|---|---|---|
| N2 | 1 | -109.0896742633 | -109.0896742637 | -0.1685162114 | -0.1685162111 | 0.956093 / 0.95609 |
| O2 | 1 | -149.7086740953 | -149.7086740836 | -0.2719738830 | -0.2719738789 | 0.936494 / 0.93649 |
| N2_sa | 1 | -109.0793169457 | -109.0793169217 | -0.1784369632 | -0.1784364677 | see job.out / 0.95357 |
| N2_sa | 2 | -108.6809772797 | -108.6809773046 | -0.2052179044 | -0.2052172532 | see job.out / 0.93877 |

The linear-dependence cut is OpenMolcas's (the metric scaled by its diagonal, eigenvalues cut at 1e-8). N2 and O2
agree to 1e-8 in E2, the CASSCF's convergence; O2 from a triplet UHF in OpenMolcas gives the same CASSCF energy and an
E2 7.9e-8 from Facett's. E2 per case (A to H+-) and E2 without the couplings are in `job.out`.

### N2_sa: the inactive-secondary coupling

**N2_sa's 6e-7 (both roots) comes from OpenMolcas: its A-E+- coupling through the inactive-secondary Fock elements is a
factor sqrt(2) larger than the matrix element of F.**

- **Not the orbitals:** OpenMolcas on Facett's orbitals of `N2_sa_tight` (`FileOrb`, `CIOnly`, then the same CASPT2)
  gives the root energies to 4e-10, and E2 -0.1784364997, -0.2052172079 against Facett's -0.1784370805,
  -0.2052178438 (`N2_sa_tight/staged.out`): the same 5.8e-7, 6.4e-7.
- **Where:** OpenMolcas's E2 grouped by inactive holes agrees to 3e-10 for none (C, F) and is 3e-7 higher for one (A,
  D, G) and two (B, E, H) alike. Both programs couple the same 24 pairs of cases (`couplings::COUPLINGS`) and build
  each state's Fock matrix alike (its own density, all three blocks rediagonalized).
- **What:** the couplings through f_ia (A-E+-, C-G+-, D-H+-) are the ones only a state-averaged reference has. Scaling
  one coupling by lambda changes E2 by about (1 - lambda^2) times its weight; for A-E+- the gaps of both roots give
  lambda^2 = 1.41. With A-E+- scaled by sqrt(2), Facett gives -0.1784365006, -0.2052172071: OpenMolcas's to 1e-9 in
  both roots. Scaling C-G or D-H does not fit.
- **Which is right:** the matrix element. With the sqrt(2), Facett's CASPT2 leaves the brute-force oracle (exact
  projected F, f_ia = 0.05) by 3e-4 (`caspt2_matches_the_brute_force_reference`); without it, it matches to 1e-9. The
  coupling is also checked against explicit matrix elements of F (the `couplings` test).

So SA-CASPT2 agrees with OpenMolcas to 1e-9 except for that coupling, which matters only when f_ia is not zero
(state-specific Fock matrices after SA-CASSCF; zero for a converged single-state CASSCF).

### O2: the starting orbitals

From RHF orbitals (occupations exactly 2 and 0, ordered by energy), Facett and OpenMolcas reach the CASSCF above. From
the natural orbitals of a triplet UHF (occupations 1.99991, 1.99923, 1.99681, 1.99374 x2, 1.0 x2, 0.00626 x2,
0.00319, ...) the pi pair's correlating orbitals (0.00626) straddle the CAS(8,6) boundary, so `cas = [8, 6]` is refused
("CAS(8,5) or CAS(8,7) keep it whole"); the 2p sigma* (0.00319) ranks below that pair, so even a whole pair would not
give the valence space. SCF (UHF, `multiplicity = 3`), `mp2`, then `casscf` with `cas = [8, 6]`: UMP2's natural
orbitals put the sigma* at 0.048 (the pi pair's correlating orbitals at 0.018), the active space is pi, 2p sigma, pi*,
2p sigma*, and the CASSCF converges to -149.7086740953, the RHF start's energy to all digits. Under D2h
(`symmetry = "D2h"`) the same, every set labelled, the active orbitals A1g, B1u, B3u, B2u, B3g, B2g.

## The shifts

On N2 and O2 (single state, where the unshifted E2 agrees to 1e-8): IPEA 0.25, imaginary shift 0.1, both. OpenMolcas
26.02 on 8 MPI ranks. Facett's, staged from the stored orbital files, in `N2/ipea.out`, `imaginary.out`, `both.out`
(and in `O2`):

    cd N2 && ../../../target/release/facett caspt2 --system N2.inp --eri-storage stored --from N2.casscf.h5 --ipea 0.25 > ipea.out
    ../../../target/release/facett caspt2 --system N2.inp --eri-storage stored --from N2.casscf.h5 --imaginary-shift 0.1 > imaginary.out
    ../../../target/release/facett caspt2 --system N2.inp --eri-storage stored --from N2.casscf.h5 --ipea 0.25 --imaginary-shift 0.1 > both.out

| Case | Shifts | E2 Facett (variational) | E2 OpenMolcas (variational) | non-variational Facett / OpenMolcas |
|---|---|---|---|---|
| N2 | Imaginary 0.1 | -0.1685160520 | -0.1685160511 | -0.1683834041 / -0.1683833977 |
| O2 | Imaginary 0.1 | -0.2719735468 | -0.2719735362 | -0.2717685880 / -0.2717685629 |
| N2 | IPEA 0.25 | -0.1670922186 | -0.1671065640 | |
| O2 | IPEA 0.25 | -0.2649534701 | -0.2649540397 | |
| N2 | both | -0.1670920757 | -0.1671100568 | -0.1669651662 / -0.1669829976 |
| O2 | both | -0.2649532465 | -0.2649549731 | -0.2647766790 / -0.2647783698 |

**The imaginary shift agrees** (1e-9 and 1e-8 in E2, as unshifted; the shift corrections to 1.5e-8).

**IPEA agrees once the orbitals are oriented alike: the IPEA energy depends on how degenerate orbitals are oriented.**
OpenMolcas on one process gives N2 -0.1671173375 and O2 -0.2649543103, not its 8-rank values above (-0.1671065640,
-0.2649540397), while its unshifted E2 is the same on 1 and 8 ranks. Its debug output prints S and B (= Facett's
F_case - f1 S) of A and C as the 2-norm of the packed lower triangle. For O2 Facett's match (S to 1e-7, B to 1e-5,
with and without IPEA). For N2 Facett's S already differs (43.12404 against 43.12323) though E2 agrees: the same space
in another basis.

The IPEA shift is a diagonal in the functions' basis, not an operator, so it is not invariant under rotations among
degenerate active orbitals (the pseudocanonical orbitals are fixed only up to such rotations). Turning both pi pairs
of N2 by one angle is a rotation about the axis, a symmetry, and changes nothing. Turning the pi_u pair by 45 degrees
against the pi_g pair, equally valid, leaves the unshifted E2 unchanged and gives B_A 46.18328 / 48.45986 (OpenMolcas
46.18320 / 48.45979) and E2 -0.1671173553: OpenMolcas's one-process value to 1.8e-8. Over such rotations N2's IPEA E2
spans about -0.167092 to -0.167117, which also covers the 8-rank value. O2's orientation already matches OpenMolcas's
(a 45-degree turn moves its E2 by 4.6e-5); its remaining 8.4e-7 is not traced (a few degrees of orientation would make
it, below what the printed norms resolve).

So the code agrees with OpenMolcas's definition; the definition itself leaves N2's IPEA energy undetermined at the
1e-5 level.

## MS-CASPT2

`LiH_ms`: SA-2 CASSCF(2,2) (both roots 1Sigma+, their transition dipole along the bond only), then
`multistate = "ms"`:

| | Root 1 | Root 2 |
|---|---|---|
| E(CASSCF) | -7.9146066070 | -7.8592694249 |
| E2 (SS) | -0.0242261436 | -0.0262292664 |
| H_eff | -7.9388327506, 0.0081314401 | 0.0081314401, -7.8854986913 |
| MS-CASPT2 | -7.9400449388 | -7.8842865031 |

N2 SA-2 (`N2_sa_tight`, `--multistate ms`): its two roots differ in symmetry, so the coupling is exactly 0.

**Against OpenMolcas (one process):** CASSCF -7.9146075792, -7.8592684522 (Facett's -9.7e-7 and +9.7e-7 from it); SS
E2 -0.0242252059, -0.0262302436; H_eff diagonal -7.93883279, -7.88549870, off-diagonal -0.00813140 (Facett's
+0.0081314401, the roots' phase); MS-CASPT2 -7.94004496, -7.88428652 (Facett's 2e-8 off); eigenvectors equal to 6
digits. Converged tightly (`LiH_ms/tight`, gradient 3e-9), Facett's root energies move by 9e-8 only (-7.9146066945,
-7.8592693375), so OpenMolcas's SA orbitals are the ones off; MS-CASPT2 -7.9400448382, -7.8842864157. **OpenMolcas on
Facett's tight orbitals** (`FileOrb`, `CIOnly`): the root energies -7.91460669, -7.85926934 (Facett's to the digits
printed), E2 -0.0242259928, -0.0262292292 (Facett's exactly), H_eff -7.93883269, -0.00813132, -7.88549857, MS-CASPT2
-7.94004484, -7.88428642: equal to the eight digits OpenMolcas prints. (The A-E sqrt(2) does not show: with one
inactive orbital E holds only i = j.)

## PT2 energies in the state interaction (EJOB, HEFF)

`N2_ejob`: SA-2 singlets and SA-2 triplets, each with its SS-CASPT2, then `si` with `energies = "caspt2"`. Each spin's
SI states are its CASPT2 total energies (-109.2577539089, -108.8861951841; -108.9768278419, -108.9282586723).

`LiH_heff`: the LiH singlets (SA-2, MS-CASPT2) and the triplet (SS-CASPT2), then `si` with `energies = "caspt2"`: the
singlets enter as their MS states (-7.9400448382, -7.8842864157), the triplet with its SS energy (-7.9280605868); the
singlets' transition moment is that of the rotated states (f = 0.471, along the bond). `LiH_ejob`: the singlets
alone, with SS-CASPT2.

**Against OpenMolcas's RASSI** on Facett's tight orbitals (`FileOrb`, `CIOnly`): MS-CASPT2's JobMix into RASSI with
HEff, and SS-CASPT2's (`NoMulti`) with EJob:

| | Facett | OpenMolcas RASSI |
|---|---|---|
| HEFF E1, E2 | -7.9400448382, -7.8842864157 | -7.94004483864, -7.88428641525 |
| HEFF f(1 -> 2) | 0.47061 | 0.470612492 |
| EJOB E1, E2 | -7.9388326873, -7.8854985667 | -7.93883268718, -7.88549856671 |
| EJOB f(1 -> 2) | 0.41114 | 0.411143298 |

Equal to 1e-10 in the energies. RASSI warns "EJOB used when HEFF is available" (the JobMix after NoMulti still holds
the coupled H_eff); ignoring that coupling is what EJOB means. Not compared with RASSI: the overlap coupling between
two runs of one spin (LiH's CAS(2,2) has three singlets, so a second run's states nearly repeat the first's; it needs
a larger case). That formula is checked by `runs_of_one_spin_together_give_the_full_ci`.

## NEVPT2

Facett's, staged (`nevpt2 --system mol.inp --eri-storage stored --from mol.casscf.h5`; `nevpt2.out` in each directory, LiH on
the tight orbitals, both SA roots):

| Case | E2 PC | E2 SC per case | E2 SC per external set |
|---|---|---|---|
| N2 | -0.1572365107 | -0.1560558192 | -0.1560545703 |
| O2 | -0.2514769171 | -0.2491865234 | -0.2491812409 |
| LiH root 1 | -0.0214193825 | -0.0204789267 | -0.0204789206 |
| LiH root 2 | -0.0250205360 | -0.0233622408 | -0.0233622405 |

The two SC columns are the two contractions: per case, and per set of external indices with the + and - couplings
together (Angeli's).

**Against OpenMolcas (one process):**

| Case | E2 PC OpenMolcas | E2 SC OpenMolcas |
|---|---|---|
| N2 | -0.1572364810 | -0.1560539908 |
| O2 | -0.2514769022 | -0.2491864838 |
| LiH root 1 (Facett's orbitals) | -0.0214193825 | -0.0204789267 |

PC agrees: LiH (identical orbitals) to 1e-10, N2 and O2 (OpenMolcas's own orbitals) to 3e-8 and 1.5e-8, as CASPT2.
**SC is contracted per case in OpenMolcas:** LiH equals Facett's per-case column to 1e-10, O2 to 4e-8 (Angeli's 5e-6
off). N2's SC differs from both columns (per case 1.8e-6), only in the cases without inactive holes (C, F; the groups
with one and two holes agree to 8e-8). **SC-NEVPT2 depends on how degenerate secondary orbitals are oriented:** it
contracts one function per secondary orbital, so it is not invariant under rotations within a degenerate set (N2's pi
and delta virtuals). With every degenerate secondary pair turned by 0.3 rad, Facett's per-case SC is -0.1560541175,
OpenMolcas's -0.1560539908 to 1.3e-7, PC unchanged; 45 degrees gives back the original value. Rotations of the
degenerate active pairs change nothing (1e-10). So the N2 difference is that orientation, as for IPEA, not an error.
PC is invariant (diagonalized per case).

## QD-NEVPT2

`LiH_ms/tight/qd_nevpt2.out` (`nevpt2 ... --multistate ms`): both SA-2 roots, each with its own Fock matrix and
pseudocanonical orbitals. QD-PC H_eff diagonal -7.9360260769, -7.8842898734, off-diagonal 0.0085966228; energies
-7.9374171133, -7.8828988371. QD-SC H_eff diagonal -7.9350856212, -7.8826315783, off-diagonal 0.0047977154; energies
-7.9355208338, -7.8821963656. **Against OpenMolcas** (Facett's orbitals, `Multistate = 2 1 2` with `NEVPT2`, one
process): QD-PC -7.93741711, -7.88289884 (H_eff off-diagonal -0.00859662, the roots' phase), QD-SC -7.93552083,
-7.88219637 (-0.00479772), the per-root PC and SC E2 identical to ten digits: equal to all the digits OpenMolcas
prints.

## NEVPT2 energies in the state interaction

`LiH_nevpt2_si`: the LiH singlets (SA-2, QD-NEVPT2) and the triplet (SS-NEVPT2), then `si` with
`energies = "sc-nevpt2"`: the singlets enter as their QD-SC states (-7.9355208338, -7.8821963656, the QD-SC-NEVPT2
eigenvalues above, OpenMolcas's -7.93552083, -7.88219637), the triplet with its SS-SC energy (-7.9279952889). The SI
path is HEFF's and EJOB's, compared with RASSI above for CASPT2; the choice of PC or SC and of the QD effective
Hamiltonian is checked by `caspt2_energies_reorder_or_rotate_a_run_and_its_vectors`. Not compared with RASSI on a
NEVPT2 JobMix.

## Frozen core

N2 with the two 1s orbitals frozen in the CASPT2 only (the CASSCF as in `N2`), in `N2/frozen.out`:

    cd N2 && ../../../target/release/facett caspt2 --system N2.inp --from N2.casscf.h5 --frozen 2 > frozen.out

OpenMolcas: the `N2` input with `Frozen = 2` in `&CASPT2`.

| | Facett | OpenMolcas |
|---|---|---|
| E2 | -0.1642650282 | -0.1642650272 (variational) |
| Reference weight | 0.956281 | 0.95628 |

1.0e-9 apart (unfrozen: 3e-10); all 13 cases equal to the 8 digits OpenMolcas prints (A -0.00190474, B+
-0.00780265, B- -0.00000020, C -0.00596093, D -0.05108045, E+ -0.00680173, E- -0.00006789, F+ -0.02574262, F-
-0.02356658, G+ -0.01226202, G- -0.01121941, H+ -0.01776639, H- -0.00008941).

## What to watch in a comparison

- **The CASSCF energies first:** if they differ beyond about 1e-8, OpenMolcas converged to another solution (active
  orbitals picked differently), and the CASPT2 numbers cannot be compared.
- **`Frozen = 0` and `IPEA = 0.0`** are set explicitly: OpenMolcas freezes the core by default, and its IPEA default
  has changed between versions.
- **The Fock matrix of each root is its own** (state-specific F^A) in the SA case. If OpenMolcas used the averaged
  density there, `N2_sa` would differ for that reason.
