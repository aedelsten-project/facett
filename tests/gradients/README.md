# Nuclear gradients

## Against PySCF

`water`: RHF of water and UHF of its cation in cc-pVDZ (spherical), C2v, against PySCF 2.11's `nuc_grad_method()`
(`pyscf_reference.py`, the geometry of `water.inp`, PySCF's own cc-pVDZ, `conv_tol = 1e-12`). Facett converged to
1e-10 in the largest error element, with the integral screening tightened (`schwarz-threshold = 1e-14`,
`overlap-threshold = 1e-16`). The cation's gradient has the oxygen's z frozen (`frozen = "0z"`), printed as such; the
other components are unchanged by it.

| Case | Quantity | Facett | PySCF |
|---|---|---|---|
| RHF | energy (Eh) | -76.0267709334 | -76.0267709334 |
| | O z (Eh/bohr) | 0.0150009285 | 0.0150009259 |
| | H y, z | 0.0104621165, -0.0075004642 | 0.0104621163, -0.0075004630 |
| UHF cation | energy | -75.6318742081 | -75.6318742081 |
| | O z | frozen | -0.0218098251 |
| | H y, z | -0.0297690734, 0.0109049127 | -0.0297690736, 0.0109049126 |

`dft_water` and `dft_nh2`: RKS of water (LDA, PBE, TPSS, B3LYP, CAM-B3LYP) and UKS of the NH2 doublet (LDA, PBE,
TPSS, B3LYP) in cc-pVDZ, C2v, against PySCF 2.11 with the grid weights' derivatives (`grid_response = True`), on the
grid and basis of `tests/dft` (`pyscf_dft_reference.py`, which reuses `../dft/pyscf_reference.py`; copy
`tests/basis/cc-pVDZ` into each directory). Facett to 1e-10 in the largest error element, PySCF to 1e-12 in the
energy, the integral screening tightened. Every energy within one unit of the last printed digit, every gradient
component within 1e-10 Eh/bohr (Eh/bohr below; the hydrogens are mirror images):

| Case | Energy (Eh) | O/N z: Facett | PySCF | H y, z: Facett | PySCF |
|---|---|---|---|---|---|
| water LDA | -75.8518722614 | -0.0246225891 | -0.0246225890 | -0.0131794750, 0.0123112945 | -0.0131794750, 0.0123112945 |
| water PBE | -76.3334445387 | -0.0257532409 | -0.0257532408 | -0.0116897336, 0.0128766205 | -0.0116897335, 0.0128766204 |
| water TPSS | -76.4231220741 | -0.0252782416 | -0.0252782416 | -0.0116517518, 0.0126391208 | -0.0116517518, 0.0126391208 |
| water B3LYP | -76.4203703569 | -0.0153678703 | -0.0153678703 | -0.0065977437, 0.0076839352 | -0.0065977437, 0.0076839351 |
| water CAM-B3LYP | -76.3917967362 | -0.0125421499 | -0.0125421500 | -0.0056731268, 0.0062710750 | -0.0056731268, 0.0062710750 |
| NH2 LDA | -55.3849351940 | -0.0276192407 | -0.0276192407 | -0.0132077608, 0.0138096204 | -0.0132077608, 0.0138096204 |
| NH2 PBE | -55.8015722639 | -0.0273954272 | -0.0273954273 | -0.0116196717, 0.0136977136 | -0.0116196718, 0.0136977136 |
| NH2 TPSS | -55.8840111349 | -0.0253380622 | -0.0253380622 | -0.0110446256, 0.0126690311 | -0.0110446256, 0.0126690311 |
| NH2 B3LYP | -55.8771568581 | -0.0180558918 | -0.0180558918 | -0.0070866306, 0.0090279459 | -0.0070866306, 0.0090279459 |

`dft_water_presets`: the built-in names HSE06 (short-range exact exchange, omega = 0.11, its own job: one set of
range-separated ERIs per job), r2SCAN and r2SCAN0 on the same water, against PySCF 2.11 (`pyscf_dft_reference.py
dft_water_presets`): energies to all printed digits, gradients within 1e-10 Eh/bohr.

| Case | Energy (Eh) | O z | H y, z |
|---|---|---|---|
| HSE06 | -76.3452002005 | -0.0111050773 | -0.0034205647, 0.0055525387 (PySCF ...386) |
| r2SCAN | -76.3813674153 | -0.0149117586 | -0.0048436343, 0.0074558793 |
| r2SCAN0 | -76.3722279383 | -0.0044536651 (PySCF ...650) | 0.0008650551, 0.0022268325 |

## X2C

`x2c_zncl2`: RHF of a bent ZnCl2 in cc-pVDZ with spin-free X2C (Gaussian nuclei), its gradient with the decoupling
held at the geometry (Ädelsten's X2C frozen densities: the primitive T, V and p.Vp differentiated with U_L and U_S
fixed). Against central differences of the full X2C energy through the program (`fd_check.py`, each displaced
geometry deriving its own decoupling), within 2.4e-5 Eh/bohr, the largest on a chlorine: the decoupling's own
response, which the frozen gradient leaves out.

| Centre | x | y | z | (Eh/bohr; frozen analytic, then full X2C central differences) |
|---|---|---|---|---|
| Zn1 | -0.0014206944 | 0.0003883853 | -0.0259042284 | |
| | -0.0014223360 | 0.0003873447 | -0.0259050171 | |
| Cl1 | 0.0002007534 | 0.0008132875 | -0.0128347709 | |
| | 0.0002025172 | 0.0008132656 | -0.0128105580 | |
| Cl2 | 0.0012199409 | -0.0012016728 | 0.0387389993 | |
| | 0.0012197870 | -0.0012002624 | 0.0387157479 | |

Exactly, with the decoupling held at every displaced geometry (the library's `set_picture_change_transforms`, the
reference geometry's transforms supplied before the integrals): the crate's tests, water in STO-3G with Gaussian nuclei,
RHF, UHF and RKS PBE, and RHF among two point charges inside and outside the transformation, within 1.4e-9 to 3.2e-9
Eh/bohr. The library's own (`tests/x2c_frozen_gradient.rs`): tr(D h_X2C) at a fixed density, point and Gaussian
nuclei, charges and a quadrupole in the transformation, within 3.7e-9.

## Geometry optimization

Both against PySCF 2.11's energy and analytic gradient minimized by scipy's BFGS from the same start, with the same
coordinates held, until the largest gradient element is below 1e-8 Eh/bohr (`pyscf_optimize_reference.py`; the basis
`tests/basis/cc-pVDZ`, Kohn-Sham on the grid of `tests/dft` with the weights' derivatives). Facett with the
convergence thresholds tightened (gradient 1e-6 Eh/bohr, step 1e-5 bohr, energy change 1e-10 Eh), the SCF to 1e-10,
the integral screening tightened; the gradient table is the optimization's own, the final geometry's.

| Case | Geometries | Energy (Eh): Facett | PySCF | Largest difference of a coordinate (bohr) |
|---|---|---|---|---|
| `optimize_water`: RHF, a free molecule (rigid motions projected out) | 6 | -76.0270535128 | -76.0270535128 | 2.4e-7 |
| `optimize_water_c2v`: RHF under C2v from a symmetric start (2 coordinates searched) | 7 | -76.0270535128 | -76.0270535128 | r(O-H) 1.78822138 bohr as PySCF's; 104.613061 against 104.613063 degrees |
| `optimize_embedded`: RKS PBE among three point charges, the oxygen and H1's z frozen | 65 (and 5 steps rejected) | -76.3552840496 | -76.3552840496 | 1.3e-7 |

The free molecule's minimum: r(O-H) 1.78822138 bohr, 104.613063 degrees (PySCF's, the same to the digits shown from
Facett's coordinates at the seventh geometry, which the energy-change criterion asked for); its largest gradient element
at the sixth, where the gradient margin ends it (the gradient 1/3 of its threshold, the step within its; the energy
change 2.0e-10 Eh against 1e-10), 6.4e-8 Eh/bohr. The embedded case swings the molecule
through a large reorientation in the charges' field (0.022 Eh below the start): the model Hessian has no curvature
there (the curvature floor, 0.005 Eh/bohr^2, is all it starts with), so BFGS learns it step by step in Cartesians;
scipy's BFGS took 83 iterations for the same path. Along a zero mode of the model the update is singular (s.H s
about 1e-17; kept as it is, a negative eigenvalue of -0.85 follows, every later update is skipped and 100 geometries
do not converge), so the Hessian is kept in the searched coordinates with its start's eigenvalues raised to the
floor. Point charges alone do not hold a molecule (no repulsion): with every atom moving, a hydrogen fell
toward the negative charge; and a free formaldehyde among the polarizable sites of `pe_formaldehyde` ran into a site
(a polarization catastrophe, -6.9e12 Eh): the cases keep atoms frozen, as an embedded cluster's environment does
through its AIMPs' repulsion.

Through the program besides (not job tests): `pe_formaldehyde` with its carbon and oxygen frozen, default thresholds,
8 geometries, the gradient stage after it 6.4e-6 Eh/bohr; the bent ZnCl2 of `x2c_zncl2` with X2C (the decoupling held
in each gradient), default thresholds, 6 geometries to a linear molecule (both Zn-Cl 3.9909 bohr), the gradient after
it 1.5e-6. Under MPI (`--features mpi`, direct ERIs): `optimize_water` on 2 and 3 ranks and `optimize_embedded` on 2
end at the same geometry and energy as one rank, to every digit printed, after as many geometries.

### Cu:MgO (a production case, through the program; not a job test)

CuO6^10- (Cu2+, UHF doublet, X2C, segmented X2C-SVPAll) in MgO: 1546 embedding AIMPs, 99458 point charges, 1544
polarizable sites, C1, every atom moving, default
thresholds: 5 geometries from the lattice positions, the final gradient 3e-7 Eh/bohr, -2111.9851053 Eh (3.5 mEh
below the start). The minimum is the d9 ion's tetragonal (Jahn-Teller) elongation: Cu-O 3.9653 bohr along x,
3.8888 in the plane (3.9628 at the start). The model Hessian took 840 of the AIMPs within reach.

One geometry on an Apple M2 (4 performance cores; a trend): about 75 s, the SCF 4 s from the start file and under
4 s from the previous geometry's orbitals and dipoles; the polarization's field integrals are kept between
inductions (evaluated again in every induction they took 51 of the SCF's 53 s). The rest is the environment's
one-electron work: the AIMPs' screened-Coulomb gradient about 40 s and integrals 12 s (exact, without distance
screening), the point charges' gradient 7 s and integrals 5 s; the two-electron gradient 7 s. Each geometry's
system frees its polarization before the next is built; otherwise the next one's ERIs fall to direct (38.8 against
14.4 s for four SCFs).

## Against finite differences

`fd_check.py` runs the comparison through the program for any job directory (its header says how).

`pe_formaldehyde`: RHF of formaldehyde/3-21G in the two waters' sites of `tests/response/pe_formaldehyde`
(charges, dipoles, quadrupoles, anisotropic polarizabilities, exclusion lists), through the program: the `gradient`
stage against central differences of the SCF energy (step 1e-4 bohr, the energy read at full precision from the
orbital file, each displaced geometry its own run). Within 6e-9 Eh/bohr, and likewise with the potential cut down
(one charge; charges; with dipoles; with quadrupoles; charges and polarizabilities):

| Centre | x | y | z | (Eh/bohr; analytic, then central differences) |
|---|---|---|---|---|
| C1 | 0.0006756794 | 0.0165087667 | -0.0003875925 | |
| | 0.0006756816 | 0.0165087697 | -0.0003875915 | |
| O1 | -0.0145865635 | -0.0146579124 | 0.0006594265 | |
| | -0.0145865614 | -0.0146579153 | 0.0006594277 | |
| H1 | 0.0106303504 | -0.0031008270 | 0.0004902764 | |
| | 0.0106303490 | -0.0031008251 | 0.0004902758 | |
| H2 | -0.0143219098 | -0.0045077026 | -0.0000353498 | |
| | -0.0143219098 | -0.0045077018 | -0.0000353491 | |

Kohn-Sham in the same sites, through the program (`fd_check.py` on copies of `pe_formaldehyde` with a `50,194`
grid): B3LYP within 3.7e-9 Eh/bohr; the cation, UKS CAM-B3LYP with the oxygen's x frozen, within 5.1e-9.

The system frees the external multipoles and the embedding AIMP operators once h1 is built, unless a stage
differentiates them: a job with a `gradient` stage keeps them (`JobNeeds::keep_environment`), and the stage refuses a
system without them.

The unit tests of `src/gradients` (`tests.rs`): distorted water in STO-3G, the analytic gradient against central
differences of the SCF energy (step 1e-4 bohr, SCF to 1e-11): RHF, UHF, among three charged isotropically polarizable
sites, among two point charges alone, beside MgO's SCEI Mg2+ and O2- embedding AIMPs, with a frozen centre and
component. All within 3e-9 Eh/bohr. Kohn-Sham on a `30,110` grid (the gradient is that of the energy on any grid):
RKS LDA, PBE, TPSS, B3LYP and CAM-B3LYP, UKS PBE, TPSS and CAM-B3LYP, RKS B3LYP among the polarizable sites with a
frozen centre and component; the RKS cases within 1.4e-9 to 1.9e-9 Eh/bohr. The exchange-correlation part alone
(`src/xc`, `nuclear_gradient.rs`): against central differences of E_xc at a fixed density matrix (F, H, H in cc-pVDZ,
restricted and unrestricted, LDA to meta-GGA) within 6e-10; without the weights' derivatives the same comparison is
off by 2e-2 to 0.6 Eh/bohr on that grid.
