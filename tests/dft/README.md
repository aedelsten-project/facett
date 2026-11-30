# DFT against PySCF

Kohn-Sham in cc-pVDZ (spherical) against PySCF 2.11's `dft.RKS` and `dft.UKS` with the same libxc functionals and the
same grid: the default, Treutler-Ahlrichs M4 radial times Lebedev-Laikov with the sizes by the element's row (H-He 50 x
302, Li-Ne 75 x 302, Na-Ar 80 x 434, K-Kr 90 x 434, Rb-Xe 95 x 434, Cs-Rn 100 x 434: PySCF's `level = 3`), unpruned,
Becke's partition with the size adjustment from the Bragg radii, no point dropped for its density. `pyscf_reference.py`
prints PySCF's side, reading each case's geometry from its input and the basis from the Molcas-format `cc-pVDZ` file in
its directory (the file Facett reads; PySCF's own copy gives the same energies to all printed digits for ZnCl2). The
basis file is `tests/basis/cc-pVDZ`: copy it into each run directory, then `facett job job.toml`.

The jobs tighten the integral screening (`schwarz-threshold = 1e-14`, `overlap-threshold = 1e-16`): at the defaults
(1e-9 and 1e-10) Facett's energies are above PySCF's by 4e-10 to 5e-10 for water and NH2 and 4e-8 for ZnCl2, the same
in Hartree-Fock (ZnCl2 RHF -2696.9792406952 against -2696.9792407355; equal to all digits with the tight screening).

| Case | Facett | PySCF |
|---|---|---|
| `water` (RKS, C2v) LDA (`LDA_X,LDA_C_PW`) | -75.8518722614 | -75.8518722614 |
| `water` PBE | -76.3334445386 | -76.3334445386 |
| `water` TPSS | -76.4231220741 | -76.4231220741 |
| `water` B3LYP (`HYB_GGA_XC_B3LYP`) | -76.4203703569 | -76.4203703569 |
| `water` PBEsol (`GGA_X_PBE_SOL,GGA_C_PBE_SOL`) | -76.0740003716 | -76.0740003716 |
| `water` PBE0 (`HYB_GGA_XC_PBEH`) | -76.3388346358 | -76.3388346358 |
| `water` HSE06 (`HYB_GGA_XC_HSE06`) | -76.3452002005 | -76.3452002005 |
| `water` r2SCAN (`MGGA_X_R2SCAN,MGGA_C_R2SCAN`) | -76.3813674153 | -76.3813674153 |
| `water` r2SCAN0 (`HYB_MGGA_XC_R2SCAN0`) | -76.3722279383 | -76.3722279383 |
| `nh2` (UKS doublet, 2B1, C2v) LDA | -55.3849351940 | -55.3849351940 |
| `nh2` PBE | -55.8015722639 | -55.8015722639 |
| `nh2` TPSS | -55.8840111349 | -55.8840111349 |
| `nh2` B3LYP | -55.8771568581 | -55.8771568581 |
| `zncl2` (RKS, linear, D2h) PBE | -2699.3100054507 | -2699.3100054507 |
| `zncl2` TPSS | -2700.0060002993 | -2700.0060002993 |

Facett converged to 1e-10 in the DIIS error, PySCF to 1e-12 in the energy. Facett runs with the point group, PySCF in
C1 (52856 points for water and NH2, 108504 for ZnCl2).

The grid (IntegratorXX's quadratures with this program's partition) gives the same energies to all printed digits as
an earlier implementation of the same grid; the unit tests compare the grid's integrals with recorded
values of that grid to 1e-12. The grid in blocks with the AOs screened per block (a bound on value and
gradient below 1e-12) gives the same energies to all printed digits again. These runs keep the AO values; evaluating
them on every build instead is bit-identical (the unit test `kept_and_evaluated_ao_values_agree`). On 1, 2 and 4 ranks
the energies of `water` and `nh2` are the same to all printed digits.

**The grid's own error** (at the default integral screening), against a `150,974` grid (`grid = "150,974"`), in uEh;
the default by row against 75,302 for every element:

| Case | by row | 75,302 |
|---|---|---|
| `water` LDA / PBE / TPSS / B3LYP | -0.37 / -0.37 / -0.58 / -0.38 | -0.37 / -0.38 / -0.59 / -0.38 |
| `nh2` LDA / PBE / TPSS / B3LYP | -0.20 / -0.27 / -0.46 / -0.31 | -0.20 / -0.27 / -0.46 / -0.31 |

The `150,974` energies: water -75.8518718876, -76.3334441654, -76.4231214974, -76.4203699727; NH2 -55.3849349925,
-55.8015719937, -55.8840106737, -55.8771565433. For the first two rows the by-row grid is 75,302 on the heavy atom and
50,302 on hydrogen: the same error with 22% fewer points.

ZnCl2 (Zn 90,434 and Cl 80,434 by row), against `250,1202` (-2699.3100032685 and -2700.0059898695), in uEh:

| Grid | PBE | TPSS |
|---|---|---|
| by row | -2.18 | -10.43 |
| 75,302 | -10.33 | 0.45 |
| 90,302 | -9.70 | 2.60 |
| 75,434 | -2.37 | -14.41 |
| 90,434 | -2.12 | -10.35 |
| 105,434 | -1.72 | -10.78 |
| 100,590 | -1.03 | 1.31 |
| 120,590 | -0.76 | 1.42 |
| 150,590 | -0.75 | 1.50 |
| 150,974 | 0.85 | -0.27 |

PBE's error is the angular grid's and falls with it (302, 434, 590: about 10, 2, 1 uEh). TPSS's is too, but not
monotonically: 434 points are 10 to 14 uEh off at any radial size, 302 and 590 about 1 to 3, so 75,302's small TPSS
error is a cancellation, not convergence. Treutler-Ahlrichs pruning (`pruning = true`; on the 75,302 grid,
12450 points per atom instead of 22650) costs ten to twenty times the grid error of the unpruned grid; the default is
unpruned.

**SCAN and the presets' grid error** (at the default integral screening, `max-orbital-gradient = 2e-9`): each built-in
name at the default grid against `grid = "250,1202"`, in uEh (default minus fine):

| | PBE | SCAN (`mgga_x_scan,mgga_c_scan`) | r2SCAN | r2SCAN0 | HSE06 |
|---|---|---|---|---|---|
| `water` | -0.4 | +831.1 | +2.2 | +1.7 | +1.0 |
| `zncl2` | -2.2 | +11338.4 | -36.2 | -15.2 | +22.6 |

SCAN's known sensitivity to the grid: 11 mEh for ZnCl2 at the default grid, so it is not a built-in name (PySCF on the
same grid gives the same energy, so the error is the grid's, not the implementation's: water SCAN -76.3897007085 in
both). r2SCAN, its regularized form, is within tens of uEh, more than PBE but about TPSS's.

