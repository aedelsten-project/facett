# SCF

The SCF stage (the default stage; `method = "scf"` in a job) solves restricted or unrestricted Hartree-Fock and
Kohn-Sham with its own solver: EDIIS/ADIIS far from convergence, DIIS near it, optimal damping, and quasi-Newton
steps on the orbital rotations once the density is close. On the command line its options are `--key value` (a switch
`--key` alone), in a job's `scf` stage `key = value`.

## Options

[scf](options/scf.md), and the system's options: [system](options/system.md).

## Functionals

Without `--xc` the SCF is Hartree-Fock. Otherwise the functional is one of:

- **A built-in name:** `lda`; the GGAs `pbe` and `pbesol`; the meta-GGAs `tpss` and `r2scan`; the hybrids `b3lyp`,
  `pbe0` (25 % exact exchange), `r2scan0` (25 %) and `hse06` (25 % short-range exact exchange, screened at omega =
  0.11 bohr^-1). The original SCAN is not a built-in name: at the default grid its energy is off by about 1 mEh for
  water and 11 mEh for ZnCl2 (r2SCAN, its regularized form, by 2 and 36 uEh). It remains reachable as
  `mgga_x_scan,mgga_c_scan` with a larger grid.
- **A comma-separated list of libxc functional names or ids,** e.g. `gga_x_pbe,gga_c_pbe` or `101,130` (both `pbe`).
  Any libxc functional works, except one that needs the Laplacian of the density or is Yukawa-screened rather than
  erf-screened: both are refused with an error.
- **A range-separated hybrid,** the same way, e.g. `hyb_gga_xc_cam_b3lyp` (or `433`). The long- and short-range
  integrals are computed at the functional's own omega.

A component can set one of libxc's named external parameters after a `:`, several separated by `;`:

```sh
facett --system h2.inp --xc "hyb_gga_xc_cam_b3lyp:_omega=0.4"
facett --system h2.inp --xc "433:_omega=0.4;_alpha=0.7"
```

An unknown parameter name is refused, with the functional's valid names, before any integral is computed.

## The grid

Every atom (ghost atoms too) carries Treutler-Ahlrichs radial shells (M4, scaled by the element's xi; 1 beyond Kr),
each a Lebedev-Laikov angular grid; Becke's partition with the Bragg-radius adjustment joins the atoms' grids. By
default the sizes go by the element's row: H-He 50 x 302, Li-Ne 75 x 302, Na-Ar 80 x 434, K-Kr 90 x 434, Rb-Xe 95 x
434, Cs-Rn 100 x 434, beyond 105 x 434. `--grid 99,590` sets one size for every element (the angular sizes: 6, 14,
26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350, 434, 590, 770, 974, 1202, ..., 5810). `--pruning` gives
the inner third of the shells 26 points and the next sixth 50. Against finer grids the defaults are within 0.6 uEh
for water and NH2, within 2 uEh for ZnCl2 with PBE and 10 uEh with TPSS.

## Convergence

The SCF stops when the largest element of the orbital gradient is at most `max-orbital-gradient`, or after
`max-fock-builds` builds. The gradient is twice the error `F D S - S D F` in the orthonormal basis, the same measure
as the CASSCF's: its largest element, not an RMS over all elements, which a large system dilutes (the largest element
is 6-9 times the RMS for water, 30-40 times for a 342-function benzene trimer). The estimated energy still to gain is
held to half the threshold, in Eh. The default 2e-6 is enough for properties and gradients of ordinary references
(about 1e-7 Eh in excitation energies); comparisons with other programs want 2e-8.

**The numerical floor.** The solver accepts a step that lowers the energy, or that lowers the error while the energy
rises by no more than its rounding noise. An energy has a finite resolution (about 1.4e-14 Eh at 75 Eh, coarser for
larger energies), and a gradient `g` corresponds to an energy error of about `g^2`, so no gradient below
`sqrt(2 x resolution)` can be resolved (about 2e-7 at 75 Eh, several 1e-6 near 1000 Eh). A stall is therefore accepted
as converged when the energy has not moved beyond about two ulp for 5 iterations and the error is below that floor;
the output says so ("treating the SCF as converged") with the error reached. A stall with a large error still ends as
"SCF did not converge". Heavy and embedded systems, whose energies are large, reach this at a correspondingly looser
threshold.

**Saddle points.** A symmetric start can converge to a saddle point (Cr2's restricted and unrestricted solutions):
use `--stability`, or a multiconfigurational method, which is what such cases need.

## Stability

With `--stability` the converged SCF is checked to be a minimum: the lowest curvature of the energy along rotations
of the orbitals (within restricted or within unrestricted orbitals), by Davidson's method, each step one Fock build of
slightly rotated orbitals (typically 3-6). At a saddle point the SCF continues from the orbitals rotated along the
downhill direction and is checked again, three times at most. A curvature too close to zero to decide (a linear
molecule, an atom breaking its symmetry) ends undecided after 20 builds, with a warning. Without a point group only.

## Screening

`--schwarz-threshold A,B` (default `1e-9,1e-11`) gives two thresholds for the integral-direct builds: an iterative
stage (the SCF, a CASSCF) starts at `A` and tightens in steps of 10 to `B`, at which it converges; the integral setup
and the later stages use `B`. One value is both, with no steps; `B` above `A` stops the run. The overlap threshold
defaults to a hundredth of `B`.

A stage moves to a tighter level once its convergence measure no longer resolves the current one. When the measure
first falls below 100 times its threshold, the stage probes: it builds the same density (or orbitals and CI) once more
at `B`, and the difference is the screening's error in the measure at the current level. From then on it steps at a
measured multiple of the level, to the loosest level that still resolves the measure, and straight to `B` once the
measure is below its threshold. The output says `Schwarz screening probed at 1e-9: ...` and
`Schwarz screening from 1e-9 to 1e-11` at each step; energies are compared within one level only.

The Schwarz threshold drops the shell pairs whose bound is below it and skips the quartets whose product of bounds
is; the overlap threshold drops primitive pairs whose overlap factor `max|c_a c_b| exp(-ab/(a+b) |A-B|^2)` is below it,
for every integral alike (one-electron, X2C's, two-electron), so the matrices stay consistent with one another. A
dropped pair changes every integral by at most a constant times that factor, which decays as the square of the
distance in the exponent; diffuse primitives make the constant large, so keep the default margin below the Schwarz
threshold. Moments about a distant origin carry powers of the distance: check a property against an unscreened run as
well as the energy.

**Near-linear dependence.** An error in the overlap or the one-electron matrix is amplified by the orthonormalizer, by
up to the inverse square root of the overlap's smallest eigenvalue. For a nearly singular overlap (embedded clusters
with diffuse functions), tighten the screening: `--schwarz-threshold 1e-9,1e-12` (the overlap threshold follows).

## Polarizable sites

With polarizable sites (`polarizable-sites`, [embedding](embedding.md)) every Fock build solves for the induced dipoles.
They are solved only as far as the density is converged: in each build to 0.01 times the best entry's largest error,
between 1e-8 and 1e-3, and a build solved looser than 1e-8 counts as inexact, so the SCF converges only on builds at
1e-8. The table's *dipoles (to)* column gives each build's solver iterations and the threshold reached. The final energy
is that of the 1e-8 solve: the loose builds cost no accuracy, only fewer iterations. The induction energy is the
functional the dipoles minimise, second order in their error, so the solver's tolerance leaves no noise the SCF can see.
