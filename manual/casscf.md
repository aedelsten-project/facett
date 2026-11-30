# CASCI and CASSCF

```sh
facett casci  --system <file> --start <name>.scf.h5 [--cas n_el,n_orb] [--roots k] [options]
facett casscf --system <file> --start <name>.scf.h5 [--cas n_el,n_orb] [--roots k] [options]
```

The CASCI solves the configuration interaction of an active space in given orbitals; the CASSCF optimizes the
orbitals and the CI together, state-averaged over its roots. The CASSCF writes `<name>.casscf.h5` (a job's second
CASSCF `<name>.casscf.2.h5`): its orbitals and states, the start of a PT2 or a state interaction; the CASCI reports its
states and writes no file. In a job they take the previous stage's orbitals
unless `start` names a file; from the command line `--start` is required. Their options: [casci](options/casci.md),
[casscf](options/casscf.md) (every CASCI option is a CASSCF option too).

## The orbital spaces

Without `cas` the spaces are the orbital file's type indices (`MO_TYPEINDICES`: `I` inactive, `2` active, `S`
secondary, `D` deleted, in any order), so they can be chosen by editing the file, e.g. in Pegamoid. A restricted
file's orbitals are taken as they are, an unrestricted file's natural orbitals.

`cas = [n_el, n_orb]` (`--cas n_el,n_orb`) chooses the active orbitals by occupation, most occupied first, and
orbitals of equal occupation (canonical orbitals' 2 and 0) by energy, lowest first. A choice whose boundary falls
inside a set of orbitals degenerate in occupation and energy (the partners of a degenerate irrep, a pi pair) is
refused, naming the nearest active space that keeps the set whole: such a space breaks the symmetry, and the CASSCF
can end far above the right state. The output lists the active orbitals with occupation and energy, and the nearest
orbital left out on each side.

Natural orbitals rank the correlating orbitals by how much they correlate, not by chemical role: a triplet UHF's
natural orbitals of O2 put the pi pair's correlating orbitals above the 2p sigma*; MP2's put the sigma* first
([MP2](pt2.md#mp2)). Inspect the active orbitals the output lists before trusting a `cas` from natural orbitals.

## States

`roots` states of spin `multiplicity` (by default 1 or 2, by the active electron count), in the M_s sector `ms`,
expanded in configuration state functions (`ci-basis = "csf"`, the default) or determinants. A CASSCF of several roots
averages them with `weights` (equal by default). The CI is solved by Davidson's method; `ci-print = "iterations"`
shows its progress, and the `ci-*` options tune it.

**With a point group** (`--symmetry`, [system options](options/system.md)) the states are labelled by
irreps, and each degenerate level's roots are rotated onto pure, aligned components of its irrep
(the default, unless `no-pure-components`; levels of equal weight only, so the averaged density and the orbitals do not
change). The CI itself has no point-group symmetry: a degenerate level comes as separate roots, degenerate to the
CI's convergence.

## Convergence

The CASSCF converges when the largest orbital-gradient element is at most `max-orbital-gradient` (1e-5) and the
energy changes by at most `energy-change` (1e-9). Its CI is solved loosely in the first macro-iterations
(`ci-early = "loose"`) and to `ci-residual` before convergence.

## With polarizable sites

The induction operator of the states' density joins the one-electron Hamiltonian, self-consistent with it: the
CASCI in a loop of its own, the CASSCF in its macro-iterations (where the dipoles are solved to 0.01 times the largest
orbital-gradient element, converging only on a macro-iteration at 1e-8). Each is converged only once its AO density
changes by less than `polarization-density-change`. With several roots the sites respond to the state-averaged density
(`polarization = "sa"`), or each root has its own environment (`"ss"`; under a point group one per degenerate level),
the orbitals then optimized for the average.
