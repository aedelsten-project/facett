# CASPT2, NEVPT2 and MP2

## CASPT2 and NEVPT2

```sh
facett caspt2 --system <file> --from <name>.casscf.h5 [options]
facett nevpt2 --system <file> --from <name>.casscf.h5 [options]
```

Second-order perturbation theory on the states of a CASSCF: CASPT2 (with the IPEA and imaginary level shifts) and
NEVPT2 (both the partially and the strongly contracted variant, PC and SC, in one run). In a job they take the
previous CASSCF's states; separately, `from` names its file. `roots` chooses the roots treated (all by default).
`multistate = "ms"` adds the multistate treatment over the roots treated: MS-CASPT2, and QD-PC- and QD-SC-NEVPT2.
`ipea` and `imaginary-shift` take a list of values, and every combination is run. The stage writes `<name>.pt2.h5`
(the reference and the PT2 energies, the start of a state interaction) and, with `natural-orbitals`, the
natural orbitals of the averaged second-order density in `<name>.caspt2.nat.h5` (or `.nevpt2.nat.h5`). The options:
[caspt2](options/caspt2.md) (a `nevpt2` stage takes the same).

**The energy:** E2 is the variational (Hylleraas) value, as OpenMolcas's "E2 (Variational)"; with an imaginary shift
the output also gives the shifted equation's E2 and the shift's correction.

**Frozen and deleted orbitals:** `frozen` leaves the lowest occupied orbitals uncorrelated (a number), or the atomic
cores found by overlap (`atomic`, with `core` per element), beyond the orbital file's `F`; `deleted` and
`deleted-above` leave out the highest secondary orbitals, beyond the file's `D`.

**Roots in parallel or in turn (`root-groups`).** By default every rank works on each root in turn, so each root gets
all the parallelism. `root-groups = n` splits the ranks into n groups of equal size, `"nodes"` gives a group per node;
each group treats every n-th root on its own ranks. A group is part of one node or whole nodes. The half-transformed
integrals are held once per node and group, so on one node n groups hold n copies and share the node's memory
bandwidth: measure the gain there. Across nodes, a group per node also saves memory. The memory plan is per rank of a
group.

### What to know about the methods

- **State-averaged references: one coupling differs from OpenMolcas.** After an SA-CASSCF, each state's own Fock
  matrix has inactive-secondary elements, which couple the cases A and E, C and G, D and H in H0. OpenMolcas's A-E
  coupling is a factor sqrt(2) larger than the Fock matrix element; Facett's is the matrix element (checked against a
  brute-force reference; OpenMolcas is reproduced to 1e-9 Eh when Facett's is scaled by sqrt(2)). In SA-2 N2/cc-pVDZ
  this is 6e-7 Eh in E2. Single-state references are not affected.
- **The IPEA shift depends on how degenerate orbitals are oriented.** It is added to the diagonal of each case's H0
  in its basis, so it is not invariant under rotations among degenerate pseudocanonical active orbitals, which the
  method leaves free: in N2/cc-pVDZ (IPEA 0.25) up to 2.5e-5 Eh (0.7 meV). Without IPEA nothing depends on the
  orientation.
- **SC-NEVPT2 depends on how degenerate secondary orbitals are oriented** (PC-NEVPT2 does not): about 2e-6 Eh in
  N2/cc-pVDZ. The SC energy reported is contracted per case; the original form, with the singlet and triplet
  couplings of a pair together, is printed beside it.
- **The components of a degenerate level split.** A CASSCF level of a symmetric molecule comes as separate roots, each
  an arbitrary mixture of the level's components, and each root's H0 is built from its own density, which has less
  than the molecule's symmetry: the SS energies of one level's roots differ, and the MS/QD effective Hamiltonian
  couples levels symmetry would keep apart (in Ni:MgO, CAS(8,5), QD-SC-NEVPT2 splits the T levels by about 0.35 mEh;
  the level averages agree to a few meV). That is the size of spin-orbit splittings: compare fine structure from a
  PT2-based state interaction with this in mind, and prefer level averages. With a point group the CASSCF's roots
  are pure components; where an operation maps them onto each other the level stays degenerate. Where none does (E
  levels in D3h, Oh), `symmetrize` projects each root's Fock operator onto the totally symmetric part, giving
  every component one H0: H3+'s E' pair then has one energy and no coupling to the A1' state. This changes the method
  for a degenerate level (the level's H0 instead of each root's own), so it is off by default; for a non-degenerate
  state the two agree.

## MP2

```sh
facett mp2 --system <file> --from <name>.scf.h5 [options]
```

MP2 on an SCF's canonical orbitals: RMP2 after a restricted SCF, UMP2 after an unrestricted one (on its alpha and beta
orbitals). In a job after an `scf` stage, or on its own from its file. It refuses orbitals with an active space or
singly occupied orbitals in a restricted set (run CASPT2 or NEVPT2 on those), and non-canonical sets. The options:
[mp2](options/mp2.md).

- **The natural orbitals** are written to `<name>.mp2.h5` (UMP2: those of the total density, and each spin's as the
  alpha and beta sets) and are the next stage's orbitals: an SCF, an MP2 and a CASSCF in one job start the CASSCF from
  them. Their type indices are aufbau, not chosen by occupation: choose the active space (`cas`, or by editing the type
  indices). The output lists the natural orbitals furthest from 2 or 0.
- **The density is the unrelaxed one:** 2 (1 per spin for UMP2) on frozen orbitals, the occupied and secondary blocks
  from the amplitudes, no block between them.
- **No IPEA shift:** it moves only active orbitals, of which a closed-shell reference has none. The imaginary shift is
  offered for small gaps; E2 is then the Hylleraas value at the shifted amplitudes, printed with the shifted equation's
  E2 and the correction, and is no longer MP2's energy.

## With polarizable sites

MP2 after a polarizable SCF, and CASPT2 and NEVPT2 after a polarizable CASSCF, keep the reference's converged induced
dipoles fixed: their potential joins the one-electron Hamiltonian, and the correlation treatment is that Hamiltonian's.
In a job the reference's dipoles are carried; from a file they are solved for again from its density.
