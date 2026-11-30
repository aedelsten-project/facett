# Embedding

A QM region can be embedded in fixed point multipoles (`multipoles`), in polarizable sites (`polarizable-sites`), and in
ab initio model potentials of the ions around it (AIMPs, in the system file: [the system file](system-file.md#aimps)).
They combine freely.

## Point multipoles (`multipoles`)

`--multipoles <file>` (`multipoles` under `[system]`) reads an xfield file: a header line with the number of sites and
optionally the unit (`Angstrom` or `Bohr`), the highest multipole order and whether polarizabilities follow, then one
line per site with its position and moments. Their electrostatic operator joins the one-electron Hamiltonian, their
interaction with the nuclei the energy. The electrons' interaction with quadrupoles and higher moments is contact-free
(only the traceless part of each order's moments), the polarizable-embedding convention.

## Polarizable sites (`polarizable-sites`)

`--polarizable-sites <file>` adds polarizable sites, read from an xfield file with polarizabilities; it may be the same
file as `multipoles` (each takes the columns it needs, and a site that carries nothing for a list, all-zero moments or
zero polarizability, is dropped from it). Every Fock build then also computes the field at the sites (the static field
of the nuclei, AIMPs and multipoles, plus the electrons'), solves for the induced dipoles (from the previous build's,
Jacobi and DIIS) and adds the induction operator to the Fock matrix and the induction energy to the total. Fragment
numbers in the leading columns keep a molecule's own multipoles out of the field at its own sites (fragment 0: none).
`--damping thole` damps the coupling between the sites.

The SCF ([SCF](scf.md#polarizable-sites)), the CASCI and CASSCF ([CASSCF](casscf.md#with-polarizable-sites)), the
response and the state interaction take the sites; MP2, CASPT2 and NEVPT2 keep the reference's dipoles fixed. Against
Dalton's polarizable embedding: its `pehf_1pa` test (acrolein in two polarizable waters: octupoles, anisotropic
polarizabilities), -188.317391916 Eh, to 2e-8 Eh; its polarizable CASSCF(4,4) of formaldehyde in two waters' sites to
4e-8 Eh.

**The sites' field integrals: what fits is kept, the rest evaluated.** Each rank keeps the field integrals of its
first sites (`3 n (n + 1) / 2` values a site, n the basis functions) in memory, as far as 90 % of what the memory
budget leaves once the system is built; the rest are evaluated in every induction, twice a Fock build, shared out over
all the ranks. Kept integrals are about five times cheaper to use. The memory plan's *Field integrals* line gives the
counts, and the `--memory` that would keep them all; with any evaluated, a warning repeats it. Nothing goes to disk.
A PT2 or MP2 stage that no stage needing the polarization follows frees them once it has its Hamiltonian.

## Potential files (`pe-potential`)

`--pe-potential <file>` reads a potential file of the polarizable-embedding library, as Dalton's `-pot` takes it:
`@COORDINATES` (`AA` angstrom, `AU` bohr), `@MULTIPOLES` (any order), `@POLARIZABILITIES` (dipole-dipole, `ORDER 1 1`,
anisotropic) and `EXCLISTS`. It is converted to an xfield file in the temporary directory, which then serves as
`multipoles` if the file has multipoles and as `polarizable-sites` if it has polarizabilities. The exclusion lists
become fragments, so they must split the sites into groups whose members exclude exactly each other (one molecule's
sites, the usual case); other lists are refused, as are polarizabilities of other orders. Not with `multipoles` or
`polarizable-sites`.

## AIMP optimization (SCEI)

A job of its own makes the embedding AIMPs of a crystal's ions self-consistently (the self-consistent embedded ions):
one `[[stage]]` with `method = "scei"` and `geod = "<Geod's .toml>"`, and one `[[site]]` per Wyckoff site (`site`,
`charge`, `basis`; optional `aimp-charge`, `multiplicity`, `start`, `fixed`). It starts from the cluster inputs of
Geod's AIMP optimization as they are; every AIMP site of those inputs needs a `[[site]]`. The options:
[scei](options/scei.md) (with every SCF key, for the ions' SCFs) and [its sites](options/scei-site.md).

- **A cycle** is one SCF of every ion being optimized, each in the previous cycle's AIMPs, converged on the ions'
  spherically averaged densities (the energies are printed as a heuristic). `density-mixing` (0.7) damps the
  alternation between cations and anions; `max-cycles` (40) counts all phases.
- **The ions** run uncontracted; their basis should hold only the l of occupied shells (other l cost every SCF and
  never enter the AIMP; Facett warns). A site starts from a library AIMP of any element (`start`), or from its
  element's ANO-RCC orbitals and orbital energies.
- **The result** is written to the library file Geod's labels name (`EMB-AIMP` by default), in the working directory,
  under Geod's labels, so Geod's production inputs find it. Other entries in that file are kept.
- **The AIMP's terms:** the projection constants of a partly filled shell are -2 times its electrons' mean orbital
  energy (weighted by the shell's occupied fraction); a shell whose electrons are not bound (mean orbital energy at or
  above zero) is an error, since its projector would attract. The screened Coulomb terms are a well-tempered series
  (`series-terms`, 25) while an ion's density moves, then free exponents reduced to as few terms as keep `fit-rmsd`.
  The electrons outside an ion's whole shells (its non-spherical part in its site) are reported per site; a spherical
  AIMP drops them.
- **Polarizabilities:** with `polarization-basis` per site, after convergence each ion's static polarizability in the
  final embedding is computed (in that basis, contracted as `polarization-contraction` says) and written to
  `<name>.polarizabilities.toml` for Geod. Where Geod wrote an ion's polarizable sites from such a file, they are its
  polarizable embedding in every cycle. `target-polarizabilities = "<file>"` fits a projector scale per site so that
  the sites' polarizabilities match the targets (a file in the stage's own output format; the targets must divide the
  polarizability between ions as LoProp does and include the same environment as the fit); `no-fit-projector-scale =
  true` keeps a site's scale. One way to make targets: a cluster around the AIMPs, through a response stage with
  `loprop-polarizabilities` ([response](response.md#loprop-polarizabilities)).
- **Parallel:** `ion-groups = g` computes ions side by side in g groups of ranks; the working directory must be shared
  by all ranks, the temporary directory may be node-local.
