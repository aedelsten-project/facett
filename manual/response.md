# Linear response and natural transition orbitals

## Linear response

A job's stage `method = "response"` computes excitation energies and dipole polarizabilities of the job's last
reference: TDHF/RPA or TDDFT after an `scf` stage, the multiconfigurational RPA after a single-state `casscf` stage. No
Tamm-Dancoff approximation is offered. Restricted references give singlet excitations only, unrestricted ones
spin-conserving excitations (no spin flip). The options: [response](options/response.md); `roots` excitations,
`frequencies` (Eh) for polarizabilities.

- **TDDFT** takes the SCF's functional and grid: the adiabatic kernel from libxc's second derivatives (LDA, GGA,
  meta-GGA; a functional that needs the Laplacian, or whose second derivatives libxc lacks, is refused) and the exact
  exchange of hybrids and range-separated hybrids.
- **What it prints:** each excitation energy in Eh and eV, its oscillator strength (length form), the transition
  moment `<0|-r|n>` about the origin (its sign is the excited state's arbitrary phase), and the leading `i -> a` with
  its weight `X+ X-` (= Z^2 - Y^2; unrestricted: per spin); after a CASSCF, each root's share of orbital and
  configuration parameters instead. The static or dynamic polarizability tensor in atomic units. Orbitals are numbered
  from 1 in the SCF's canonical order. The results are written to `<name>.states.h5`.
- **SCF convergence:** the response's results are first order in the orbitals' error (the SCF energy is second order).
  At the default `max-orbital-gradient` (2e-6) excitation energies are within about 1e-7 Eh and polarizabilities 1e-6
  relative of a tightly converged SCF's; comparisons with other programs want 2e-8. The stage warns when its SCF was
  converged more loosely than the default.
- **A failed start:** "E+ ... has a Ritz value" means the reference is not a minimum (run the SCF with `--stability`;
  a CASSCF that is a saddle point is refused this way); "E-" means it is unstable toward complex orbitals.
- **With polarizable sites:** the induced dipoles respond to each transition density, as in the energy's second
  derivative; the transition moments include the effective external field (unless `no-eef`). The response of a CASSCF
  reference is not offered with polarizable sites.
- **Basis data:** comparisons with other programs need the same basis to the last digit: the STO-3G of PySCF and of
  Facett differ by 2.4e-8 Eh in water's SCF, and its excitation energies by as much.

### LoProp polarizabilities

`loprop-polarizabilities` (after an SCF, with `frequencies` holding 0) divides the static polarizability
between the atoms by LoProp (L. Gagliardi, R. Lindh, G. Karlström, J. Chem. Phys. 121, 4494 (2004)), from the
response's first-order densities: per atom its isotropic, local and charge-flow parts, and their sum against the
molecule's. The charge flows between atom pairs are weighted by the atoms' radii: `charge-flow-radii = "bragg-slater"`
(the default, LoProp as published) or `"shannon"` (ionic radii, with `shannon-ions = "Mg 2 6, O -2 6"`: per element
its charge, coordination and, where the table has both, `high` or `low` spin; for ions, not covalent units).
Only the division depends on them; the sum is the molecule's. It needs generally contracted ANO-type bases (LoProp
takes each atom's first contracted functions of each l as its occupied ones). With polarizable sites it divides the
QM density's own response.

## Natural transition orbitals

A job's stage `method = "nto"` gives the natural transition orbitals of the transitions in a states file (a state
interaction's or a response's, the job's last by default): per final level its hole and particle orbitals with
their weights, and starting orbitals for a CASSCF of the excited states, whose active space holds the holes and
particles up to a cumulative weight (`active-weight`). It writes `<name>.nto.h5`. The options: [nto](options/nto.md).
