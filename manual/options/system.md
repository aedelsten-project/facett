<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# The system's options

The options every stage takes: the system file, the resources, the Hamiltonian, the embedding, the screening and the point group. On the command line `--key value`, a switch `--key` alone; in a job file's `[system]` `key = value`, a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `system` | text | required | The file of the centres and their basis sets or potentials: the QM atoms, ghost centres, embedding AIMPs (the manual's chapter on the system file). |
| `contraction` | text | general | How the basis sets' contractions are represented: `general`, `segmented`, or `primitive` (the decontracted basis). With `start-system`, the start file's basis is taken to be in the same representation. |
| `memory` | number | 2 | The memory budget per MPI rank, in GiB. |
| `integral-scratch` | integer | measured | The integral library's scratch per rank, in whole MiB, instead of the need measured from the basis at setup (at least 1). The need follows the basis's largest shells and the job's stages, not the molecule; below it a warning, and a computation that needs more stops. |
| `threads` | text | auto | The BLAS threads per rank in the large products: `auto` or a count. |
| `eri-storage` | text | auto | The two-electron integrals: `stored` keeps the dense n^4 tensor (two with a range-separated functional), `direct` recomputes them in every Fock build. `auto` is `direct` under MPI; otherwise `stored` while the tensors fit both what `memory` leaves after the integral library's scratch and 3 GiB (about 126 basis functions under the 2 GiB default; 119 range-separated), `direct` beyond. |
| `properties` | text | mulliken | The population analyses printed after an SCF and for each CASSCF state: `mulliken` (with Mayer bond orders), `loprop` (with local dipoles and second moments), `both`, or `none`. |
| `x2c` | switch | off | The spin-free exact two-component (X2C) one-electron Hamiltonian, formed in the decontracted basis and contracted back. Not with core AIMPs. Embedding AIMPs and external multipoles are added after the transformation, non-relativistically, unless `x2c-picture-change` says otherwise. |
| `x2c-picture-change` | text | none | With `x2c`: comma-separated potentials that also go into the X2C transformation, with their picture change: `multipoles` (the `multipoles` file's), `aimps` (the embedding AIMPs' Coulomb part; their exchange stays outside, non-relativistic). |
| `spin-orbit` | text | none | With `x2c`: the spin-orbit integrals. `amfi`: the one-electron term (the X2C picture change of the potentials' p x Vp) and the atomic mean-field two-electron term (each neutral atom's ground-state density, one-centre); `one-electron`: the one-electron term alone; `none`. The one-electron Hamiltonian stays spin-free; the state interaction uses them, spin-free stages ignore them. |
| `nucleus` | text | gaussian with x2c, else point | The nuclear charge distribution: `point` charges, or `gaussian` (Visscher-Dyall exponents). Changes the nuclear repulsion as well as the attraction. |
| `sap-fit` | text | grasp with x2c, else helfem | The atoms' fitted potentials of the `sap` start: from four-component (`grasp`) or nonrelativistic (`helfem`) atoms. Either works with either Hamiltonian; the potential is added after the X2C transformation, never picture-changed. |
| `multipoles` | text | none | An xfield file of external point charges and multipoles (any order) in the Hamiltonian. |
| `polarizable-sites` | text | none | An xfield file with polarizabilities: polarizable sites (may be the `multipoles` file). |
| `pe-potential` | text | none | A potential file of the polarizable-embedding library (as Dalton's `-pot` takes it): its multipoles and polarizabilities, as `multipoles` and `polarizable-sites` would read them. Not with either. |
| `damping` | text | none | `thole`: Thole damping of the dipole-dipole coupling between polarizable sites; `none`. |
| `recompute-static-field` | switch | off | Do not keep the static field at the polarizable sites in memory; recompute it in every Fock build. |
| `no-eef` | switch | off | With polarizable sites: leave out the effective external field (the sites' response to the external field) from the dipole operators of the response and the state interaction. |
| `schwarz-threshold` | text | 1e-9,1e-11 | The Schwarz thresholds of the integral-direct builds, `A,B`: an iterative stage starts at `A` and tightens in steps of 10 to `B`, at which it converges; the integral setup and the later stages use `B`. One value is both; `0` turns the screening off. No effect on stored integrals. In a job file also `[1e-9, 1e-11]`. |
| `overlap-threshold` | number | B / 100 (1e-13) | Primitive pairs whose overlap falls below it are dropped when the shell pairs are formed; `0` turns it off. |
| `symmetry` | text | c1 | The point group: `c1` (none), `auto` (the highest the centres have), or a group's name (the highest or one of its subgroups). The orbitals and states are labelled by irreps, the SCF's and CASSCF's solutions kept symmetric, a CASSCF level's roots rotated onto pure components, and `optimize` keeps the geometry's symmetry. A geometry outside the tolerance, or a group with complex characters, stops the run. `facett symmetry --system <file>` reports the group without computing anything. |
| `symmetry-axis` | text | none | The principal axis `x,y,z` of a named subgroup, to choose its orientation. |
| `symmetry-tolerance` | number | 1e-8 | How far a centre may be from its symmetric position (bohr). |
