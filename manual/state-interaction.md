# The state interaction and spin-orbit coupling

The state interaction (SI) computes matrix elements between CASSCF states, of one run or of several runs of any
spins, whose orbitals need not be the same (Malmqvist's method): the spin-free states' overlaps, Hamiltonian couplings
and transition moments, and with spin-orbit coupling the spin-orbit (SO) states and their properties.

## How it is run

- **Automatically:** a converged CASSCF of more than one root that no `si` stage takes is followed by its SI, with the
  default options.
- **In a job:** a stage `method = "si"` takes the states of the `casscf` stages since the previous `si`, then those
  of the files in `runs`. The spin-free energies are the CASSCF's, or with `energies = "caspt2"`, `"pc-nevpt2"` or
  `"sc-nevpt2"` those of a PT2 stage on every root of each run: after a single-state PT2 each state gets its own energy
  and the states are re-sorted by it; after a multistate one the run enters as its multistate states (the CASSCF states
  rotated by the effective Hamiltonian's eigenvectors) with their energies. Runs of one spin are coupled by
  `1/2 S_ij (E_i + E_j)`; the spin-orbit couplings and transition moments are those of the (rotated) CASSCF states.
  Mixing CASSCF and PT2 energies across runs is refused.
- **From files:** `runs` names `.casscf.h5` files (CASSCF energies) or the `.pt2.h5` files of PT2 stages; the SI may be
  a job's only stage, or `facett si --system <file> --runs a.pt2.h5,b.pt2.h5`. The system (the basis, X2C, spin-orbit
  integrals, embedding) must be the one the runs were made in; the basis is checked against each file.

```toml
[system]
system = "Ni_MgO.inp"
x2c = true
spin-orbit = "amfi"

[[stage]]
method = "casscf"        # the triplets
cas = [8, 5]
multiplicity = 3
roots = 10

[[stage]]
method = "casscf"        # the singlets, from the triplets' orbitals
cas = [8, 5]
multiplicity = 1
roots = 15

[[stage]]
method = "si"
```

The states of several runs must share their orbital spaces (the same inactive, active and secondary counts). Levels
are grouped by energy (`degeneracy`); the CI has no point-group symmetry, so a degenerate level's components are
separate roots. The options: [si](options/si.md). The SI writes `<name>.states.h5`, the input of an NTO stage
([response](response.md#natural-transition-orbitals)).

## Spin-orbit coupling

With `spin-orbit` (`amfi` or `one-electron`) and `x2c` ([system options](options/system.md)) the SI also forms
the SO Hamiltonian over the spin-free states and all their spin components, and prints the SO states, their spin-free
composition, the transition moments and oscillator strengths between them, and the g-tensor. The spin-orbit
integrals are the one-electron term through the spin-free X2C decoupling plus, with `amfi`, the atomic mean-field
two-electron term (AMFI). The fine structure of O, Br and I agrees with OpenMolcas's to 0.5 % (its AMFI uses
Douglas-Kroll kinematics, Facett's the X2C decoupling).

**The g-tensor** is of the lowest 2S+1 SO states, S the spin of the lowest spin-free state. Where that cuts a
degenerate SO level (an atom's J levels: O's 3P2 has five components, Br's and I's 2P3/2 four), the printed g values
are meaningless; the output gives the gap to the next SO state.

**PT2 energies and degenerate levels:** the PT2 energies of one CASSCF level's roots differ slightly
([PT2](pt2.md#what-to-know-about-the-methods)), and the SI takes them as they are: compare fine structure with this in
mind.

## With polarizable sites

The transition moments include the effective external field (the default, unless `no-eef`): the dipoles the sites induce
in a uniform external field, so a moment is the QM region's and the environment's. The CASSCF's environment gives each
state the induction energy of its own (or the averaged) density; the SI adds the environment's response to each
transition density, printed per level as *The environment's response to the transitions* (the first-order shift
`K` beside each excitation energy). Several runs of one spin must share their converged induced dipoles (one
environment); runs of different spins keep their own CASSCF's environment.
