# The system file and basis sets

The system file gives the centres and their basis sets, one `Basis set ... End of Basis` block per basis set:

```
Basis set
    O.ANO-RCC...3s2p1d
    O1   0.000000   0.000000   0.117300  Angstrom
End of Basis
Basis set
    H.ANO-RCC...2s1p
    H1   0.000000   0.757200  -0.469200  Angstrom
    H2   0.000000  -0.757200  -0.469200  Angstrom
End of Basis
```

- The first line of a block names the element and the basis-set entry, in the Molcas basis-library convention:
  `<element>.<library file>.<author>.<primitives>.<contraction>`, with the fields that do not matter left empty
  (`O.ANO-RCC...3s2p1d`: ANO-RCC contracted to 3s2p1d). The library's shorthands are accepted too (`O.ANO-RCC-VDZP`).
- Each further line is a centre: `<label> <x> <y> <z>`, in bohr unless the line ends in `Angstrom` (or `Bohr`). The
  label names the centre in the output and the orbital files; it need not be the element's symbol.
- Blocks may be repeated for one element, with different basis sets or options.

## Basis sets

Basis sets are read in the **Molcas basis-library format**. Take them from the Basis Set Exchange
(basissetexchange.org) in that format, so that a calculation can be reproduced from its input and its basis files. A
library file is looked for in the working directory (the directory the run starts in, not the system file's), then
in the directories of `AEDELSTEN_BASIS_LIBRARY` (separated as in `PATH`). The integral library carries a few basis
files of its own, for its tests and for internal uses (the reference orbitals of the model-Fockian start and of the
spin-orbit mean field); do not rely on them for a calculation's basis.

**Generally contracted sets run generally contracted.** ANO sets (ANO-RCC and the like) are generally contracted: each
contracted function is a combination of all the shell's primitives. That is how they are meant to be used and how
Facett runs them by default (`--contraction general`). Run segmented sets (the Karlsruhe def2 and x2c sets) with
`--contraction segmented`; `primitive` decontracts any set entirely. A generally contracted set run segmented
repeats its primitives once per contracted function: correct, but far slower.

## Options of a block

Lines right after the basis-set line, before the centres, change the block:

| Option | Effect |
|---|---|
| `GHOST` (or `PSEUDOCHARGE`) | The centres carry the basis functions but no nucleus. |
| `CHARGE <q>` | The centres' nuclear charge is `q` instead of the element's (`CHARGE 0` is a ghost). |
| `CARTESIAN <l>` / `SPHERICAL <l>` | The shells of angular momentum `l` (or `all`) are Cartesian, or spherical (the default). |
| `ORTHOGONALITY` | For an embedding AIMP: orthogonality functions on its centres (below). |

## AIMPs

An ab initio model potential (AIMP) entry is a block like a basis set's, read from an AIMP library file.

- **A core AIMP** replaces an atom's core electrons: its entry has the valence basis functions and the model
  potential of the core, and its centre is a real centre of the QM region.
- **An embedding AIMP** represents an ion of the environment (a cluster's surrounding lattice): its entry has no basis
  functions, only the ion's Coulomb potential and the projection operator of its electrons, and its centres are
  outside the QM region. Embedding AIMP blocks come after every block of real atoms.
- **`ORTHOGONALITY`** in an embedding AIMP block adds orthogonality functions on its centres: per projection shell,
  the projected orbital of the smallest projection constant, as basis functions of an orthogonality ghost (no nucleus,
  no gradient). They let the QM orbitals stay orthogonal to the ion's. An AIMP entry that carries basis functions of
  its own (orthogonality functions written into the library entry) is refused: use the entry without functions (its
  label `0s.0s`) with `ORTHOGONALITY`.

The AIMPs of an embedding can be made with Facett itself ([the AIMP optimization](embedding.md#aimp-optimization-scei)).
