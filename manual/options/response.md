<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `response`

Linear response of an SCF or a CASSCF: excitation energies, polarizabilities. In a job file's stage, `key = value`; a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `roots` | integer | 5 | the lowest excitations wanted (0 for none) |
| `frequencies` | text | none | Eh, comma-separated: the dipole polarizability at each |
| `residual` | number | 1e-5; after a CASSCF at least 10 x its largest orbital-gradient element | the residual norm below which a root or a polarizability is converged |
| `max-iterations` | integer | 100 | subspace iterations at most |
| `subspace` | integer | 8 per root or frequency component, at least 30 | vectors per basis of the subspace before it collapses |
| `degeneracy` | number | 1e-5 | roots within this energy (Eh) of a level's lowest are one level |
| `loprop-polarizabilities` | switch | off | the static polarizability divided between the atoms by LoProp (needs frequency 0) |
| `charge-flow-radii` | text | bragg-slater | the radii of LoProp's charge-flow weights: bragg-slater or shannon (needs shannon-ions) |
| `charge-flow-exponent` | number | 7.1421297 | the exponent of LoProp's charge-flow weights |
| `shannon-ions` | text | none | per element its ion for Shannon's radii: 'Mg 2 6, O -2 6' (symbol, charge, coordination, high\|low where both) |
