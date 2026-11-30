<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `scei`

The embedding AIMP optimization of a Geod project's ions, a job of its own; besides its keys, every SCF key, for the ions' SCFs. In a job file's stage, `key = value`; a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `geod` | text | required | Geod's input (in mode aimp-optimization); its directory holds the project's files |
| `max-cycles` | integer | 40 | SCEI cycles at most, all phases together |
| `max-density-change` | number | 1e-5 | converged once no ion's spherically averaged density changes by more than this |
| `density-mixing` | number | 0.7 | the fraction of an ion's new averaged density its next AIMP is made from, the rest its previous one (above 0, at most 1) |
| `fit-rmsd` | number | 1e-4 | the screened Coulomb fit's target RMSD: a free fit is reduced to as few terms as keep it, and a site whose free fit misses it at convergence gets a longer series |
| `keep-all-terms` | switch | off | the free fits keep all the series' terms (no reduction) |
| `series-terms` | integer | 25 | the terms of the well-tempered series every site's fit starts from (at least 6) |
| `max-series-terms` | integer | 40 | the most terms a site's series is raised to when even its free fit misses fit-rmsd at convergence |
| `ion-groups` | integer | 1 | groups of ranks that compute ions side by side |
| `polarization-contraction` | text | general | the contraction of the sites' polarization bases: general, segmented or primitive |
| `polarization-x2c` | switch | as the system | the polarizabilities with X2C (true) or without (false), whatever the system's x2c |
| `target-polarizabilities` | text | none | a file of target polarizabilities (the stage's <stem>.polarizabilities.toml format): the sites' projector scales are fitted until each target site's polarizability matches |
| `target-tolerance` | number | 1e-3 | the relative tolerance of the targets |
| `projector-scale-bounds` | text | 0.55,1.5 | low,high: the interval the projector scales stay in, 0.5 < low <= 1 <= high (in a job file also [low, high]) |
| `max-macroiterations` | integer | 5 | macroiterations of the projector scales' fit at most |
