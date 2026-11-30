<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `scei-site`

A site of an scei job, each in a [[site]] table. In a job file's `[[site]]`, `key = value`; a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `site` | text | required | the CIF site label, as in Geod's file names and AIMP labels |
| `charge` | number | required | the ion's charge (its SCF's) |
| `aimp-charge` | number | charge | the charge the site's AIMP is written with |
| `multiplicity` | integer | 1 | the ion's spin multiplicity; above 1 its SCF is unrestricted |
| `basis` | text | required unless fixed | the ion's basis label, run uncontracted |
| `start` | text | from ANO-RCC | a library AIMP (any element) to start from; for a fixed site, its AIMP throughout |
| `fixed` | switch | off | the site's AIMP is start throughout, never optimized |
| `polarization-basis` | text | none | with it, the site's static polarizability after convergence, in this basis |
| `no-fit-projector-scale` | switch | off | the site's projector scale stays 1 in the fit to the target polarizabilities |
