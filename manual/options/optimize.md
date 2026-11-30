<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `optimize`

A geometry optimization on the SCF's gradient. In a job file's stage, `key = value`; a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `frozen` | text | none | zero-based centres or ranges, each optionally with components: "2-3, 5z, 7-9xy" |
| `rigid-motions` | text | auto | auto, project or keep: translations and rotations projected out (auto: for a free molecule with nothing frozen) |
| `max-geometries` | integer | 100 | geometries whose gradient is computed, at most |
| `trust-radius` | number | 0.3 | the first step's largest length (bohr); then from the ratio of the actual to the predicted energy change |
| `max-gradient` | number | 4.5e-4 | convergence: the gradient's largest element (Eh/bohr) |
| `rms-gradient` | number | 3e-4 | convergence: the gradient's RMS element (Eh/bohr) |
| `max-step` | number | 1.8e-3 | convergence: the next step's largest element (bohr) |
| `rms-step` | number | 1.2e-3 | convergence: the next step's RMS element (bohr) |
| `energy-change` | number | 1e-6 | convergence: the last step's energy change (Eh) |
