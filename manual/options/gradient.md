<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->

# Options of `gradient`

The nuclear gradient of an SCF. In a job file's stage, `key = value`; a switch `key = true`.

| Key | Takes | Default | Meaning |
|---|---|---|---|
| `frozen` | text | none | zero-based centres or ranges, each optionally with components: "2-3, 5z, 7-9xy" |
| `rigid-motions` | text | auto | auto, project or keep: translations and rotations projected out (auto: for a free molecule with nothing frozen) |
