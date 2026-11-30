// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT
//! The small jobs of `tests/`, run by the built program: each run's results against the stored output of the same run.
//!
//! A test copies a job's directory (its files, not its subdirectories) and the basis files of `tests/basis` into a
//! directory of its own under the system's temporary directory and runs `facett` there, once per command, in order.
//! Each command's output is compared with its stored output: the quantities the test names, in the order printed, each
//! within its tolerance plus one unit of the last digit printed. The new outputs are written there as
//! `<stored name>.new`; the directory is removed when the test passes and kept for inspection when it fails.
//!
//! The jobs converge tightly (SCF, CASSCF, the PT2 and response equations), so that every value compared is fixed to
//! about 1e-10 Eh and moves only by summation order. SC-NEVPT2 is the exception: some of its strongly contracted
//! functions have a norm and a Dyall energy that both nearly vanish, and their ratio moves with rounding by up to about
//! 1e-7 Eh.
//!
//! With `FACETT_UPDATE_REFERENCES` set, a test writes its outputs over the stored ones instead of comparing.

use std::path::Path;
use std::process::Command;

/// A quantity read from an output, with the largest change of its value that passes.
#[derive(Clone, Copy)]
enum Quantity {
    /// Every number on the lines that start with this label (after the indentation), the label followed by space.
    Line(&'static str, f64),
    /// The given columns (0-based, by whitespace) of the rows below a header that starts with these words, up to the
    /// first row whose first column is not a whole number.
    Column(&'static str, &'static [usize], f64),
}

use Quantity::{Column, Line};

/// What a summation order moves in a tightly converged energy.
const TIGHT: f64 = 1e-9;
/// What rounding moves in SC-NEVPT2's nearly vanishing contracted functions.
const SC: f64 = 1e-6;

const SCF: &[Quantity] = &[Line("Final energy", TIGHT)];
/// The nuclear gradient's components (a frozen one prints as a word and is skipped).
const GRADIENT: &[Quantity] = &[Column("Centre x (Eh/bohr) y z", &[2, 3, 4], TIGHT)];
/// A water's optimized geometry, its input lines (bohr): where a tight optimization ends moves with its last step.
const WATER_GEOMETRY: &[Quantity] = &[Line("O1", 1e-6), Line("H1", 1e-6), Line("H2", 1e-6)];
const CASSCF: &[Quantity] = &[Line("Energy", TIGHT), Line("State-averaged energy", TIGHT)];
/// E2 per excitation class (PC and SC columns of NEVPT2 alike).
const CLASSES: [&str; 13] = ["A", "B+", "B-", "C", "D", "E+", "E-", "F+", "F-", "G+", "G-", "H+", "H-"];
const CASPT2: &[Quantity] = &[
    Line("Reference energy", TIGHT),
    Line("Reference weight", TIGHT),
    Line("E2 (CASPT2)", TIGHT),
    Line("CASPT2 energy", TIGHT),
    Line("Shift correction", TIGHT),
    Line("E2 without couplings", TIGHT),
    Line(CLASSES[0], TIGHT),
    Line(CLASSES[1], TIGHT),
    Line(CLASSES[2], TIGHT),
    Line(CLASSES[3], TIGHT),
    Line(CLASSES[4], TIGHT),
    Line(CLASSES[5], TIGHT),
    Line(CLASSES[6], TIGHT),
    Line(CLASSES[7], TIGHT),
    Line(CLASSES[8], TIGHT),
    Line(CLASSES[9], TIGHT),
    Line(CLASSES[10], TIGHT),
    Line(CLASSES[11], TIGHT),
    Line(CLASSES[12], TIGHT),
    Column("State Energy (Eh)", &[1], TIGHT),
];
/// PC-NEVPT2 tight; SC-NEVPT2, the classes' lines (PC and SC together) and the QD states (PC and SC) at `SC`.
const NEVPT2: &[Quantity] = &[
    Line("Reference energy", TIGHT),
    Line("Reference weight", SC),
    Line("E2 (PC-NEVPT2)", TIGHT),
    Line("PC-NEVPT2 energy", TIGHT),
    Line("E2 (SC-NEVPT2)", SC),
    Line("SC-NEVPT2 energy", SC),
    Line(CLASSES[0], SC),
    Line(CLASSES[1], SC),
    Line(CLASSES[2], SC),
    Line(CLASSES[3], SC),
    Line(CLASSES[4], SC),
    Line(CLASSES[5], SC),
    Line(CLASSES[6], SC),
    Line(CLASSES[7], SC),
    Line(CLASSES[8], SC),
    Line(CLASSES[9], SC),
    Line(CLASSES[10], SC),
    Line(CLASSES[11], SC),
    Line(CLASSES[12], SC),
    Column("State Energy (Eh)", &[1], SC),
];
/// The levels' energies and the oscillator strengths between them.
const SI: &[Quantity] = &[Column("Level Energy (Eh)", &[1], TIGHT), Column("From To dE (eV)", &[5], TIGHT)];
/// The SI of SC-NEVPT2 energies.
const SI_SC: &[Quantity] = &[Column("Level Energy (Eh)", &[1], SC), Column("From To dE (eV)", &[5], SC)];
const MP2: &[Quantity] = &[
    Line("Reference energy", TIGHT),
    Line("Opposite spin", TIGHT),
    Line("Same spin", TIGHT),
    Line("Alpha-alpha", TIGHT),
    Line("Beta-beta", TIGHT),
    Line("Alpha-beta", TIGHT),
    Line("E2 (MP2)", TIGHT),
    Line("MP2 energy", TIGHT),
];
/// The excitation energies and oscillator strengths per level; the polarizability tensors.
const RESPONSE: &[Quantity] = &[
    Column("Level Roots omega (Eh)", &[2, 4], TIGHT),
    Line("x", TIGHT),
    Line("y", TIGHT),
    Line("z", TIGHT),
    Line("Isotropic", TIGHT),
];

/// One command of a test: its arguments and the name of its stored output in the job's directory.
type Run<'a> = (&'a [&'a str], &'a str);

/// The job directory `dir` (relative to `tests/`) run with each of `runs` in turn; each output's quantities `what`
/// against its stored output.
fn check(name: &str, dir: &str, runs: &[Run], what: &[&[Quantity]]) {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(dir);
    let run_dir = std::env::temp_dir().join(format!("facett-test-{name}-{}", std::process::id()));
    if run_dir.exists() {
        std::fs::remove_dir_all(&run_dir).unwrap();
    }
    std::fs::create_dir_all(&run_dir).unwrap();
    copy_files(&source, &run_dir);
    copy_files(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/basis"), &run_dir);
    let quantities: Vec<Quantity> = what.iter().flat_map(|group| group.iter().copied()).collect();
    let update = std::env::var_os("FACETT_UPDATE_REFERENCES").is_some();

    let mut failures = Vec::new();
    for (args, reference) in runs {
        let output = Command::new(env!("CARGO_BIN_EXE_facett")).args(*args).current_dir(&run_dir).output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        std::fs::write(run_dir.join(format!("{reference}.new")), &stdout).unwrap();
        if !output.status.success() {
            panic!(
                "{name}: facett {} failed ({}) in {}\n{}",
                args.join(" "),
                output.status,
                run_dir.display(),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let reference_path = source.join(reference);
        if update {
            std::fs::write(&reference_path, &stdout).unwrap();
            continue;
        }
        let stored = std::fs::read_to_string(&reference_path).unwrap_or_else(|e| panic!("{}: {e}", reference_path.display()));
        let expected = extract(&stored, &quantities);
        assert!(!expected.is_empty(), "{name}: nothing to compare in {}", reference_path.display());
        let differences = compare(&expected, &extract(&stdout, &quantities));
        if !differences.is_empty() {
            failures.push(format!("{} of {} values differ from {}:\n{}", differences.len(), expected.len(), reference_path.display(), differences.join("\n")));
        }
    }
    if !failures.is_empty() {
        panic!("{name} (run kept in {}):\n{}", run_dir.display(), failures.join("\n"));
    }
    std::fs::remove_dir_all(&run_dir).unwrap();
}

/// The regular files of `from` copied into `to`.
fn copy_files(from: &Path, to: &Path) {
    for entry in std::fs::read_dir(from).unwrap_or_else(|e| panic!("{}: {e}", from.display())) {
        let path = entry.unwrap().path();
        if path.is_file() {
            std::fs::copy(&path, to.join(path.file_name().unwrap())).unwrap();
        }
    }
}

/// A value read from an output: where it was, the value, one unit of its last printed digit, its tolerance.
struct Value {
    what: String,
    value: f64,
    unit: f64,
    tolerance: f64,
}

/// The quantities `what` in `text`, in the order printed.
fn extract(text: &str, what: &[Quantity]) -> Vec<Value> {
    let lines: Vec<&str> = text.lines().collect();
    let mut values = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let words: Vec<&str> = line.split_whitespace().collect();
        for quantity in what {
            match *quantity {
                Line(label, tolerance) => {
                    let label_words: Vec<&str> = label.split_whitespace().collect();
                    if words.len() > label_words.len() && words[..label_words.len()] == label_words[..] {
                        for word in &words[label_words.len()..] {
                            if let Some((value, unit)) = number(word) {
                                values.push(Value { what: format!("{label} (line {})", i + 1), value, unit, tolerance });
                            }
                        }
                    }
                }
                Column(header, columns, tolerance) => {
                    let header_words: Vec<&str> = header.split_whitespace().collect();
                    if words.len() >= header_words.len() && words[..header_words.len()] == header_words[..] {
                        for row in &lines[i + 1..] {
                            let cells: Vec<&str> = row.split_whitespace().collect();
                            if cells.first().is_none_or(|c| c.parse::<usize>().is_err()) {
                                break;
                            }
                            for &c in columns {
                                if let Some((value, unit)) = cells.get(c).and_then(|cell| number(cell)) {
                                    values.push(Value { what: format!("{header}, row {}, column {c}", cells[0]), value, unit, tolerance });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    values
}

/// A printed number and one unit of its last digit (`-0.1685162114`: 1e-10; `4.7061e-1`: 1e-5); `None` if `word` is
/// not a number with a decimal point.
fn number(word: &str) -> Option<(f64, f64)> {
    let value: f64 = word.parse().ok()?;
    let (mantissa, exponent) = match word.find(['e', 'E']) {
        Some(e) => (&word[..e], word[e + 1..].parse::<i32>().ok()?),
        None => (word, 0),
    };
    let decimals = mantissa.split_once('.')?.1.len() as i32;
    Some((value, 10f64.powi(exponent - decimals)))
}

/// The values of `found` that differ from `expected` beyond their tolerance and the printed precision, and a count
/// that differs.
fn compare(expected: &[Value], found: &[Value]) -> Vec<String> {
    let mut differences: Vec<String> = expected
        .iter()
        .zip(found)
        .filter(|(e, f)| (e.value - f.value).abs() > e.tolerance + e.unit.max(f.unit))
        .map(|(e, f)| format!("  {}: {} against {} ({:.1e})", e.what, f.value, e.value, f.value - e.value))
        .collect();
    if expected.len() != found.len() {
        differences.push(format!("  {} values found, {} stored", found.len(), expected.len()));
    }
    differences
}

/// A staged CASPT2 or NEVPT2 run of `method` on `input` from `orbitals`, with `extra` arguments, on stored ERIs.
fn staged<'a>(method: &'a str, input: &'a str, orbitals: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    staged_with(method, input, orbitals, "stored", extra)
}

/// `staged` on the ERIs of `storage` (`stored`; `direct`, the integral walks and their half transform).
fn staged_with<'a>(method: &'a str, input: &'a str, orbitals: &'a str, storage: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut args = vec![method, "--system", input, "--eri-storage", storage, "--from", orbitals, "--residual", "1e-10"];
    args.extend_from_slice(extra);
    args
}

// CASSCF and CASPT2/NEVPT2 (against OpenMolcas: tests/caspt2/README.md).

#[test]
fn n2_caspt2_job() {
    check("n2_job", "caspt2/N2", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2]);
}

#[test]
fn n2_caspt2_staged() {
    check("n2_staged", "caspt2/N2", &[(&staged("caspt2", "N2.inp", "N2.casscf.h5", &[]), "staged.out")], &[CASPT2]);
}

#[test]
fn n2_caspt2_ipea() {
    check("n2_ipea", "caspt2/N2", &[(&staged("caspt2", "N2.inp", "N2.casscf.h5", &["--ipea", "0.25"]), "ipea.out")], &[CASPT2]);
}

#[test]
fn n2_caspt2_imaginary_shift() {
    check("n2_imaginary", "caspt2/N2", &[(&staged("caspt2", "N2.inp", "N2.casscf.h5", &["--imaginary-shift", "0.1"]), "imaginary.out")], &[CASPT2]);
}

#[test]
fn n2_caspt2_both_shifts() {
    check("n2_both", "caspt2/N2", &[(&staged("caspt2", "N2.inp", "N2.casscf.h5", &["--ipea", "0.25", "--imaginary-shift", "0.1"]), "both.out")], &[CASPT2]);
}

#[test]
fn n2_caspt2_frozen() {
    check("n2_frozen", "caspt2/N2", &[(&staged("caspt2", "N2.inp", "N2.casscf.h5", &["--frozen", "2"]), "frozen.out")], &[CASPT2]);
}

#[test]
fn n2_nevpt2() {
    check("n2_nevpt2", "caspt2/N2", &[(&staged("nevpt2", "N2.inp", "N2.casscf.h5", &[]), "nevpt2.out")], &[NEVPT2]);
}

// The same staged runs on direct ERIs: the half transform of the walks, in batches (`x-batch`), and the (ai|bj)
// integrals on disk.

#[test]
fn n2_caspt2_direct() {
    check("n2_direct", "caspt2/N2", &[(&staged_with("caspt2", "N2.inp", "N2.casscf.h5", "direct", &[]), "direct.out")], &[CASPT2]);
}

#[test]
fn n2_nevpt2_direct_in_batches() {
    check("n2_nevpt2_batches", "caspt2/N2", &[(&staged_with("nevpt2", "N2.inp", "N2.casscf.h5", "direct", &["--x-batch", "2"]), "nevpt2_batches.out")], &[NEVPT2]);
}

#[test]
fn n2_caspt2_direct_aibj_on_disk() {
    check("n2_aibj_on_disk", "caspt2/N2", &[(&staged_with("caspt2", "N2.inp", "N2.casscf.h5", "direct", &["--aibj-on-disk"]), "aibj_on_disk.out")], &[CASPT2]);
}

#[test]
fn o2_caspt2_job() {
    check("o2_job", "caspt2/O2", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2]);
}

#[test]
fn o2_caspt2_staged() {
    check("o2_staged", "caspt2/O2", &[(&staged("caspt2", "O2.inp", "O2.casscf.h5", &[]), "staged.out")], &[CASPT2]);
}

#[test]
fn o2_caspt2_ipea() {
    check("o2_ipea", "caspt2/O2", &[(&staged("caspt2", "O2.inp", "O2.casscf.h5", &["--ipea", "0.25"]), "ipea.out")], &[CASPT2]);
}

#[test]
fn o2_caspt2_imaginary_shift() {
    check("o2_imaginary", "caspt2/O2", &[(&staged("caspt2", "O2.inp", "O2.casscf.h5", &["--imaginary-shift", "0.1"]), "imaginary.out")], &[CASPT2]);
}

#[test]
fn o2_caspt2_both_shifts() {
    check("o2_both", "caspt2/O2", &[(&staged("caspt2", "O2.inp", "O2.casscf.h5", &["--ipea", "0.25", "--imaginary-shift", "0.1"]), "both.out")], &[CASPT2]);
}

#[test]
fn o2_nevpt2() {
    check("o2_nevpt2", "caspt2/O2", &[(&staged("nevpt2", "O2.inp", "O2.casscf.h5", &[]), "nevpt2.out")], &[NEVPT2]);
}

#[test]
fn n2_state_averaged_job() {
    check("n2_sa_job", "caspt2/N2_sa", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2]);
}

#[test]
fn n2_state_averaged_staged() {
    check("n2_sa_staged", "caspt2/N2_sa", &[(&staged("caspt2", "N2.inp", "N2.casscf.h5", &[]), "staged.out")], &[CASPT2]);
}

#[test]
fn n2_state_averaged_tight_job() {
    check("n2_sa_tight_job", "caspt2/N2_sa_tight", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2]);
}

#[test]
fn n2_state_averaged_tight_staged() {
    check("n2_sa_tight_staged", "caspt2/N2_sa_tight", &[(&staged("caspt2", "N2.inp", "N2.casscf.h5", &[]), "staged.out")], &[CASPT2]);
}

#[test]
fn n2_ms_caspt2() {
    check("n2_ms", "caspt2/N2_sa_tight", &[(&staged("caspt2", "N2.inp", "N2.casscf.h5", &["--multistate", "ms"]), "ms.out")], &[CASPT2]);
}

#[test]
fn n2_ejob() {
    check("n2_ejob", "caspt2/N2_ejob", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2, SI]);
}

#[test]
fn lih_ms_caspt2_job() {
    check("lih_ms_job", "caspt2/LiH_ms", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2]);
}

#[test]
fn lih_ms_caspt2_tight_job() {
    check("lih_ms_tight_job", "caspt2/LiH_ms/tight", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2]);
}

#[test]
fn lih_nevpt2() {
    check("lih_nevpt2", "caspt2/LiH_ms/tight", &[(&staged("nevpt2", "LiH.inp", "LiH.casscf.h5", &[]), "nevpt2.out")], &[NEVPT2]);
}

#[test]
fn lih_qd_nevpt2() {
    check("lih_qd_nevpt2", "caspt2/LiH_ms/tight", &[(&staged("nevpt2", "LiH.inp", "LiH.casscf.h5", &["--multistate", "ms"]), "qd_nevpt2.out")], &[NEVPT2]);
}

#[test]
fn lih_heff() {
    check("lih_heff", "caspt2/LiH_heff", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2, SI]);
}

#[test]
fn lih_ejob() {
    check("lih_ejob", "caspt2/LiH_ejob", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, CASPT2, SI]);
}

#[test]
fn lih_nevpt2_si() {
    check("lih_nevpt2_si", "caspt2/LiH_nevpt2_si", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, NEVPT2, SI_SC]);
}

// MP2 and UMP2 (against PySCF: tests/mp2/README.md): the job, then the frozen (and deleted) case from the SCF's file;
// for water and its cation that case again on direct ERIs in batches of sigma with (ia|jb) on disk, against the same
// reference.

#[test]
fn water_mp2() {
    let frozen: &[&str] = &["mp2", "--system", "water.inp", "--symmetry", "auto", "--from", "water.scf.h5", "--frozen", "1", "--deleted", "2"];
    let store: &[&str] = &["mp2", "--system", "water.inp", "--symmetry", "auto", "--from", "water.scf.h5", "--frozen", "1", "--deleted", "2", "--eri-storage", "direct", "--x-batch", "3", "--aibj-on-disk"];
    check("water_mp2", "mp2/water", &[(&["job", "job.toml"], "job.out"), (frozen, "frozen.out"), (store, "frozen.out")], &[SCF, MP2]);
}

#[test]
fn water_cation_ump2() {
    let frozen: &[&str] = &["mp2", "--system", "water.inp", "--symmetry", "auto", "--from", "water.scf.h5", "--frozen", "1"];
    let stores: &[&str] = &["mp2", "--system", "water.inp", "--symmetry", "auto", "--from", "water.scf.h5", "--frozen", "1", "--eri-storage", "direct", "--x-batch", "3", "--aibj-on-disk"];
    check("water_cation_ump2", "mp2/water_cation", &[(&["job", "job.toml"], "job.out"), (frozen, "frozen.out"), (stores, "frozen.out")], &[SCF, MP2]);
}

#[test]
fn nh2_ump2() {
    let frozen: &[&str] = &["mp2", "--system", "nh2.inp", "--symmetry", "auto", "--from", "nh2.scf.h5", "--frozen", "1"];
    check("nh2_ump2", "mp2/nh2", &[(&["job", "job.toml"], "job.out"), (frozen, "frozen.out")], &[SCF, MP2]);
}

// Kohn-Sham (against PySCF: tests/dft/README.md).

#[test]
fn water_dft() {
    check("water_dft", "dft/water", &[(&["job", "job.toml"], "job.out")], &[SCF]);
}

#[test]
fn nh2_dft() {
    check("nh2_dft", "dft/nh2", &[(&["job", "job.toml"], "job.out")], &[SCF]);
}

#[test]
fn zncl2_dft() {
    check("zncl2_dft", "dft/zncl2", &[(&["job", "job.toml"], "job.out")], &[SCF]);
}

// Nuclear gradients (against PySCF: tests/gradients/README.md).

#[test]
fn water_gradient() {
    check("water_gradient", "gradients/water", &[(&["job", "job.toml"], "job.out")], &[SCF, GRADIENT]);
}

#[test]
fn pe_formaldehyde_gradient() {
    check("pe_formaldehyde_gradient", "gradients/pe_formaldehyde", &[(&["job", "job.toml"], "job.out")], &[SCF, GRADIENT]);
}

#[test]
fn water_kohn_sham_gradient() {
    check("water_kohn_sham_gradient", "gradients/dft_water", &[(&["job", "job.toml"], "job.out")], &[SCF, GRADIENT]);
}

#[test]
fn nh2_kohn_sham_gradient() {
    check("nh2_kohn_sham_gradient", "gradients/dft_nh2", &[(&["job", "job.toml"], "job.out")], &[SCF, GRADIENT]);
}

#[test]
fn water_preset_functional_gradients() {
    check("water_preset_functional_gradients", "gradients/dft_water_presets", &[(&["job", "job.toml"], "job.out")], &[SCF, GRADIENT]);
}

#[test]
fn zncl2_x2c_gradient() {
    check("zncl2_x2c_gradient", "gradients/x2c_zncl2", &[(&["job", "job.toml"], "job.out")], &[SCF, GRADIENT]);
}

// Geometry optimizations (against PySCF minimized by scipy: tests/gradients/README.md).

#[test]
fn water_optimization() {
    check("water_optimization", "gradients/optimize_water", &[(&["job", "job.toml"], "job.out")], &[SCF, WATER_GEOMETRY, GRADIENT]);
}

#[test]
fn water_optimization_under_c2v() {
    check("water_optimization_under_c2v", "gradients/optimize_water_c2v", &[(&["job", "job.toml"], "job.out")], &[SCF, WATER_GEOMETRY, GRADIENT]);
}

#[test]
fn embedded_water_optimization() {
    check("embedded_water_optimization", "gradients/optimize_embedded", &[(&["job", "job.toml"], "job.out")], &[SCF, WATER_GEOMETRY, GRADIENT]);
}

// Linear response (against PySCF and Dalton: tests/response/README.md).

#[test]
fn water_tdhf() {
    check("water_tdhf", "response/water", &[(&["job", "job.toml"], "job.out")], &[SCF, RESPONSE]);
}

#[test]
fn water_tddft() {
    check("water_tddft", "response/water", &[(&["job", "tddft.toml"], "tddft.out")], &[SCF, RESPONSE]);
}

#[test]
fn formaldehyde_casscf_response() {
    check("formaldehyde_casscf", "response/pe_formaldehyde", &[(&["job", "casscf.toml"], "casscf.out")], &[SCF, CASSCF, RESPONSE]);
}

#[test]
fn formaldehyde_polarizable_rhf_response() {
    check("formaldehyde_pe_rhf", "response/pe_formaldehyde", &[(&["job", "rhf.toml"], "rhf.out")], &[SCF, RESPONSE]);
}

#[test]
fn formaldehyde_polarizable_rhf_response_with_the_effective_external_field() {
    check("formaldehyde_pe_rhf_eef", "response/pe_formaldehyde", &[(&["job", "rhf_eef.toml"], "rhf_eef.out")], &[SCF, RESPONSE]);
}

#[test]
fn formaldehyde_polarizable_pbe_response() {
    check("formaldehyde_pe_pbe", "response/pe_formaldehyde", &[(&["job", "pbe.toml"], "pbe.out")], &[SCF, RESPONSE]);
}

#[test]
fn formaldehyde_polarizable_casscf() {
    check("formaldehyde_pe_casscf", "response/pe_formaldehyde", &[(&["job", "pe_casscf.toml"], "pe_casscf.out")], &[SCF, CASSCF, &[Line("E_env", TIGHT)]]);
}

#[test]
fn formaldehyde_polarizable_casscf_response() {
    check("formaldehyde_pe_casscf_response", "response/pe_formaldehyde", &[(&["job", "pe_casscf_response.toml"], "pe_casscf_response.out")], &[SCF, CASSCF, RESPONSE]);
}

/// The coupled excitations of the SI's environment response: every level's omega and f.
const SI_ENVIRONMENT: &[Quantity] = &[Column("Level omega (Eh)", &[1, 5], TIGHT)];

/// The polarizable SI's environment response on a complete CASCI (H2/3-21G beside the two waters, every orbital
/// active, the SA weights on the ground state) against the ground state's MC-RPA, which has no orbital rotations there:
/// the same excitations and oscillator strengths (`tests/response/README.md`). Each run against its stored output, and
/// the stored outputs against each other.
#[test]
fn h2_polarizable_si_is_the_ci_only_response() {
    let runs: &[Run] = &[(&["job", "h2_si.toml"], "h2_si.out"), (&["job", "h2_rpa.toml"], "h2_rpa.out")];
    check("h2_polarizable_si", "response/pe_formaldehyde", runs, &[SCF, CASSCF, SI, SI_ENVIRONMENT, RESPONSE]);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/response/pe_formaldehyde");
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let coupled = extract(&read("h2_si.out"), SI_ENVIRONMENT);
    let response = extract(&read("h2_rpa.out"), &[Column("Level Roots omega (Eh)", &[2, 4], TIGHT)]);
    assert!(!coupled.is_empty());
    let differences = compare(&response, &coupled);
    assert!(differences.is_empty(), "the SI's coupled excitations against MC-RPA's:\n{}", differences.join("\n"));
}

/// The same through the SI of several runs: the complete CASCI as two runs of one spin in the ground state's
/// environment (10 and 5 roots), the densities between the runs and the generalized eigenproblem; against its stored
/// output, and that against MC-RPA's (`h2_rpa.out`, `h2_polarizable_si_is_the_ci_only_response`'s).
#[test]
fn h2_polarizable_si_of_several_runs_is_the_ci_only_response() {
    check("h2_polarizable_si_runs", "response/pe_formaldehyde", &[(&["job", "h2_si_runs.toml"], "h2_si_runs.out")], &[SCF, CASSCF, SI_ENVIRONMENT]);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/response/pe_formaldehyde");
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let coupled = extract(&read("h2_si_runs.out"), SI_ENVIRONMENT);
    let response = extract(&read("h2_rpa.out"), &[Column("Level Roots omega (Eh)", &[2, 4], TIGHT)]);
    assert!(!coupled.is_empty());
    let differences = compare(&response, &coupled);
    assert!(differences.is_empty(), "the several runs' coupled excitations against MC-RPA's:\n{}", differences.join("\n"));
}

/// The SO states' energies of the spin-orbit state interaction.
const SO: &[Quantity] = &[Column("State Energy (Eh) E - E(1) cm-1", &[1], TIGHT)];

/// The fine structure with AMFI (`tests/spin_orbit/README.md`, against OpenMolcas's SO-RASSI): O's 3P, 1D and 1S over
/// a triplet and a singlet run, Br's and I's 2P.
#[test]
fn oxygen_fine_structure() {
    check("so_oxygen", "spin_orbit/O", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, SO]);
}

#[test]
fn bromine_fine_structure() {
    check("so_bromine", "spin_orbit/Br", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, SO]);
}

#[test]
fn iodine_fine_structure() {
    check("so_iodine", "spin_orbit/I", &[(&["job", "job.toml"], "job.out")], &[SCF, CASSCF, SO]);
}

#[test]
fn printed_precision_is_one_unit_of_the_last_digit() {
    assert_eq!(number("-0.1685162114").map(|(_, u)| u), Some(10f64.powi(-10)));
    assert_eq!(number("4.7061e-1").map(|(_, u)| u), Some(10f64.powi(-5)));
    assert_eq!(number("12"), None);
    assert_eq!(number("(PC),"), None);
}
