// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! An AIMP as an entry of a basis library file (the format of Ädelsten's basis parser, as OpenMolcas's library files
//! write AIMPs):
//!
//! ```text
//!     /<label>.                       the label, e.g. Sr.EMB-AIMP.author.0s.0s.ECP.Sr2TaInO6-Sr0
//!     <reference>
//!     <description>
//!          2.0    0                   the charge, and no valence shells beyond one empty s shell
//!     * s-type functions
//!         0    0
//!     M1                              the screened Coulomb terms: count, exponents, coefficients relative to the
//!        13                           charge, A_k = c_k / -charge (the potential of charge Z is Z (1 + sum_k A_k
//!     <exponents> <A_k>               exp(-z_k r^2)) / r)
//!     M2
//!         0
//!     COREREP
//!          1.0
//!     PROJOP                          the projection shells: the highest l; per l from 0 the primitive and function
//!         1                           counts with each function's electrons, the constants -2 eps, the exponents
//!     * s-type projection shells      (one per line), and the coefficients (a row per primitive); the occupations
//!         9    3    2    2    2       are whole numbers of electrons, written as integers (the format reads them
//!     ...                             as integers)
//!     Spectral Representation Operator
//!     Core primitive basis            the spectral representation of the core's exchange, in the projection
//!     Exchange                        shells' primitives
//!     End of Spectral Representation Operator
//!                                     a blank line, between entries
//! ```
//!
//! Every l up to the highest has shells (an ion's occupied l always do; Ädelsten cannot read an empty projection
//! shell). The real numbers stand in aligned columns, four to a line, in exponent form with 16 decimals
//! (`-1.2345678901234567E-02`): Rust's shortest round-trip digits padded with zeros, so the file holds every double to
//! the last bit. Comment lines stand only before lines read one at a time, never inside a block of numbers.

use std::fmt::Write;

use aedelsten::arrays::matrix::MatrixTrait;

use crate::error::AimpError;
use crate::types::Aimp;

/// The width of a real number's column: a sign, 17 digits, the point, a three-digit exponent, and a space.
const COLUMN: usize = 25;
const PER_LINE: usize = 4;
const L_NAMES: &str = "spdfghik";

/// The library entry of `aimp` under `label` (without the leading `/` and trailing `.`), with a reference and a
/// description line.
pub fn library_entry(label: &str, aimp: &Aimp, reference: &str, description: &str) -> Result<String, AimpError> {
    if aimp.charge == 0.0 {
        return Err(AimpError::NeutralAimp);
    }
    let mut out = String::new();
    // Writing into a String cannot fail.
    let w = &mut out;
    writeln!(w, "/{label}.").unwrap();
    writeln!(w, "{}", single_line(reference)).unwrap();
    writeln!(w, "{}", single_line(description)).unwrap();
    // The charge in Rust's shortest round-trip form, which keeps the point of a whole number (2.0).
    writeln!(w, "{:>9}{:>5}", format!("{:?}", aimp.charge), 0).unwrap();
    writeln!(w, "* s-type functions").unwrap();
    writeln!(w, "{:>5}{:>5}", 0, 0).unwrap();

    let screened = &aimp.screened_coulomb;
    writeln!(w, "M1").unwrap();
    writeln!(w, "{:>5}", screened.exponents.len()).unwrap();
    write_values(w, screened.exponents.iter().copied());
    write_values(w, screened.coefficients.iter().map(|c| c / -aimp.charge));
    writeln!(w, "M2").unwrap();
    writeln!(w, "{:>5}", 0).unwrap();
    writeln!(w, "COREREP").unwrap();
    writeln!(w, "{:>9}", "1.0").unwrap();

    writeln!(w, "PROJOP").unwrap();
    let max_l = aimp.shells.iter().map(|shell| shell.l).max().unwrap_or(0);
    writeln!(w, "{max_l:>5}").unwrap();
    for l in 0..=max_l {
        let shell = aimp.shells.iter().find(|shell| shell.l == l).ok_or(AimpError::MissingShells(l))?;
        match L_NAMES.chars().nth(l) {
            Some(name) => writeln!(w, "* {name}-type projection shells").unwrap(),
            None => writeln!(w, "* l = {l} projection shells").unwrap(),
        }
        write!(w, "{:>5}{:>5}", shell.exponents.len(), shell.coefficients.cols()).unwrap();
        for &occupation in shell.occupations.iter() {
            if occupation.fract() != 0.0 || occupation < 0.0 {
                return Err(AimpError::NotWholeOccupation { l, occupation });
            }
            write!(w, "{:>5}", occupation as u64).unwrap();
        }
        writeln!(w).unwrap();
        write_values(w, shell.projection_constants());
        for &exponent in shell.exponents.iter() {
            writeln!(w, "{:>COLUMN$}", number(exponent)).unwrap();
        }
        // A row per primitive: across the functions, a strided read of a small matrix, once.
        for row in 0..shell.exponents.len() {
            for col in 0..shell.coefficients.cols() {
                write!(w, "{:>COLUMN$}", number(shell.coefficients[(row, col)])).unwrap();
            }
            writeln!(w).unwrap();
        }
    }
    writeln!(w, "Spectral Representation Operator").unwrap();
    writeln!(w, "Core primitive basis").unwrap();
    writeln!(w, "Exchange").unwrap();
    writeln!(w, "End of Spectral Representation Operator").unwrap();
    writeln!(w).unwrap();
    Ok(out)
}

/// A real number in exponent form, its mantissa to 16 decimals and a signed two- or three-digit exponent,
/// `-1.2345678901234567E-02`: the digits are Rust's shortest round-trip ones (at most 17), padded with zeros, so every
/// double reads back to the last bit and a value of few digits shows them (`2.9060000000000000E+02`).
fn number(value: f64) -> String {
    let text = format!("{value:e}");
    let (mantissa, exponent) = text.split_once('e').expect("the e format has an exponent");
    let exponent: i32 = exponent.parse().expect("the e format's exponent is an integer");
    let (whole, decimals) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{whole}.{decimals:0<16}E{sign}{:02}", exponent.abs())
}

// Values in aligned columns, four to a line.
fn write_values(w: &mut String, values: impl Iterator<Item = f64>) {
    let values: Vec<f64> = values.collect();
    for line in values.chunks(PER_LINE) {
        for &value in line.iter() {
            write!(w, "{:>COLUMN$}", number(value)).unwrap();
        }
        writeln!(w).unwrap();
    }
}

// A free-text line of the entry: one line, and not one the parser could take for a label.
fn single_line(text: &str) -> String {
    let line = text.lines().map(str::trim).collect::<Vec<_>>().join(" ");
    line.trim_start_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};
    use aedelsten::{AedelstenContext, AedelstenError, OneElectronOperator};

    use crate::types::{AimpShell, ScreenedCoulomb};

    // A made-up K+-like embedding AIMP (not a physical model potential), as an Aimp and as a library entry written by
    // hand in the file's conventions (M1 coefficients relative to the charge, projection constants -2 eps), so that the
    // writer is compared with an entry it did not write.
    const M1_EXPONENTS: [f64; 4] = [2.0e3, 1.5e2, 1.2e1, 1.1];
    const M1_RELATIVE: [f64; 4] = [0.15, 0.42, 1.30, 0.95];
    const S_EXPONENTS: [f64; 4] = [8.0e2, 9.0e1, 6.0, 0.8];
    const S_ORBITALS: [[f64; 4]; 2] = [[0.08, 0.45, 0.62, 0.05], [-0.03, -0.20, 0.35, 0.80]];
    const S_CONSTANTS: [f64; 2] = [2.4e2, 3.1];
    const P_EXPONENTS: [f64; 3] = [4.0e1, 6.5, 1.2];
    const P_ORBITAL: [f64; 3] = [0.20, 0.55, 0.40];
    const P_CONSTANT: f64 = 2.2e1;

    fn made_up() -> Aimp {
        let charge = 1.0;
        let eps = |constants: &[f64]| constants.iter().map(|c| -c / 2.0).collect();
        Aimp {
            charge,
            screened_coulomb: ScreenedCoulomb {
                exponents: M1_EXPONENTS.to_vec(),
                coefficients: M1_RELATIVE.iter().map(|a| -charge * a).collect(),
                rmsd: 0.0,
            },
            shells: vec![
                AimpShell {
                    l: 0,
                    exponents: S_EXPONENTS.to_vec(),
                    coefficients: Matrix::from_columns(&[&S_ORBITALS[0], &S_ORBITALS[1]]),
                    orbital_energies: eps(&S_CONSTANTS),
                    occupations: vec![2.0; 2],
                },
                AimpShell { l: 1, exponents: P_EXPONENTS.to_vec(), coefficients: Matrix::from_columns(&[&P_ORBITAL]), orbital_energies: eps(&[P_CONSTANT]), occupations: vec![6.0] },
            ],
        }
    }

    // `made_up()` as a library entry of `label`, written by hand.
    fn made_up_by_hand(label: &str) -> String {
        let join = |values: &[f64]| values.iter().map(|v| format!("{v:e}")).collect::<Vec<_>>().join(" ");
        let mut text = format!("/{label}.\nhand-written\nmade-up K+-like AIMP\n1.0 0\n0 0\nM1\n4\n{}\n{}\nM2\n0\nCOREREP\n1.0\nPROJOP\n1\n", join(&M1_EXPONENTS), join(&M1_RELATIVE));
        text += &format!("4 2\n{}\n{}\n", join(&S_CONSTANTS), join(&S_EXPONENTS));
        for k in 0..4 {
            text += &format!("{:e} {:e}\n", S_ORBITALS[0][k], S_ORBITALS[1][k]);
        }
        text += &format!("3 1\n{P_CONSTANT:e}\n{}\n{}\n", join(&P_EXPONENTS), join(&P_ORBITAL).replace(' ', "\n"));
        text
    }

    trait FromColumns {
        fn from_columns(columns: &[&[f64]]) -> Matrix<f64>;
    }
    impl FromColumns for Matrix<f64> {
        fn from_columns(columns: &[&[f64]]) -> Matrix<f64> {
            let mut m = Matrix::<f64>::new(columns[0].len(), columns.len());
            for (col, values) in m.iter_mut().zip(columns.iter()) {
                col.copy_from_slice(values);
            }
            m
        }
    }

    // A library file in the working directory (where Ädelsten looks for one), removed when dropped.
    struct LibraryFile(std::path::PathBuf);
    impl LibraryFile {
        fn write(name: &str, text: &str) -> LibraryFile {
            let path = std::env::current_dir().unwrap().join(name);
            std::fs::write(&path, text).unwrap();
            LibraryFile(path)
        }
    }
    impl Drop for LibraryFile {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    type Getter = fn(&AedelstenContext) -> Result<OneElectronOperator<'_>, AedelstenError>;

    // A probe (F, cc-pVDZ) with the AIMP of `label` 2.5 bohr away: its embedding Coulomb, projection and exchange
    // integrals, and the nuclear energy with the AIMP.
    fn probe(label: &str, tag: &str) -> (Vec<Matrix<f64>>, f64) {
        let dir = std::env::temp_dir().join(format!("facett_aimp_writer_{}_{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("probe.inp");
        let text = format!(
            "  Basis set\n    F.cc-pVDZ\n    F1 0.0 0.0 0.0\n  End of Basis\n  Basis set\n    {label}\n    pseudocharge\n    A1 0.0 0.0 2.5\n  End of Basis\n"
        );
        std::fs::write(&input, text).unwrap();
        let mut ctx = AedelstenContext::new(input.to_str().unwrap(), aedelsten::ContractionType::General, &aedelsten_mpi::Communicator::single()).unwrap();
        ctx.set_shell_pairs(None).unwrap();
        ctx.set_scratch((16, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
        ctx.set_embedding_aimp_operators().unwrap();
        let n = ctx.get_n_cont();
        let getters: [Getter; 3] = [
            AedelstenContext::get_embedding_aimp_coulomb_operator,
            AedelstenContext::get_embedding_aimp_projection_operator,
            AedelstenContext::get_embedding_aimp_exchange_operator,
        ];
        let matrices = getters
            .iter()
            .map(|getter| {
                let mut m = Matrix::<f64>::new(n, n);
                ctx.compute_one_electron_integrals(m.get_data_mut(), getter(&ctx).unwrap(), false).unwrap();
                m
            })
            .collect();
        let energy = ctx.compute_nuclear_aimp_embedding_energy();
        std::fs::remove_dir_all(&dir).ok();
        (matrices, energy)
    }

    fn largest_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        a.iter().zip(b.iter()).flat_map(|(x, y)| x.iter().zip(y.iter()).map(|(p, q)| (p - q).abs())).fold(0.0, f64::max)
    }

    #[test]
    fn a_written_aimp_gives_the_integrals_of_the_entry_it_came_from() {
        let name = format!("WRITERTEST-{}", std::process::id());
        let label = format!("K.{name}.test.0s.0s.ECP.MadeUp");
        let _file = LibraryFile::write(&name, &library_entry(&label, &made_up(), "a reference", "a description").unwrap());
        let hand = format!("WRITERHAND-{}", std::process::id());
        let hand_label = format!("K.{hand}.test.0s.0s.ECP.MadeUp");
        let _hand_file = LibraryFile::write(&hand, &made_up_by_hand(&hand_label));
        let (by_hand, by_hand_energy) = probe(&hand_label, "by_hand");
        let (written, written_energy) = probe(&label, "written");
        for (what, (a, b)) in ["Coulomb", "projection", "exchange"].iter().zip(by_hand.iter().zip(written.iter())) {
            let scale = a.iter().flat_map(|c| c.iter()).fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(scale > 1e-6, "{what}: no integrals to compare");
            assert!(largest_difference(a, b) < 1e-12 * scale.max(1.0), "{what}: differs by {}", largest_difference(a, b));
        }
        assert!((by_hand_energy - written_energy).abs() < 1e-12 * by_hand_energy.abs().max(1.0));
    }

    #[test]
    fn a_shell_s_constant_is_weighted_by_its_occupied_fraction() {
        // The p shell as 6 electrons with constant c, and as 3 electrons with constant 2c: the reader weights each by
        // occupation / 6, so both give the same projection operator.
        let name = format!("WRITERTEST-OCC-{}", std::process::id());
        let full = made_up();
        let mut half = full.clone();
        half.shells[1].occupations = vec![3.0];
        half.shells[1].orbital_energies.iter_mut().for_each(|e| *e *= 2.0);
        let text = library_entry(&format!("K.{name}.full.0s.0s.ECP.X"), &full, "r", "d").unwrap()
            + &library_entry(&format!("K.{name}.half.0s.0s.ECP.X"), &half, "r", "d").unwrap();
        let _file = LibraryFile::write(&name, &text);
        let (a, _) = probe(&format!("K.{name}.full.0s.0s.ECP.X"), "full");
        let (b, _) = probe(&format!("K.{name}.half.0s.0s.ECP.X"), "half");
        assert!(largest_difference(&a[1], &b[1]) < 1e-12);
    }

    #[test]
    fn occupations_are_integers_and_the_spectral_block_closes_the_entry() {
        // The format reads a shell's occupations as integers ("2e0" or "2.0" is not one) and ends the entry with the
        // spectral representation block.
        let text = library_entry("K.X.int.0s.0s.ECP.Y", &made_up(), "r", "d").unwrap();
        assert!(text.contains("\n    4    2    2    2\n") && text.contains("\n    3    1    6\n"), "{text}");
        assert!(text.ends_with("Spectral Representation Operator\nCore primitive basis\nExchange\nEnd of Spectral Representation Operator\n\n"));
        let mut fractional = made_up();
        fractional.shells[1].occupations[0] = 5.5;
        assert!(matches!(library_entry("K.X.frac.0s.0s.ECP.Y", &fractional, "r", "d"), Err(AimpError::NotWholeOccupation { l: 1, .. })));
    }

    #[test]
    fn an_l_without_shells_is_refused() {
        let mut gap = made_up();
        gap.shells[1].l = 2;
        assert!(matches!(library_entry("K.X.gap.0s.0s.ECP.Y", &gap, "r", "d"), Err(AimpError::MissingShells(1))));
    }

    #[test]
    fn numbers_are_written_to_the_last_bit() {
        for value in [0.1_f64, -1.0 / 3.0, 2.6627978700e2, 1e-300, -6.02214076e23, 5e-324, -f64::MAX, 0.0] {
            let text = number(value);
            assert_eq!(text.parse::<f64>().unwrap().to_bits(), value.to_bits(), "{text}");
            // The column keeps a space before the widest number.
            assert!(text.len() < COLUMN, "{text}");
        }
        assert_eq!(number(-0.012345678901234567), "-1.2345678901234567E-02");
        assert_eq!(number(2.0), "2.0000000000000000E+00");
        assert_eq!(number(290.6), "2.9060000000000000E+02");
        let mut neutral = made_up();
        neutral.charge = 0.0;
        assert!(matches!(library_entry("K.X.a.0s.0s.ECP.Y", &neutral, "", ""), Err(AimpError::NeutralAimp)));
    }
}
