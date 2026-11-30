// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! Atomic radii for LoProp's charge-flow weights: the Bragg-Slater radii (J. C. Slater, J. Chem. Phys. 41, 3199
//! (1964), completed by A. D. Becke, J. Chem. Phys. 88, 2547 (1988)) of the free atoms, and Shannon's effective ionic
//! radii (R. D. Shannon, Acta Cryst. A32, 751 (1976)) of an ion by its charge, coordination and spin. Bohr.

use std::sync::OnceLock;

/// The default exponent of the charge-flow weights with either kind of radii.
pub const DEFAULT_EXPONENT: f64 = 7.1421297;

/// Which radii the charge-flow weights take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadiiKind {
    BraggSlater,
    Shannon,
}

impl RadiiKind {
    /// `bragg-slater` or `shannon`, in any case.
    pub fn parse(value: &str) -> Option<RadiiKind> {
        match value.to_lowercase().as_str() {
            "bragg-slater" => Some(RadiiKind::BraggSlater),
            "shannon" => Some(RadiiKind::Shannon),
            _ => None,
        }
    }

    /// The radii's name, for the report.
    pub fn name(self) -> &'static str {
        match self {
            RadiiKind::BraggSlater => "Bragg-Slater",
            RadiiKind::Shannon => "Shannon (ionic)",
        }
    }
}

/// The Bragg-Slater radius of element `z`.
pub fn bragg_slater(z: u8) -> Result<f64, String> {
    match constants::BRAGG_RADII.get(z as usize) {
        Some(&r) if z > 0 => Ok(r),
        _ => Err(format!("no Bragg-Slater radius for Z = {z}")),
    }
}

/// An ion's spin, where Shannon's table distinguishes high- and low-spin radii.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    High,
    Low,
}

/// One row of Shannon's table: element, charge, coordination (its Roman numeral with any suffix), spin, ionic radius
/// in Angstrom.
struct Row {
    z: u8,
    charge: i32,
    coordination: String,
    spin: Option<Spin>,
    ionic: f64,
}

const SHANNON_TABLE: &str = include_str!("../data/shannon_radii.csv");

fn shannon_rows() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| {
        SHANNON_TABLE
            .lines()
            .filter(|line| !line.starts_with('#') && !line.starts_with("element,") && !line.trim().is_empty())
            .map(|line| {
                let f: Vec<&str> = line.split(',').collect();
                let z = constants::ELEMENT_SYMBOLS.iter().position(|s| *s == f[0]).unwrap_or_else(|| panic!("Shannon's table: unknown element {}", f[0]));
                let spin = match f[3] {
                    "high" => Some(Spin::High),
                    "low" => Some(Spin::Low),
                    _ => None,
                };
                Row { z: z as u8, charge: f[1].parse().expect("Shannon's table: a charge"), coordination: f[2].to_string(), spin, ionic: f[5].parse().expect("Shannon's table: an ionic radius") }
            })
            .collect()
    })
}

/// The table's geometry suffixes: square planar, pyramidal.
const SUFFIXES: [&str; 2] = ["SQ", "PY"];

const ROMAN: [&str; 15] = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV"];

/// Shannon's effective ionic radius of element `z` with `charge`, `coordination` neighbours and, where the table
/// distinguishes them, `spin`. The table's coordination of that number without a suffix; else its one suffixed form
/// (square planar, pyramidal); an error when the table has none, or several and no plain one, or both spins and
/// `spin` is `None`.
pub fn shannon(z: u8, charge: i32, coordination: usize, spin: Option<Spin>) -> Result<f64, String> {
    let element = constants::ELEMENT_SYMBOLS.get(z as usize).copied().unwrap_or("?");
    let ion = format!("{element}{charge:+}");
    let numeral = ROMAN.get(coordination).copied().filter(|n| !n.is_empty()).ok_or_else(|| format!("{ion}: no Shannon radius for coordination {coordination}"))?;
    let of_ion: Vec<&Row> = shannon_rows().iter().filter(|r| r.z == z && r.charge == charge).collect();
    if of_ion.is_empty() {
        return Err(format!("{ion}: not in Shannon's table"));
    }
    let available = || of_ion.iter().map(|r| r.coordination.as_str()).collect::<Vec<_>>().join(", ");
    let plain: Vec<&&Row> = of_ion.iter().filter(|r| r.coordination == numeral).collect();
    let rows: Vec<&&Row> = if !plain.is_empty() {
        plain
    } else {
        let suffixed: Vec<&&Row> = of_ion.iter().filter(|r| SUFFIXES.iter().any(|s| r.coordination.strip_prefix(numeral) == Some(s))).collect();
        let forms: std::collections::BTreeSet<&str> = suffixed.iter().map(|r| r.coordination.as_str()).collect();
        if forms.len() != 1 {
            return Err(format!("{ion}: Shannon's table has no single radius for coordination {numeral} (it has {})", available()));
        }
        suffixed
    };
    match rows.as_slice() {
        [only] => Ok(only.ionic * constants::ANGSTROM2AU),
        several => {
            let wanted = spin.ok_or_else(|| format!("{ion} in coordination {numeral}: Shannon's table has high- and low-spin radii; the spin is needed"))?;
            several.iter().find(|r| r.spin == Some(wanted)).map(|r| r.ionic * constants::ANGSTROM2AU).ok_or_else(|| format!("{ion} in coordination {numeral}: no {wanted:?}-spin radius in Shannon's table"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn angstrom(r: f64) -> f64 {
        r / constants::ANGSTROM2AU
    }

    /// Values of Shannon's table read back (Angstrom): plain coordinations, both spins, a suffixed form taken when it
    /// is the only one, and the errors.
    #[test]
    fn shannon_radii_are_read_by_charge_coordination_and_spin() {
        let close = |r: f64, expected: f64| (angstrom(r) - expected).abs() < 1e-12;
        assert!(close(shannon(8, -2, 6, None).unwrap(), 1.40));
        assert!(close(shannon(12, 2, 6, None).unwrap(), 0.72));
        assert!(close(shannon(22, 4, 6, None).unwrap(), 0.605));
        assert!(close(shannon(26, 2, 6, Some(Spin::High)).unwrap(), 0.78));
        assert!(close(shannon(26, 2, 6, Some(Spin::Low)).unwrap(), 0.61));
        assert!(shannon(26, 2, 6, None).unwrap_err().contains("spin is needed"));
        // Cu2+ has IV and IVSQ: the plain one. Pd2+ has IVSQ only.
        assert!(close(shannon(29, 2, 4, None).unwrap(), 0.57));
        assert!(close(shannon(46, 2, 4, None).unwrap(), 0.64));
        assert!(shannon(12, 2, 13, None).unwrap_err().contains("XIII"));
        assert!(shannon(12, 3, 6, None).unwrap_err().contains("not in Shannon's table"));
        assert!(shannon(8, -2, 5, None).unwrap_err().contains("no single radius"));
    }

    #[test]
    fn bragg_slater_radii_are_the_constants() {
        assert!((angstrom(bragg_slater(12).unwrap()) - 1.50).abs() < 1e-6);
        assert!((angstrom(bragg_slater(8).unwrap()) - 0.60).abs() < 1e-6);
        assert!(bragg_slater(0).is_err());
    }
}
