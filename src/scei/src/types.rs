// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};

/// The projection shells of one l: radial functions over the primitives of that l, each with the mean orbital energy
/// of its electrons and their number.
#[derive(Clone, Debug)]
pub struct AimpShell {
    /// The angular momentum.
    pub l: usize,
    /// The primitive exponents (normalized primitives `r^l exp(-z r^2)`).
    pub exponents: Vec<f64>,
    /// Exponents x radial functions; each function normalized, all orthogonal, the largest coefficient positive.
    pub coefficients: Matrix<f64>,
    /// Per radial function: the occupation-weighted mean orbital energy of its electrons.
    pub orbital_energies: Vec<f64>,
    /// Per radial function: its electrons, at most `2 (2l + 1)`.
    pub occupations: Vec<f64>,
}

impl AimpShell {
    /// The projection constants as the library file holds them, `-2 eps`. The reader weights each by its shell's
    /// occupied fraction, `occupation / (2 (2l + 1))`, so a partly filled shell is shifted by that fraction of
    /// Huzinaga's constant and a closed one by all of it.
    pub fn projection_constants(&self) -> impl Iterator<Item = f64> + '_ {
        self.orbital_energies.iter().map(|e| -2.0 * e)
    }
}

/// The screened Coulomb potential the AIMP's electrons and nucleus add to the bare `-charge / r`, as felt by an
/// electron: `sum_k c_k exp(-z_k r^2) / r`, with `sum_k c_k = -n_electrons`. Exponents in descending order.
#[derive(Clone, Debug)]
pub struct ScreenedCoulomb {
    /// The exponents, descending.
    pub exponents: Vec<f64>,
    /// The coefficients `c_k`.
    pub coefficients: Vec<f64>,
    /// The weighted root-mean-square deviation of the fit from its target.
    pub rmsd: f64,
}

/// An embedding AIMP: the ion's charge (the bare Coulomb term), its screened Coulomb terms and its projection shells
/// (from which Ädelsten also makes its exchange).
#[derive(Clone, Debug)]
pub struct Aimp {
    /// The ion's charge, the bare Coulomb term's.
    pub charge: f64,
    /// The screened Coulomb terms.
    pub screened_coulomb: ScreenedCoulomb,
    /// The projection shells, one per l.
    pub shells: Vec<AimpShell>,
}

impl Aimp {
    /// The AIMP as a list of numbers (counts included, exactly representable), for a broadcast between ranks:
    /// charge; the screened Coulomb terms (count, exponents, coefficients, RMSD); the shells (count; per shell l, the
    /// counts of exponents and functions, the exponents, the coefficients column by column, the orbital energies, the
    /// occupations).
    pub fn to_numbers(&self) -> Vec<f64> {
        let sc = &self.screened_coulomb;
        let mut out = vec![self.charge, sc.exponents.len() as f64];
        out.extend_from_slice(&sc.exponents);
        out.extend_from_slice(&sc.coefficients);
        out.push(sc.rmsd);
        out.push(self.shells.len() as f64);
        for shell in self.shells.iter() {
            out.extend([shell.l as f64, shell.exponents.len() as f64, shell.coefficients.cols() as f64]);
            out.extend_from_slice(&shell.exponents);
            for col in shell.coefficients.iter() {
                out.extend_from_slice(col);
            }
            out.extend_from_slice(&shell.orbital_energies);
            out.extend_from_slice(&shell.occupations);
        }
        out
    }

    /// The AIMP of `to_numbers`.
    pub fn from_numbers(numbers: &[f64]) -> Aimp {
        let mut at = 0;
        let mut take = |n: usize| {
            let part = &numbers[at..at + n];
            at += n;
            part
        };
        let charge = take(1)[0];
        let n_terms = take(1)[0] as usize;
        let exponents = take(n_terms).to_vec();
        let coefficients = take(n_terms).to_vec();
        let rmsd = take(1)[0];
        let n_shells = take(1)[0] as usize;
        let mut shells = Vec::with_capacity(n_shells);
        for _ in 0..n_shells {
            let head = take(3);
            let (l, n_exp, n_fun) = (head[0] as usize, head[1] as usize, head[2] as usize);
            let exponents = take(n_exp).to_vec();
            let mut matrix = Matrix::<f64>::new(n_exp, n_fun);
            for col in matrix.iter_mut() {
                col.copy_from_slice(take(n_exp));
            }
            let orbital_energies = take(n_fun).to_vec();
            let occupations = take(n_fun).to_vec();
            shells.push(AimpShell { l, exponents, coefficients: matrix, orbital_energies, occupations });
        }
        Aimp { charge, screened_coulomb: ScreenedCoulomb { exponents, coefficients, rmsd }, shells }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_aimp_survives_its_numbers() {
        let mut coefficients = Matrix::<f64>::new(3, 2);
        for (k, col) in coefficients.iter_mut().enumerate() {
            for (j, c) in col.iter_mut().enumerate() {
                *c = 0.1 * (j + 3 * k) as f64 - 0.25;
            }
        }
        let aimp = Aimp {
            charge: -2.0,
            screened_coulomb: ScreenedCoulomb { exponents: vec![30.0, 2.0, 0.1], coefficients: vec![-4.0, -3.5, -2.5], rmsd: 1e-4 },
            shells: vec![AimpShell { l: 1, exponents: vec![9.0, 1.5, 0.3], coefficients, orbital_energies: vec![-20.0, -0.4], occupations: vec![6.0, 4.0] }],
        };
        let back = Aimp::from_numbers(&aimp.to_numbers());
        assert_eq!(back.charge, aimp.charge);
        assert_eq!(back.screened_coulomb.exponents, aimp.screened_coulomb.exponents);
        assert_eq!(back.screened_coulomb.coefficients, aimp.screened_coulomb.coefficients);
        assert_eq!(back.screened_coulomb.rmsd, aimp.screened_coulomb.rmsd);
        let (a, b) = (&aimp.shells[0], &back.shells[0]);
        assert_eq!((a.l, &a.exponents, &a.orbital_energies, &a.occupations), (b.l, &b.exponents, &b.orbital_energies, &b.occupations));
        assert_eq!(a.coefficients.get_data(), b.coefficients.get_data());
    }
}
