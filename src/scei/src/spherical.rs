// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! The projection shells of an ion from the spherical average of its SCF orbitals.
//!
//! Per l, over the occupied orbitals i of every spin set (RHF: one set, `n_i = 2`; UHF: alpha and beta, `n_i = 1`,
//! each orbital with its own Fock eigenvalue `eps_i`), and over the components m:
//!
//! ```text
//!     N_l = 1/(2l+1) sum_i n_i       sum_m c_im c_im^T      the averaged density, per component
//!     W_l = 1/(2l+1) sum_i n_i eps_i sum_m c_im c_im^T      the averaged energy-weighted density
//! ```
//!
//! with `c_im` the coefficients of orbital i on the primitives of (l, m). These are the m-averaged l blocks of the
//! density matrices, so they do not depend on how the orbitals mix the components, nor on their order or signs.
//! In the S-orthonormal radial basis (`S_l^{1/2} N_l S_l^{1/2}`), the `n_l` largest eigenvalues `lambda` of `N_l`
//! span the shells, `n_l` the occupied orbitals of dominant l per spin set over 2l+1, rounded up. Within that space,
//! the eigenvectors of `Lambda^{-1/2} V^T W_l V Lambda^{-1/2}` are the radial functions and its eigenvalues their
//! energies; a function's electrons are `(2l+1) u^T Lambda u`. For a spherical ion, `N_l` and `W_l` are diagonal in
//! the same radial orbitals, and this gives them exactly, with their orbital energies and occupations, whatever the
//! occupations (a closed shell, or the open shell of a high-spin UHF ion). Empty orbitals never enter.
//!
//! In a non-spherical environment the averaged density is not exactly whole shells: the components of an l shell
//! differ slightly in their radial shape along different directions, and orbitals of one l take small parts of others.
//! The shells take the leading radial functions with their electrons rounded to whole numbers (the AIMP is a spherical
//! ion of whole shells); the amount rounded away is reported ([`SphericalShells::rounded`]). More than a quarter of an
//! electron from a whole number is an error.
//!
//! A shell whose mean energy is not below zero is an error: its constant `-2 eps` would make the projector attractive.
//!
//! The orthonormal `N_l` is also what the SCEI cycle converges on ([`SphericalDensity`]).
//!
//! Allocation: per call, a handful of `n_exp x n_exp` matrices per l (n_exp the primitives of that l). The call is
//! made once per ion and SCEI cycle, beside the ion's SCF, and returns the shells it builds.

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};
use orbitals::SpinOrbitals;

use crate::basis::{IonBasis, primitive_overlap};
use crate::error::AimpError;
use crate::types::AimpShell;

/// A radial shell's electrons are rounded to the whole number; more than this from one is an error (the shell is
/// genuinely fractional, not a whole shell of a slightly non-spherical ion).
const FRACTIONAL_LIMIT: f64 = 0.25;

/// The ion's spherically averaged density and energy-weighted density, per l, in the S-orthonormal radial basis of that
/// l's primitives, with the number of radial shells each l holds. Both are linear in the ion's density, so a mix of two
/// is the average of their densities (`mixed`).
#[derive(Clone, Debug)]
pub struct SphericalDensity {
    /// Index l; one `n_exp x n_exp` matrix per l of the basis: `N_l`.
    pub blocks: Vec<Matrix<f64>>,
    /// Likewise, `W_l`.
    pub energy_blocks: Vec<Matrix<f64>>,
    /// Per l, its radial shells.
    pub n_shells: Vec<usize>,
}

impl SphericalDensity {
    /// `fraction` of this density and `1 - fraction` of `previous` (of the same basis), with this one's shells.
    pub fn mixed(&self, previous: &SphericalDensity, fraction: f64) -> SphericalDensity {
        let mix = |new: &[Matrix<f64>], old: &[Matrix<f64>]| -> Vec<Matrix<f64>> {
            new.iter()
                .zip(old.iter())
                .map(|(n, o)| {
                    let mut m = n.clone();
                    for (m_col, o_col) in m.iter_mut().zip(o.iter()) {
                        for (x, y) in m_col.iter_mut().zip(o_col.iter()) {
                            *x = fraction * *x + (1.0 - fraction) * y;
                        }
                    }
                    m
                })
                .collect()
        };
        SphericalDensity { blocks: mix(&self.blocks, &previous.blocks), energy_blocks: mix(&self.energy_blocks, &previous.energy_blocks), n_shells: self.n_shells.clone() }
    }

    /// The largest absolute difference of an element between two densities of the same basis.
    pub fn max_difference(&self, other: &SphericalDensity) -> f64 {
        let mut largest = 0.0_f64;
        for (a, b) in self.blocks.iter().zip(other.blocks.iter()) {
            for (a_col, b_col) in a.iter().zip(b.iter()) {
                for (x, y) in a_col.iter().zip(b_col.iter()) {
                    largest = largest.max((x - y).abs());
                }
            }
        }
        largest
    }
}

/// The projection shells and the averaged density they came from.
#[derive(Clone, Debug)]
pub struct SphericalShells {
    /// One per l with occupied shells, in increasing l.
    pub shells: Vec<AimpShell>,
    /// The averaged density they came from.
    pub density: SphericalDensity,
    /// The electrons in the shells.
    pub n_electrons: f64,
    /// The largest amount by which a shell's electrons were rounded to the whole number: the part of the averaged
    /// density outside the whole shells, a measure of how far the ion is from spherical.
    pub rounded: f64,
}

/// The shells of the occupied orbitals of `spin_sets` (one set for a restricted solve, two for an unrestricted one)
/// in `basis`.
pub fn spherical_shells(basis: &IonBasis, spin_sets: &[&SpinOrbitals]) -> Result<SphericalShells, AimpError> {
    shells_of(basis, spherical_density(basis, spin_sets)?)
}

/// The averaged densities `N_l` and `W_l` of the occupied orbitals of `spin_sets` in `basis`, and each l's shells.
pub fn spherical_density(basis: &IonBasis, spin_sets: &[&SpinOrbitals]) -> Result<SphericalDensity, AimpError> {
    for set in spin_sets.iter() {
        if set.orbitals.rows() != basis.n_functions() {
            return Err(AimpError::OrbitalRows { expected: basis.n_functions(), found: set.orbitals.rows() });
        }
    }

    // The orbitals of dominant l, per spin set and l.
    let n_l = basis.n_l();
    let mut dominant = vec![vec![0usize; n_l]; spin_sets.len()];
    let mut weights = vec![0.0; n_l];
    for (counts, set) in dominant.iter_mut().zip(spin_sets.iter()) {
        for (orbital, occupation) in set.orbitals.iter().zip(set.occupations.iter()) {
            if *occupation > 0.0 {
                counts[dominant_l(orbital, basis, &mut weights)] += 1;
            }
        }
    }

    let mut blocks = Vec::with_capacity(n_l);
    let mut energy_blocks = Vec::with_capacity(n_l);
    let mut n_shells = Vec::with_capacity(n_l);
    for l in 0..n_l {
        let exponents = basis.exponents(l);
        let (n_exp, n_components) = (exponents.len(), 2 * l + 1);

        // N_l and W_l over the primitives.
        let mut density = Matrix::<f64>::new(n_exp, n_exp);
        let mut energy_density = Matrix::<f64>::new(n_exp, n_exp);
        let mut radial = Matrix::<f64>::new(n_exp, n_components);
        for set in spin_sets.iter() {
            for (orbital, (occupation, energy)) in set.orbitals.iter().zip(set.occupations.iter().zip(set.energies.iter())) {
                if *occupation <= 0.0 {
                    continue;
                }
                scatter_radial(orbital, basis, l, &mut radial);
                let weight = occupation / n_components as f64;
                let radial_t = radial.view_transposed();
                radial.matmul_scaled_prealloc(&radial_t, &mut density, weight, 1.0);
                radial.matmul_scaled_prealloc(&radial_t, &mut energy_density, weight * energy, 1.0);
            }
        }

        // To the S-orthonormal radial basis.
        let (overlap_sqrt, _) = radial_overlap(exponents, l).symmetric_sqrt_and_inverse_sqrt();
        blocks.push(density.congruence_transform(&overlap_sqrt));
        energy_blocks.push(energy_density.congruence_transform(&overlap_sqrt));
        n_shells.push(dominant.iter().map(|counts| counts[l].div_ceil(n_components)).max().unwrap_or(0));
    }
    Ok(SphericalDensity { blocks, energy_blocks, n_shells })
}

/// The shells of an averaged density (`spherical_density`, or a mix of two) in `basis`.
pub fn shells_of(basis: &IonBasis, density: SphericalDensity) -> Result<SphericalShells, AimpError> {
    let mut shells = Vec::new();
    let mut rounded = 0.0_f64;
    for (l, ((n, w), &n_shells)) in density.blocks.iter().zip(density.energy_blocks.iter()).zip(density.n_shells.iter()).enumerate() {
        if n_shells > 0 {
            let exponents = basis.exponents(l);
            let (_, overlap_inverse_sqrt) = radial_overlap(exponents, l).symmetric_sqrt_and_inverse_sqrt();
            let (shell, shell_rounded) = shells_of_l(l, exponents, n, w, &overlap_inverse_sqrt, n_shells)?;
            shells.push(shell);
            rounded = rounded.max(shell_rounded);
        }
    }
    let n_electrons = shells.iter().flat_map(|shell| shell.occupations.iter()).sum();
    Ok(SphericalShells { shells, density, n_electrons, rounded })
}

// The n_shells radial functions of l from the orthonormal N_l and W_l: see the module comment.
fn shells_of_l(
    l: usize,
    exponents: &[f64],
    density: &Matrix<f64>,
    energy_density: &Matrix<f64>,
    overlap_inverse_sqrt: &Matrix<f64>,
    n_shells: usize,
) -> Result<(AimpShell, f64), AimpError> {
    let n_exp = exponents.len();
    let n_components = (2 * l + 1) as f64;

    // The shells' space: the n_shells largest eigenvalues (ascending order).
    let (eigenvalues, vectors) = density.eigenvectors();
    let lambda = &eigenvalues[n_exp - n_shells..];
    if let Some(smallest) = lambda.iter().copied().find(|value| *value * n_components < 1.0 - FRACTIONAL_LIMIT) {
        return Err(AimpError::FractionalOccupation { l, occupation: smallest * n_components });
    }
    let occupied = vectors.view_columns(n_exp - n_shells..n_exp);

    // Lambda^{-1/2} V^T W V Lambda^{-1/2}.
    let mut energies = energy_density.congruence_transform(&occupied);
    for (col, lambda_k) in energies.iter_mut().zip(lambda.iter()) {
        for (value, lambda_j) in col.iter_mut().zip(lambda.iter()) {
            *value /= (lambda_j * lambda_k).sqrt();
        }
    }
    let (orbital_energies, rotation) = energies.eigenvectors();
    // Ascending: the highest is the last.
    if let Some(&energy) = orbital_energies.last().filter(|energy| **energy >= 0.0) {
        return Err(AimpError::UnboundShell { l, energy });
    }

    // Each function's electrons, (2l+1) u^T Lambda u, rounded to the whole number.
    let mut occupations = Vec::with_capacity(n_shells);
    let mut rounded = 0.0_f64;
    for u in rotation.iter() {
        let occupation = n_components * u.iter().zip(lambda.iter()).map(|(u_j, lambda_j)| u_j * u_j * lambda_j).sum::<f64>();
        let whole = occupation.round();
        if (occupation - whole).abs() > FRACTIONAL_LIMIT {
            return Err(AimpError::FractionalOccupation { l, occupation });
        }
        rounded = rounded.max((occupation - whole).abs());
        occupations.push(whole);
    }

    // Back to the primitives, the largest coefficient of each function positive.
    let mut coefficients = overlap_inverse_sqrt.matmul(&occupied.matmul(&rotation));
    for col in coefficients.iter_mut() {
        let largest = col.iter().fold(0.0_f64, |largest, c| if c.abs() > largest.abs() { *c } else { largest });
        if largest < 0.0 {
            col.iter_mut().for_each(|c| *c = -*c);
        }
    }

    Ok((AimpShell { l, exponents: exponents.to_vec(), coefficients, orbital_energies: orbital_energies.to_vec(), occupations }, rounded))
}

// The l whose functions carry the largest part of the orbital's coefficients (squared).
fn dominant_l(orbital: &[f64], basis: &IonBasis, weights: &mut [f64]) -> usize {
    weights.fill(0.0);
    for (c, function) in orbital.iter().zip(basis.functions().iter()) {
        weights[function.l] += c * c;
    }
    weights.iter().enumerate().fold((0, f64::MIN), |best, (l, w)| if *w > best.1 { (l, *w) } else { best }).0
}

// The l part of an orbital as an exponent x component matrix: a scatter through the basis' index table.
fn scatter_radial(orbital: &[f64], basis: &IonBasis, l: usize, radial: &mut Matrix<f64>) {
    for (c, function) in orbital.iter().zip(basis.functions().iter()) {
        if function.l == l {
            radial[(function.radial, function.component)] = *c;
        }
    }
}

/// The overlap of the normalized primitives of one l.
pub fn radial_overlap(exponents: &[f64], l: usize) -> Matrix<f64> {
    let mut overlap = Matrix::<f64>::new(exponents.len(), exponents.len());
    for (col, b) in overlap.iter_mut().zip(exponents.iter()) {
        for (s, a) in col.iter_mut().zip(exponents.iter()) {
            *s = primitive_overlap(*a, *b, l);
        }
    }
    overlap
}

#[cfg(test)]
mod tests {
    use super::*;

    // Primitive coefficients of radial functions orthonormal in the S metric of `exponents`.
    fn radial_orbitals(exponents: &[f64], l: usize, seeds: &[f64]) -> Matrix<f64> {
        let n = exponents.len();
        let (_, inverse_sqrt) = radial_overlap(exponents, l).symmetric_sqrt_and_inverse_sqrt();
        // Orthonormal columns of a fixed non-trivial matrix in the orthonormal basis, by Gram-Schmidt.
        let mut q = Matrix::<f64>::new(n, seeds.len());
        for (k, col) in q.iter_mut().enumerate() {
            for (j, v) in col.iter_mut().enumerate() {
                *v = (seeds[k] * (j as f64 + 1.0)).sin() + if j == k { 2.0 } else { 0.0 };
            }
        }
        for k in 0..seeds.len() {
            for i in 0..k {
                let dot: f64 = q.get_col(i).iter().zip(q.get_col(k).iter()).map(|(a, b)| a * b).sum();
                let qi = q.get_col(i).to_vec();
                q.get_col_mut(k).iter_mut().zip(qi.iter()).for_each(|(v, a)| *v -= dot * a);
            }
            let norm = q.get_col(k).iter().map(|v| v * v).sum::<f64>().sqrt();
            q.get_col_mut(k).iter_mut().for_each(|v| *v /= norm);
        }
        inverse_sqrt.matmul(&q)
    }

    // A spherical ion: s and p primitives; two s shells and one p shell, given as orbitals whose p components are
    // mixed by a rotation (so no orbital is a pure m), with energies; occupations per spin set.
    struct Ion {
        basis: IonBasis,
        s: Matrix<f64>,
        p: Matrix<f64>,
    }

    fn ion() -> Ion {
        let basis = IonBasis::from_exponents(vec![vec![900.0, 120.0, 30.0, 8.0, 2.0, 0.6, 0.15], vec![40.0, 9.0, 2.5, 0.7, 0.2]]);
        let s = radial_orbitals(basis.exponents(0), 0, &[0.3, 1.7]);
        let p = radial_orbitals(basis.exponents(1), 1, &[0.9]);
        Ion { basis, s, p }
    }

    // Orbitals in the basis' order (l, exponent, component): the s shells, then the p shell's three components
    // rotated by `rotation` (columns), each with an occupation and energy.
    fn orbitals(ion: &Ion, rotation: &[[f64; 3]; 3], occupations: [f64; 5], energies: [f64; 5]) -> SpinOrbitals {
        let n = ion.basis.n_functions();
        let mut c = Matrix::<f64>::new(n, 5);
        let n_s = ion.basis.exponents(0).len();
        for k in 0..2 {
            for j in 0..n_s {
                c[(j, k)] = ion.s[(j, k)];
            }
        }
        for (k, column) in rotation.iter().enumerate() {
            for j in 0..ion.basis.exponents(1).len() {
                for (m, r) in column.iter().enumerate() {
                    c[(n_s + 3 * j + m, 2 + k)] = ion.p[(j, 0)] * r;
                }
            }
        }
        SpinOrbitals { orbitals: c, occupations: occupations.into(), energies: energies.into(), labels: None }
    }

    fn rotation() -> [[f64; 3]; 3] {
        let (a, b) = (0.7_f64, 0.4_f64);
        // Rotation about z by a, then about x by b: orthonormal columns.
        [
            [a.cos(), a.sin() * b.cos(), a.sin() * b.sin()],
            [-a.sin(), a.cos() * b.cos(), a.cos() * b.sin()],
            [0.0, -b.sin(), b.cos()],
        ]
    }

    fn same_function(a: &[f64], b: &[f64]) -> bool {
        let sign = if a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
        a.iter().zip(b.iter()).all(|(x, y)| (x - sign * y).abs() < 1e-10)
    }

    #[test]
    fn a_closed_shell_ion_gives_its_orbitals_energies_and_occupations() {
        let ion = ion();
        let set = orbitals(&ion, &rotation(), [2.0; 5], [-40.0, -3.0, -2.0, -2.0, -2.0]);
        let result = spherical_shells(&ion.basis, &[&set]).unwrap();
        assert_eq!(result.shells.len(), 2);
        let (s, p) = (&result.shells[0], &result.shells[1]);
        assert_eq!(s.occupations, vec![2.0, 2.0]);
        assert_eq!(p.occupations, vec![6.0]);
        assert!((s.orbital_energies[0] + 40.0).abs() < 1e-10 && (s.orbital_energies[1] + 3.0).abs() < 1e-10);
        assert!((p.orbital_energies[0] + 2.0).abs() < 1e-10);
        assert!(same_function(s.coefficients.get_col(0), ion.s.get_col(0)));
        assert!(same_function(s.coefficients.get_col(1), ion.s.get_col(1)));
        assert!(same_function(p.coefficients.get_col(0), ion.p.get_col(0)));
        assert!((result.n_electrons - 10.0).abs() < 1e-12);
        assert!(result.rounded < 1e-10);
        // The radial functions come out S-orthonormal from the eigenvectors, with no orthonormalization step.
        for shell in result.shells.iter() {
            let gram = radial_overlap(&shell.exponents, shell.l).congruence_transform(&shell.coefficients);
            for (j, col) in gram.iter().enumerate() {
                for (i, value) in col.iter().enumerate() {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((value - expected).abs() < 1e-10, "l = {}: <{i}|{j}> = {value}", shell.l);
                }
            }
        }
    }

    #[test]
    fn a_mix_of_densities_is_their_average() {
        let ion = ion();
        let a = spherical_density(&ion.basis, &[&orbitals(&ion, &rotation(), [2.0; 5], [-40.0, -3.0, -2.0, -2.0, -2.0])]).unwrap();
        let b = spherical_density(&ion.basis, &[&orbitals(&ion, &rotation(), [2.0; 5], [-41.0, -3.5, -2.2, -2.2, -2.2])]).unwrap();
        assert!(a.mixed(&b, 1.0).max_difference(&a) < 1e-15);
        assert!(a.mixed(&b, 0.0).max_difference(&b) < 1e-15);
        // Same orbitals, other energies: the mix's shells carry the mean energies.
        let half = shells_of(&ion.basis, a.mixed(&b, 0.5)).unwrap();
        assert!((half.shells[0].orbital_energies[0] + 40.5).abs() < 1e-10);
        assert!((half.shells[1].orbital_energies[0] + 2.1).abs() < 1e-10);
    }

    #[test]
    fn an_unbound_shell_is_refused() {
        let ion = ion();
        let set = orbitals(&ion, &rotation(), [2.0; 5], [-40.0, -3.0, 0.1, 0.1, 0.1]);
        assert!(matches!(spherical_shells(&ion.basis, &[&set]), Err(AimpError::UnboundShell { l: 1, .. })));
    }

    #[test]
    fn the_average_does_not_depend_on_how_the_components_mix() {
        let ion = ion();
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let a = spherical_shells(&ion.basis, &[&orbitals(&ion, &identity, [2.0; 5], [-40.0, -3.0, -2.0, -2.0, -2.0])]).unwrap();
        let b = spherical_shells(&ion.basis, &[&orbitals(&ion, &rotation(), [2.0; 5], [-40.0, -3.0, -2.0, -2.0, -2.0])]).unwrap();
        assert!(a.density.max_difference(&b.density) < 1e-12);
        for (x, y) in a.shells.iter().zip(b.shells.iter()) {
            for (cx, cy) in x.coefficients.iter().zip(y.coefficients.iter()) {
                assert!(same_function(cx, cy));
            }
        }
    }

    #[test]
    fn an_ion_s_aimp_holds_its_charge_and_cites_the_method() {
        let ion = ion();
        let set = orbitals(&ion, &rotation(), [2.0; 5], [-40.0, -3.0, -2.0, -2.0, -2.0]);
        let fit = crate::ScreenedCoulombFit::new(crate::ScreenedCoulombSettings::default());
        let crate::IonAimp { aimp, density, .. } = crate::ion_aimp(&ion.basis, &[&set], 1.0, &fit, crate::CoulombFit::Scan(20), None, 1.0).unwrap();
        assert_eq!(density.blocks.len(), 2);
        assert!((aimp.screened_coulomb.coefficients.iter().sum::<f64>() + 10.0).abs() < 1e-10);
        let cited = instrumentation::citations();
        for doi in ["10.1063/1.1675720", "10.1063/1.452111", "10.1063/1.455549", "10.1016/j.chemphys.2022.111549", "10.1016/0009-2614(85)80543-1"] {
            assert!(cited.iter().any(|record| record.reference.doi() == Some(doi)), "{doi} not cited");
        }
        assert!(cited.iter().any(|record| record.topics.iter().any(|topic| topic == "Embedding AIMPs (SCEI)") && record.reference.doi().is_none()));
        let reduced = crate::reduced(&aimp, &fit);
        assert!(reduced.screened_coulomb.exponents.len() <= aimp.screened_coulomb.exponents.len());
    }

    #[test]
    fn an_open_shell_takes_the_mean_energy_of_its_electrons_only() {
        // UHF, p^2 in alpha (two of the three p components), beta p empty: one p shell with 2 electrons whose energy
        // is the mean of the two occupied alpha energies. The empty p orbital's energy never enters.
        let ion = ion();
        let alpha = orbitals(&ion, &rotation(), [1.0, 1.0, 1.0, 1.0, 0.0], [-40.0, -3.0, -1.0, -1.5, 5.0]);
        let beta = orbitals(&ion, &rotation(), [1.0, 1.0, 0.0, 0.0, 0.0], [-39.0, -2.5, 2.0, 2.0, 2.0]);
        let result = spherical_shells(&ion.basis, &[&alpha, &beta]).unwrap();
        let (s, p) = (&result.shells[0], &result.shells[1]);
        assert_eq!(s.occupations, vec![2.0, 2.0]);
        assert!((s.orbital_energies[0] + 39.5).abs() < 1e-10 && (s.orbital_energies[1] + 2.75).abs() < 1e-10);
        assert_eq!(p.occupations, vec![2.0]);
        assert!((p.orbital_energies[0] + 1.25).abs() < 1e-10);
        assert!((result.n_electrons - 6.0).abs() < 1e-12);
    }
}
