// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// E2[DIAGONAL]: the CASPT2 second-order energy with the couplings between cases dropped, case by case. In
// pseudocanonical orbitals each case's block of F - E0 is, per external index set, `F_case + (Delta_ext - f1) S_case`
// (fock_block.rs; E0 = 2 sum_k e_k + f1 cancels the inactive sum). In the case's orthonormal basis X,
// `X^T F_case X = W diag(e) W^T`, so with `w = (X W)^T V` per external set,
//
//   E2_case = - sum_ext sum_k w_k^2 / (e_k + Delta_ext - f1).
//
// Once per state; it allocates per case.

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};

use crate::cases::Case;
use crate::densities::Densities;
use crate::fock_block::{external_energy, fock_block, FockContractions};
use crate::integrals::IntegralClasses;
use crate::orthonormal::{orthonormal_basis, LinearDependence};
use crate::overlap::overlap;
use crate::rhs::rhs;

/// E2 per case with the couplings between cases dropped, for the densities `d` (fock4 computed with the diagonal
/// active f), the integral classes `g`, and the pseudocanonical orbital energies `energies` over the correlated
/// orbitals (inactive, active, secondary). `cut`: the linear-dependence cut (`orthonormal`). The standard H0: no IPEA
/// shift, no level shift (`caspt2` reports `E2[DIAGONAL]` with them).
pub fn e2_diagonal(d: &Densities, g: &IntegralClasses, energies: &[f64], cut: &LinearDependence) -> Vec<(Case, f64)> {
    let (ni, na) = (g.inactive, g.active);
    let (inactive, rest) = energies.split_at(ni);
    let (active, secondary) = rest.split_at(na);
    let c = FockContractions::new(d, active);
    Case::ALL
        .iter()
        .map(|&case| {
            let (m, externals) = (case.label_count(na), case.external_count(ni, g.secondary));
            if m == 0 || externals == 0 {
                return (case, 0.0);
            }
            let mut s = Matrix::<f64>::new(m, m);
            overlap(case, d, &mut s.view_mut());
            let (x, _) = orthonormal_basis(&s, cut);
            if x.cols() == 0 {
                return (case, 0.0);
            }
            let mut v = Matrix::<f64>::new(m, externals);
            rhs(case, d, g, &s.view(), 0..externals, &mut v.view_mut());
            let mut f = Matrix::<f64>::new(m, m);
            fock_block(case, d, &c, 0.0, &mut f.view_mut());
            let (e, w) = x.view_transposed().matmul(&f.matmul(&x)).eigenvectors();
            let xw = x.matmul(&w);
            let projected = xw.view_transposed().matmul(&v);
            let energy = projected
                .iter()
                .zip(case.external_sets(ni, g.secondary))
                .map(|(column, external)| {
                    let shift = external_energy(case, external, inactive, secondary) - c.f1;
                    column.iter().zip(e.iter()).map(|(w, e)| -w * w / (e + shift)).sum::<f64>()
                })
                .sum();
            (case, energy)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array6d::{Array6DTrait, Array6DTraitMut};
    use ci::ic_reference::{ic_energies, IcEnergies, Orbitals, Problem};
    use ci::CiSpace;

    use super::*;
    use crate::pseudocanonical::pseudocanonical;
    use crate::test_support::{cas_state, inactive_fock, rotate, separated_hamiltonian};

    /// The whole chain against the brute-force oracle: a CASCI root of a random Hamiltonian with separated spaces, its
    /// Fock matrix, pseudocanonical orbitals, then densities, F4, integral classes and E2 per case; summed per class
    /// (holes, particles), equal to the oracle's `E2[DIAGONAL]` in the same orbitals. A singlet, a doublet and a
    /// triplet.
    #[test]
    fn e2_diagonal_matches_the_brute_force_reference() {
        for (ni, na, ns, n_alpha, n_beta, seed) in [(2, 2, 2, 1, 1, 61), (1, 3, 2, 2, 1, 62), (2, 3, 2, 2, 0, 63)] {
            let n = ni + na + ns;
            let label = format!("{ni} inactive, CAS({}, {na}) 2S = {}, {ns} secondary", n_alpha + n_beta, n_alpha - n_beta);
            let (h0, eri0) = separated_hamiltonian([ni, na, ns], seed);
            let (_, _, _, f0) = cas_state(&h0, &eri0, [ni, na, ns], n_alpha, n_beta);
            let (h, eri) = rotate(&h0, &eri0, &pseudocanonical(&f0, [ni, na, ns]).rotation);
            let (mut d, active, c, f) = cas_state(&h, &eri, [ni, na, ns], n_alpha, n_beta);
            let energies: Vec<f64> = (0..n).map(|p| f[(p, p)]).collect();
            let mut f_active = Matrix::<f64>::new(na, na);
            for t in 0..na {
                f_active[(t, t)] = energies[ni + t];
            }
            d.fock4.get_data_mut().copy_from_slice(active.rdm3(&c, &c, Some(&f_active)).get_data());
            let g = IntegralClasses::from_dense(ni, na, ns, inactive_fock(&h, &eri, ni), &eri);
            let ours = e2_diagonal(&d, &g, &energies, &LinearDependence::default());

            let space = CiSpace::cas(n_alpha + n_beta, na, n_alpha - n_beta + 1).unwrap();
            let orbitals = Orbitals { inactive: ni, active: na, secondary: ns };
            let oracle = ic_energies(&Problem { core: 0.0, h: &h, eri: &eri, orbitals, space: &space, root: 0 });
            for (class, expected) in &oracle.caspt2_diagonal {
                let sum: f64 = ours.iter().filter(|(case, _)| case.external() == (class.holes, class.particles)).map(|(_, e)| e).sum();
                assert!((sum - expected).abs() < 1e-9, "{label}: {class:?}: ours {sum}, brute force {expected}; per case {ours:?}");
            }
            let total: f64 = ours.iter().map(|(_, e)| e).sum();
            assert!((total - IcEnergies::total(&oracle.caspt2_diagonal)).abs() < 1e-9, "{label}: total");
        }
    }
}
