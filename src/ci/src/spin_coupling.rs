// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Spin coupling between states of different spin: the reduced matrix elements of the one-electron triplet operator,
// from which every M_s pair follows by Wigner-Eckart, as spin-orbit coupling needs them. Both states are taken at a
// common M_s, where they share one determinant sector, and the T_0 component `E^alpha_tu - E^beta_tu` there, which
// stays inside the sector; the reduced element is that over the Clebsch-Gordan coefficient. At M = min(S, S') the
// coefficient is non-zero whenever the reduced element can be. CSF vectors are expanded at any M_s; determinant vectors
// are carried there by S+ or S- (`DeterminantEngine::into_ms`).
//
// Convention: `<S M| E^alpha_tu - E^beta_tu |S' M> = <S' M; 1 0 | S M> R_tu`, Condon-Shortley Clebsch-Gordan
// coefficients, no further factor. Then for one spin (S = S', M = S): `R = sqrt((S + 1)/S) x` the spin density at
// M_s = S.

use aedelsten::arrays::matrix::{MatrixMathMut, MatrixTraitMut, MatrixViewMut};

use crate::csf::CsfHamiltonian;
use crate::determinant::DeterminantHamiltonian;
use crate::{CiHamiltonian, CiSpace};

/// `<j1 m; 1 0 | J m>` (Condon-Shortley), all in doubled units: `two_j1 = 2 j1`, `two_m = 2 m`, `two_j = 2 J`. Zero
/// unless `|J - j1| <= 1`, `|m| <= min(j1, J)` and the parities agree.
pub fn clebsch_gordan_q0(two_j1: usize, two_m: i64, two_j: usize) -> f64 {
    let (j1, m) = (two_j1 as f64 / 2.0, two_m as f64 / 2.0);
    if two_m.unsigned_abs() as usize > two_j1.min(two_j) || (two_j1 as i64 - two_m) % 2 != 0 {
        return 0.0;
    }
    if two_j == two_j1 + 2 {
        ((j1 - m + 1.0) * (j1 + m + 1.0) / ((2.0 * j1 + 1.0) * (j1 + 1.0))).sqrt()
    } else if two_j == two_j1 {
        if two_j1 == 0 { 0.0 } else { m / (j1 * (j1 + 1.0)).sqrt() }
    } else if two_j + 2 == two_j1 {
        -((j1 - m) * (j1 + m) / (j1 * (2.0 * j1 + 1.0))).sqrt()
    } else {
        0.0
    }
}

/// `<j1 m1; 1 q | J m>` (Condon-Shortley) with `m = m1 + q`, `q` in -1, 0, 1, all in doubled units (`two_m` is 2m, the
/// total): the coefficients the Wigner-Eckart theorem needs for every component of a rank-1 spin tensor (spin-orbit
/// coupling). Zero unless `|J - j1| <= 1`, `|m1| <= j1`, `|m| <= J` and the parities agree.
pub fn clebsch_gordan_rank1(two_j1: usize, q: i64, two_m: i64, two_j: usize) -> f64 {
    let two_m1 = two_m - 2 * q;
    if !(-1..=1).contains(&q) || two_m1.unsigned_abs() as usize > two_j1 || two_m.unsigned_abs() as usize > two_j || (two_j1 as i64 - two_m1) % 2 != 0 || (two_j as i64 - two_m) % 2 != 0 {
        return 0.0;
    }
    if q == 0 {
        return clebsch_gordan_q0(two_j1, two_m, two_j);
    }
    let (j, m) = (two_j1 as f64 / 2.0, two_m as f64 / 2.0);
    // The table for j2 = 1 in terms of the total m: (+) for q = +1, (-) for q = -1.
    let (p, d) = if q == 1 { (m, 1.0) } else { (-m, -1.0) };
    if two_j == two_j1 + 2 {
        ((j + p) * (j + p + 1.0) / ((2.0 * j + 1.0) * (2.0 * j + 2.0))).sqrt()
    } else if two_j == two_j1 {
        if two_j1 == 0 { 0.0 } else { -d * ((j + p) * (j - p + 1.0) / (2.0 * j * (j + 1.0))).sqrt() }
    } else if two_j + 2 == two_j1 {
        ((j - p) * (j - p + 1.0) / (2.0 * j * (2.0 * j + 1.0))).sqrt()
    } else {
        0.0
    }
}

/// The Clebsch-Gordan coefficient `<S' M; 1 0 | S M>` that relates the T_0 element between the spaces `bra` (spin S)
/// and `ket` (spin S') to the reduced one, `None` where the triplet operator cannot couple them (`|S - S'| > 1`, or two
/// singlets). Refused unless both are one determinant sector of one active space, and at an M_s where the coefficient
/// vanishes (S = S' at M_s = 0).
fn t0_coefficient(bra: &CiSpace, ket: &CiSpace) -> Result<Option<f64>, String> {
    if (bra.n_alpha, bra.n_beta, bra.n_orbitals()) != (ket.n_alpha, ket.n_beta, ket.n_orbitals()) || bra.spaces != ket.spaces {
        return Err("reduced triplet density: the two states are not in one determinant sector of one active space".to_string());
    }
    let (two_s, two_s_ket, two_m) = (bra.two_s(), ket.two_s(), bra.two_ms());
    if two_s.abs_diff(two_s_ket) > 2 || two_s + two_s_ket == 0 {
        return Ok(None);
    }
    let coefficient = clebsch_gordan_q0(two_s_ket, two_m, two_s);
    if coefficient.abs() < 1e-12 {
        return Err(format!("reduced triplet density: <S' M; 1 0 | S M> vanishes at 2M_s = {two_m} (2S = {two_s}, 2S' = {two_s_ket}); use M_s = min(S, S')"));
    }
    Ok(Some(coefficient))
}

/// The reduced triplet transition density `R_tu` (the convention above) between the CSF vector `bra_csf` of `bra`
/// (spin S) and `ket_csf` of `ket` (spin S'), both engines at one M_s over the same active space and communicator,
/// into `out` (n x n). Zero when the triplet operator cannot couple them (`|S - S'| > 1`, or two singlets). Refused at
/// an M_s where the Clebsch-Gordan coefficient vanishes (S = S' at M_s = 0): take M_s = min(S, S'). `bra_det` and
/// `ket_det` are scratch, the sector's local length each. Allocates nothing. Collective.
pub fn reduced_triplet_density(
    bra: &CsfHamiltonian<'_>,
    bra_csf: &[f64],
    ket: &CsfHamiltonian<'_>,
    ket_csf: &[f64],
    bra_det: &mut [f64],
    ket_det: &mut [f64],
    out: &mut MatrixViewMut<'_, f64>,
) -> Result<(), String> {
    if t0_coefficient(bra.space(), ket.space())?.is_none() {
        out.get_data_mut().fill(0.0);
        return Ok(());
    }
    let local = bra.determinants().local_dimension();
    if ket.determinants().local_dimension() != local || bra_det.len() != local || ket_det.len() != local {
        return Err("reduced triplet density: the two expansions do not share one layout (another communicator?)".to_string());
    }
    bra.expand(bra_csf, bra_det)?;
    ket.expand(ket_csf, ket_det)?;
    reduced_triplet_density_of_determinants(bra.determinants(), bra_det, ket.determinants(), ket_det, out)
}

/// As `reduced_triplet_density`, for determinant vectors: `bra_det` of `bra` and `ket_det` of `ket`, both engines in
/// the same sector, at M_s = min(S, S'), each space's spin S that of its vectors, which must be pure (a determinant
/// sector also holds every higher spin; the caller checks `s2`). States solved in another sector are carried there
/// first (`DeterminantEngine::into_ms`). Allocates nothing. Collective.
pub fn reduced_triplet_density_of_determinants(
    bra: &DeterminantHamiltonian<'_>,
    bra_det: &[f64],
    ket: &DeterminantHamiltonian<'_>,
    ket_det: &[f64],
    out: &mut MatrixViewMut<'_, f64>,
) -> Result<(), String> {
    let Some(coefficient) = t0_coefficient(bra.space(), ket.space())? else {
        out.get_data_mut().fill(0.0);
        return Ok(());
    };
    let local = bra.local_dimension();
    if ket.local_dimension() != local || bra_det.len() != local || ket_det.len() != local {
        return Err("reduced triplet density: the two vectors do not share one layout (another communicator?)".to_string());
    }
    bra.spin_density(bra_det, ket_det, out)?;
    out.scale_in_place(1.0 / coefficient);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::{Matrix, MatrixTrait};

    use crate::csf::CsfEngine;
    use crate::davidson::{davidson, DavidsonSettings};
    use crate::determinant::DeterminantEngine;
    use crate::reference::ReferenceEngine;
    use crate::tests::random_hamiltonian;
    use crate::{ActiveHamiltonian, CiBasis, CiEngine, CiSpace, CiVectors};
    use runtime::communicator::Communicator;

    /// Known values, and `sum_J <j1 m; 1 0 | J m>^2 = 1` (the coupled states are orthonormal).
    #[test]
    fn clebsch_gordan_coefficients_are_condon_shortley() {
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-14, "{a} vs {b}");
        close(clebsch_gordan_q0(0, 0, 2), 1.0);
        close(clebsch_gordan_q0(2, 0, 0), -1.0 / 3f64.sqrt());
        close(clebsch_gordan_q0(2, 2, 2), 1.0 / 2f64.sqrt());
        close(clebsch_gordan_q0(2, 0, 4), (2.0f64 / 3.0).sqrt());
        close(clebsch_gordan_q0(1, 1, 1), 1.0 / 3f64.sqrt());
        assert_eq!(clebsch_gordan_q0(2, 0, 2), 0.0);
        assert_eq!(clebsch_gordan_q0(2, 0, 6), 0.0);
        for two_j1 in 0..7usize {
            for two_m in (-(two_j1 as i64)..=two_j1 as i64).step_by(2) {
                let total: f64 = [two_j1 + 2, two_j1, two_j1.wrapping_sub(2)].iter().filter(|&&j| j <= two_j1 + 2).map(|&j| clebsch_gordan_q0(two_j1, two_m, j).powi(2)).sum();
                close(total, 1.0);
            }
        }
    }

    /// `<j1 m1; j2 m2 | J M>` by Racah's formula, for any angular momenta (doubled units): the oracle for the tables.
    fn racah(two_j1: i64, two_m1: i64, two_j2: i64, two_m2: i64, two_j: i64, two_m: i64) -> f64 {
        if two_m1 + two_m2 != two_m || two_j < (two_j1 - two_j2).abs() || two_j > two_j1 + two_j2 || two_m1.abs() > two_j1 || two_m2.abs() > two_j2 || two_m.abs() > two_j {
            return 0.0;
        }
        let f = |two_x: i64| -> f64 { (1..=two_x / 2).map(|k| k as f64).product() };
        let (a, b, c) = (two_j1, two_j2, two_j);
        let delta = (f(a + b - c) * f(a - b + c) * f(-a + b + c) / f(a + b + c + 2)).sqrt();
        let pre = ((c + 1) as f64 * f(a + two_m1) * f(a - two_m1) * f(b + two_m2) * f(b - two_m2) * f(c + two_m) * f(c - two_m)).sqrt();
        let mut sum = 0.0;
        for two_k in (0..=2 * (a + b + c)).step_by(2) {
            let terms = [two_k, a + b - c - two_k, a - two_m1 - two_k, b + two_m2 - two_k, c - b + two_m1 + two_k, c - a - two_m2 + two_k];
            if terms.iter().any(|&t| t < 0) {
                continue;
            }
            let sign = if (two_k / 2) % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign / terms.iter().map(|&t| f(t)).product::<f64>();
        }
        delta * pre * sum
    }

    /// Every rank-1 coefficient the Wigner-Eckart theorem uses here, against Racah's formula, for j1 up to 3.
    #[test]
    fn rank1_clebsch_gordan_coefficients_match_racah() {
        for two_j1 in 0..7usize {
            for two_j in [two_j1 + 2, two_j1, two_j1.wrapping_sub(2)].into_iter().filter(|&j| j <= two_j1 + 2) {
                for q in -1..=1i64 {
                    for two_m in (-(two_j as i64)..=two_j as i64).step_by(2) {
                        let expected = racah(two_j1 as i64, two_m - 2 * q, 2, 2 * q, two_j as i64, two_m);
                        let got = clebsch_gordan_rank1(two_j1, q, two_m, two_j);
                        assert!((got - expected).abs() < 1e-13, "<{two_j1}/2 {}/2; 1 {q} | {two_j}/2 {two_m}/2>: {got} vs Racah {expected}", two_m - 2 * q);
                    }
                }
            }
        }
    }

    /// Between the lowest states of spins S and S' in CAS(4,4): the reduced element is the same at every M_s where it
    /// can be taken (the same CSF vectors expanded at each: Wigner-Eckart, and the coefficients' signs), and its T_0
    /// component at M = min(S, S') is the reference engine's `<S M| E^alpha - E^beta |S' M>` between its own exact
    /// states of those spins (up to their arbitrary relative sign).
    #[test]
    fn reduced_triplet_densities_follow_wigner_eckart_and_match_the_reference() {
        let n = 4;
        let (core, h, eri) = random_hamiltonian(n, 21);
        let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
        let lowest = |space: &CiSpace| -> Vec<f64> {
            let mut engine = CsfEngine::new(space, &Communicator::single()).unwrap();
            let bound = engine.bind(&hamiltonian).unwrap();
            let found = davidson(&bound, &DavidsonSettings { residual_threshold: 1e-11, ..DavidsonSettings::new(1) }, None).unwrap();
            assert!(found.converged);
            found.vectors.col(0).to_vec()
        };
        for (two_s, two_s_ket) in [(0usize, 2usize), (2, 0), (2, 2), (2, 4), (4, 2)] {
            let (space, space_ket) = (CiSpace::cas(4, n, two_s + 1).unwrap(), CiSpace::cas(4, n, two_s_ket + 1).unwrap());
            let two_min = two_s.min(two_s_ket) as i64;
            // The CSF coefficients do not depend on M_s: solve once, at M = min.
            let (c_bra, c_ket) = (lowest(&space.with_ms(two_min).unwrap()), lowest(&space_ket.with_ms(two_min).unwrap()));
            let reduced_at = |two_m: i64| -> Matrix<f64> {
                let (mut e_bra, mut e_ket) = (CsfEngine::new(&space.with_ms(two_m).unwrap(), &Communicator::single()).unwrap(), CsfEngine::new(&space_ket.with_ms(two_m).unwrap(), &Communicator::single()).unwrap());
                let (b_bra, b_ket) = (e_bra.bind(&hamiltonian).unwrap(), e_ket.bind(&hamiltonian).unwrap());
                let local = b_bra.determinants().local_dimension();
                let (mut d_bra, mut d_ket) = (vec![0.0; local], vec![0.0; local]);
                let mut out = Matrix::<f64>::new(n, n);
                reduced_triplet_density(&b_bra, &c_bra, &b_ket, &c_ket, &mut d_bra, &mut d_ket, &mut out.view_mut()).unwrap();
                // Again, counted: a pair loop over states (spin-orbit coupling) calls it once per pair.
                let before = instrumentation::memory::thread_allocations();
                reduced_triplet_density(&b_bra, &c_bra, &b_ket, &c_ket, &mut d_bra, &mut d_ket, &mut out.view_mut()).unwrap();
                assert_eq!(instrumentation::memory::thread_allocations() - before, 0, "allocations in reduced_triplet_density");
                out
            };
            let at_min = reduced_at(two_min);
            let largest = at_min.get_data().iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(largest > 1e-4, "2S = {two_s}, 2S' = {two_s_ket}: a non-trivial coupling ({largest})");

            // The same states as determinant vectors, each solved in its own lowest sector (M_s = -S) and carried to
            // M = min by S+: the determinant route gives the same reduced density.
            let as_determinants = |space: &CiSpace, csf: &[f64]| -> (DeterminantEngine, CiVectors) {
                let lowest = space.with_ms(-(space.two_s() as i64)).unwrap();
                let mut engine = CsfEngine::new(&lowest, &Communicator::single()).unwrap();
                let bound = engine.bind(&hamiltonian).unwrap();
                let mut det = CiVectors::zeros(bound.determinants().local_dimension(), 1);
                bound.expand(csf, det.col_mut(0)).unwrap();
                let solved = DeterminantEngine::new(&lowest, CiBasis::Determinants, &Communicator::single()).unwrap();
                solved.into_ms(det, two_min).unwrap()
            };
            let ((mut e_bra, d_bra), (mut e_ket, d_ket)) = (as_determinants(&space, &c_bra), as_determinants(&space_ket, &c_ket));
            let mut by_determinants = Matrix::<f64>::new(n, n);
            reduced_triplet_density_of_determinants(&e_bra.bind(&hamiltonian).unwrap(), d_bra.col(0), &e_ket.bind(&hamiltonian).unwrap(), d_ket.col(0), &mut by_determinants.view_mut()).unwrap();
            let difference = by_determinants.get_data().iter().zip(at_min.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(difference < 1e-10, "2S = {two_s}, 2S' = {two_s_ket}: determinant vectors carried from M_s = -S differ by {difference}");
            for two_m in (-two_min..=two_min).step_by(2) {
                if clebsch_gordan_q0(two_s_ket, two_m, two_s).abs() < 1e-12 {
                    continue;
                }
                let other = reduced_at(two_m);
                let difference = other.get_data().iter().zip(at_min.get_data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(difference < 1e-10, "2S = {two_s}, 2S' = {two_s_ket}: the reduced element at 2M = {two_m} differs by {difference}");
            }

            // The reference: its lowest exact states of each spin in the sector M = min, T_0 between them.
            let (mut r_bra, mut r_ket) = (ReferenceEngine::new(&space.with_ms(two_min).unwrap()), ReferenceEngine::new(&space_ket.with_ms(two_min).unwrap()));
            let (rb, rk) = (r_bra.bind(&hamiltonian).unwrap(), r_ket.bind(&hamiltonian).unwrap());
            let of_spin = |r: &crate::reference::ReferenceHamiltonian, two_s: usize| -> Vec<f64> {
                let (_, vectors) = r.exact();
                let s = two_s as f64 / 2.0;
                (0..vectors.cols()).map(|k| vectors.get_col(k).to_vec()).find(|v| (r.s2(v).unwrap() - s * (s + 1.0)).abs() < 1e-6).expect("a state of that spin")
            };
            let (v_bra, v_ket) = (of_spin(&rb, two_s), of_spin(&rk, two_s_ket));
            let mut t0 = Matrix::<f64>::new(n, n);
            rb.spin_density(&v_bra, &v_ket, &mut t0.view_mut()).unwrap();
            let coefficient = clebsch_gordan_q0(two_s_ket, two_min, two_s);
            let (mut big, mut sign) = (0.0, 1.0);
            for (a, b) in at_min.get_data().iter().zip(t0.get_data()) {
                if b.abs() > big {
                    big = b.abs();
                    sign = (a * coefficient * b).signum();
                }
            }
            for (a, b) in at_min.get_data().iter().zip(t0.get_data()) {
                assert!((sign * a * coefficient - b).abs() < 1e-9, "2S = {two_s}, 2S' = {two_s_ket}: T_0 {} vs the reference's {b}", sign * a * coefficient);
            }
        }
    }
}
