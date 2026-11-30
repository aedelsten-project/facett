// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The model Hessian a geometry optimization starts from (R. Lindh, A. Bernhardsson, G. Karlström, P.-Å. Malmqvist,
// Chem. Phys. Lett. 241, 423 (1995)): in Cartesian coordinates, a sum over every pair, bend and torsion of atoms,
//
// H = sum_ij k_r rho_ij b_ij b_ij^T + sum_ijk k_phi rho_ij rho_jk b_ijk b_ijk^T + sum_ijkl k_tau rho_ij rho_jk rho_kl
// b_ijkl b_ijkl^T
//
// b the Cartesian derivative of the stretch r_ij, of the bend at j and of the torsion about j-k, and rho_ij =
// exp(alpha_ij (r_ref,ij^2 - r_ij^2)) with alpha and r_ref by the atoms' rows of the periodic table (beyond the third,
// the third's). A bend within LINEAR_ANGLE of 180 or of 0 degrees (the end atoms on one line through the centre, on
// either side of it or on the same side, as along a lattice's rows) is two linear bends, the end atoms' displacements
// perpendicular to the line over their distances to the centre; a torsion with such a bend in it is left out. A term
// whose weight (the product of its rho) is below WEIGHT_MIN is left out, and so are atoms on the same position.
// Positive semidefinite by construction.
//
// Fixed atoms (the environment's, such as embedding AIMPs) take part in the terms but have no rows: only those within
// three neighbours (weight WEIGHT_MIN or more, pair by pair) of a moving atom are kept, as no term of a torsion's reach
// goes further.

use aedelsten::arrays::matrix::{Matrix, MatrixTraitMut};

/// The force constants of the stretches, bends and torsions (Eh/bohr^2, Eh/rad^2).
const K_STRETCH: f64 = 0.45;
const K_BEND: f64 = 0.15;
const K_TORSION: f64 = 0.005;

/// alpha_ij (bohr^-2) and r_ref,ij (bohr) by the rows of i and j (first, second, third and beyond).
const ALPHA: [[f64; 3]; 3] = [[1.0, 0.3949, 0.3949], [0.3949, 0.28, 0.28], [0.3949, 0.28, 0.28]];
const R_REF: [[f64; 3]; 3] = [[1.35, 2.10, 2.53], [2.10, 2.87, 3.40], [2.53, 3.40, 3.40]];

/// Terms whose weight is below this are left out.
const WEIGHT_MIN: f64 = 1e-8;

/// Atoms closer than this (bohr) are on the same position: no term between them.
const COINCIDENT: f64 = 1e-6;

/// A bend whose angle is within this of 180 or of 0 degrees is treated as linear.
const LINEAR_ANGLE_DEGREES: f64 = 5.0;

/// The row of the periodic table, as an index of ALPHA and R_REF.
fn row(atomic_number: u8) -> usize {
    match atomic_number {
        0..=2 => 0,
        3..=10 => 1,
        _ => 2,
    }
}

/// An atom of the model: its atomic number and position (bohr), and its index among the Hessian's centres (`None`
/// for a fixed atom of the environment).
#[derive(Debug, Clone, Copy)]
pub struct ModelAtom {
    /// The element.
    pub atomic_number: u8,
    /// Bohr.
    pub position: [f64; 3],
    /// Its index among the Hessian's centres; `None` for a fixed atom of the environment.
    pub centre: Option<usize>,
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn scaled(a: &[f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn combine(terms: &[([f64; 3], f64)]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for (v, s) in terms {
        for (o, x) in out.iter_mut().zip(v) {
            *o += s * x;
        }
    }
    out
}

/// The derivative of the distance |x_i - x_j| with respect to x_i and x_j.
pub(crate) fn stretch(xi: &[f64; 3], xj: &[f64; 3]) -> [[f64; 3]; 2] {
    let u = sub(xi, xj);
    let e = scaled(&u, 1.0 / dot3(&u, &u).sqrt());
    [e, scaled(&e, -1.0)]
}

/// The cosine of the bend i-j-k at j.
fn bend_cosine(xi: &[f64; 3], xj: &[f64; 3], xk: &[f64; 3]) -> f64 {
    let (u, v) = (sub(xi, xj), sub(xk, xj));
    (dot3(&u, &v) / (dot3(&u, &u) * dot3(&v, &v)).sqrt()).clamp(-1.0, 1.0)
}

fn is_linear(cosine: f64) -> bool {
    cosine.abs() > LINEAR_ANGLE_DEGREES.to_radians().cos()
}

/// The derivative of the bend angle i-j-k (at j) with respect to x_i, x_j, x_k; not near-linear.
pub(crate) fn bend(xi: &[f64; 3], xj: &[f64; 3], xk: &[f64; 3]) -> [[f64; 3]; 3] {
    let (u, v) = (sub(xi, xj), sub(xk, xj));
    let (lu, lv) = (dot3(&u, &u).sqrt(), dot3(&v, &v).sqrt());
    let (eu, ev) = (scaled(&u, 1.0 / lu), scaled(&v, 1.0 / lv));
    let cosine = dot3(&eu, &ev).clamp(-1.0, 1.0);
    let sine = (1.0 - cosine * cosine).sqrt();
    let bi = scaled(&combine(&[(eu, cosine), (ev, -1.0)]), 1.0 / (lu * sine));
    let bk = scaled(&combine(&[(ev, cosine), (eu, -1.0)]), 1.0 / (lv * sine));
    let bj = combine(&[(bi, -1.0), (bk, -1.0)]);
    [bi, bj, bk]
}

/// The two linear bends of a near-linear i-j-k: the end atoms' displacements along two directions perpendicular to the
/// line through j, each over its distance to j, the centre's taking up the rest. With the end atoms on either side of j
/// (180 degrees) a common displacement of both bends the line; on the same side (0 degrees), opposite ones.
fn linear_bends(xi: &[f64; 3], xj: &[f64; 3], xk: &[f64; 3]) -> [[[f64; 3]; 3]; 2] {
    let axis = sub(xi, xj);
    let axis = scaled(&axis, 1.0 / dot3(&axis, &axis).sqrt());
    let side = if bend_cosine(xi, xj, xk) < 0.0 { 1.0 } else { -1.0 };
    // The Cartesian direction least along the axis, made perpendicular to it.
    let least = (0..3).min_by(|&a, &b| axis[a].abs().total_cmp(&axis[b].abs())).unwrap_or(0);
    let mut e = [0.0; 3];
    e[least] = 1.0;
    let w1 = cross(&axis, &e);
    let w1 = scaled(&w1, 1.0 / dot3(&w1, &w1).sqrt());
    let w2 = cross(&axis, &w1);
    let (lu, lv) = (dot3(&sub(xi, xj), &sub(xi, xj)).sqrt(), dot3(&sub(xk, xj), &sub(xk, xj)).sqrt());
    [w1, w2].map(|w| [scaled(&w, 1.0 / lu), scaled(&w, -(1.0 / lu + side / lv)), scaled(&w, side / lv)])
}

/// The torsion angle of i-j-k-l about j-k (radians).
#[cfg(test)]
pub(crate) fn torsion_angle(xi: &[f64; 3], xj: &[f64; 3], xk: &[f64; 3], xl: &[f64; 3]) -> f64 {
    let (b1, b2, b3) = (sub(xj, xi), sub(xk, xj), sub(xl, xk));
    let (n1, n2) = (cross(&b1, &b2), cross(&b2, &b3));
    let m = cross(&n1, &scaled(&b2, 1.0 / dot3(&b2, &b2).sqrt()));
    -dot3(&m, &n2).atan2(dot3(&n1, &n2))
}

/// The derivative of the torsion i-j-k-l about j-k with respect to x_i, x_j, x_k, x_l; neither bend near-linear
/// (A. Blondel, M. Karplus, J. Comput. Chem. 17, 1132 (1996)).
pub(crate) fn torsion(xi: &[f64; 3], xj: &[f64; 3], xk: &[f64; 3], xl: &[f64; 3]) -> [[f64; 3]; 4] {
    let (f, g, h) = (sub(xi, xj), sub(xj, xk), sub(xl, xk));
    let (a, b) = (cross(&f, &g), cross(&h, &g));
    let (a2, b2, lg) = (dot3(&a, &a), dot3(&b, &b), dot3(&g, &g).sqrt());
    let (fg, hg) = (dot3(&f, &g), dot3(&h, &g));
    let bi = scaled(&a, -lg / a2);
    let bl = scaled(&b, lg / b2);
    let bj = combine(&[(a, lg / a2 + fg / (a2 * lg)), (b, -hg / (b2 * lg))]);
    let bk = combine(&[(b, hg / (b2 * lg) - lg / b2), (a, -fg / (a2 * lg))]);
    [bi, bj, bk, bl]
}

/// Adds `constant b b^T` to `hessian`, `b` the derivative with respect to the atoms `atoms` (their Hessian centres;
/// a fixed atom's part left out).
fn add_term<const N: usize>(hessian: &mut Matrix<f64>, constant: f64, atoms: [Option<usize>; N], b: &[[f64; 3]; N]) {
    for (&column_atom, b_column) in atoms.iter().zip(b).filter_map(|(a, b)| a.as_ref().map(|a| (a, b))) {
        for (l, &b_l) in b_column.iter().enumerate() {
            let column = hessian.get_col_mut(3 * column_atom + l);
            for (&row_atom, b_row) in atoms.iter().zip(b).filter_map(|(a, b)| a.as_ref().map(|a| (a, b))) {
                for (value, &b_k) in column[3 * row_atom..3 * row_atom + 3].iter_mut().zip(b_row) {
                    *value += constant * b_k * b_l;
                }
            }
        }
    }
}

fn weight(a: &ModelAtom, b: &ModelAtom) -> f64 {
    let (ra, rb) = (row(a.atomic_number), row(b.atomic_number));
    let d = sub(&a.position, &b.position);
    (ALPHA[ra][rb] * (R_REF[ra][rb] * R_REF[ra][rb] - dot3(&d, &d))).exp()
}

/// The atoms with a centre and the fixed atoms within three neighbours of them, in that order.
pub fn reached(atoms: &[ModelAtom]) -> Vec<ModelAtom> {
    let mut kept: Vec<ModelAtom> = atoms.iter().filter(|a| a.centre.is_some()).copied().collect();
    let mut taken: Vec<bool> = atoms.iter().map(|a| a.centre.is_some()).collect();
    let mut frontier = 0..kept.len();
    for _ in 0..3 {
        let start = kept.len();
        for (atom, taken) in atoms.iter().zip(taken.iter_mut()) {
            if !*taken && kept[frontier.clone()].iter().any(|other| weight(atom, other) >= WEIGHT_MIN) {
                *taken = true;
                kept.push(*atom);
            }
        }
        frontier = start..kept.len();
    }
    kept
}

/// The model Hessian over `n_centres` centres (`(3 n_centres)^2`, Eh/bohr^2, a centre's x, y, z consecutive), from
/// `atoms` (the centres with a nucleus, and fixed atoms; the other centres' rows and columns are zero).
pub fn lindh(atoms: &[ModelAtom], n_centres: usize) -> Matrix<f64> {
    let mut hessian = Matrix::<f64>::new(3 * n_centres, 3 * n_centres);
    let atoms = reached(atoms);
    let atoms = atoms.as_slice();
    let n = atoms.len();
    // Each atom's neighbours: the atoms whose weight with it is WEIGHT_MIN or more, with that weight.
    let apart = |i: usize, j: usize| {
        let d = sub(&atoms[i].position, &atoms[j].position);
        dot3(&d, &d) > COINCIDENT * COINCIDENT
    };
    let neighbours: Vec<Vec<(usize, f64)>> =
        (0..n).map(|i| (0..n).filter(|&j| j != i && apart(i, j)).map(|j| (j, weight(&atoms[i], &atoms[j]))).filter(|&(_, w)| w >= WEIGHT_MIN).collect()).collect();
    let x = |i: usize| &atoms[i].position;
    let centre = |i: usize| atoms[i].centre;

    for (i, list) in neighbours.iter().enumerate() {
        for &(j, w) in list.iter().filter(|&&(j, _)| j > i) {
            add_term(&mut hessian, K_STRETCH * w, [centre(i), centre(j)], &stretch(x(i), x(j)));
        }
    }
    // Bends i-j-k at j, i < k.
    for (j, list) in neighbours.iter().enumerate() {
        for (a, &(i, wi)) in list.iter().enumerate() {
            for &(k, wk) in &list[a + 1..] {
                let w = wi * wk;
                if w < WEIGHT_MIN {
                    continue;
                }
                let atoms3 = [centre(i), centre(j), centre(k)];
                if is_linear(bend_cosine(x(i), x(j), x(k))) {
                    for b in linear_bends(x(i), x(j), x(k)) {
                        add_term(&mut hessian, K_BEND * w, atoms3, &b);
                    }
                } else {
                    add_term(&mut hessian, K_BEND * w, atoms3, &bend(x(i), x(j), x(k)));
                }
            }
        }
    }
    // Torsions i-j-k-l about j-k, j < k (each once).
    for (j, list) in neighbours.iter().enumerate() {
        for &(k, wjk) in list.iter().filter(|&&(k, _)| k > j) {
            for &(i, wij) in list.iter().filter(|&&(i, _)| i != k) {
                if is_linear(bend_cosine(x(i), x(j), x(k))) {
                    continue;
                }
                for &(l, wkl) in neighbours[k].iter().filter(|&&(l, _)| l != j && l != i) {
                    let w = wij * wjk * wkl;
                    if w < WEIGHT_MIN || is_linear(bend_cosine(x(j), x(k), x(l))) {
                        continue;
                    }
                    add_term(&mut hessian, K_TORSION * w, [centre(i), centre(j), centre(k), centre(l)], &torsion(x(i), x(j), x(k), x(l)));
                }
            }
        }
    }
    hessian
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::{MatrixMath, MatrixTrait};

    const STEP: f64 = 1e-6;

    /// Central differences of `f` with respect to every coordinate of `points`, against `analytic`.
    fn check<const N: usize>(points: [[f64; 3]; N], f: impl Fn(&[[f64; 3]; N]) -> f64, analytic: [[f64; 3]; N]) {
        for a in 0..N {
            for k in 0..3 {
                let mut plus = points;
                let mut minus = points;
                plus[a][k] += STEP;
                minus[a][k] -= STEP;
                let difference = (f(&plus) - f(&minus)) / (2.0 * STEP);
                assert!((difference - analytic[a][k]).abs() < 1e-8, "atom {a}, axis {k}: {difference} against {}", analytic[a][k]);
            }
        }
    }

    const P: [[f64; 3]; 4] = [[0.1, 1.2, -0.3], [0.0, 0.0, 0.0], [2.1, 0.3, 0.2], [2.9, 1.1, 1.4]];

    #[test]
    fn the_stretch_bend_and_torsion_derivatives_match_finite_differences() {
        check([P[0], P[1]], |p| dot3(&sub(&p[0], &p[1]), &sub(&p[0], &p[1])).sqrt(), stretch(&P[0], &P[1]));
        check([P[0], P[1], P[2]], |p| bend_cosine(&p[0], &p[1], &p[2]).acos(), bend(&P[0], &P[1], &P[2]));
        check(P, |p| torsion_angle(&p[0], &p[1], &p[2], &p[3]), torsion(&P[0], &P[1], &P[2], &P[3]));
    }

    #[test]
    fn a_linear_bend_is_two_perpendicular_bends() {
        let (xi, xj, xk) = ([-2.0, 0.1, 0.0], [0.0, 0.1, 0.0], [2.2, 0.1, 0.0]);
        let [b1, b2] = linear_bends(&xi, &xj, &xk);
        for b in [b1, b2] {
            // No component along the axis, and no net translation.
            assert!(b.iter().all(|v| v[0].abs() < 1e-14));
            let total = combine(&[(b[0], 1.0), (b[1], 1.0), (b[2], 1.0)]);
            assert!(total.iter().all(|v| v.abs() < 1e-14));
        }
        // Displaced by t b, the atoms bend away from 180 degrees by t |b|^2 to first order.
        let t = 1e-4;
        let bent = bend_cosine(&combine(&[(xi, 1.0), (b1[0], t)]), &combine(&[(xj, 1.0), (b1[1], t)]), &combine(&[(xk, 1.0), (b1[2], t)]));
        let expected = t * b1.iter().map(|v| dot3(v, v)).sum::<f64>();
        let deviation = std::f64::consts::PI - bent.acos();
        assert!((deviation - expected).abs() < 1e-3 * expected, "{deviation} against {expected}");

        // The end atoms on the same side (0 degrees, a lattice row): the same, the angle away from 0.
        let (xi, xk) = ([2.0, 0.1, 0.0], [4.2, 0.1, 0.0]);
        assert!(is_linear(bend_cosine(&xi, &xj, &xk)));
        for b in linear_bends(&xi, &xj, &xk) {
            assert!(b.iter().all(|v| v[0].abs() < 1e-14));
            let total = combine(&[(b[0], 1.0), (b[1], 1.0), (b[2], 1.0)]);
            assert!(total.iter().all(|v| v.abs() < 1e-14));
            let opened = bend_cosine(&combine(&[(xi, 1.0), (b[0], t)]), &combine(&[(xj, 1.0), (b[1], t)]), &combine(&[(xk, 1.0), (b[2], t)]));
            let expected = t * b.iter().map(|v| dot3(v, v)).sum::<f64>();
            assert!((opened.acos() - expected).abs() < 1e-3 * expected, "{} against {expected}", opened.acos());
        }
    }

    /// Water near its equilibrium: symmetric, positive semidefinite, its six rigid motions zero modes, its three
    /// vibrations stiff.
    #[test]
    fn the_model_hessian_of_water_has_six_zero_modes_and_three_stiff_ones() {
        let atoms = [
            ModelAtom { atomic_number: 8, position: [0.0, 0.0, 0.2217], centre: Some(0) },
            ModelAtom { atomic_number: 1, position: [0.0, 1.4309, -0.8867], centre: Some(1) },
            ModelAtom { atomic_number: 1, position: [0.0, -1.4309, -0.8867], centre: Some(2) },
        ];
        let h = lindh(&atoms, 3);
        for (j, column) in h.iter_col().enumerate() {
            for (i, &value) in column.iter().enumerate() {
                assert!((value - h[(j, i)]).abs() < 1e-14);
            }
        }
        let values = h.eigenvalues();
        assert!(values[..6].iter().all(|v| v.abs() < 1e-10), "{values:?}");
        assert!(values[6..].iter().all(|&v| v > 0.05), "{values:?}");
    }

    /// A fixed atom gives the moving atom bound to it its stretch, and has no rows itself; one beyond three neighbours
    /// of any moving atom is left out.
    #[test]
    fn a_fixed_atom_holds_the_moving_atom_bound_to_it() {
        let atoms = [
            ModelAtom { atomic_number: 1, position: [0.0, 0.0, 0.0], centre: Some(0) },
            ModelAtom { atomic_number: 9, position: [0.0, 0.0, 1.8], centre: None },
            ModelAtom { atomic_number: 9, position: [0.0, 0.0, 60.0], centre: None },
        ];
        assert_eq!(reached(&atoms).len(), 2);
        let h = lindh(&atoms, 1);
        let expected = K_STRETCH * weight(&atoms[0], &atoms[1]);
        assert!((h[(2, 2)] - expected).abs() < 1e-14 * expected, "{} against {expected}", h[(2, 2)]);
        assert!(h[(0, 0)].abs() < 1e-14 && h[(1, 1)].abs() < 1e-14);
    }

    /// A moving atom in a fixed rock-salt lattice (many atoms on a line through another, at 0 and 180 degrees): finite,
    /// and the moving atom held in every direction.
    #[test]
    fn a_lattice_holds_a_moving_atom_at_its_centre() {
        let a = 3.96;
        let mut atoms = vec![ModelAtom { atomic_number: 29, position: [0.0; 3], centre: Some(0) }];
        for (i, j, k) in (-2i32..=2).flat_map(|i| (-2i32..=2).flat_map(move |j| (-2i32..=2).map(move |k| (i, j, k)))) {
            if (i, j, k) != (0, 0, 0) {
                let atomic_number = if (i + j + k).rem_euclid(2) == 0 { 12 } else { 8 };
                atoms.push(ModelAtom { atomic_number, position: [a * f64::from(i), a * f64::from(j), a * f64::from(k)], centre: None });
            }
        }
        let h = lindh(&atoms, 1);
        assert!(h.get_data().iter().all(|v| v.is_finite()));
        let values = h.eigenvalues();
        assert!(values.iter().all(|&v| v > 0.01), "{values:?}");
    }

    /// A centre without a nucleus (a ghost) has zero rows; atoms placed at other centres fill theirs.
    #[test]
    fn a_centre_without_an_atom_has_no_curvature() {
        let atoms = [ModelAtom { atomic_number: 1, position: [0.0, 0.0, 0.0], centre: Some(0) }, ModelAtom { atomic_number: 1, position: [0.0, 0.0, 1.4], centre: Some(2) }];
        let h = lindh(&atoms, 3);
        assert!(h.get_col(3).iter().chain(h.get_col(4)).chain(h.get_col(5)).all(|&v| v == 0.0));
        // H2 along z: the zz block of the bond, k_r times rho (r = 1.4, rho = exp(1.35^2 - 1.4^2)).
        let expected = K_STRETCH * (1.35f64 * 1.35 - 1.4 * 1.4).exp();
        assert!((h[(2, 2)] - expected).abs() < 1e-14 && (h[(8, 2)] + expected).abs() < 1e-14);
    }
}
