// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// One atom's integration grid, centred on the origin and not partitioned: the Treutler-Ahlrichs M4 radial quadrature
// (O. Treutler and R. Ahlrichs, J. Chem. Phys. 102, 346 (1995)) times Lebedev-Laikov angular quadratures
// (V. I. Lebedev and D. N. Laikov, Dokl. Math. 59, 477 (1999)), from IntegratorXX through the C wrapper in
// grid_interface/.

use std::os::raw::c_int;

use aedelsten::arrays::matrix::{Matrix, MatrixTraitMut};

unsafe extern "C" {
    fn grid_atom_size(n_radial: usize, n_angular: usize, pruning: c_int, n_points: *mut usize) -> c_int;
    fn grid_atom_fill(
        n_radial: usize,
        radial_scale: f64,
        n_angular: usize,
        pruning: c_int,
        n_points: usize,
        points: *mut f64,
        weights: *mut f64,
    ) -> c_int;
}

// grid_interface.h's GridStatus.
const GRID_OK: c_int = 0;
const GRID_INVALID_ARGUMENT: c_int = 1;

/// The angular quadrature on every radial shell (grid_interface.h's GridPruning).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pruning {
    /// `n_angular` points on every shell.
    None = 0,
    /// The Treutler-Ahlrichs scheme: the inner shells with the Lebedev-Laikov grids of order 7 and 11.
    TreutlerAhlrichs = 1,
}

/// The Treutler-Ahlrichs radial scale factors xi of H to Kr, index the atomic number minus one: O. Treutler and
/// R. Ahlrichs, J. Chem. Phys. 102, 346 (1995), table III.
const TREUTLER_AHLRICHS_XI: [f64; 36] = [
    0.8, 0.9, // H, He
    1.8, 1.4, 1.3, 1.1, 0.9, 0.9, 0.9, 0.9, // Li-Ne
    1.4, 1.3, 1.3, 1.2, 1.1, 1.0, 1.0, 1.0, // Na-Ar
    1.5, 1.4, 1.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1, // K-Zn
    1.1, 1.0, 0.9, 0.9, 0.9, 0.9, // Ga-Kr
];

/// The Treutler-Ahlrichs xi of the element: the paper's table for H to Kr, 1.0 (the unscaled grid) for a heavier
/// element.
pub fn treutler_ahlrichs_xi(atomic_number: u8) -> Result<f64, String> {
    (atomic_number as usize)
        .checked_sub(1)
        .map(|i| TREUTLER_AHLRICHS_XI.get(i).copied().unwrap_or(1.0))
        .ok_or_else(|| format!("no Treutler-Ahlrichs radial scale for atomic number {atomic_number}"))
}

/// An atom's grid: `points` (3 x n, bohr) and their `weights`, which include the volume element.
pub struct AtomicGrid {
    /// 3 x n, bohr.
    pub points: Matrix<f64>,
    /// Including the volume element.
    pub weights: Box<[f64]>,
}

/// The grid of `n_radial` shells scaled by `radial_scale` (the Treutler-Ahlrichs xi of the element) with up to
/// `n_angular` Lebedev-Laikov points each.
pub fn atomic_grid(n_radial: usize, radial_scale: f64, n_angular: usize, pruning: Pruning) -> Result<AtomicGrid, String> {
    let refused = || format!("no atomic grid of {n_radial} radial and {n_angular} angular points (a Lebedev-Laikov size)");
    let mut n_points = 0;
    // SAFETY: n_points is a valid place for the size.
    match unsafe { grid_atom_size(n_radial, n_angular, pruning as c_int, &mut n_points) } {
        GRID_OK => {}
        GRID_INVALID_ARGUMENT => return Err(refused()),
        status => return Err(format!("the atomic grid's size failed with status {status}")),
    }
    let mut points = Matrix::<f64>::new(3, n_points);
    let mut weights = vec![0.0; n_points].into_boxed_slice();
    // SAFETY: points holds 3 * n_points values and weights n_points, the sizes the call writes.
    let status = unsafe {
        grid_atom_fill(
            n_radial,
            radial_scale,
            n_angular,
            pruning as c_int,
            n_points,
            points.get_data_mut().as_mut_ptr(),
            weights.as_mut_ptr(),
        )
    };
    match status {
        GRID_OK => Ok(AtomicGrid { points, weights }),
        GRID_INVALID_ARGUMENT => Err(refused()),
        status => Err(format!("the atomic grid failed with status {status}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixTrait;

    /// sum_g w_g f(r_g) for f(x, y, z) = exp(-a |r - c|^2).
    fn integrate_gaussian(grid: &AtomicGrid, a: f64, c: [f64; 3]) -> f64 {
        grid.points
            .iter_col()
            .zip(grid.weights.iter())
            .map(|(p, w)| {
                let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                w * (-a * d2).exp()
            })
            .sum()
    }

    #[test]
    fn the_grid_integrates_gaussians() {
        let exact = |a: f64| (std::f64::consts::PI / a).powf(1.5);
        for pruning in [Pruning::None, Pruning::TreutlerAhlrichs] {
            let grid = atomic_grid(75, 1.0, 302, pruning).unwrap();
            for a in [0.1, 1.0, 10.0, 1000.0] {
                let value = integrate_gaussian(&grid, a, [0.0; 3]);
                assert!((value / exact(a) - 1.0).abs() < 1e-10, "{pruning:?}, a = {a}: {value} against {}", exact(a));
            }
            // Off the centre the angular quadrature matters too.
            let value = integrate_gaussian(&grid, 1.0, [0.3, -0.2, 0.1]);
            assert!((value / exact(1.0) - 1.0).abs() < 1e-8, "{pruning:?}, off centre: {value}");
        }
    }

    #[test]
    fn the_sizes_follow_the_pruning() {
        assert_eq!(atomic_grid(75, 1.0, 302, Pruning::None).unwrap().weights.len(), 75 * 302);
        // Shells 0..26 with 26 points, 26..38 with 50, 38..75 with 302.
        assert_eq!(atomic_grid(75, 1.2, 302, Pruning::TreutlerAhlrichs).unwrap().weights.len(), 26 * 26 + 12 * 50 + 37 * 302);
    }

    #[test]
    fn a_size_without_a_lebedev_laikov_grid_is_refused() {
        assert!(atomic_grid(75, 1.0, 300, Pruning::None).is_err());
        assert!(atomic_grid(0, 1.0, 302, Pruning::None).is_err());
    }

    #[test]
    fn xi_is_tabulated_from_h_to_kr_and_one_beyond() {
        assert_eq!(treutler_ahlrichs_xi(1), Ok(0.8));
        assert_eq!(treutler_ahlrichs_xi(24), Ok(1.2)); // Cr
        assert_eq!(treutler_ahlrichs_xi(36), Ok(0.9));
        assert!(treutler_ahlrichs_xi(0).is_err());
        assert_eq!(treutler_ahlrichs_xi(37), Ok(1.0));
        assert_eq!(treutler_ahlrichs_xi(78), Ok(1.0)); // Pt
    }

    /// Carbon's unpruned grid against recorded integrals of Gaussians: the same quadrature (75 Treutler-Ahlrichs
    /// shells, xi = 1.1, of 302 Lebedev-Laikov points) from an independent implementation.
    #[test]
    fn the_unpruned_grid_reproduces_recorded_integrals() {
        let grid = atomic_grid(75, treutler_ahlrichs_xi(6).unwrap(), 302, Pruning::None).unwrap();
        let recorded: [(f64, [f64; 3], f64); 4] = [
            (0.05, [0.0, 0.0, 0.0], 4.98046418660601830e2),
            (1.0, [0.4, 0.1, -0.7], 5.56832799683171054e0),
            (30.0, [0.05, 0.0, 0.02], 3.38877650161362523e-2),
            (5000.0, [0.0, 0.0, 0.0], 1.57496099758746753e-5),
        ];
        for (a, c, expected) in recorded {
            let value = integrate_gaussian(&grid, a, c);
            assert!((value - expected).abs() < 1e-12 * expected.abs().max(1.0), "a = {a}, c = {c:?}: {value} against {expected}");
        }
    }
}
