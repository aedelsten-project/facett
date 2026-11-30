// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The point group acting on the gradient centres' displacements. Operation g with Cartesian matrix R_g sends centre a
// to g(a) and a displacement v of a to R_g v at g(a): (T_g v)[g(a)] = R_g v[a], T_g orthogonal on the 3 n Cartesians.
// A gradient of a symmetric energy at a symmetric geometry is invariant under every T_g, and so is a step that keeps
// the symmetry; the average P = (1/h) sum_g T_g is the orthogonal projector onto those displacements.

use aedelsten::arrays::matrix::Matrix;

use crate::frozen::FrozenCoordinates;

/// One operation of the point group on the gradient centres: its Cartesian matrix `matrix[i][k]` (the input's axes)
/// and the centre `images[a]` it takes centre `a` to.
#[derive(Debug, Clone, PartialEq)]
pub struct CentreOperation {
    /// The Cartesian matrix, `matrix[i][k]`, in the input's axes.
    pub matrix: [[f64; 3]; 3],
    /// `images[a]`: the centre it takes centre `a` to.
    pub images: Vec<usize>,
}

/// A component of the matrix below this is zero (the matrices are exact up to rounding).
const ZERO: f64 = 1e-8;

/// The projector onto the displacements every operation leaves unchanged, `(3 n, 3 n)`, `(1/h) sum_g T_g`.
pub fn symmetric_projector(operations: &[CentreOperation], n_centres: usize) -> Result<Matrix<f64>, String> {
    let n = 3 * n_centres;
    let mut projector = Matrix::<f64>::new(n, n);
    if operations.is_empty() {
        return Err("a point group without operations".to_string());
    }
    let weight = 1.0 / operations.len() as f64;
    for (op, operation) in operations.iter().enumerate() {
        if operation.images.len() != n_centres || operation.images.iter().any(|&b| b >= n_centres) {
            return Err(format!("operation {op} maps the {n_centres} gradient centres onto {:?}", operation.images));
        }
        for (a, &b) in operation.images.iter().enumerate() {
            for i in 0..3 {
                for k in 0..3 {
                    projector[(3 * b + i, 3 * a + k)] += weight * operation.matrix[i][k];
                }
            }
        }
    }
    Ok(projector)
}

/// An error unless every operation maps the frozen components onto frozen components: a frozen x without its y on an
/// atom a C4 moves would let the step break the symmetry or move what is frozen.
pub fn check_frozen(operations: &[CentreOperation], frozen: &FrozenCoordinates) -> Result<(), String> {
    const AXES: [char; 3] = ['x', 'y', 'z'];
    for (op, operation) in operations.iter().enumerate() {
        for (a, &b) in operation.images.iter().enumerate() {
            for k in (0..3).filter(|&k| frozen.is_frozen(a, k)) {
                if let Some(i) = (0..3).find(|&i| operation.matrix[i][k].abs() > ZERO && !frozen.is_frozen(b, i)) {
                    return Err(format!(
                        "frozen: the point group's operation {op} takes centre {a}'s frozen {} into centre {b}'s {}, which moves; freeze the coordinates the group maps onto each other together, or lower the symmetry",
                        AXES[k], AXES[i]
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frozen::FrozenSpec;
    use aedelsten::arrays::matrix::Factor;

    /// C2v of a water in the yz plane, z the axis: E, C2(z), sigma(xz), sigma(yz); centre 0 on the axis, 1 and 2
    /// swapped by C2 and sigma(xz).
    fn c2v() -> Vec<CentreOperation> {
        let diag = |x: f64, y: f64, z: f64| [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]];
        vec![
            CentreOperation { matrix: diag(1.0, 1.0, 1.0), images: vec![0, 1, 2] },
            CentreOperation { matrix: diag(-1.0, -1.0, 1.0), images: vec![0, 2, 1] },
            CentreOperation { matrix: diag(1.0, -1.0, 1.0), images: vec![0, 2, 1] },
            CentreOperation { matrix: diag(-1.0, 1.0, 1.0), images: vec![0, 1, 2] },
        ]
    }

    #[test]
    fn the_projector_keeps_the_totally_symmetric_displacements() {
        let p = symmetric_projector(&c2v(), 3).unwrap();
        // Idempotent and symmetric.
        let p2 = p.matmul(&p);
        for i in 0..9 {
            for j in 0..9 {
                assert!((p2[(i, j)] - p[(i, j)]).abs() < 1e-14 && (p[(i, j)] - p[(j, i)]).abs() < 1e-14);
            }
        }
        // Water's three totally symmetric displacements (3 A1 of 9): O z, the H's in-phase y (opposite) and z (equal).
        let trace: f64 = (0..9).map(|i| p[(i, i)]).sum();
        assert!((trace - 3.0).abs() < 1e-14);
        let stretch = [0.0, 0.0, 0.3, 0.0, 0.5, -0.2, 0.0, -0.5, -0.2];
        let kept = p.matvec(&stretch);
        assert!(kept.iter().zip(stretch).all(|(a, b)| (a - b).abs() < 1e-14));
        // An x of the oxygen (B1) is removed.
        let x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(p.matvec(&x).iter().all(|v| v.abs() < 1e-14));
    }

    #[test]
    fn frozen_components_must_map_onto_frozen_ones() {
        let resolve = |text: &str| FrozenSpec::parse(text).unwrap().resolve(&[true; 3]).unwrap();
        assert!(check_frozen(&c2v(), &resolve("0")).is_ok());
        assert!(check_frozen(&c2v(), &resolve("1-2z")).is_ok());
        let error = check_frozen(&c2v(), &resolve("1z")).unwrap_err();
        assert!(error.contains("centre 1's frozen z into centre 2's z"), "{error}");
    }
}
