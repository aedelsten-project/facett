// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Pseudocanonical orbitals: the rotation that diagonalizes the Fock matrix within the inactive, the active and the
// secondary orbitals. The caller rotates the orbitals by all of it (`C' = C U`, MO-sized) and the densities by its
// active block (`Densities::rotate`, together with the active block of f for `fock4`), never the CI vector. After a
// single-state CASSCF the inactive and secondary blocks are already diagonal (`mcscf`'s final orbitals) and only the
// active block moves; after SA-CASSCF, with each state's own Fock matrix, all three do. One-shot per state; it
// allocates its result.

use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};

/// The rotation `u` (n x n, block diagonal over the spaces) and the orbital energies (`u^T f u`'s diagonal), each
/// block's eigenvalues ascending.
pub struct Pseudocanonical {
    /// The rotation u.
    pub rotation: Matrix<f64>,
    /// The orbital energies.
    pub energies: Vec<f64>,
}

/// For the Fock matrix `f` over the correlated orbitals (inactive, active, secondary: `spaces` orbitals each).
pub fn pseudocanonical(f: &Matrix<f64>, spaces: [usize; 3]) -> Pseudocanonical {
    let n: usize = spaces.iter().sum();
    assert_eq!((f.rows(), f.cols()), (n, n), "a Fock matrix over the {n} correlated orbitals");
    let mut rotation = Matrix::<f64>::new(n, n);
    let mut energies = Vec::with_capacity(n);
    let mut start = 0;
    for m in spaces {
        if m == 0 {
            continue;
        }
        let mut block = Matrix::<f64>::new(m, m);
        for (j, column) in block.iter_mut().enumerate() {
            column.copy_from_slice(&f.get_col(start + j)[start..start + m]);
        }
        let (values, vectors) = block.eigenvectors();
        for (j, column) in vectors.iter().enumerate() {
            rotation.get_col_mut(start + j)[start..start + m].copy_from_slice(column);
        }
        energies.extend_from_slice(&values);
        start += m;
    }
    Pseudocanonical { rotation, energies }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::matrix::{ColumnFactor, Factor};

    use super::*;
    use crate::test_support::random_integrals;

    /// `u^T f u` is diagonal, with the energies on the diagonal, and u orthogonal; also with an empty space (no
    /// secondary orbitals, or no inactive ones).
    #[test]
    fn the_rotation_diagonalizes_each_block() {
        for spaces in [[2, 3, 4], [3, 2, 0], [0, 3, 2]] {
            let n: usize = spaces.iter().sum();
            let (f, _) = random_integrals(n, 51);
            let p = pseudocanonical(&f, spaces);
            let rotated = p.rotation.view_transposed().matmul(&f.matmul(&p.rotation));
            // Each space's block of u^T f u: its columns' entries within the space.
            let space_of: Vec<usize> = spaces.iter().enumerate().flat_map(|(k, &size)| std::iter::repeat_n(k, size)).collect();
            for (j, column) in rotated.iter().enumerate() {
                for (i, &value) in column.iter().enumerate().filter(|&(i, _)| space_of[i] == space_of[j]) {
                    let expected = if i == j { p.energies[i] } else { 0.0 };
                    assert!((value - expected).abs() < 1e-12, "{spaces:?} ({i}, {j}): {value} vs {expected}");
                }
            }
            let identity = p.rotation.view_transposed().matmul(&p.rotation);
            for (j, column) in identity.iter().enumerate() {
                for (i, &value) in column.iter().enumerate() {
                    assert!((value - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12, "{spaces:?}");
                }
            }
        }
    }
}
