// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The irrep of each level's transitions, from the point group's operations on the orbitals (implicit symmetry: the
// solver runs without it). E2 and S2 commute with the group when the reference is symmetric, so the roots of a level
// span a representation of it; so does any part of them the group maps onto itself, such as the orbital rotations. With
// U(R) = C^T S (R C) over each space the rotations connect (each space mapped onto itself), an operation takes the
// rotations between the spaces `up` and `lo`, a matrix X, to `U_up X U_lo^T`. Over a level's roots, P their orbital
// parts (columns), the representation is `D(R) = (P^T P)^-1 P^T (R P)`, its character `tr D(R)`, and the irreps follow
// from the characters. The irrep found is the transition's, the excited state's times the reference's.
//
// A CASSCF root has a configuration part too, which transforms as the excited state: `<I| R |J>` between the roots'
// parts (`mcscf::components::operation_matrices`, through the active orbitals), times the reference's character `<0| R
// |0>` so that it transforms as the transition, joins the orbital part's `P^T (R P)` and `P^T P` (`Configurations`). A
// level whose orbital and configuration parts are both negligible is left unlabelled. One-shot; it allocates.

use std::ops::Range;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView};
use orbitals::PointGroup;

/// A block of orbital parameters: the rotations from the orbitals `lower` to `upper` (columns of `orbitals`, n x m),
/// held column-major as an `upper.len() x lower.len()` matrix from `offset` in a vector.
pub struct Block<'a> {
    /// The orbitals, n x m.
    pub orbitals: &'a Matrix<f64>,
    /// The upper orbitals, columns of `orbitals`.
    pub upper: Range<usize>,
    /// The lower orbitals.
    pub lower: Range<usize>,
    /// Where the block starts in a vector.
    pub offset: usize,
}

/// The configuration parts' share of the representation, over all the roots (roots x roots): their inner products
/// `gram`, and per operation of the group (in its order) `chi_0(R) <I| R |J>`.
pub struct Configurations {
    /// The configuration parts' inner products, roots x roots.
    pub gram: Matrix<f64>,
    /// Per operation, `chi_0(R) <I| R |J>`.
    pub operations: Vec<Matrix<f64>>,
}

/// A level's inverse Gram matrix and its orbital parameters (none without rotations).
type LevelPart = (Matrix<f64>, Option<Matrix<f64>>);

/// How far U(R) of a space may be from orthogonal before the space is not the group's.
const CLOSURE_TOLERANCE: f64 = 1e-6;

/// Below this squared norm a root's orbital and configuration parts are too small to label its level.
const SMALLEST_PART: f64 = 1e-12;

/// The irrep of each level's transitions (`levels`: ranges of roots), from the roots' orbital parameters
/// (`vectors[r]`, laid out as `blocks`) and their configuration parts (`configurations`, a CASSCF's) under `group`,
/// with the AO `overlap`: its name, several joined by "+" if the level is not one irrep, "?" for a level the group does
/// not map onto itself (cut by the roots asked for), or `None` when the roots' parts are negligible.
pub fn transition_irreps(group: &PointGroup<'_>, overlap: &Matrix<f64>, blocks: &[Block<'_>], levels: &[Range<usize>], vectors: &[&[f64]], configurations: Option<&Configurations>) -> Result<Vec<Option<String>>, String> {
    // The configurations' block of a level: `m[level, level]`.
    let block_of = |m: &Matrix<f64>, level: &Range<usize>| {
        let mut out = Matrix::<f64>::new(level.len(), level.len());
        for (column, j) in out.iter_mut().zip(level.clone()) {
            column.copy_from_slice(&m.get_col(j)[level.clone()]);
        }
        out
    };
    let h = group.operation_count()?;
    // The blocks that hold parameters (a CASSCF without inactive or secondary orbitals has empty ones).
    let blocks: Vec<&Block<'_>> = blocks.iter().filter(|b| !b.upper.is_empty() && !b.lower.is_empty()).collect();
    // Per level the Gram matrix's inverse and its orbital parameters P (len x d, none without rotations); `None` for
    // negligible parts.
    let len = blocks.iter().map(|b| b.offset + b.upper.len() * b.lower.len()).max().unwrap_or(0);
    let parts: Vec<Option<LevelPart>> = levels
        .iter()
        .map(|level| {
            let p = (len > 0).then(|| {
                let mut p = Matrix::<f64>::new(len, level.len());
                for (column, r) in p.iter_mut().zip(level.clone()) {
                    column.copy_from_slice(&vectors[r][..len]);
                }
                p
            });
            let mut gram = match &p {
                Some(p) => p.view_transposed().matmul(p),
                None => Matrix::<f64>::new(level.len(), level.len()),
            };
            if let Some(configurations) = configurations {
                gram.add_in_place(&block_of(&configurations.gram, level));
            }
            let smallest = (0..level.len()).map(|k| gram[(k, k)]).fold(f64::INFINITY, f64::min);
            (smallest > SMALLEST_PART).then(|| (gram.invert(), p))
        })
        .collect();
    let mut characters = vec![vec![0.0; h]; levels.len()];
    let columns = |c: &Matrix<f64>, range: &Range<usize>| Matrix::new_from_vec(c.rows(), range.len(), c.view_columns(range.clone()).get_data().to_vec().into_boxed_slice());
    for op in 0..h {
        // U(R) of each block's two spaces.
        let mut transforms = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let mut pair = Vec::with_capacity(2);
            for range in [&block.upper, &block.lower] {
                let c = columns(block.orbitals, range);
                let mut image = Matrix::<f64>::new(c.rows(), c.cols());
                group.apply_operation(op, &c, &mut image)?;
                let u = c.view_transposed().matmul(&overlap.matmul(&image));
                let off = orthogonality_error(&u);
                if off > CLOSURE_TOLERANCE {
                    return Err(format!("operation {op} of {} takes orbitals {}-{} out of their space ({off:.1e})", group.name(), range.start + 1, range.end));
                }
                pair.push(u);
            }
            transforms.push(pair);
        }
        for ((part, character), level) in parts.iter().zip(&mut characters).zip(levels) {
            let Some((gram_inverse, p)) = part else { continue };
            // P^T (R P), R P block by block: U_up X U_lo^T.
            let mut projected = match p {
                Some(p) => {
                    let mut image = Matrix::<f64>::new(p.rows(), p.cols());
                    for k in 0..p.cols() {
                        for (block, pair) in blocks.iter().zip(&transforms) {
                            let (rows, cols) = (block.upper.len(), block.lower.len());
                            let range = block.offset..block.offset + rows * cols;
                            let x = MatrixView::new(rows, cols, &p.get_col(k)[range.clone()]);
                            let moved = pair[0].matmul(&x.matmul(&pair[1].view_transposed()));
                            image.get_col_mut(k)[range].copy_from_slice(moved.get_data());
                        }
                    }
                    p.view_transposed().matmul(&image)
                }
                None => Matrix::<f64>::new(level.len(), level.len()),
            };
            if let Some(configurations) = configurations {
                projected.add_in_place(&block_of(&configurations.operations[op], level));
            }
            let d = gram_inverse.matmul(&projected);
            character[op] = (0..d.cols()).map(|k| d[(k, k)]).sum();
        }
    }
    let mut labels = Vec::with_capacity(levels.len());
    for ((part, character), level) in parts.iter().zip(&characters).zip(levels) {
        labels.push(match part {
            Some(_) => Some(group.irrep_name(character, level.len())?.unwrap_or_else(|| "?".to_string())),
            None => None,
        });
    }
    Ok(labels)
}

/// The largest element of `U^T U - 1`.
fn orthogonality_error(u: &Matrix<f64>) -> f64 {
    let product = u.view_transposed().matmul(u);
    let mut worst = 0.0f64;
    for (j, column) in product.iter().enumerate() {
        for (i, &value) in column.iter().enumerate() {
            worst = worst.max((value - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    worst
}
