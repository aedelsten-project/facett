// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The reference interface: what the MRPT2 code sees of the reference for one (bra, ket) pair, as plain arrays over the
// active orbitals, in the CI engines' conventions (`ci::CiHamiltonian::rdm12`, `rdm3`): spin-summed and normal-ordered,
//
//   gamma0                     = <bra|ket>  (1 for a state with itself, 0 between orthogonal states)
//   gamma1[(p, q)]             = <bra| a+_p a_q |ket>
//   gamma2[(p, q, r, s)]       = <bra| a+_p a+_r a_s a_q |ket>
//   gamma3[(p, q, r, s, t, u)] = <bra| a+_p a+_r a+_t a_u a_s a_q |ket>
//   fock4[(p, q, r, s, t, u)]  = sum_vw f_vw <bra| a+_p a+_r a+_t a+_v a_w a_u a_s a_q |ket>
//
// (a pair is a creator and the annihilator of the same spin sum, in the order (p, q), (r, s), (t, u)). Every further
// contraction is the MRPT2 code's. Pseudocanonical orbitals are reached by rotating these, not the CI vector: `rotate`.
//
// Memory: 2 n^6 + n^4 + n^2 doubles for n active orbitals (n = 14: 120 MB), allocated once per pair and reused.

use aedelsten::arrays::array4d::{Array4D, Array4DTraitMut};
use aedelsten::arrays::array6d::{Array6D, Array6DTraitMut};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::scratch::{Arena, ArenaError};

/// The densities of one (bra, ket) pair over the active orbitals (module comment).
pub struct Densities {
    /// `<bra|ket>`: the density-free terms of the metrics (B, E, H) carry it. Unchanged by rotations.
    pub gamma0: f64,
    /// gamma1.
    pub gamma1: Matrix<f64>,
    /// gamma2.
    pub gamma2: Array4D<f64>,
    /// gamma3.
    pub gamma3: Array6D<f64>,
    /// With the active Fock matrix the caller computed them with (rotated with them).
    pub fock4: Array6D<f64>,
}

/// Read access to the densities of one pair in the conventions above, element by element: what the metric formulas
/// (`overlap`) read, so that they also run on contracted densities with no arrays of this shape (`dyall`).
pub trait DensityAccess {
    fn gamma0(&self) -> f64;
    fn gamma1(&self, p: usize, q: usize) -> f64;
    /// e(pq, rs) = <bra| a+_p a+_r a_s a_q |ket>.
    fn gamma2(&self, p: usize, q: usize, r: usize, s: usize) -> f64;
    /// e(pq, rs, tu) = <bra| a+_p a+_r a+_t a_u a_s a_q |ket>.
    fn gamma3(&self, p: usize, q: usize, r: usize, s: usize, t: usize, u: usize) -> f64;
}

impl DensityAccess for Densities {
    fn gamma0(&self) -> f64 {
        self.gamma0
    }
    fn gamma1(&self, p: usize, q: usize) -> f64 {
        self.gamma1[(p, q)]
    }
    fn gamma2(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.gamma2[(p, q, r, s)]
    }
    fn gamma3(&self, p: usize, q: usize, r: usize, s: usize, t: usize, u: usize) -> f64 {
        self.gamma3[(p, q, r, s, t, u)]
    }
}

impl Densities {
    /// Zeros over `n` active orbitals.
    pub fn new(n: usize) -> Densities {
        Densities {
            gamma0: 1.0,
            gamma1: Matrix::new(n, n),
            gamma2: Array4D::new(n, n, n, n),
            gamma3: Array6D::new(n, n, n, n, n, n),
            fock4: Array6D::new(n, n, n, n, n, n),
        }
    }

    /// The number of active orbitals.
    pub fn n_active(&self) -> usize {
        self.gamma1.rows()
    }

    /// To the orbitals `phi'_p = sum_r phi_r u[(r, p)]` (u orthogonal, n x n): every index of every density, in place
    /// (the Fock matrix of `fock4` rotates with them, so the caller rotates f the same way). Scratch: n^6 doubles from
    /// `arena`.
    pub fn rotate(&mut self, u: &MatrixView<'_, f64>, arena: &Arena<'_>) -> Result<(), ArenaError> {
        let n = self.n_active();
        let scratch = arena.alloc::<f64>(n.pow(6))?;
        transform_every_index(self.gamma1.get_data_mut(), n, 2, u, scratch);
        transform_every_index(self.gamma2.get_data_mut(), n, 4, u, scratch);
        transform_every_index(self.gamma3.get_data_mut(), n, 6, u, scratch);
        transform_every_index(self.fock4.get_data_mut(), n, 6, u, scratch);
        Ok(())
    }
}

/// Every index of the `indices`-index tensor `x` over n transformed to the orbitals `phi u` (as `Densities::rotate`),
/// in place, for active-space tensors other than the densities (NEVPT2's intermediates). Scratch: n^indices doubles
/// from `arena`.
pub(crate) fn rotate_tensor(x: &mut [f64], n: usize, indices: usize, u: &MatrixView<'_, f64>, arena: &Arena<'_>) -> Result<(), ArenaError> {
    let scratch = arena.alloc::<f64>(n.pow(indices as u32))?;
    transform_every_index(x, n, indices, u, scratch);
    Ok(())
}

/// `x` (the column-major data of an `indices`-index tensor over n) with every index transformed, `x'_{p...} = sum_r
/// u[(r, p)] x_{r...}`: the first index transformed into `scratch` (one product), then moved last by the transposed
/// copy back; `indices` rounds restore the order.
pub(crate) fn transform_every_index(x: &mut [f64], n: usize, indices: usize, u: &MatrixView<'_, f64>, scratch: &mut [f64]) {
    let rest = x.len() / n;
    let scratch = &mut scratch[..x.len()];
    for _ in 0..indices {
        let mut transformed = MatrixViewMut::new(n, rest, &mut *scratch);
        u.view_transposed().matmul_prealloc(&MatrixView::new(n, rest, &*x), &mut transformed);
        transformed.transpose_prealloc(&mut MatrixViewMut::new(rest, n, &mut *x));
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array6d::Array6DTrait;
    use aedelsten::arrays::scratch::{Scratch, ByteUnit};

    use super::*;

    /// The rotation against the explicit six-fold sum, for a random tensor and a non-trivial orthogonal u.
    #[test]
    fn rotating_transforms_every_index() {
        let n = 3;
        let mut seed = 5u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut d = Densities::new(n);
        for x in d.gamma3.get_data_mut() {
            *x = next();
        }
        let original = Array6D::new_from_vec(n, n, n, n, n, n, d.gamma3.get_data().to_vec().into_boxed_slice());
        let (c, s) = (0.6f64, 0.8f64);
        let u = Matrix::<f64>::new_from_vec(n, n, vec![c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0].into_boxed_slice());
        let mut scratch = Scratch::new(64, ByteUnit::KiB).unwrap();
        d.rotate(&u.view(), &scratch.get_arena()).unwrap();
        let (p, q, r, s_, t, w) = (1, 0, 2, 1, 0, 1);
        let mut expected = 0.0;
        for a in 0..n {
            for b in 0..n {
                for e in 0..n {
                    for f in 0..n {
                        for g in 0..n {
                            for h in 0..n {
                                expected += u[(a, p)] * u[(b, q)] * u[(e, r)] * u[(f, s_)] * u[(g, t)] * u[(h, w)] * original[(a, b, e, f, g, h)];
                            }
                        }
                    }
                }
            }
        }
        assert!((d.gamma3[(p, q, r, s_, t, w)] - expected).abs() < 1e-14, "{} vs {expected}", d.gamma3[(p, q, r, s_, t, w)]);
    }
}
