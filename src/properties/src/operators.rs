// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// One-electron operators as properties, and their matrix elements between states from one-particle transition
// densities, whatever made those (a CI's transition densities between states, a response's from the ground state).
//
// With `gamma_pq = <I| E_pq |J>` (bra I, spin-summed) over some orbitals C, an operator acts in one of two ways:
//
//   real       a real symmetric matrix A (Hermitian and real: the position, quadrupoles, field gradients):
//              <I|O|J> = sum_pq A_pq gamma_pq;
//   imaginary  -i A with A real antisymmetric (Hermitian and imaginary: linear and angular momentum, the magnetic
//              dipole): <I|O|J> = -i sum_pq A_pq gamma_pq.
//
// Either way the computed value is `sum_pq A_pq gamma_pq` (`moments`): the matrix element itself, or its coefficient
// of -i. A spin-dependent operator (a triplet's components, such as the spin-orbit planes) needs spin densities and
// the Wigner-Eckart theorem instead; its kind says so, so that a spin-free contraction refuses it.
//
// The derived quantities are formulas on the moments (`oscillator_strength`).

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::AedelstenContext;

/// How a one-electron operator acts (the module's comment).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hermiticity {
    /// A real symmetric matrix.
    Real,
    /// `-i A`, A real antisymmetric.
    Imaginary,
}

/// Whether an operator acts alike on both spins, or is the spatial part of a triplet operator's components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinDependence {
    SpinFree,
    Triplet,
}

/// A one-electron operator: its components' AO matrices (A of the module's comment), its kind, and the origin it is
/// taken about.
#[derive(Debug, Clone)]
pub struct OneElectronOperator {
    /// The operator's name, for the output.
    pub name: &'static str,
    /// Its components' labels (x, y, z, ...).
    pub labels: &'static [&'static str],
    /// The components' AO matrices, A of the module's comment.
    pub planes: Vec<Matrix<f64>>,
    /// How it acts: real symmetric, or -i times real antisymmetric.
    pub hermiticity: Hermiticity,
    /// Spin-free, or a triplet operator's spatial part.
    pub spin: SpinDependence,
    /// The origin it is taken about.
    pub origin: [f64; 3],
}

const XYZ: &[&str] = &["x", "y", "z"];

impl OneElectronOperator {
    /// The electronic electric dipole `-r` about the origin (length form). One-shot.
    pub fn electric_dipole(ctx: &AedelstenContext) -> Result<OneElectronOperator, String> {
        Ok(Self::electric_dipole_of(&crate::moment_integrals(ctx, 1)?))
    }

    /// The electric dipole `-r` from given position integrals `r` (x, y, z; e.g. the scalar part of a picture-changed
    /// position operator), about the origin. One-shot.
    pub fn electric_dipole_of(position: &[Matrix<f64>]) -> OneElectronOperator {
        assert_eq!(position.len(), 3, "the position operator has three components");
        let planes = position
            .iter()
            .map(|r| {
                let mut a = r.clone();
                a.scale_in_place(-1.0);
                a
            })
            .collect();
        OneElectronOperator { name: "electric dipole", labels: XYZ, planes, hermiticity: Hermiticity::Real, spin: SpinDependence::SpinFree, origin: [0.0; 3] }
    }

    /// The orbital angular momentum `L = -i (r - origin) x nabla` (its antisymmetric planes,
    /// `crate::angular_momentum_integrals`). One-shot.
    pub fn angular_momentum(ctx: &AedelstenContext, origin: [f64; 3]) -> Result<OneElectronOperator, String> {
        let planes = crate::angular_momentum_integrals(ctx, origin)?.into_iter().collect();
        Ok(OneElectronOperator { name: "angular momentum", labels: XYZ, planes, hermiticity: Hermiticity::Imaginary, spin: SpinDependence::SpinFree, origin })
    }

    /// The number of components.
    pub fn len(&self) -> usize {
        self.planes.len()
    }

    /// Whether it has no components.
    pub fn is_empty(&self) -> bool {
        self.planes.is_empty()
    }

    /// The operator over the orbitals `bra` (rows) and `ket` (columns), `C_bra^T A C_ket` per component: what
    /// transition densities over those orbitals contract with. One-shot.
    pub fn in_basis<B: Factor + ColumnFactor, K: Factor>(&self, bra: &B, ket: &K) -> OperatorInBasis {
        let (m_bra, m_ket) = (bra.shape().1, ket.shape().1);
        let mut planes = Matrix::<f64>::new(m_bra * m_ket, self.len());
        let mut half = Matrix::<f64>::new(self.planes.first().map_or(0, |p| p.rows()), m_ket);
        for (column, a) in planes.iter_mut().zip(&self.planes) {
            a.matmul_prealloc(ket, &mut half);
            bra.view_transposed().matmul_prealloc(&half, &mut MatrixViewMut::new(m_bra, m_ket, column));
        }
        OperatorInBasis { hermiticity: self.hermiticity, spin: self.spin, rows: m_bra, planes }
    }

    /// `sum_pq A_pq D_pq` per component, into `out`, for an AO transition density `D = C gamma C'^T`: the moments of
    /// the module's comment. Refuses a spin-dependent operator.
    pub fn moments_ao<D: MatrixTrait<f64>>(&self, density: &D, out: &mut [f64]) {
        assert_eq!(self.spin, SpinDependence::SpinFree, "{}: a spin-dependent operator needs spin densities", self.name);
        for (value, a) in out.iter_mut().zip(&self.planes) {
            *value = a.frobenius_inner(density);
        }
    }
}

/// An operator over given orbitals (`OneElectronOperator::in_basis`): each component's matrix vectorized into a column
/// (`p + rows q`).
#[derive(Debug, Clone)]
pub struct OperatorInBasis {
    /// How the operator acts.
    pub hermiticity: Hermiticity,
    /// Spin-free, or a triplet operator's spatial part.
    pub spin: SpinDependence,
    rows: usize,
    planes: Matrix<f64>,
}

impl OperatorInBasis {
    /// The number of components.
    pub fn len(&self) -> usize {
        self.planes.cols()
    }

    /// Whether it has no components.
    pub fn is_empty(&self) -> bool {
        self.planes.cols() == 0
    }

    /// The component `k` as a matrix over the orbitals.
    pub fn component(&self, k: usize) -> MatrixView<'_, f64> {
        let column = self.planes.get_col(k);
        MatrixView::new(self.rows, column.len() / self.rows.max(1), column)
    }

    /// The moments of every density in the columns of `densities` (each `gamma` over these orbitals, vectorized as the
    /// components are): row d of the result holds density d's moments, one column per component. One product.
    /// Refuses a spin-dependent operator.
    pub fn moments<D: Factor + ColumnFactor>(&self, densities: &D) -> Matrix<f64> {
        assert_eq!(self.spin, SpinDependence::SpinFree, "a spin-dependent operator needs spin densities");
        densities.view_transposed().matmul(&self.planes)
    }
}

/// The oscillator strength `f = 2/3 omega |mu|^2` of a transition of energy `omega` with the electric dipole moment
/// `mu` (length form).
pub fn oscillator_strength(omega: f64, dipole: &[f64]) -> f64 {
    2.0 / 3.0 * omega * dipole.iter().map(|d| d * d).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, cols: usize, salt: f64) -> Matrix<f64> {
        let mut m = Matrix::<f64>::new(rows, cols);
        for j in 0..cols {
            for i in 0..rows {
                m[(i, j)] = ((i * 3 + j * 7) as f64 * 0.37 + salt).sin();
            }
        }
        m
    }

    /// The moments over orbitals equal those of the AO density `C gamma C'^T`, for a density of no symmetry and both
    /// kinds of operator.
    #[test]
    fn moments_over_orbitals_equal_those_of_the_ao_density() {
        let (n, m_bra, m_ket) = (7, 3, 4);
        let symmetric = {
            let a = matrix(n, n, 0.2);
            let mut s = a.clone();
            s.add_in_place(&a.transpose());
            s
        };
        let antisymmetric = {
            let a = matrix(n, n, 1.1);
            let mut s = a.clone();
            s.add_scaled_in_place(&a.transpose(), -1.0);
            s
        };
        let (bra, ket, gamma) = (matrix(n, m_bra, 0.5), matrix(n, m_ket, 2.3), matrix(m_bra, m_ket, 0.9));
        let density_ao = bra.matmul(&gamma.matmul(&ket.view_transposed()));
        for hermiticity in [Hermiticity::Real, Hermiticity::Imaginary] {
            let op = OneElectronOperator { name: "test", labels: &["a", "b"], planes: vec![symmetric.clone(), antisymmetric.clone()], hermiticity, spin: SpinDependence::SpinFree, origin: [0.0; 3] };
            let in_basis = op.in_basis(&bra, &ket);
            let moments = in_basis.moments(&MatrixView::new(m_bra * m_ket, 1, gamma.get_data()));
            let mut ao = [0.0; 2];
            op.moments_ao(&density_ao, &mut ao);
            for k in 0..2 {
                assert!((moments[(0, k)] - ao[k]).abs() < 1e-12, "{hermiticity:?}, component {k}: {} against {}", moments[(0, k)], ao[k]);
            }
            assert_eq!(in_basis.component(1).rows(), m_bra);
        }
    }

    #[test]
    fn the_oscillator_strength_is_two_thirds_omega_mu_squared() {
        assert!((oscillator_strength(0.3, &[1.0, 2.0, 2.0]) - 2.0 / 3.0 * 0.3 * 9.0).abs() < 1e-15);
    }
}
