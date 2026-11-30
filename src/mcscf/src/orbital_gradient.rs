// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The generalized Fock matrix and the orbital gradient of a CAS wave function (T. Helgaker, P. Jørgensen and J. Olsen,
// *Molecular Electronic-Structure Theory* (Wiley, 2000), section 10.8). With the MO-basis inactive and active Fock
// matrices
//
//   F^I = C^T (h1 + 2 J_I - K_I) C,        F^A = C^T (J_A - 1/2 K_A) C,        (D_A = C_A gamma C_A^T)
//
// (F^A comes in AO from the caller: a CASSCF builds it after the CI from that CI's gamma)
//
// and Q_pv = sum_{w,x,y} (pw|xy) Gamma_vwxy, the generalized Fock matrix F_pq (p the density index) has the rows
//
//   F_iq = 2 (F^I_qi + F^A_qi)                       (i frozen or inactive)
//   F_vq = sum_w gamma_vw F^I_qw + Q_qv              (v active)
//   F_aq = 0                                         (a virtual)
//
// and the energy is E_nuc + 1/2 (sum_pq D_pq h_pq + sum_p F_pp). For the rotation C <- C exp(kappa) with kappa_pq = x =
// -kappa_qp, orbital q gains x phi_p and orbital p loses x phi_q, so dE/dx = 2 (F_qp - F_pq): the gradient. Only pairs
// in different spaces count (inactive-active, inactive-virtual, active-virtual); rotations within a space are
// redundant, and frozen orbitals are not rotated at all (they are doubly occupied like the inactive ones, so they enter
// F^I and the core energy, but no pair with a frozen orbital is a parameter). Deleted orbitals are not among the
// orbitals here.
//
// Everything here is orbital-space dense algebra on the transform's outputs, once per macro-iteration; the buffers are
// allocated once in `new`.

use aedelsten::arrays::array3d::Array3DTrait;
use aedelsten::arrays::array4d::Array4D;
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};

use crate::active_integrals::ActiveIntegralBuilder;

/// Which space an orbital is in, by its index in the sorted order frozen | inactive | active | virtual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Frozen,
    Inactive,
    Active,
    Virtual,
}

/// The generalized Fock matrix and the orbital gradient for orbitals of fixed sizes, refilled by `compute`. Holds
/// 3 n_mo^2 + n_mo n_act + n_act^2 n_pairs + n n_mo doubles.
pub struct OrbitalGradient {
    /// Supersymmetry labels of the sorted orbitals: a rotation between different labels is not a parameter.
    labels: Option<Vec<i32>>,
    n_frozen: usize,
    /// Frozen and inactive: the doubly occupied orbitals, the transform's inactive space.
    n_doubly: usize,
    n_active: usize,
    n_orbitals: usize,
    /// `F^I` in the MO basis.
    pub fi: Matrix<f64>,
    /// `F^A` in the MO basis.
    pub fa: Matrix<f64>,
    /// The generalized Fock matrix transposed: column p is row p, `ft[(q, p)] = F_pq`.
    ft: Matrix<f64>,
    /// `Q_pv`, n_mo x n_act.
    q: Matrix<f64>,
    /// `Gamma_vwxy` packed over the pairs x >= y, `[(w + n_act xy), v]`, the layout of `(pw|xy)` in the transform.
    gamma_packed: Matrix<f64>,
    half: Matrix<f64>,
}

impl OrbitalGradient {
    /// For `n` basis functions and `n_orbitals` MOs, sorted `n_frozen` | `n_inactive` | `n_active` | the rest
    /// (virtual); the builder's inactive space is the first `n_frozen + n_inactive`.
    pub fn new(n: usize, n_orbitals: usize, n_frozen: usize, n_inactive: usize, n_active: usize) -> OrbitalGradient {
        let n_pairs = n_active * (n_active + 1) / 2;
        OrbitalGradient {
            labels: None,
            n_frozen,
            n_doubly: n_frozen + n_inactive,
            n_active,
            n_orbitals,
            fi: Matrix::new(n_orbitals, n_orbitals),
            fa: Matrix::new(n_orbitals, n_orbitals),
            ft: Matrix::new(n_orbitals, n_orbitals),
            q: Matrix::new(n_orbitals, n_active),
            gamma_packed: Matrix::new(n_active * n_pairs, n_active),
            half: Matrix::new(n, n_orbitals),
        }
    }

    /// The bytes `new` allocates (and the labels, if given), for memory plans.
    pub fn bytes(n: usize, n_orbitals: usize, n_active: usize) -> usize {
        let n_pairs = n_active * (n_active + 1) / 2;
        8 * (3 * n_orbitals * n_orbitals + n_orbitals * n_active + n_active * n_pairs * n_active + n * n_orbitals) + 4 * n_orbitals
    }

    /// With supersymmetry labels (one per sorted orbital): rotations between different labels are not parameters.
    pub fn with_labels(mut self, labels: Vec<i32>) -> OrbitalGradient {
        assert_eq!(labels.len(), self.n_orbitals, "one supersymmetry label per orbital");
        self.labels = Some(labels);
        self
    }

    /// The space of orbital `p`.
    pub fn space(&self, p: usize) -> Space {
        if p < self.n_frozen {
            Space::Frozen
        } else if p < self.n_doubly {
            Space::Inactive
        } else if p < self.n_doubly + self.n_active {
            Space::Active
        } else {
            Space::Virtual
        }
    }

    /// From the builder's last `build` (in `orbitals`), the active Fock matrix `fa_ao = J[D_A] - 1/2 K[D_A]` (AO) of
    /// the active 1-RDM `gamma`, and the active 2-RDM `big_gamma` (`Gamma_tuvw = <E_tu E_vw - delta_uv E_tw>`).
    pub fn compute(&mut self, builder: &ActiveIntegralBuilder, orbitals: &Matrix<f64>, fa_ao: &Matrix<f64>, gamma: &Matrix<f64>, big_gamma: &Array4D<f64>) {
        let (n_i, n_a) = (self.n_doubly, self.n_active);
        let transform = builder.transform();
        builder.inactive_fock().congruence_transform_prealloc(orbitals, &mut self.half, &mut self.fi);
        fa_ao.congruence_transform_prealloc(orbitals, &mut self.half, &mut self.fa);

        // Q = (pw|xy)^T Gamma, one product over the packed (w, xy) rows.
        for (v, column) in self.gamma_packed.iter_mut().enumerate() {
            let mut entries = column.iter_mut();
            for x in 0..n_a {
                for y in 0..=x {
                    for w in 0..n_a {
                        let value = if x == y { big_gamma[(v, w, x, x)] } else { big_gamma[(v, w, x, y)] + big_gamma[(v, w, y, x)] };
                        *entries.next().expect("packed rows") = value;
                    }
                }
            }
        }
        transform.puvw.view_as_matrix((2, 1)).view_transposed().matmul_prealloc(&self.gamma_packed, &mut self.q);

        // Rows of F as columns of F^T: frozen and inactive 2 (F^I + F^A), active F^I gamma + Q, virtual zero.
        for ((ft, fi), fa) in self.ft.iter_mut().zip(self.fi.iter()).zip(self.fa.iter()).take(n_i) {
            ft.iter_mut().zip(fi.iter().zip(fa)).for_each(|(f, (a, b))| *f = 2.0 * (a + b));
        }
        let active = n_i..n_i + n_a;
        self.fi.view_columns(active.clone()).matmul_prealloc(gamma, &mut self.ft.view_columns_mut(active.clone()));
        for (ft, q) in self.ft.iter_mut().skip(n_i).zip(self.q.iter()) {
            ft.iter_mut().zip(q).for_each(|(f, x)| *f += x);
        }
        for ft in self.ft.iter_mut().skip(n_i + n_a) {
            ft.fill(0.0);
        }
    }

    /// Adds `extra` (n_mo x n_act) to the active rows of the last `compute`'s generalized Fock matrix, `F_vq +=
    /// extra[(q, v)]`: a one-electron term that differs between the states, `sum_k w_k (C^T W_k C_A gamma_k)` for
    /// state k's operator `W_k` and 1-RDM `gamma_k`, which the averaged `F^I gamma` does not hold.
    pub fn add_active_rows(&mut self, extra: &Matrix<f64>) {
        for (ft, x) in self.ft.iter_mut().skip(self.n_doubly).zip(extra.iter()) {
            ft.iter_mut().zip(x).for_each(|(f, e)| *f += e);
        }
    }

    /// `F_pq` of the last `compute`.
    pub fn generalized(&self, p: usize, q: usize) -> f64 {
        self.ft[(q, p)]
    }

    /// Whether orbitals `p` and `q` carry the same supersymmetry label (always without labels).
    pub fn same_label(&self, p: usize, q: usize) -> bool {
        self.labels.as_ref().is_none_or(|labels| labels[p] == labels[q])
    }

    /// Whether `kappa_pq` is a parameter: p and q in different spaces, neither frozen, and of the same supersymmetry
    /// label (when there are labels).
    pub fn rotates(&self, p: usize, q: usize) -> bool {
        let (a, b) = (self.space(p), self.space(q));
        let same_label = self.labels.as_ref().is_none_or(|labels| labels[p] == labels[q]);
        a != b && a != Space::Frozen && b != Space::Frozen && same_label
    }

    /// The orbital gradient into `out` (n_mo x n_mo, antisymmetric): `out[(p, q)] = dE/dkappa_pq` for
    /// `C <- C exp(kappa)`, `2 (F_qp - F_pq)`, for the pairs that are parameters (`rotates`); zero elsewhere.
    pub fn gradient_into(&self, out: &mut Matrix<f64>) {
        for (q, column) in out.iter_mut().enumerate() {
            for (p, g) in column.iter_mut().enumerate() {
                // ft[(p, q)] = F_qp is this column's walk; ft[(q, p)] = F_pq the transposed partner.
                *g = if self.rotates(p, q) { 2.0 * (self.ft[(p, q)] - self.ft[(q, p)]) } else { 0.0 };
            }
        }
    }

    /// `FP = F^I + F^A` (MO) of the last `compute`.
    pub fn fock(&self, p: usize, q: usize) -> f64 {
        self.fi[(p, q)] + self.fa[(p, q)]
    }

    /// The one-particle density `D_pq` in the MO basis: 2 delta_pq for frozen and inactive orbitals, `gamma` within the
    /// active block, zero elsewhere.
    pub fn density(&self, p: usize, q: usize, gamma: &Matrix<f64>) -> f64 {
        match (self.space(p), self.space(q)) {
            (Space::Frozen | Space::Inactive, Space::Frozen | Space::Inactive) if p == q => 2.0,
            (Space::Active, Space::Active) => gamma[(p - self.n_doubly, q - self.n_doubly)],
            _ => 0.0,
        }
    }

    /// The occupation `D_pp` of orbital `p` (2 frozen and inactive, `gamma_tt` active, 0 virtual).
    pub fn occupation(&self, p: usize, gamma: &Matrix<f64>) -> f64 {
        match self.space(p) {
            Space::Frozen | Space::Inactive => 2.0,
            Space::Active => gamma[(p - self.n_doubly, p - self.n_doubly)],
            Space::Virtual => 0.0,
        }
    }

    /// The one-index approximation to the diagonal of the orbital Hessian for the pair (p, q) in different spaces:
    /// `2 (FP_pp D_qq + FP_qq D_pp) - 2 (F_pp + F_qq)` (D diagonal across spaces). Limits: an inactive-virtual pair
    /// gives RHF's `4 (eps_a - eps_i)`; an active orbital fully occupied behaves as inactive, empty as virtual.
    pub fn hessian_diagonal(&self, p: usize, q: usize, gamma: &Matrix<f64>) -> f64 {
        2.0 * (self.fock(p, p) * self.occupation(q, gamma) + self.fock(q, q) * self.occupation(p, gamma)) - 2.0 * (self.generalized(p, p) + self.generalized(q, q))
    }

    /// The number of MOs.
    pub fn n_orbitals(&self) -> usize {
        self.n_orbitals
    }
}
