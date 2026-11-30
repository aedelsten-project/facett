// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The work on one block of the grid, shared by the restricted and unrestricted builders: one spin density's rho,
// grad rho and tau on the block's points, the libxc functionals there, and one spin's Vxc from the potential's
// coefficients. With rho(g) = sum_pq P_pq phi_p(g) phi_q(g) for a symmetric P:
//
//   rho(g)      = sum_p phi_p(g) (P phi)_p(g)
//   grad rho(g) = 2 sum_p grad phi_p(g) (P phi)_p(g)
//   tau(g)      = 1/2 sum_d sum_p d_d phi_p(g) (P d_d phi)_p(g)
//
// and Vxc_pq = dExc/dP_pq = sum_g w(g) [v_rho phi_p phi_q + (v_grad . grad phi_p) phi_q + (v_grad . grad phi_q) phi_p
// + v_tau 1/2 grad phi_p . grad phi_q], v_grad = 2 v_sigma grad rho (restricted), = 2 v_sigma_ss grad rho_s +
// v_sigma_ab grad rho_s' (spin s). That is Vxc = M + M^T with
//
//   M = (c_0 phi + sum_d c_d d_d phi) phi^T + sum_d (c_tau d_d phi) d_d phi^T,
//
// the coefficients per point c_0 = w v_rho / 2, c_d = w (v_grad)_d, c_tau = w v_tau / 4.

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math::{add_scaled_in_place, dot, scale_in_place};

use crate::grid::BlockBasis;
use crate::selection::{family_needs_gradient, family_needs_tau, XcComponent};

/// Scratch of one block, the largest block's size: the density matrix on its AOs, one AO-by-point product and one
/// AO-by-AO product.
pub struct BlockScratch {
    density: Box<[f64]>,
    products: Box<[f64]>,
    potential: Box<[f64]>,
}

impl BlockScratch {
    /// The scratch of blocks of at most `max_aos` AOs and `max_points` points.
    pub fn new(max_aos: usize, max_points: usize) -> Self {
        BlockScratch {
            density: vec![0.0; max_aos * max_aos].into_boxed_slice(),
            products: vec![0.0; max_aos * max_points].into_boxed_slice(),
            potential: vec![0.0; max_aos * max_aos].into_boxed_slice(),
        }
    }
}

/// Per-point values of one spin on a block: rho, the gradient's components and tau (`compute`); or the potential's
/// coefficients c_0, c_d and c_tau (`add_potential`). Each `max_points` long, the gradient and tau empty when not
/// needed.
pub struct PointValues {
    /// rho, or c_0.
    pub rho: Box<[f64]>,
    /// The gradient's components, or c_d; empty when not needed.
    pub grad: [Box<[f64]>; 3],
    /// tau, or c_tau; empty when not needed.
    pub tau: Box<[f64]>,
}

impl PointValues {
    /// For `max_points` points, with the gradient and tau when asked for.
    pub fn new(max_points: usize, gradient: bool, tau: bool) -> Self {
        let sized = |on: bool| vec![0.0; if on { max_points } else { 0 }].into_boxed_slice();
        PointValues { rho: sized(true), grad: [sized(gradient), sized(gradient), sized(gradient)], tau: sized(tau) }
    }

    /// Whether the gradient is held.
    pub fn has_gradient(&self) -> bool {
        !self.grad[0].is_empty()
    }

    /// Whether tau is held.
    pub fn has_tau(&self) -> bool {
        !self.tau.is_empty()
    }

    /// rho, grad rho and tau of the AO-basis density `p` (symmetric) on the block's points.
    pub fn compute(&mut self, basis: &BlockBasis, p: &Matrix<f64>, scratch: &mut BlockScratch) {
        let _span = instrumentation::fine_span("xc: density");
        let (n_aos, n_points) = (basis.aos.len(), basis.weights.len());
        let mut p_block = MatrixViewMut::new(n_aos, n_aos, &mut scratch.density[..n_aos * n_aos]);
        for (col, &nu) in p_block.iter_col_mut().zip(basis.aos) {
            let p_col = p.get_col(nu);
            for (v, &mu) in col.iter_mut().zip(basis.aos) {
                *v = p_col[mu];
            }
        }
        let mut product = MatrixViewMut::new(n_aos, n_points, &mut scratch.products[..n_aos * n_points]);
        p_block.matmul_prealloc(&basis.phi, &mut product);
        for (rho, (phi, pphi)) in self.rho.iter_mut().zip(basis.phi.iter_col().zip(product.iter_col())) {
            *rho = dot(phi, pphi);
        }
        if let (Some(grad_phi), true) = (&basis.grad, self.has_gradient()) {
            for (component, grad_phi_d) in self.grad.iter_mut().zip(grad_phi) {
                for (g, (dphi, pphi)) in component.iter_mut().zip(grad_phi_d.iter_col().zip(product.iter_col())) {
                    *g = 2.0 * dot(dphi, pphi);
                }
            }
        }
        if let (Some(grad_phi), true) = (&basis.grad, self.has_tau()) {
            self.tau[..n_points].fill(0.0);
            for grad_phi_d in grad_phi {
                p_block.matmul_prealloc(grad_phi_d, &mut product);
                for (t, (dphi, pdphi)) in self.tau.iter_mut().zip(grad_phi_d.iter_col().zip(product.iter_col())) {
                    *t += 0.5 * dot(dphi, pdphi);
                }
            }
        }
    }

    /// `vxc += M + M^T` on the block's AOs, these values being the coefficients c_0, c_d and c_tau.
    pub fn add_potential(&self, basis: &BlockBasis, scratch: &mut BlockScratch, vxc: &mut Matrix<f64>) {
        let _span = instrumentation::fine_span("xc: potential");
        let (n_aos, n_points) = (basis.aos.len(), basis.weights.len());
        let mut a = MatrixViewMut::new(n_aos, n_points, &mut scratch.products[..n_aos * n_points]);
        for (g, a_col) in a.iter_col_mut().enumerate() {
            a_col.copy_from_slice(basis.phi.get_col(g));
            scale_in_place(a_col, self.rho[g]);
            if let (Some(grad_phi), true) = (&basis.grad, self.has_gradient()) {
                for (component, grad_phi_d) in self.grad.iter().zip(grad_phi) {
                    add_scaled_in_place(a_col, grad_phi_d.get_col(g), component[g]);
                }
            }
        }
        let mut m = MatrixViewMut::new(n_aos, n_aos, &mut scratch.potential[..n_aos * n_aos]);
        a.matmul_prealloc(&basis.phi.view_transposed(), &mut m);
        if let (Some(grad_phi), true) = (&basis.grad, self.has_tau()) {
            for grad_phi_d in grad_phi {
                for ((a_col, dphi), &c) in a.iter_col_mut().zip(grad_phi_d.iter_col()).zip(self.tau.iter()) {
                    a_col.copy_from_slice(dphi);
                    scale_in_place(a_col, c);
                }
                a.matmul_scaled_prealloc(&grad_phi_d.view_transposed(), &mut m, 1.0, 1.0);
            }
        }
        let m = MatrixView::new(n_aos, n_aos, &scratch.potential[..n_aos * n_aos]);
        for (j, (m_col, &nu)) in m.iter_col().zip(basis.aos).enumerate() {
            let v_col = vxc.get_col_mut(nu);
            for (i, (m_ij, &mu)) in m_col.iter().zip(basis.aos).enumerate() {
                v_col[mu] += m_ij + m[(j, i)];
            }
        }
    }
}

/// libxc's values on a block, summed over the selection's components: the energy per particle and the derivatives
/// with respect to rho, sigma and tau, in libxc's layout (spin components interleaved per point). Every buffer
/// `max_points` times its number of spin components long; the laplacian's always zero.
pub struct FunctionalValues {
    /// The energy per particle.
    pub zk: Box<[f64]>,
    /// d/d rho.
    pub vrho: Box<[f64]>,
    /// d/d sigma.
    pub vsigma: Box<[f64]>,
    /// d/d tau.
    pub vtau: Box<[f64]>,
    lapl: Box<[f64]>,
    component: [Box<[f64]>; 5],
}

impl FunctionalValues {
    /// For `max_points` points, polarized (two rho and three sigma components per point) or not.
    pub fn new(max_points: usize, polarized: bool, gradient: bool, tau: bool) -> Self {
        let (n_rho, n_sigma) = if polarized { (2, 3) } else { (1, 1) };
        let sized = |on: bool, per: usize| vec![0.0; if on { per * max_points } else { 0 }].into_boxed_slice();
        FunctionalValues {
            zk: sized(true, 1),
            vrho: sized(true, n_rho),
            vsigma: sized(gradient, n_sigma),
            vtau: sized(tau, n_rho),
            lapl: sized(tau, n_rho),
            component: [sized(true, 1), sized(true, n_rho), sized(gradient, n_sigma), sized(tau, n_rho), sized(tau, n_rho)],
        }
    }

    /// The functionals at `n_points` points of rho, sigma and tau (libxc's layout); each component evaluated by its
    /// own family.
    pub fn evaluate(&mut self, components: &[XcComponent], n_points: usize, rho: &[f64], sigma: &[f64], tau: &[f64]) {
        let _span = instrumentation::fine_span("xc: functionals");
        let n_rho = rho.len() / n_points;
        let n_sigma = if sigma.is_empty() { 0 } else { sigma.len() / n_points };
        let (zk, vrho) = (&mut self.zk[..n_points], &mut self.vrho[..n_rho * n_points]);
        zk.fill(0.0);
        vrho.fill(0.0);
        let vsigma = &mut self.vsigma[..n_sigma * n_points];
        vsigma.fill(0.0);
        let vtau_len = if tau.is_empty() { 0 } else { n_rho * n_points };
        let vtau = &mut self.vtau[..vtau_len];
        vtau.fill(0.0);
        let [c_zk, c_vrho, c_vsigma, c_vtau, c_vlapl] = &mut self.component;
        let (c_zk, c_vrho) = (&mut c_zk[..n_points], &mut c_vrho[..n_rho * n_points]);
        for component in components {
            if family_needs_tau(component.family) {
                let (c_vsigma, c_vtau, c_vlapl) = (&mut c_vsigma[..n_sigma * n_points], &mut c_vtau[..vtau_len], &mut c_vlapl[..vtau_len]);
                component.functional.eval_mgga(rho, sigma, &self.lapl[..vtau_len], tau, c_zk, c_vrho, c_vsigma, c_vlapl, c_vtau);
                add_scaled_in_place(vsigma, c_vsigma, 1.0);
                add_scaled_in_place(vtau, c_vtau, 1.0);
            } else if family_needs_gradient(component.family) {
                let c_vsigma = &mut c_vsigma[..n_sigma * n_points];
                component.functional.eval_gga(rho, sigma, c_zk, c_vrho, c_vsigma);
                add_scaled_in_place(vsigma, c_vsigma, 1.0);
            } else {
                component.functional.eval_lda(rho, c_zk, c_vrho);
            }
            add_scaled_in_place(zk, c_zk, 1.0);
            add_scaled_in_place(vrho, c_vrho, 1.0);
        }
    }
}
