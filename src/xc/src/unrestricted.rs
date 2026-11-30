// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Unrestricted (spin-polarized) Kohn-Sham exchange-correlation: Exc and the two spins' Vxc of the AO-basis spin
// densities on the grid, block by block (block.rs for the formulas), summed over the ranks. Called from the SCF's
// unrestricted Fock build.

use aedelsten::AedelstenContext;

use aedelsten::arrays::matrix::{Matrix, MatrixMathMut, MatrixTraitMut};
use runtime::communicator::Communicator;

use crate::block::{BlockScratch, FunctionalValues, PointValues};
use crate::ffi::ExchangeMixing;
use crate::grid::{GridSpec, XcGrid};
use crate::selection::{cite, combined_exchange_mixing, family_needs_gradient, family_needs_tau, init_components, XcComponent, XcSelection};

/// The grid and everything one Fock build's exchange-correlation needs: 2 n_ao^2 for the Vxc, the grid's (grid.rs),
/// and per block a few times the largest block's points or AOs squared.
pub struct UnrestrictedXc<'a> {
    grid: XcGrid<'a>,
    communicator: Communicator,
    components: Vec<XcComponent>,
    exchange_mixing: ExchangeMixing,
    vxc_a: Matrix<f64>,
    vxc_b: Matrix<f64>,
    scratch: BlockScratch,
    density_a: PointValues,
    density_b: PointValues,
    // libxc's layout: rho and tau (alpha, beta) per point, sigma (aa, ab, bb) per point.
    rho: Box<[f64]>,
    sigma: Box<[f64]>,
    tau: Box<[f64]>,
    values: FunctionalValues,
    coefficients: PointValues,
}

impl<'a> UnrestrictedXc<'a> {
    /// The functionals of `selection` on the context's grid `spec`, its AO values kept if they take at most
    /// `cache_limit` bytes.
    pub fn new(ctx: &'a AedelstenContext, selection: &XcSelection, spec: GridSpec, cache_limit: usize) -> Result<Self, String> {
        let components = init_components(selection, true)?;
        let needs_gradient = components.iter().any(|c| family_needs_gradient(c.family));
        let needs_tau = components.iter().any(|c| family_needs_tau(c.family));
        let exchange_mixing = combined_exchange_mixing(&components)?;
        let communicator = runtime::communicator::world();
        let grid = XcGrid::new(ctx, spec, needs_gradient, cache_limit, &communicator)?;
        let (max_points, max_aos) = (grid.max_points(), grid.max_aos());
        let n = ctx.get_n_cont();
        let sized = |on: bool, per: usize| vec![0.0; if on { per * max_points } else { 0 }].into_boxed_slice();
        cite(&components);
        Ok(UnrestrictedXc {
            grid,
            communicator,
            components,
            exchange_mixing,
            vxc_a: Matrix::new(n, n),
            vxc_b: Matrix::new(n, n),
            scratch: BlockScratch::new(max_aos, max_points),
            density_a: PointValues::new(max_points, needs_gradient, needs_tau),
            density_b: PointValues::new(max_points, needs_gradient, needs_tau),
            rho: sized(true, 2),
            sigma: sized(needs_gradient, 3),
            tau: sized(needs_tau, 2),
            values: FunctionalValues::new(max_points, true, needs_gradient, needs_tau),
            coefficients: PointValues::new(max_points, needs_gradient, needs_tau),
        })
    }

    /// See `RestrictedXc::exchange_mixing`.
    pub fn exchange_mixing(&self) -> ExchangeMixing {
        self.exchange_mixing
    }

    /// Adds the two spins' Vxc into `fock_alpha_ao` and `fock_beta_ao` (AO basis) and returns Exc, for the AO-basis
    /// spin densities `p_alpha` and `p_beta`.
    pub fn accumulate(
        &mut self,
        p_alpha: &Matrix<f64>,
        p_beta: &Matrix<f64>,
        fock_alpha_ao: &mut Matrix<f64>,
        fock_beta_ao: &mut Matrix<f64>,
    ) -> f64 {
        let _span = instrumentation::span(crate::restricted::XC_SPAN);
        self.vxc_a.fill(0.0);
        self.vxc_b.fill(0.0);
        let mut exc = 0.0;
        for b in 0..self.grid.n_blocks() {
            let basis = self.grid.basis(b);
            let n_points = basis.weights.len();
            let (a, bb) = (&mut self.density_a, &mut self.density_b);
            a.compute(&basis, p_alpha, &mut self.scratch);
            bb.compute(&basis, p_beta, &mut self.scratch);
            let (gradient, tau) = (a.has_gradient(), a.has_tau());
            for (rho, (ra, rb)) in self.rho.chunks_exact_mut(2).zip(a.rho.iter().zip(bb.rho.iter())).take(n_points) {
                rho.copy_from_slice(&[*ra, *rb]);
            }
            if gradient {
                for (g, sigma) in self.sigma.chunks_exact_mut(3).take(n_points).enumerate() {
                    let ga = [a.grad[0][g], a.grad[1][g], a.grad[2][g]];
                    let gb = [bb.grad[0][g], bb.grad[1][g], bb.grad[2][g]];
                    sigma[0] = ga[0] * ga[0] + ga[1] * ga[1] + ga[2] * ga[2];
                    sigma[1] = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
                    sigma[2] = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
                }
            }
            if tau {
                for (t, (ta, tb)) in self.tau.chunks_exact_mut(2).zip(a.tau.iter().zip(bb.tau.iter())).take(n_points) {
                    t.copy_from_slice(&[*ta, *tb]);
                }
            }
            let sigma = if gradient { &self.sigma[..3 * n_points] } else { &[][..] };
            let tau_values = if tau { &self.tau[..2 * n_points] } else { &[][..] };
            self.values.evaluate(&self.components, n_points, &self.rho[..2 * n_points], sigma, tau_values);
            let values = &self.values;
            exc += basis
                .weights
                .iter()
                .zip(self.rho.chunks_exact(2).zip(values.zk.iter()))
                .map(|(w, (rho, zk))| w * (rho[0] + rho[1]) * zk)
                .sum::<f64>();

            // Spin s (0 alpha, 1 beta), its density `own` and the other's `other`.
            for (s, own, other, vxc) in [(0, &*a, &*bb, &mut self.vxc_a), (1, &*bb, &*a, &mut self.vxc_b)] {
                let c = &mut self.coefficients;
                for (c0, (w, vrho)) in c.rho.iter_mut().zip(basis.weights.iter().zip(values.vrho.chunks_exact(2))) {
                    *c0 = 0.5 * w * vrho[s];
                }
                if gradient {
                    let own_sigma = 2 * s;
                    for (c_d, (own_d, other_d)) in c.grad.iter_mut().zip(own.grad.iter().zip(other.grad.iter())) {
                        for (c, ((w, vsigma), (g_own, g_other))) in c_d
                            .iter_mut()
                            .zip(basis.weights.iter().zip(values.vsigma.chunks_exact(3)).zip(own_d.iter().zip(other_d.iter())))
                        {
                            *c = w * (2.0 * vsigma[own_sigma] * g_own + vsigma[1] * g_other);
                        }
                    }
                }
                if tau {
                    for (ct, (w, vtau)) in c.tau.iter_mut().zip(basis.weights.iter().zip(values.vtau.chunks_exact(2))) {
                        *ct = 0.25 * w * vtau[s];
                    }
                }
                c.add_potential(&basis, &mut self.scratch, vxc);
            }
        }
        let mut total = [exc];
        self.communicator.sum(self.vxc_a.get_data_mut()).expect("Vxc summed over the ranks");
        self.communicator.sum(self.vxc_b.get_data_mut()).expect("Vxc summed over the ranks");
        self.communicator.sum(&mut total).expect("Exc summed over the ranks");
        fock_alpha_ao.add_in_place(&self.vxc_a);
        fock_beta_ao.add_in_place(&self.vxc_b);
        total[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixTrait;
    use crate::restricted::tests::{h2_context, test_density};
    use crate::RestrictedXc;

    /// With equal spin densities, P_alpha = P_beta = P / 2, the unrestricted Exc and Vxc are the restricted ones.
    #[test]
    fn equal_spins_give_the_restricted_result() {
        let ctx = h2_context();
        let n = ctx.get_n_cont();
        let p = test_density(n, 0.4);
        let half = test_density(n, 0.2);
        for name in ["lda", "pbe", "tpss", "b3lyp"] {
            let selection = XcSelection::parse(name).unwrap();
            let mut restricted = RestrictedXc::new(&ctx, &selection, GridSpec::default(), usize::MAX).unwrap();
            let mut unrestricted = UnrestrictedXc::new(&ctx, &selection, GridSpec::default(), 0).unwrap();
            let mut f = Matrix::<f64>::new(n, n);
            let (mut fa, mut fb) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
            let e = restricted.accumulate(&p, &mut f);
            let e_u = unrestricted.accumulate(&half, &half, &mut fa, &mut fb);
            assert!((e - e_u).abs() < 1e-12 * e.abs(), "{name}: Exc {e} against {e_u}");
            for ((x, y), z) in f.get_data().iter().zip(fa.get_data()).zip(fb.get_data()) {
                assert!((x - y).abs() < 1e-11 && (x - z).abs() < 1e-11, "{name}: Vxc {x} against {y}, {z}");
            }
        }
    }
}
