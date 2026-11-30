// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The exchange-correlation kernel of linear response: the change of Vxc along a change D1 of the density at a fixed
// ground state, `K[D1]_pq = d/dh Vxc_pq[P + h D1]` (adiabatic: libxc's second derivatives at the ground-state density;
// E. K. U. Gross, W. Kohn, Phys. Rev. Lett. 55, 2850 (1985)). Restricted: P and D1 are total densities and Vxc is the
// closed shell's; unrestricted: one D1 per spin, one K per spin.
//
// Vxc is M + M^T with the per-point coefficients of block.rs (c_0 = w v_rho / 2, c_d = w (v_grad)_d,
// c_tau = w v_tau / 4), so K is the same with the coefficients' derivatives along D1. With rho1, grad rho1 and tau1 of
// D1 (block.rs's `compute`, linear in the density) and the ground state's grad rho:
//
//   restricted:   sigma1 = 2 grad rho . grad rho1
//                 dv_rho   = f_rr rho1 + f_rs sigma1 + f_rt tau1
//                 dv_sigma = f_rs rho1 + f_ss sigma1 + f_st tau1
//                 dv_tau   = f_rt rho1 + f_st sigma1 + f_tt tau1
//                 d(v_grad) = 2 dv_sigma grad rho + 2 v_sigma grad rho1
//   unrestricted: sigma1_aa = 2 grad rho_a . grad rho1_a,
//                 sigma1_ab = grad rho_a . grad rho1_b + grad rho1_a . grad rho_b,
//                 sigma1_bb likewise; dv_rho_s, dv_sigma_c and dv_tau_s the sums of libxc's second derivatives over
//                 every rho1_t, sigma1_c' and tau1_t; d(v_grad)_s = 2 dv_sigma_ss grad rho_s + 2 v_sigma_ss grad rho1_s
//                 + dv_sigma_ab grad rho_s' + v_sigma_ab grad rho1_s'.
//
// The ground state's per-point quantities (its gradient, v_sigma and the second derivatives) are evaluated once, in
// `new`, and kept: `bytes` per point, from 1 (restricted LDA) to 37 doubles (unrestricted meta-GGA). Each `apply` is
// one pass over the grid with the transition density alone. The kernel is the same whatever hybrid the functional is:
// the exact exchange is the caller's (K of the ERIs).

use aedelsten::AedelstenContext;
use aedelsten::arrays::matrix::{Matrix, MatrixTraitMut};
use runtime::communicator::Communicator;

use aedelsten::arrays::vector_math::add_scaled_in_place;

use crate::block::{BlockScratch, FunctionalValues, PointValues};
use crate::grid::{GridSpec, XcGrid};
use crate::ffi::ExchangeMixing;
use crate::selection::{cite, combined_exchange_mixing, family_needs_gradient, family_needs_tau, init_components, XcComponent, XcSelection};

/// The span of a kernel's application.
pub(crate) const KERNEL_SPAN: &str = "Exchange-correlation kernel";

/// The index of the symmetric pair (s, t), s <= t, of two spin components: aa, ab, bb.
fn pair2(s: usize, t: usize) -> usize {
    let (s, t) = (s.min(t), s.max(t));
    s + t
}

/// The index of the symmetric pair (c, c'), c <= c', of the three sigma components, the upper triangle row by row.
fn pair3(c: usize, d: usize) -> usize {
    let (c, d) = (c.min(d), c.max(d));
    [[0, 1, 2], [1, 3, 4], [2, 4, 5]][c][d]
}

/// The ground state's quantities on the rank's points, block after block, in libxc's layouts (spin components
/// interleaved per point); the gradient per point and spin, x, y, z.
struct GroundState {
    offsets: Vec<usize>,
    grad: Vec<f64>,
    vsigma: Vec<f64>,
    v2rho2: Vec<f64>,
    v2rhosigma: Vec<f64>,
    v2sigma2: Vec<f64>,
    v2rhotau: Vec<f64>,
    v2sigmatau: Vec<f64>,
    v2tau2: Vec<f64>,
}

/// The kernel of a selection at a ground-state density (this module's comment).
pub struct XcKernel<'a> {
    grid: XcGrid<'a>,
    exchange_mixing: ExchangeMixing,
    communicator: Communicator,
    polarized: bool,
    gradient: bool,
    tau: bool,
    ground: GroundState,
    scratch: BlockScratch,
    response: [PointValues; 2],
    coefficients: PointValues,
    /// The derivatives of the three sigma components at one point (unrestricted).
    dv_sigma: [f64; 3],
}

impl<'a> XcKernel<'a> {
    /// The kernel of `selection` on the grid `spec` at the ground state `densities` (AO basis, symmetric): the total
    /// density for a restricted reference, the alpha and beta densities for an unrestricted one. The AO values kept if
    /// they take at most `cache_limit` bytes. A functional whose second derivatives libxc does not implement is an
    /// error. Collective under MPI (each rank its blocks).
    pub fn new(ctx: &'a AedelstenContext, selection: &XcSelection, spec: GridSpec, cache_limit: usize, densities: &[&Matrix<f64>]) -> Result<Self, String> {
        let polarized = match densities.len() {
            1 => false,
            2 => true,
            k => return Err(format!("the exchange-correlation kernel takes one density (restricted) or two (unrestricted), not {k}")),
        };
        let components = init_components(selection, polarized)?;
        if let Some((c, _)) = selection.components.iter().zip(&components).find(|(_, c)| !c.functional.has_second_derivatives()) {
            return Err(format!("libxc has no second derivatives of the functional with id {} (its kernel for linear response)", c.id));
        }
        let gradient = components.iter().any(|c| family_needs_gradient(c.family));
        let tau = components.iter().any(|c| family_needs_tau(c.family));
        let exchange_mixing = combined_exchange_mixing(&components)?;
        let communicator = runtime::communicator::world();
        let mut grid = XcGrid::new(ctx, spec, gradient, cache_limit, &communicator)?;
        let (max_points, max_aos) = (grid.max_points(), grid.max_aos());
        let mut scratch = BlockScratch::new(max_aos, max_points);
        let ground = ground_state(&mut grid, &components, densities, gradient, tau, &mut scratch, max_points);
        cite(&components);
        Ok(XcKernel {
            grid,
            exchange_mixing,
            communicator,
            polarized,
            gradient,
            tau,
            ground,
            scratch,
            response: [PointValues::new(max_points, gradient, tau), PointValues::new(max_points, gradient, tau)],
            coefficients: PointValues::new(max_points, gradient, tau),
            dv_sigma: [0.0; 3],
        })
    }

    /// The selection's exact-exchange mixing (as `RestrictedXc::exchange_mixing`): the caller's share of the kernel.
    pub fn exchange_mixing(&self) -> ExchangeMixing {
        self.exchange_mixing
    }

    /// The bytes kept per point of the rank's grid (beyond the grid's own): the ground state's gradient, v_sigma and
    /// second derivatives.
    pub fn bytes_per_point(polarized: bool, gradient: bool, tau: bool) -> usize {
        let (n_rho, n_sigma) = if polarized { (2, 3) } else { (1, 1) };
        let pairs = |k: usize| if polarized { k * (k + 1) / 2 } else { 1 };
        let mut doubles = pairs(2);
        if gradient {
            doubles += 3 * n_rho + n_sigma + n_rho * n_sigma + pairs(3);
        }
        if tau {
            doubles += n_rho * n_rho + n_sigma * n_rho + pairs(2);
        }
        8 * doubles
    }

    /// The bytes this kernel keeps beyond its grid.
    pub fn bytes(&self) -> usize {
        Self::bytes_per_point(self.polarized, self.gradient, self.tau) * self.ground.offsets.last().copied().unwrap_or(0)
    }

    /// `out[s] = K_s[D1]` (AO basis, overwritten), for `d1` one symmetric density (restricted) or one per spin
    /// (unrestricted), summed over the ranks. Allocates nothing. Collective under MPI.
    pub fn apply(&mut self, d1: &[&Matrix<f64>], out: &mut [Matrix<f64>]) {
        let spins = if self.polarized { 2 } else { 1 };
        assert!(d1.len() == spins && out.len() == spins, "the kernel takes {spins} densities and outputs");
        let _span = instrumentation::span(KERNEL_SPAN);
        for k in out.iter_mut() {
            k.fill(0.0);
        }
        for b in 0..self.grid.n_blocks() {
            let basis = self.grid.basis(b);
            let (n_points, offset) = (basis.weights.len(), self.ground.offsets[b]);
            for (response, d) in self.response.iter_mut().zip(d1) {
                response.compute(&basis, d, &mut self.scratch);
            }
            for (s, k) in out.iter_mut().enumerate() {
                if self.polarized {
                    unrestricted_coefficients(&self.ground, &self.response, &mut self.coefficients, &mut self.dv_sigma, basis.weights, offset, n_points, s, self.gradient, self.tau);
                } else {
                    restricted_coefficients(&self.ground, &self.response[0], &mut self.coefficients, basis.weights, offset, n_points, self.gradient, self.tau);
                }
                self.coefficients.add_potential(&basis, &mut self.scratch, k);
            }
        }
        for k in out.iter_mut() {
            self.communicator.sum(k.get_data_mut()).expect("the kernel summed over the ranks");
        }
    }
}

/// The ground state's per-point quantities on every block of `grid` (`GroundState`), from libxc's first and second
/// derivatives summed over the components. One-shot.
fn ground_state(
    grid: &mut XcGrid<'_>,
    components: &[XcComponent],
    densities: &[&Matrix<f64>],
    gradient: bool,
    tau: bool,
    scratch: &mut BlockScratch,
    max_points: usize,
) -> GroundState {
    let polarized = densities.len() == 2;
    let (n_rho, n_sigma) = if polarized { (2, 3) } else { (1, 1) };
    let pairs = |k: usize| if polarized { k * (k + 1) / 2 } else { 1 };
    // Values per point of each kept array: rho-rho, rho-sigma, sigma-sigma, rho-tau, sigma-tau, tau-tau.
    let per = [pairs(2), n_rho * n_sigma, pairs(3), n_rho * n_rho, n_sigma * n_rho, pairs(2)];
    let present = [true, gradient, gradient, tau, tau, tau];
    let mut offsets = Vec::with_capacity(grid.n_blocks() + 1);
    let mut total = 0;
    for b in 0..grid.n_blocks() {
        offsets.push(total);
        total += grid.basis(b).weights.len();
    }
    offsets.push(total);
    let sized = |on: bool, count: usize| vec![0.0; if on { count } else { 0 }];
    let mut second: [Vec<f64>; 6] = std::array::from_fn(|k| sized(present[k], per[k] * total));
    let mut grad = sized(gradient, 3 * n_rho * total);
    let mut vsigma = sized(gradient, n_sigma * total);

    // Per block: the ground state's values and libxc's inputs and outputs.
    let mut points = [PointValues::new(max_points, gradient, tau), PointValues::new(max_points, gradient, tau)];
    let (mut rho, mut sigma) = (sized(true, n_rho * max_points), sized(gradient, n_sigma * max_points));
    let (mut tau_values, lapl) = (sized(tau, n_rho * max_points), sized(tau, n_rho * max_points));
    let mut first = FunctionalValues::new(max_points, polarized, gradient, tau);
    let mut block: [Vec<f64>; 6] = std::array::from_fn(|k| sized(present[k], per[k] * max_points));
    let mut lapl_scratch = sized(tau, 17 * max_points);
    for b in 0..grid.n_blocks() {
        let basis = grid.basis(b);
        let (n, at) = (basis.weights.len(), offsets[b]);
        for (values, p) in points.iter_mut().zip(densities) {
            values.compute(&basis, p, scratch);
        }
        // libxc's layout: the spins interleaved per point; the gradient kept per point and spin.
        for (s, values) in points[..n_rho].iter().enumerate() {
            for g in 0..n {
                rho[n_rho * g + s] = values.rho[g];
                if tau {
                    tau_values[n_rho * g + s] = values.tau[g];
                }
                if gradient {
                    for (d, component) in values.grad.iter().enumerate() {
                        grad[d + 3 * (s + n_rho * (at + g))] = component[g];
                    }
                }
            }
        }
        if gradient {
            let dot = |x: &[f64], y: &[f64]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
            for (g, point) in grad[3 * n_rho * at..3 * n_rho * (at + n)].chunks_exact(3 * n_rho).enumerate() {
                if polarized {
                    let (a, b) = point.split_at(3);
                    sigma[3 * g..3 * g + 3].copy_from_slice(&[dot(a, a), dot(a, b), dot(b, b)]);
                } else {
                    sigma[g] = dot(point, point);
                }
            }
        }
        let rho_b = &rho[..n_rho * n];
        let sigma_b = if gradient { &sigma[..n_sigma * n] } else { &[][..] };
        let tau_b = if tau { &tau_values[..n_rho * n] } else { &[][..] };
        first.evaluate(components, n, rho_b, sigma_b, tau_b);
        if gradient {
            vsigma[n_sigma * at..n_sigma * (at + n)].copy_from_slice(&first.vsigma[..n_sigma * n]);
        }
        for component in components {
            // A component of a lower family leaves the higher terms zero.
            for (values, &count) in block.iter_mut().zip(&per) {
                let len = values.len().min(count * n);
                values[..len].fill(0.0);
            }
            let [rr, rs, ss, rt, st, tt] = &mut block;
            let cut = |v: &mut Vec<f64>, count: usize| -> std::ops::Range<usize> { 0..v.len().min(count * n) };
            let (r_rr, r_rs, r_ss, r_rt, r_st, r_tt) = (cut(rr, per[0]), cut(rs, per[1]), cut(ss, per[2]), cut(rt, per[3]), cut(st, per[4]), cut(tt, per[5]));
            if family_needs_tau(component.family) {
                component.functional.eval_mgga_second(
                    rho_b, sigma_b, &lapl[..n_rho * n], tau_b,
                    &mut rr[r_rr], &mut rs[r_rs], &mut rt[r_rt], &mut ss[r_ss], &mut st[r_st], &mut tt[r_tt],
                    &mut lapl_scratch[..17 * n],
                );
            } else if family_needs_gradient(component.family) {
                component.functional.eval_gga_second(rho_b, sigma_b, &mut rr[r_rr], &mut rs[r_rs], &mut ss[r_ss]);
            } else {
                component.functional.eval_lda_second(rho_b, &mut rr[r_rr]);
            }
            for ((kept, values), &count) in second.iter_mut().zip(&block).zip(&per) {
                if !kept.is_empty() {
                    add_scaled_in_place(&mut kept[count * at..count * (at + n)], &values[..count * n], 1.0);
                }
            }
        }
    }
    let [v2rho2, v2rhosigma, v2sigma2, v2rhotau, v2sigmatau, v2tau2] = second;
    GroundState { offsets, grad, vsigma, v2rho2, v2rhosigma, v2sigma2, v2rhotau, v2sigmatau, v2tau2 }
}

/// The kernel's coefficients of a restricted reference on one block (points `offset..offset + n` of the ground state):
/// this module's comment, into `c` as block.rs's `add_potential` takes them.
#[allow(clippy::too_many_arguments)]
fn restricted_coefficients(ground: &GroundState, response: &PointValues, c: &mut PointValues, weights: &[f64], offset: usize, n: usize, gradient: bool, tau: bool) {
    for g in 0..n {
        let (at, w) = (offset + g, weights[g]);
        let rho1 = response.rho[g];
        let (mut sigma1, mut tau1) = (0.0, 0.0);
        let grad0 = if gradient { &ground.grad[3 * at..3 * at + 3] } else { &[][..] };
        if gradient {
            sigma1 = 2.0 * (grad0[0] * response.grad[0][g] + grad0[1] * response.grad[1][g] + grad0[2] * response.grad[2][g]);
        }
        if tau {
            tau1 = response.tau[g];
        }
        let mut dv_rho = ground.v2rho2[at] * rho1;
        if gradient {
            dv_rho += ground.v2rhosigma[at] * sigma1;
            let mut dv_sigma = ground.v2rhosigma[at] * rho1 + ground.v2sigma2[at] * sigma1;
            if tau {
                dv_sigma += ground.v2sigmatau[at] * tau1;
            }
            for (d, c_d) in c.grad.iter_mut().enumerate() {
                c_d[g] = w * (2.0 * dv_sigma * grad0[d] + 2.0 * ground.vsigma[at] * response.grad[d][g]);
            }
        }
        if tau {
            dv_rho += ground.v2rhotau[at] * tau1;
            let dv_tau = ground.v2rhotau[at] * rho1 + ground.v2sigmatau[at] * sigma1 + ground.v2tau2[at] * tau1;
            c.tau[g] = 0.25 * w * dv_tau;
        }
        c.rho[g] = 0.5 * w * dv_rho;
    }
}

/// The kernel's coefficients of spin `s` of an unrestricted reference on one block (this module's comment), into `c`;
/// `dv_sigma` the three sigma components' derivatives at a point.
#[allow(clippy::too_many_arguments)]
fn unrestricted_coefficients(
    ground: &GroundState,
    response: &[PointValues; 2],
    c: &mut PointValues,
    dv_sigma: &mut [f64; 3],
    weights: &[f64],
    offset: usize,
    n: usize,
    s: usize,
    gradient: bool,
    tau: bool,
) {
    let other = 1 - s;
    for g in 0..n {
        let (at, w) = (offset + g, weights[g]);
        let rho1 = [response[0].rho[g], response[1].rho[g]];
        let tau1 = if tau { [response[0].tau[g], response[1].tau[g]] } else { [0.0; 2] };
        let grad0 = |t: usize| &ground.grad[3 * (t + 2 * at)..3 * (t + 2 * at) + 3];
        let grad1 = |t: usize| [response[t].grad[0][g], response[t].grad[1][g], response[t].grad[2][g]];
        let dot = |x: &[f64], y: &[f64]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        let sigma1 = if gradient {
            let (g0a, g0b, g1a, g1b) = (grad0(0), grad0(1), grad1(0), grad1(1));
            [2.0 * dot(g0a, &g1a), dot(g0a, &g1b) + dot(&g1a, g0b), 2.0 * dot(g0b, &g1b)]
        } else {
            [0.0; 3]
        };
        let mut dv_rho: f64 = (0..2).map(|t| ground.v2rho2[3 * at + pair2(s, t)] * rho1[t]).sum();
        if gradient {
            dv_rho += (0..3).map(|k| ground.v2rhosigma[6 * at + 3 * s + k] * sigma1[k]).sum::<f64>();
            for (k, dv) in dv_sigma.iter_mut().enumerate() {
                *dv = (0..2).map(|t| ground.v2rhosigma[6 * at + 3 * t + k] * rho1[t]).sum::<f64>()
                    + (0..3).map(|l| ground.v2sigma2[6 * at + pair3(k, l)] * sigma1[l]).sum::<f64>();
                if tau {
                    *dv += (0..2).map(|t| ground.v2sigmatau[6 * at + 2 * k + t] * tau1[t]).sum::<f64>();
                }
            }
            let (own, cross) = (2 * s, 1);
            let vsigma = &ground.vsigma[3 * at..3 * at + 3];
            let (g0s, g0o, g1s, g1o) = (grad0(s), grad0(other), grad1(s), grad1(other));
            for (d, c_d) in c.grad.iter_mut().enumerate() {
                c_d[g] = w * (2.0 * dv_sigma[own] * g0s[d] + 2.0 * vsigma[own] * g1s[d] + dv_sigma[cross] * g0o[d] + vsigma[cross] * g1o[d]);
            }
        }
        if tau {
            dv_rho += (0..2).map(|t| ground.v2rhotau[4 * at + 2 * s + t] * tau1[t]).sum::<f64>();
            let dv_tau = (0..2).map(|t| ground.v2rhotau[4 * at + 2 * t + s] * rho1[t]).sum::<f64>()
                + (0..3).map(|k| ground.v2sigmatau[6 * at + 2 * k + s] * sigma1[k]).sum::<f64>()
                + (0..2).map(|t| ground.v2tau2[3 * at + pair2(s, t)] * tau1[t]).sum::<f64>();
            c.tau[g] = 0.25 * w * dv_tau;
        }
        c.rho[g] = 0.5 * w * dv_rho;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::{MatrixMathMut, MatrixTrait};
    use crate::restricted::tests::{h2_context, test_density};
    use crate::{RestrictedXc, UnrestrictedXc};

    /// A symmetric change of the density with no structure.
    fn change(n: usize, salt: f64) -> Matrix<f64> {
        let mut d = Matrix::<f64>::new(n, n);
        for j in 0..n {
            for i in 0..n {
                let (lo, hi) = (i.min(j), i.max(j));
                d[(i, j)] = 0.05 * ((lo * 3 + hi * 5) as f64 * 0.7 + salt).sin();
            }
        }
        d
    }

    fn largest(m: &Matrix<f64>) -> f64 {
        m.get_data().iter().fold(0.0, |a, &x| a.max(x.abs()))
    }

    /// The kernel is the derivative of Vxc along D1 (central differences), restricted and unrestricted, for every
    /// family: LDA, GGA (PBE), meta-GGA (TPSS) and a hybrid's libxc part (B3LYP).
    #[test]
    fn the_kernel_is_the_derivative_of_vxc() {
        let ctx = h2_context();
        let n = ctx.get_n_cont();
        let h = 1e-5;
        for name in ["lda", "pbe", "tpss", "b3lyp"] {
            let selection = XcSelection::parse(name).unwrap();
            // Restricted.
            let p = test_density(n, 0.3);
            let d1 = change(n, 0.4);
            let mut kernel = XcKernel::new(&ctx, &selection, GridSpec::default(), usize::MAX, &[&p]).unwrap();
            let mut k = [Matrix::<f64>::new(n, n)];
            kernel.apply(&[&d1], &mut k);
            let mut xc = RestrictedXc::new(&ctx, &selection, GridSpec::default(), usize::MAX).unwrap();
            let vxc = |xc: &mut RestrictedXc<'_>, sign: f64| {
                let mut shifted = p.clone();
                shifted.add_scaled_in_place(&d1, sign * h);
                let mut v = Matrix::<f64>::new(n, n);
                xc.accumulate(&shifted, &mut v);
                v
            };
            let (plus, minus) = (vxc(&mut xc, 1.0), vxc(&mut xc, -1.0));
            let mut finite = plus.clone();
            finite.add_scaled_in_place(&minus, -1.0);
            finite.scale_in_place(0.5 / h);
            let mut difference = finite.clone();
            difference.add_scaled_in_place(&k[0], -1.0);
            assert!(largest(&difference) < 1e-6 * largest(&finite).max(1.0), "{name} restricted: off by {:e} of {:e}", largest(&difference), largest(&finite));

            // Unrestricted: different spin densities and changes.
            let (pa, pb) = (test_density(n, 0.2), test_density(n, 0.12));
            let (da, db) = (change(n, 1.3), change(n, 2.9));
            let mut kernel = XcKernel::new(&ctx, &selection, GridSpec::default(), usize::MAX, &[&pa, &pb]).unwrap();
            let mut k = [Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n)];
            kernel.apply(&[&da, &db], &mut k);
            let mut xc = UnrestrictedXc::new(&ctx, &selection, GridSpec::default(), usize::MAX).unwrap();
            let vxc = |xc: &mut UnrestrictedXc<'_>, sign: f64| {
                let (mut a, mut b) = (pa.clone(), pb.clone());
                a.add_scaled_in_place(&da, sign * h);
                b.add_scaled_in_place(&db, sign * h);
                let (mut va, mut vb) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
                xc.accumulate(&a, &b, &mut va, &mut vb);
                [va, vb]
            };
            let (plus, minus) = (vxc(&mut xc, 1.0), vxc(&mut xc, -1.0));
            for s in 0..2 {
                let mut finite = plus[s].clone();
                finite.add_scaled_in_place(&minus[s], -1.0);
                finite.scale_in_place(0.5 / h);
                let mut difference = finite.clone();
                difference.add_scaled_in_place(&k[s], -1.0);
                assert!(largest(&difference) < 1e-6 * largest(&finite).max(1.0), "{name} unrestricted, spin {s}: off by {:e} of {:e}", largest(&difference), largest(&finite));
            }
        }
    }

    /// An application of the kernel with kept AO values allocates nothing.
    #[test]
    fn an_application_allocates_nothing() {
        let ctx = h2_context();
        let n = ctx.get_n_cont();
        let (pa, pb) = (test_density(n, 0.2), test_density(n, 0.12));
        let mut kernel = XcKernel::new(&ctx, &XcSelection::parse("tpss").unwrap(), GridSpec::default(), usize::MAX, &[&pa, &pb]).unwrap();
        let (da, db) = (change(n, 1.3), change(n, 2.9));
        let mut k = [Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n)];
        kernel.apply(&[&da, &db], &mut k);
        let before = instrumentation::memory::thread_allocations();
        kernel.apply(&[&da, &db], &mut k);
        assert_eq!(instrumentation::memory::thread_allocations() - before, 0, "allocations in an application of the kernel");
    }
}
