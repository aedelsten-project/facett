// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The exchange-correlation energy's derivatives with respect to the centres at a fixed AO density matrix, for the
// nuclear gradient of a Kohn-Sham energy (B. G. Johnson, P. M. W. Gill, J. A. Pople, J. Chem. Phys. 98, 5612
// (1993)). With E_xc = sum_g w_g f(r_g), each point r_g moving with its owner A(g):
//
//   dE_xc/dR_C = sum_g w_g df_g/dR_C|_r  -  delta_(C, A(g)) sum_C' w_g df_g/dR_C'|_r  +  sum_g f_g dw_g/dR_C.
//
// The first term moves the basis functions of C at fixed points; the second is the points' motion, which by the
// invariance of the density under a common translation of every centre and the point is minus the first summed over
// the centres; the third is the partition's (molecular_grid.rs). For one spin density D (the total one restricted):
//
//   d rho / dR_Cx       = -2 sum_{mu on C} d_x phi_mu (D phi)_mu
//   d d_i rho / dR_Cx   = -2 sum_{mu on C} [d_x d_i phi_mu (D phi)_mu + d_x phi_mu (D d_i phi)_mu]
//   d tau / dR_Cx       = -sum_{mu on C} sum_i d_x d_i phi_mu (D d_i phi)_mu
//
// contracted with the coefficients c_0 = w v_rho, c_i = w v_grad,i (v_grad as in block.rs) and c_tau = w v_tau.

use aedelsten::arrays::matrix::{Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math::dot;
use aedelsten::{AedelstenContext, ShellInfo};

use crate::block::FunctionalValues;
use crate::grid::{BlockBasis, GridSpec, XcGrid};
use crate::selection::{cite, family_needs_gradient, family_needs_tau, init_components, XcSelection};

/// The span of the exchange-correlation part of a nuclear gradient.
pub const XC_GRADIENT_SPAN: &str = "Gradient: exchange-correlation";

/// The AO density matrices the exchange-correlation energy is taken at.
pub enum XcDensities<'d> {
    /// The total density of a closed shell.
    Restricted(&'d Matrix<f64>),
    /// The two spin densities.
    Unrestricted { alpha: &'d Matrix<f64>, beta: &'d Matrix<f64> },
}

/// The exchange-correlation energy and its derivatives with respect to the grid centres (3 x n_centres, Eh/bohr).
pub struct XcNuclearGradient {
    /// 3 x n_centres, Eh/bohr.
    pub gradient: Matrix<f64>,
    /// E_xc.
    pub energy: f64,
}

/// The index of the second derivative d_a d_b phi among xx, xy, xz, yy, yz, zz.
const SECOND: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

/// E_xc of `selection` on the grid `spec` at `densities`, and its derivatives with respect to every grid centre (the
/// context's centres but the orthogonality functions of embedding AIMPs, the gradient centres' order), the density
/// matrices fixed. Collective under MPI: every rank gets the whole result.
pub fn nuclear_gradient(ctx: &AedelstenContext, selection: &XcSelection, spec: GridSpec, densities: XcDensities<'_>) -> Result<XcNuclearGradient, String> {
    let _span = instrumentation::span(XC_GRADIENT_SPAN);
    let spins: Vec<&Matrix<f64>> = match densities {
        XcDensities::Restricted(d) => vec![d],
        XcDensities::Unrestricted { alpha, beta } => vec![alpha, beta],
    };
    let polarized = spins.len() == 2;
    let components = init_components(selection, polarized)?;
    let gga = components.iter().any(|c| family_needs_gradient(c.family));
    let meta = components.iter().any(|c| family_needs_tau(c.family));
    let communicator = runtime::communicator::world();
    let mut grid = XcGrid::for_nuclear_gradient(ctx, spec, &communicator)?;
    let n_centres = grid.molecular().map(|m| m.n_centres()).ok_or("internal error: a nuclear gradient's grid without its molecular grid")?;
    if n_centres != ctx.get_n_gradient_centres() {
        return Err(format!("the grid has {n_centres} centres, the gradient {}", ctx.get_n_gradient_centres()));
    }
    let n = ctx.get_n_cont();
    if spins.iter().any(|d| d.rows() != n || d.cols() != n) {
        return Err(format!("density matrices of the wrong size for {n} basis functions"));
    }
    let ao_centre = ao_centres(ctx, n_centres)?;

    let (max_points, max_aos) = (grid.max_points(), grid.max_aos());
    let mut scratch = Scratch::new(spins.len(), max_aos, max_points, gga || meta, meta);
    let n_rho = spins.len();
    let n_sigma = if polarized { 3 } else { 1 };
    let mut rho = vec![0.0; n_rho * max_points];
    let mut sigma = vec![0.0; if gga { n_sigma * max_points } else { 0 }];
    let mut tau = vec![0.0; if meta { n_rho * max_points } else { 0 }];
    let mut values = FunctionalValues::new(max_points, polarized, gga, meta);
    // Per point of the rank, for the owners' and the weights' terms once the blocks are done: the point's index in the
    // molecular grid, its energy density f and its basis terms summed over the centres.
    let mut point_terms: Vec<(usize, f64, [f64; 3])> = Vec::new();
    let mut gradient = Matrix::<f64>::new(3, n_centres);
    let mut energy = 0.0;

    for b in 0..grid.n_blocks() {
        let basis = grid.basis(b);
        let n_points = basis.weights.len();
        for (spin, d) in scratch.spins.iter_mut().zip(&spins) {
            spin.densities(&basis, d);
        }
        for (s, spin) in scratch.spins.iter().enumerate() {
            for (r, value) in rho.chunks_exact_mut(n_rho).zip(&spin.rho[..n_points]) {
                r[s] = *value;
            }
            if meta {
                for (t, value) in tau.chunks_exact_mut(n_rho).zip(&spin.tau[..n_points]) {
                    t[s] = *value;
                }
            }
        }
        if gga {
            let grad = |s: usize, g: usize| -> [f64; 3] { std::array::from_fn(|i| scratch.spins[s].grad[i][g]) };
            for (g, out) in sigma.chunks_exact_mut(n_sigma).take(n_points).enumerate() {
                let a = grad(0, g);
                if polarized {
                    let bb = grad(1, g);
                    out.copy_from_slice(&[dot(&a, &a), dot(&a, &bb), dot(&bb, &bb)]);
                } else {
                    out[0] = dot(&a, &a);
                }
            }
        }
        let sigma_in = if gga { &sigma[..n_sigma * n_points] } else { &[][..] };
        let tau_in = if meta { &tau[..n_rho * n_points] } else { &[][..] };
        values.evaluate(&components, n_points, &rho[..n_rho * n_points], sigma_in, tau_in);

        // The energy density and the weights.
        let first = point_terms.len();
        for (g, (&global, w)) in basis.points.iter().zip(basis.weights).enumerate() {
            let density: f64 = rho[n_rho * g..n_rho * (g + 1)].iter().sum();
            let f = values.zk[g] * density;
            energy += w * f;
            point_terms.push((global, f, [0.0; 3]));
        }

        // The basis-function terms, spin by spin.
        for s in 0..spins.len() {
            let coefficients = &mut scratch.coefficients;
            for (g, w) in basis.weights.iter().enumerate() {
                coefficients.c0[g] = w * values.vrho[n_rho * g + s];
                if gga {
                    let own: [f64; 3] = std::array::from_fn(|i| scratch.spins[s].grad[i][g]);
                    let v = if polarized {
                        let other: [f64; 3] = std::array::from_fn(|i| scratch.spins[1 - s].grad[i][g]);
                        let vs = &values.vsigma[3 * g..3 * g + 3];
                        std::array::from_fn(|i| 2.0 * vs[2 * s] * own[i] + vs[1] * other[i])
                    } else {
                        own.map(|x| 2.0 * values.vsigma[g] * x)
                    };
                    for (c, v) in coefficients.c_grad.iter_mut().zip(v) {
                        c[g] = w * v;
                    }
                }
                if meta {
                    coefficients.c_tau[g] = w * values.vtau[n_rho * g + s];
                }
            }
            basis_terms(&basis, &scratch.spins[s], &scratch.coefficients, gga, meta, &mut scratch.per_ao, &mut point_terms[first..]);
            for (column, &mu) in scratch.per_ao.iter_col().zip(basis.aos) {
                let target = gradient.get_col_mut(ao_centre[mu]);
                for (t, v) in target.iter_mut().zip(column) {
                    *t += v;
                }
            }
        }
    }

    // The points' motion with their owners, and the weights' derivatives.
    let molecular = grid.molecular().expect("checked above");
    let mut weight_gradient = vec![0.0; 3 * n_centres];
    let mut weight_scratch = vec![0.0; 5 * n_centres];
    for (global, f, total) in &point_terms {
        let owner = molecular.owner(*global);
        for (t, v) in gradient.get_col_mut(owner).iter_mut().zip(total) {
            *t -= v;
        }
        if *f != 0.0 {
            molecular.weight_gradient(*global, &mut weight_gradient, &mut weight_scratch);
            aedelsten::arrays::vector_math::add_scaled_in_place(gradient.get_data_mut(), &weight_gradient, *f);
        }
    }

    let mut total = [energy];
    communicator.sum(gradient.get_data_mut()).map_err(|e| format!("the exchange-correlation gradient summed over the ranks: {e}"))?;
    communicator.sum(&mut total).map_err(|e| format!("the exchange-correlation energy summed over the ranks: {e}"))?;
    cite(&components);
    crate::molecular_grid::cite_weight_derivatives();
    Ok(XcNuclearGradient { gradient, energy: total[0] })
}

/// The centre of every AO, checked to be a grid centre.
fn ao_centres(ctx: &AedelstenContext, n_centres: usize) -> Result<Vec<usize>, String> {
    let mut shells = vec![ShellInfo { centre: 0, l: 0, first_ao: 0, n_ao: 0 }; ctx.get_n_shells()];
    ctx.get_shells(&mut shells).map_err(|e| format!("the basis for the exchange-correlation gradient: {e}"))?;
    let mut centres = vec![0; ctx.get_n_cont()];
    for shell in &shells {
        if shell.centre >= n_centres {
            return Err(format!("a basis shell on centre {}, which is not a gradient centre", shell.centre));
        }
        centres[shell.first_ao..shell.first_ao + shell.n_ao].fill(shell.centre);
    }
    Ok(centres)
}

/// The per-AO basis-function terms of one spin on a block into `per_ao` (3 x n_aos), and each point's sum over the
/// AOs added into `points`' third fields.
fn basis_terms(
    basis: &BlockBasis,
    spin: &SpinBlock,
    c: &Coefficients,
    gga: bool,
    meta: bool,
    per_ao: &mut Matrix<f64>,
    points: &mut [(usize, f64, [f64; 3])],
) {
    let _span = instrumentation::fine_span("xc gradient: basis terms");
    let n_aos = basis.aos.len();
    let n_points = basis.weights.len();
    let grad = basis.grad.as_ref().expect("a nuclear gradient's grid has the AOs' gradients");
    let hessian = basis.hessian.as_ref().expect("a nuclear gradient's grid has the AOs' second derivatives");
    let mut per_ao = MatrixViewMut::new(3, n_aos, &mut per_ao.get_data_mut()[..3 * n_aos]);
    per_ao.fill(0.0);
    let p = MatrixView::new(n_aos, n_points, &spin.p[..n_aos * n_points]);
    let with_p_grad = gga || meta;
    let p_grad: [&[f64]; 3] = std::array::from_fn(|i| if with_p_grad { &spin.p_grad[i][..n_aos * n_points] } else { &[][..] });
    for (g, point) in points.iter_mut().enumerate().take(n_points) {
        let p_g = p.get_col(g);
        let dphi: [&[f64]; 3] = std::array::from_fn(|x| grad[x].get_col(g));
        let d2phi: [&[f64]; 6] = std::array::from_fn(|k| hessian[k].get_col(g));
        let c_i = [c.c_grad[0].get(g), c.c_grad[1].get(g), c.c_grad[2].get(g)].map(|v| v.copied().unwrap_or(0.0));
        let c_tau = if meta { c.c_tau[g] } else { 0.0 };
        let p_i: [&[f64]; 3] = p_grad.map(|m| if with_p_grad { &m[g * n_aos..(g + 1) * n_aos] } else { &[][..] });
        let mut sums = [0.0; 3];
        for (mu, out) in per_ao.iter_col_mut().enumerate() {
            for (x, (o, sum)) in out.iter_mut().zip(sums.iter_mut()).enumerate() {
                let mut q = c.c0[g] * dphi[x][mu] * p_g[mu];
                if gga {
                    for i in 0..3 {
                        q += c_i[i] * (d2phi[SECOND[x][i]][mu] * p_g[mu] + dphi[x][mu] * p_i[i][mu]);
                    }
                }
                q *= -2.0;
                if meta {
                    q -= c_tau * (0..3).map(|i| d2phi[SECOND[x][i]][mu] * p_i[i][mu]).sum::<f64>();
                }
                *o += q;
                *sum += q;
            }
        }
        for (t, s) in point.2.iter_mut().zip(sums) {
            *t += s;
        }
    }
}

/// One spin's density on a block: the products D phi and D d_i phi (n_aos x n_points), rho, grad rho and tau.
struct SpinBlock {
    density: Box<[f64]>,
    p: Box<[f64]>,
    p_grad: [Box<[f64]>; 3],
    rho: Box<[f64]>,
    grad: [Box<[f64]>; 3],
    tau: Box<[f64]>,
}

impl SpinBlock {
    fn new(max_aos: usize, max_points: usize, gradient: bool, tau: bool) -> Self {
        let sized = |on: bool, len: usize| vec![0.0; if on { len } else { 0 }].into_boxed_slice();
        let products = max_aos * max_points;
        SpinBlock {
            density: sized(true, max_aos * max_aos),
            p: sized(true, products),
            p_grad: std::array::from_fn(|_| sized(gradient, products)),
            rho: sized(true, max_points),
            grad: std::array::from_fn(|_| sized(gradient, max_points)),
            tau: sized(tau, max_points),
        }
    }

    /// The products, rho, grad rho and tau of the AO density `d` on the block.
    fn densities(&mut self, basis: &BlockBasis, d: &Matrix<f64>) {
        let (n_aos, n_points) = (basis.aos.len(), basis.weights.len());
        let mut d_block = MatrixViewMut::new(n_aos, n_aos, &mut self.density[..n_aos * n_aos]);
        for (col, &nu) in d_block.iter_col_mut().zip(basis.aos) {
            let d_col = d.get_col(nu);
            for (v, &mu) in col.iter_mut().zip(basis.aos) {
                *v = d_col[mu];
            }
        }
        let d_block = MatrixView::new(n_aos, n_aos, &self.density[..n_aos * n_aos]);
        let mut p = MatrixViewMut::new(n_aos, n_points, &mut self.p[..n_aos * n_points]);
        d_block.matmul_prealloc(&basis.phi, &mut p);
        for (rho, (phi, pphi)) in self.rho.iter_mut().zip(basis.phi.iter_col().zip(p.iter_col())) {
            *rho = dot(phi, pphi);
        }
        if self.grad[0].is_empty() {
            return;
        }
        let grad = basis.grad.as_ref().expect("a nuclear gradient's grid has the AOs' gradients");
        for (grad_rho, grad_phi) in self.grad.iter_mut().zip(grad) {
            for (value, (dphi, pphi)) in grad_rho.iter_mut().zip(grad_phi.iter_col().zip(p.iter_col())) {
                *value = 2.0 * dot(dphi, pphi);
            }
        }
        for (p_i, grad_phi) in self.p_grad.iter_mut().zip(grad) {
            let mut product = MatrixViewMut::new(n_aos, n_points, &mut p_i[..n_aos * n_points]);
            d_block.matmul_prealloc(grad_phi, &mut product);
        }
        if !self.tau.is_empty() {
            self.tau[..n_points].fill(0.0);
            for (p_i, grad_phi) in self.p_grad.iter().zip(grad) {
                let product = MatrixView::new(n_aos, n_points, &p_i[..n_aos * n_points]);
                for (t, (dphi, pdphi)) in self.tau.iter_mut().zip(grad_phi.iter_col().zip(product.iter_col())) {
                    *t += 0.5 * dot(dphi, pdphi);
                }
            }
        }
    }
}

/// One spin's coefficients on a block's points: c_0, c_i and c_tau.
struct Coefficients {
    c0: Box<[f64]>,
    c_grad: [Box<[f64]>; 3],
    c_tau: Box<[f64]>,
}

/// The scratch of the block loop, sized once for the largest block: per spin its densities, one spin's coefficients,
/// the per-AO terms.
struct Scratch {
    spins: Vec<SpinBlock>,
    coefficients: Coefficients,
    per_ao: Matrix<f64>,
}

impl Scratch {
    fn new(n_spins: usize, max_aos: usize, max_points: usize, gradient: bool, tau: bool) -> Self {
        let sized = |on: bool| vec![0.0; if on { max_points } else { 0 }].into_boxed_slice();
        Scratch {
            spins: (0..n_spins).map(|_| SpinBlock::new(max_aos, max_points, gradient, tau)).collect(),
            coefficients: Coefficients { c0: sized(true), c_grad: std::array::from_fn(|_| sized(gradient)), c_tau: sized(tau) },
            per_ao: Matrix::new(3, max_aos),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::restricted::tests::test_density;
    use crate::{RestrictedXc, UnrestrictedXc};

    /// F, H, H in cc-pVDZ (bundled with the library; F's d shell for every second derivative), bohr, no symmetry.
    const POSITIONS: [[f64; 3]; 3] = [[0.0, 0.05, 0.2217], [0.0, 1.4309, -0.8867], [0.1, -1.5309, -0.8067]];

    fn context(positions: &[[f64; 3]; 3]) -> AedelstenContext {
        let [f, h1, h2] = positions;
        let input = format!(
            "Basis set\n    F.cc-pVDZ\n    F1 {} {} {}\nEnd of Basis\nBasis set\n    H.cc-pVDZ\n    H1 {} {} {}\n    H2 {} {} {}\nEnd of Basis\n",
            f[0], f[1], f[2], h1[0], h1[1], h1[2], h2[0], h2[1], h2[2]
        );
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("xc_gradient_test_{}_{call}.inp", std::process::id()));
        std::fs::write(&path, input).unwrap();
        let ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests());
        std::fs::remove_file(&path).ok();
        let mut ctx = ctx.unwrap();
        ctx.set_shell_pairs(None).unwrap();
        ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
        ctx
    }

    /// A small grid: the derivatives are those of the energy on whatever grid, so its size does not matter here.
    fn spec() -> GridSpec {
        GridSpec::default().with_sizes("30,110").unwrap()
    }

    /// E_xc at `positions` with the density matrices held: restricted (one) or unrestricted (two).
    fn energy(positions: &[[f64; 3]; 3], selection: &XcSelection, densities: &[Matrix<f64>]) -> f64 {
        let ctx = context(positions);
        let n = ctx.get_n_cont();
        match densities {
            [d] => RestrictedXc::new(&ctx, selection, spec(), 0).unwrap().accumulate(d, &mut Matrix::new(n, n)),
            [a, b] => UnrestrictedXc::new(&ctx, selection, spec(), 0).unwrap().accumulate(a, b, &mut Matrix::new(n, n), &mut Matrix::new(n, n)),
            _ => unreachable!(),
        }
    }

    /// The analytic derivatives against central differences of E_xc (step 1e-4 bohr), the energy against the Fock
    /// build's, and the sum over the centres zero.
    fn check(name: &str, densities: &[Matrix<f64>]) {
        let selection = XcSelection::parse(name).unwrap();
        let ctx = context(&POSITIONS);
        let result = match densities {
            [d] => nuclear_gradient(&ctx, &selection, spec(), XcDensities::Restricted(d)),
            [a, b] => nuclear_gradient(&ctx, &selection, spec(), XcDensities::Unrestricted { alpha: a, beta: b }),
            _ => unreachable!(),
        }
        .unwrap();
        let e0 = energy(&POSITIONS, &selection, densities);
        assert!((result.energy - e0).abs() < 1e-12 * e0.abs(), "{name}: E_xc {} against the Fock build's {e0}", result.energy);
        for k in 0..3 {
            let sum: f64 = (0..3).map(|c| result.gradient[(k, c)]).sum();
            assert!(sum.abs() < 1e-10, "{name}: the derivatives along axis {k} sum to {sum}");
        }
        let step = 1e-4;
        for atom in 0..3 {
            for axis in 0..3 {
                let displaced = |sign: f64| {
                    let mut positions = POSITIONS;
                    positions[atom][axis] += sign * step;
                    energy(&positions, &selection, densities)
                };
                let difference = (displaced(1.0) - displaced(-1.0)) / (2.0 * step);
                let analytic = result.gradient[(axis, atom)];
                assert!((analytic - difference).abs() < 2e-8, "{name}, atom {atom}, axis {axis}: {analytic} against {difference}");
            }
        }
    }

    #[test]
    fn restricted_derivatives_match_finite_differences() {
        let n = context(&POSITIONS).get_n_cont();
        for name in ["lda", "pbe", "tpss", "b3lyp"] {
            check(name, &[test_density(n, 0.3)]);
        }
    }

    #[test]
    fn unrestricted_derivatives_match_finite_differences() {
        let n = context(&POSITIONS).get_n_cont();
        for name in ["lda", "pbe", "tpss"] {
            check(name, &[test_density(n, 0.2), test_density(n, 0.1)]);
        }
    }

    #[test]
    fn a_gradient_cites_the_weight_derivatives() {
        let ctx = context(&POSITIONS);
        let d = test_density(ctx.get_n_cont(), 0.3);
        nuclear_gradient(&ctx, &XcSelection::parse("lda").unwrap(), spec(), XcDensities::Restricted(&d)).unwrap();
        let cited = instrumentation::citations();
        assert!(cited.iter().any(|r| r.reference.doi() == Some("10.1063/1.464906") && r.topics.iter().any(|t| t == "Nuclear gradients")));
    }
}
