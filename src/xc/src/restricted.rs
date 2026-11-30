// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Restricted (closed-shell) Kohn-Sham exchange-correlation: Exc and Vxc of the AO-basis density on the grid, block by
// block (block.rs for the formulas), summed over the ranks. Called from the SCF's restricted Fock build.

use aedelsten::AedelstenContext;

use aedelsten::arrays::matrix::{Matrix, MatrixMathMut, MatrixTraitMut};
use runtime::communicator::Communicator;

use crate::block::{BlockScratch, FunctionalValues, PointValues};
use crate::ffi::ExchangeMixing;
use crate::grid::{GridSpec, XcGrid};
use crate::selection::{cite, combined_exchange_mixing, family_needs_gradient, family_needs_tau, init_components, XcComponent, XcSelection};

/// The span of the exchange-correlation in a Fock build.
pub(crate) const XC_SPAN: &str = "Exchange-correlation";

/// The grid and everything one Fock build's exchange-correlation needs: n_ao^2 for Vxc, the grid's (grid.rs), and
/// per block a few times the largest block's points or AOs squared.
pub struct RestrictedXc<'a> {
    grid: XcGrid<'a>,
    communicator: Communicator,
    components: Vec<XcComponent>,
    exchange_mixing: ExchangeMixing,
    vxc: Matrix<f64>,
    scratch: BlockScratch,
    density: PointValues,
    sigma: Box<[f64]>,
    values: FunctionalValues,
    coefficients: PointValues,
}

impl<'a> RestrictedXc<'a> {
    /// The functionals of `selection` on the context's grid `spec`, its AO values kept if they take at most
    /// `cache_limit` bytes.
    pub fn new(ctx: &'a AedelstenContext, selection: &XcSelection, spec: GridSpec, cache_limit: usize) -> Result<Self, String> {
        let components = init_components(selection, false)?;
        let needs_gradient = components.iter().any(|c| family_needs_gradient(c.family));
        let needs_tau = components.iter().any(|c| family_needs_tau(c.family));
        let exchange_mixing = combined_exchange_mixing(&components)?;
        let communicator = runtime::communicator::world();
        let grid = XcGrid::new(ctx, spec, needs_gradient, cache_limit, &communicator)?;
        let (max_points, max_aos) = (grid.max_points(), grid.max_aos());
        let n = ctx.get_n_cont();
        cite(&components);
        Ok(RestrictedXc {
            grid,
            communicator,
            components,
            exchange_mixing,
            vxc: Matrix::new(n, n),
            scratch: BlockScratch::new(max_aos, max_points),
            density: PointValues::new(max_points, needs_gradient, needs_tau),
            sigma: vec![0.0; if needs_gradient { max_points } else { 0 }].into_boxed_slice(),
            values: FunctionalValues::new(max_points, false, needs_gradient, needs_tau),
            coefficients: PointValues::new(max_points, needs_gradient, needs_tau),
        })
    }

    /// This selection's exact-exchange mixing: `Global(0.0)` for a pure functional, `Global(f)` for a global hybrid,
    /// `RangeSeparated` for a range-separated one (the SCF's Fock build scales K accordingly).
    pub fn exchange_mixing(&self) -> ExchangeMixing {
        self.exchange_mixing
    }

    /// Adds Vxc into `fock_ao` (AO basis) and returns Exc, for the AO-basis density `p` (doubly occupied).
    pub fn accumulate(&mut self, p: &Matrix<f64>, fock_ao: &mut Matrix<f64>) -> f64 {
        let _span = instrumentation::span(XC_SPAN);
        self.vxc.fill(0.0);
        let mut exc = 0.0;
        for b in 0..self.grid.n_blocks() {
            let basis = self.grid.basis(b);
            let n_points = basis.weights.len();
            let density = &mut self.density;
            density.compute(&basis, p, &mut self.scratch);
            let gradient = density.has_gradient();
            if gradient {
                let [gx, gy, gz] = &density.grad;
                for (s, ((x, y), z)) in self.sigma.iter_mut().zip(gx.iter().zip(gy.iter()).zip(gz.iter())).take(n_points) {
                    *s = x * x + y * y + z * z;
                }
            }
            let sigma = if gradient { &self.sigma[..n_points] } else { &[][..] };
            let tau = if density.has_tau() { &density.tau[..n_points] } else { &[][..] };
            self.values.evaluate(&self.components, n_points, &density.rho[..n_points], sigma, tau);
            let values = &self.values;
            exc += basis.weights.iter().zip(density.rho.iter().zip(values.zk.iter())).map(|(w, (rho, zk))| w * rho * zk).sum::<f64>();

            let c = &mut self.coefficients;
            for (c0, (w, vrho)) in c.rho.iter_mut().zip(basis.weights.iter().zip(values.vrho.iter())) {
                *c0 = 0.5 * w * vrho;
            }
            if gradient {
                for (c_d, grad_d) in c.grad.iter_mut().zip(density.grad.iter()) {
                    for (c, ((w, vsigma), g)) in c_d.iter_mut().zip(basis.weights.iter().zip(values.vsigma.iter()).zip(grad_d.iter())) {
                        *c = 2.0 * w * vsigma * g;
                    }
                }
            }
            if c.has_tau() {
                for (ct, (w, vtau)) in c.tau.iter_mut().zip(basis.weights.iter().zip(values.vtau.iter())) {
                    *ct = 0.25 * w * vtau;
                }
            }
            c.add_potential(&basis, &mut self.scratch, &mut self.vxc);
        }
        let mut total = [exc];
        self.communicator.sum(self.vxc.get_data_mut()).expect("Vxc summed over the ranks");
        self.communicator.sum(&mut total).expect("Exc summed over the ranks");
        fock_ao.add_in_place(&self.vxc);
        total[0]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixTrait;

    /// H2 at 1 bohr in cc-pVDZ (bundled with the library): s and p functions, enough for every term.
    pub(crate) fn h2_context() -> AedelstenContext {
        let input = "Basis set\n    H.cc-pVDZ-2\n    H 0.0 0.0 0.0\n    H 0.0 1.0 0.0\nEnd of Basis\n";
        let path = std::env::temp_dir().join(format!("xc_vxc_test_{}_{:?}.inp", std::process::id(), std::thread::current().id()));
        std::fs::write(&path, input).unwrap();
        let ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests());
        std::fs::remove_file(&path).ok();
        let mut ctx = ctx.unwrap();
        ctx.set_shell_pairs(None).unwrap();
        ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
        ctx
    }

    /// P = 0.2 I plus a small symmetric off-diagonal part: rho > 0 everywhere, not uniform in space.
    pub(crate) fn test_density(n: usize, scale: f64) -> Matrix<f64> {
        let mut p = Matrix::<f64>::new(n, n);
        for j in 0..n {
            for i in 0..n {
                p[(i, j)] = if i == j { scale } else { 0.01 * scale / (1.0 + (i + j) as f64) };
            }
        }
        p
    }

    /// Vxc is the derivative of Exc (a central difference, P perturbed symmetrically: the formulas assume a symmetric
    /// P), for every family: LDA (c_0 only), PBE (c_d), TPSS (c_tau), and the libxc part of the hybrids.
    #[test]
    fn vxc_matches_finite_difference_of_exc() {
        let ctx = h2_context();
        let n = ctx.get_n_cont();

        // A Vxc builder cites libxc and its functionals' references.
        RestrictedXc::new(&ctx, &XcSelection::parse("pbe").unwrap(), GridSpec::default(), usize::MAX).unwrap();
        let cited = instrumentation::citations();
        for doi in ["10.1016/j.softx.2017.11.002", "10.1103/PhysRevLett.77.3865"] {
            let found = cited.iter().any(|r| r.reference.doi() == Some(doi) && r.topics.iter().any(|t| t == "Exchange-correlation functionals"));
            assert!(found, "{doi} not cited");
        }

        for name in ["lda", "pbe", "tpss", "b3lyp", "pbe0"] {
            let mut xc = RestrictedXc::new(&ctx, &XcSelection::parse(name).unwrap(), GridSpec::default(), usize::MAX).unwrap();
            let p = test_density(n, 0.2);
            let mut fock0 = Matrix::<f64>::new(n, n);
            xc.accumulate(&p, &mut fock0);

            let h = 1e-6;
            for &(pp, qq) in &[(0usize, 0usize), (1, 1), (0, 1), (2, 3)] {
                let mut p_plus = p.clone();
                p_plus[(pp, qq)] += h;
                let mut p_minus = p.clone();
                p_minus[(pp, qq)] -= h;
                if pp != qq {
                    p_plus[(qq, pp)] += h;
                    p_minus[(qq, pp)] -= h;
                }
                let mut fock_scratch = Matrix::<f64>::new(n, n);
                let e_plus = xc.accumulate(&p_plus, &mut fock_scratch);
                let e_minus = xc.accumulate(&p_minus, &mut fock_scratch);
                // Both P_pq and P_qp moved: the derivative is 2 Vxc_pq off the diagonal.
                let fd = (e_plus - e_minus) / (2.0 * h);
                let analytic = if pp == qq { fock0[(pp, qq)] } else { 2.0 * fock0[(pp, qq)] };
                assert!((analytic - fd).abs() < 1e-6, "{name} Vxc[{pp},{qq}]: analytic {analytic} vs finite-difference {fd}");
            }
        }
    }

    /// Kept AO values and AO values evaluated on every build give the same Exc and Vxc.
    #[test]
    fn kept_and_evaluated_ao_values_agree() {
        let ctx = h2_context();
        let n = ctx.get_n_cont();
        let p = test_density(n, 0.3);
        for name in ["lda", "tpss"] {
            let selection = XcSelection::parse(name).unwrap();
            let mut kept = RestrictedXc::new(&ctx, &selection, GridSpec::default(), usize::MAX).unwrap();
            let mut evaluated = RestrictedXc::new(&ctx, &selection, GridSpec::default(), 0).unwrap();
            assert!(kept.grid.is_cached() && !evaluated.grid.is_cached());
            let (mut f_kept, mut f_evaluated) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
            let (e_kept, e_evaluated) = (kept.accumulate(&p, &mut f_kept), evaluated.accumulate(&p, &mut f_evaluated));
            assert_eq!(e_kept, e_evaluated, "{name}");
            assert_eq!(f_kept.get_data(), f_evaluated.get_data(), "{name}");
        }
    }

    /// A Fock build with kept AO values allocates nothing (the library's AO evaluation does).
    #[test]
    fn a_build_allocates_nothing() {
        let ctx = h2_context();
        let n = ctx.get_n_cont();
        let p = test_density(n, 0.3);
        let mut xc = RestrictedXc::new(&ctx, &XcSelection::parse("tpss").unwrap(), GridSpec::default(), usize::MAX).unwrap();
        let mut fock = Matrix::<f64>::new(n, n);
        xc.accumulate(&p, &mut fock);
        let before = instrumentation::memory::thread_allocations();
        xc.accumulate(&p, &mut fock);
        assert_eq!(instrumentation::memory::thread_allocations() - before, 0, "allocations in a Fock build");
    }
}
