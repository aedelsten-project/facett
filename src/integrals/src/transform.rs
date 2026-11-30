// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The MO integrals the post-SCF methods need, in one place:
//
// - `eri_ao_to_mo`: the dense four-index transformation of a stored (S1) tensor, `(pq|rs)` for four sets of orbitals,
//   in one of three layouts (MP2 uses `Qrps`, the active-space integrals below `Rpqs`);
// - `ActiveSpaceTransform`: the integrals of an inactive/active partition. With `C_I`, `C_A` the inactive and active
//   orbitals and `gamma` the active 1-RDM,
//
//     D_I = C_I C_I^T,   D_A = C_A gamma C_A^T,   J[D], K[D] as the Fock builders define them (coefficient 1),
//     (pu|vw) for every MO p and the active pairs v >= w,
//
//   pair index `vw = v (v + 1)/2 + w`. Everything a CASSCF macro-iteration needs from the ERIs follows from these:
//   F^I = h + 2 J_I - K_I, F^A = J_A - 1/2 K_A, (tu|vw) as the active rows of (pu|vw), Q and the generalized Fock.
//   Direct: one shell-quartet walk gives J/K of both densities and the Coulomb matrices of the active pair densities
//   `M(vw, mu nu) = sum_{lambda sigma} P_{lambda sigma, vw} (mu nu|lambda sigma)`, `P_{lambda sigma, vw} =
//   1/2 (C_lambda,v C_sigma,w + C_sigma,v C_lambda,w)` (the context's `compute_fock_direct_active_space`,
//   MPI-partitioned, summed over ranks); `T(u, vw, mu) = sum_nu C_nu,u M(vw, mu nu)` (the context's
//   `transform_pair_coulomb_one_index`) and `(pu|vw) = sum_mu T(u, vw, mu) C_mu,p` are products. Stored: J/K from the
//   dense tensor, `(pu|vw)` by `eri_ao_to_mo`.
//
// The two-electron operator of the wave function is a parameter (`TwoElectronOperator`): full range for CASCI and
// CASSCF; long range for MC-srDFT (J full range, K and (pu|vw) long range), not implemented. A range-separated
// backend is refused for full range.

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::{Array4DTrait, Array4DTraitMut, Array4DViewMut};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::scratch::{Arena, ArenaError};
use aedelsten::fock_constructors;

use crate::eri_source::EriBackend;

/// Where `eri_ao_to_mo` puts the four MO indices of `(pq|rs)`, named by their order in `out`. The slot of each
/// orbital set is its place in `(pq|rs)`; the first slot is contracted first, at the cost `n^4 m0`, so the smallest
/// set belongs there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoLayout {
    /// `out[(p, q, r, s)]`.
    Pqrs,
    /// `out[(r, p, q, s)]`: with `r` active and `s` any orbital, `(pq|rs) = (sr|pq)` stored with the active
    /// indices first, as the active-space integrals want them.
    Rpqs,
    /// `out[(q, r, p, s)]`: MP2's pair matrices `K[a, b, i, j] = (ai|bj)` from the orbitals `[o, v, v, o]`, i.e.
    /// `(ia|bj)`, an occupied set first.
    Qrps,
}

impl MoLayout {
    fn dims(self, m: [usize; 4]) -> [usize; 4] {
        match self {
            MoLayout::Pqrs => m,
            MoLayout::Rpqs => [m[2], m[0], m[1], m[3]],
            MoLayout::Qrps => [m[1], m[2], m[0], m[3]],
        }
    }
}

/// The arena `eri_ao_to_mo` takes for `n` basis functions and `m[k]` orbitals in slot k, in bytes (alignment slack
/// included): `n^2 m0 + n m0 m1 + m0 m1 m2 n` doubles, plus `m0 m1 m2` for `Qrps`.
pub fn eri_ao_to_mo_scratch_bytes(n: usize, m: [usize; 4], layout: MoLayout) -> usize {
    let permuted = if layout == MoLayout::Qrps { m[0] * m[1] * m[2] } else { 0 };
    (n * n * m[0] + n * m[0] * m[1] + m[0] * m[1] * m[2] * n + permuted) * size_of::<f64>() + 4 * 64
}

/// `(pq|rs) = sum C0(mu, p) C1(nu, q) C2(lambda, r) C3(sigma, s) g(mu, nu, lambda, sigma)` for the dense tensor `g`
/// (n^4, Mulliken, `g[(mu, nu, lambda, sigma)] = (mu nu|lambda sigma)`; no permutational symmetry is assumed), into
/// `out` in `layout`. Scratch from a scope of `arena` (`eri_ao_to_mo_scratch_bytes`), free again on return.
///
/// Slab by slab over sigma, each slab `S(mu, nu, lambda)` takes three GEMMs. A GEMM with the slab's leading index as
/// the transposed operand contracts that index and puts the new one last, so two of them give `(lambda, p, q)`; a third
/// of the same kind gives `(p, q, r)` (`Pqrs`, and `Qrps` after a transpose of the slab as the `m0 x (m1 m2)` matrix),
/// a left product `C2^T` gives `(r, p, q)` (`Rpqs`). Each lands in the slab sigma of `X(.., .., .., sigma)`, and the
/// last quarter is one GEMM, `X C3`. Every operand is contiguous.
pub fn eri_ao_to_mo<A, O>(out: &mut O, g: &A, c: [MatrixView<'_, f64>; 4], layout: MoLayout, arena: &mut Arena<'_>) -> Result<(), ArenaError>
where
    A: Array4DTrait<f64>,
    O: Array4DTraitMut<f64>,
{
    let n = g.dim0();
    assert_eq!((g.dim1(), g.dim2(), g.dim3()), (n, n, n), "eri_ao_to_mo: the AO tensor is n^4");
    assert!(c.iter().all(|c| c.rows() == n), "eri_ao_to_mo: the orbitals are expanded in the tensor's {n} basis functions");
    let m = c.each_ref().map(|c| c.cols());
    let [m0, m1, m2, _] = m;
    assert_eq!([out.dim0(), out.dim1(), out.dim2(), out.dim3()], layout.dims(m), "eri_ao_to_mo: the output is not {layout:?} for {m:?} orbitals");
    let [c0, c1, c2, c3] = &c;
    arena.scope(|scratch| {
        let mut w1 = MatrixViewMut::<f64>::from_arena(n * n, m0, scratch)?;
        let mut w2 = MatrixViewMut::<f64>::from_arena(n * m0, m1, scratch)?;
        let mut w3 = MatrixViewMut::<f64>::from_arena(if layout == MoLayout::Qrps { m0 } else { 0 }, m1 * m2, scratch)?;
        let [x0, x1, x2, _] = layout.dims([m0, m1, m2, 0]);
        let mut x = Array4DViewMut::<f64>::from_arena(x0, x1, x2, n, scratch)?;
        for (slab, mut x_sigma) in g.iter().zip(x.iter_mut()) {
            // (mu, nu, lambda) -> (nu, lambda, p) -> (lambda, p, q)
            slab.view_as_matrix((1, 2)).view_transposed().matmul_prealloc(c0, &mut w1);
            MatrixView::new(n, n * m0, w1.get_data()).view_transposed().matmul_prealloc(c1, &mut w2);
            let lambda_pq = MatrixView::new(n, m0 * m1, w2.get_data());
            match layout {
                MoLayout::Pqrs => lambda_pq.view_transposed().matmul_prealloc(c2, &mut x_sigma.view_as_matrix_mut((2, 1))),
                MoLayout::Rpqs => c2.view_transposed().matmul_prealloc(&lambda_pq, &mut x_sigma.view_as_matrix_mut((1, 2))),
                MoLayout::Qrps => {
                    // (p, q, r) as p x (q r), transposed: (q, r, p). At MO size, a small part of the slab's work.
                    lambda_pq.view_transposed().matmul_prealloc(c2, &mut MatrixViewMut::new(m0 * m1, m2, w3.get_data_mut()));
                    w3.transpose_prealloc(&mut x_sigma.view_as_matrix_mut((2, 1)));
                }
            }
        }
        x.view_as_matrix((3, 1)).matmul_prealloc(c3, &mut out.view_as_matrix_mut((3, 1)));
        Ok(())
    })
}

/// The two-electron interaction the wave function sees, which `ActiveSpaceTransform` builds K and `(pu|vw)` with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TwoElectronOperator {
    /// 1/r12: CASCI, CASSCF.
    FullRange,
    /// erf(omega r12)/r12 for K and `(pu|vw)`, J full range: the wave-function part of MC-srDFT
    /// Not implemented: an error names what is missing.
    LongRange { omega: f64 },
}

/// The outputs above for orbitals of fixed sizes, refilled in place by `compute` (a CASSCF's macro-iterations).
/// Persistent, allocated once in `new`: 6 n^2 + n_act n_pairs (n + n_mo) doubles. Per-call scratch comes
/// from the caller's arena (`scratch_bytes`), M among it for direct ERIs (n (n + 1)/2 n_pairs doubles).
pub struct ActiveSpaceTransform {
    n: usize,
    n_inactive: usize,
    n_active: usize,
    n_orbitals: usize,
    /// The direct walk's active threshold as a factor on its pairwise one (its current Schwarz level): batches whose
    /// bound for T is below it add nothing to M (still to the J/K); `None` adds all, which matches the stored path to
    /// rounding.
    active_scale: Option<f64>,
    operator: TwoElectronOperator,
    /// `D_I = C_I C_I^T`.
    pub d_inactive: Matrix<f64>,
    /// `D_A = C_A gamma C_A^T`.
    pub d_active: Matrix<f64>,
    /// `J[D_I]`.
    pub j_inactive: Matrix<f64>,
    /// `K[D_I]`.
    pub k_inactive: Matrix<f64>,
    /// `J[D_A]`.
    pub j_active: Matrix<f64>,
    /// `K[D_A]`.
    pub k_active: Matrix<f64>,
    /// `T(u, vw, mu)`, n_act x n_pairs x n, for direct ERIs (stored ones go to `(pu|vw)` without it).
    t: Array3D<f64>,
    /// `(pu|vw)` stored (u, vw, p), n_act x n_pairs x n_mo.
    pub puvw: Array3D<f64>,
}

impl ActiveSpaceTransform {
    /// For `n` basis functions and `n_orbitals` MOs, of which the first `n_inactive` are inactive and the next
    /// `n_active` active, with the wave function's two-electron `operator`; `active_scale` as the field says.
    pub fn new(n: usize, n_orbitals: usize, n_inactive: usize, n_active: usize, active_scale: Option<f64>, operator: TwoElectronOperator) -> ActiveSpaceTransform {
        assert!(n_inactive + n_active <= n_orbitals && n_orbitals <= n, "{n_inactive} inactive and {n_active} active of {n_orbitals} orbitals in {n} basis functions");
        let n_pairs = n_active * (n_active + 1) / 2;
        let square = || Matrix::new(n, n);
        ActiveSpaceTransform {
            n,
            n_inactive,
            n_active,
            n_orbitals,
            active_scale,
            operator,
            d_inactive: square(),
            d_active: square(),
            j_inactive: square(),
            k_inactive: square(),
            j_active: square(),
            k_active: square(),
            t: Array3D::new(n_active, n_pairs, n),
            puvw: Array3D::new(n_active, n_pairs, n_orbitals),
        }
    }

    /// The active pairs v >= w.
    pub fn n_pairs(&self) -> usize {
        self.n_active * (self.n_active + 1) / 2
    }

    /// Bytes held, for the memory budget.
    pub fn memory_bytes(&self) -> usize {
        let (n, a, q) = (self.n, self.n_active, self.n_pairs());
        (6 * n * n + a * q * (n + self.n_orbitals)) * size_of::<f64>()
    }

    /// The arena `compute` needs: `C_A gamma` (n n_act); for direct ERIs the walk's M, n (n + 1)/2 n_pairs; for stored
    /// ones `eri_ao_to_mo`'s scratch and its unpacked `(pu|vw)`, n_act^3 n_mo.
    pub fn scratch_bytes(&self, backend: &EriBackend<'_>) -> usize {
        let (n, a) = (self.n, self.n_active);
        let backend_bytes = match backend {
            EriBackend::Stored(_) => eri_ao_to_mo_scratch_bytes(n, [a, a, a, self.n_orbitals], MoLayout::Rpqs) + a * a * a * self.n_orbitals * size_of::<f64>(),
            EriBackend::Direct(_) => n * (n + 1) / 2 * self.n_pairs() * size_of::<f64>(),
        };
        n * a * size_of::<f64>() + backend_bytes + 2 * 64
    }

    /// Fills every output from `orbitals` (n x n_mo, inactive | active | rest, of the sizes given to `new`) and the
    /// active 1-RDM `gamma` (n_act x n_act; `None` for no active density, as in a CASCI: `D_A`, `J_A`, `K_A` are then
    /// zero and not built). The scratch is taken in a scope of `arena`, free again on return.
    pub fn compute(&mut self, backend: &mut EriBackend<'_>, orbitals: &Matrix<f64>, gamma: Option<&Matrix<f64>>, arena: &mut Arena<'_>) -> Result<(), String> {
        arena.scope(|scratch| self.compute_in(backend, orbitals, gamma, scratch))
    }

    fn compute_in(&mut self, backend: &mut EriBackend<'_>, orbitals: &Matrix<f64>, gamma: Option<&Matrix<f64>>, arena: &mut Arena<'_>) -> Result<(), String> {
        let (n, n_i, n_a) = (self.n, self.n_inactive, self.n_active);
        assert_eq!((orbitals.rows(), orbitals.cols()), (n, self.n_orbitals), "orbitals of other sizes than the transform's");
        match self.operator {
            TwoElectronOperator::FullRange if backend.is_range_separated() => {
                return Err("full-range active-space integrals from a range-separated ERI backend are not supported".into());
            }
            TwoElectronOperator::FullRange => {}
            TwoElectronOperator::LongRange { omega } => {
                return Err(format!(
                    "long-range active-space integrals (omega = {omega}, MC-srDFT) are not implemented: they need the range \
                     operator on aedelsten's compute_fock_direct_active_space and the long-range tensor for stored ERIs"
                ));
            }
        }
        let scratch_bytes = self.scratch_bytes(backend);
        let arena_error = move |e| format!("active-space integrals: {e} (scratch of {scratch_bytes} bytes expected)");

        let c_active = orbitals.view_columns(n_i..n_i + n_a);
        if n_i > 0 {
            let c_inactive = orbitals.view_columns(0..n_i);
            c_inactive.matmul_prealloc(&c_inactive.view_transposed(), &mut self.d_inactive);
        } else {
            self.d_inactive.fill(0.0);
        }
        match gamma {
            Some(gamma) => {
                assert_eq!((gamma.rows(), gamma.cols()), (n_a, n_a), "the active 1-RDM is n_act x n_act");
                let mut c_gamma = MatrixViewMut::<f64>::from_arena(n, n_a, arena).map_err(arena_error)?;
                c_active.matmul_prealloc(gamma, &mut c_gamma);
                c_gamma.matmul_prealloc(&c_active.view_transposed(), &mut self.d_active);
            }
            None => self.d_active.fill(0.0),
        }
        let (coeff_i, coeff_a) = (if n_i > 0 { 1.0 } else { 0.0 }, if gamma.is_some() { 1.0 } else { 0.0 });

        let span = instrumentation::span(crate::phases::ACTIVE_SPACE_INTEGRALS);
        match backend {
            EriBackend::Direct(direct) => {
                let (ctx, pairwise_threshold) = direct.walk_setup();
                let n_pairs = self.n_pairs();
                let coulomb = arena.alloc::<f64>(n * (n + 1) / 2 * n_pairs).map_err(arena_error)?;
                // The active columns are a contiguous block of `orbitals`: handed over as they are, no copy.
                ctx.compute_fock_direct_active_space(
                    self.d_inactive.get_data(), self.d_active.get_data(),
                    self.j_inactive.get_data_mut(), self.k_inactive.get_data_mut(),
                    self.j_active.get_data_mut(), self.k_active.get_data_mut(),
                    coeff_i, coeff_i, coeff_a, coeff_a,
                    c_active.get_data(), n_a, coulomb,
                    pairwise_threshold.zip(self.active_scale).map(|(t, scale)| t * scale), pairwise_threshold,
                )
                .map_err(|e| format!("direct active-space integrals: {e:?}"))?;
                ctx.transform_pair_coulomb_one_index(coulomb, n_pairs, c_active.get_data(), n_a, self.t.get_data_mut())
                    .map_err(|e| format!("direct active-space integrals: {e:?}"))?;
                // The last quarter: (pu|vw) = T(u vw, mu) C(mu, p).
                self.t.view_as_matrix((2, 1)).matmul_prealloc(orbitals, &mut self.puvw.view_as_matrix_mut((2, 1)));
            }
            EriBackend::Stored(stored) => {
                let g = stored.full_range().expect("range separation was refused above");
                for (d, j, k, coeff) in [
                    (&self.d_inactive, &mut self.j_inactive, &mut self.k_inactive, coeff_i),
                    (&self.d_active, &mut self.j_active, &mut self.k_active, coeff_a),
                ] {
                    if coeff == 0.0 {
                        j.fill(0.0);
                        k.fill(0.0);
                    } else {
                        fock_constructors::construct_j_and_k_stored(&g, d, j, k, 1.0, 1.0);
                    }
                }
                let n_mo = self.n_orbitals;
                let c_a = || orbitals.view_columns(n_i..n_i + n_a);
                // (vw|up) = (pu|vw), stored (u, v, w, p).
                let mut uvwp = Array4DViewMut::<f64>::from_arena(n_a, n_a, n_a, n_mo, arena).map_err(arena_error)?;
                eri_ao_to_mo(&mut uvwp, &g, [c_a(), c_a(), c_a(), orbitals.view_columns(0..n_mo)], MoLayout::Rpqs, arena).map_err(arena_error)?;
                pack_pairs(&uvwp, &mut self.puvw);
            }
        }
        drop(span);
        Ok(())
    }
}

/// `(pu|vw)` stored (u, v, w, p) into the packed (u, vw, p), `v >= w`. By the pair symmetry the pairs of one `v` are
/// (u, w, v, p) for `w = 0..=v`: a contiguous block of `(v + 1) n_act`, as are their destinations.
fn pack_pairs<A>(uvwp: &A, puvw: &mut Array3D<f64>)
where
    A: Array4DTrait<f64>,
{
    let n_a = uvwp.dim0();
    for (uwv, mut packed) in uvwp.iter().zip(puvw.iter_mut()) {
        let mut rest = packed.get_data_mut();
        for (v, uw) in uwv.iter().enumerate() {
            let (pairs, tail) = std::mem::take(&mut rest).split_at_mut((v + 1) * n_a);
            pairs.copy_from_slice(&uw.get_data()[..(v + 1) * n_a]);
            rest = tail;
        }
    }
}
