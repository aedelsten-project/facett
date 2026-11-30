// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The active-space Hamiltonian of a set of orbitals: with `C_I` the inactive and `C_A` the active
// orbitals (AO x MO) and `D_I = C_I C_I^T`,
//
//   F^I        = h + 2 J[D_I] - K[D_I]                          (inactive Fock matrix, AO basis)
//   E_core     = E_nuc + tr(D_I (h + F^I))                      (nuclear repulsion and embedding
//                                                                scalars included in E_nuc)
//   h_eff[tu]  = (C_A^T F^I C_A)[tu]
//   (tu|vw)    = the active rows p = t of (pu|vw)
//
// (T. Helgaker, P. Jørgensen and J. Olsen, *Molecular Electronic-Structure Theory* (Wiley, 2000), section 10.8). J, K
// and (pu|vw) come from `integrals::transform::ActiveSpaceTransform`: one shell-quartet walk for direct ERIs, the dense
// transformation for stored ones, MPI-distributed either way. The (pu|vw) for every p, J/K of an active density and the
// generalized Fock that a CASSCF macro-iteration needs on top come from the same transform.

use aedelsten::arrays::array3d::{Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::{Array4D, Array4DTraitMut};
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMathMut, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math;
use aedelsten::arrays::scratch::{Scratch, ByteUnit};
use integrals::transform::{ActiveSpaceTransform, TwoElectronOperator};
use integrals::{EriBackend, IntegralInput};
use orbitals::PointGroup;

/// The active screen's threshold as a fraction of the pairwise one: `(pu|vw)` needs quartets whose Schwarz bound is
/// below the J/K's threshold where the active pair densities on them are large, so the walk's M is screened more
/// tightly than the J/K.
const ACTIVE_SCREENING_SCALE: f64 = 0.01;

/// What the CI needs: `H = core + sum h_tu E_tu + 1/2 sum (tu|vw) (E_tu E_vw - delta_uv E_tw)`.
pub struct ActiveIntegrals {
    /// The core energy.
    pub core_energy: f64,
    /// n_act x n_act.
    pub h: Matrix<f64>,
    /// `eri[(t, u, v, w)] = (tu|vw)`, column-major n_act^4.
    pub eri: Array4D<f64>,
}

/// Builds the active-space Hamiltonian again and again for orbitals of fixed sizes (a CASSCF's
/// macro-iterations): the transform, its scratch (sized exactly for the backend), the Fock
/// matrix and the result are allocated once in `new`, and `build` refills them in place. Holds
/// `memory_bytes()`: the transform's 6 n^2 + n_act n_pairs (n + n_mo), its scratch (with direct ERIs the walk's M,
/// n (n + 1)/2 n_pairs), plus n^2 + n n_act + n_act^2 + n_act^4.
pub struct ActiveIntegralBuilder {
    n_inactive: usize,
    n_active: usize,
    transform: ActiveSpaceTransform,
    scratch: Scratch,
    /// The inactive Fock matrix `F^I`, AO basis.
    fock: Matrix<f64>,
    /// `F^I C_A`, n x n_act.
    half: Matrix<f64>,
    result: ActiveIntegrals,
    /// The largest element change averaging `F^I` over the point group made in the last `build` (0 without a group).
    fock_change: f64,
}

impl ActiveIntegralBuilder {
    /// For `n` basis functions and `n_orbitals` MOs, of which the first `n_inactive` are inactive and the next
    /// `n_active` active (`n_orbitals` may stop there, as for a CASCI, or include the secondary orbitals), and the
    /// wave function's two-electron `operator`. The scratch is sized for `backend` (stored and direct ERIs need
    /// different amounts). A direct backend's pairwise threshold (its current Schwarz level, each walk's), times
    /// `ACTIVE_SCREENING_SCALE`, also screens the
    /// walk's M: a batch whose Schwarz bound times the largest active pair density on its shells is below it adds
    /// nothing to `(pu|vw)`, as a J/K build skips a quartet by its bound times the density.
    pub fn new(backend: &EriBackend<'_>, n: usize, n_orbitals: usize, n_inactive: usize, n_active: usize, operator: TwoElectronOperator) -> Result<ActiveIntegralBuilder, String> {
        let active_scale = backend.pairwise_threshold().map(|_| ACTIVE_SCREENING_SCALE);
        let transform = ActiveSpaceTransform::new(n, n_orbitals, n_inactive, n_active, active_scale, operator);
        let bytes = transform.scratch_bytes(backend);
        let scratch = Scratch::new(bytes.div_ceil(1024).max(1), ByteUnit::KiB).map_err(|e| format!("active-space integrals: a scratch buffer of {bytes} bytes: {e:?}"))?;
        Ok(ActiveIntegralBuilder {
            n_inactive,
            n_active,
            transform,
            scratch,
            fock: Matrix::new(n, n),
            half: Matrix::new(n, n_active),
            result: ActiveIntegrals { core_energy: 0.0, h: Matrix::new(n_active, n_active), eri: Array4D::new(n_active, n_active, n_active, n_active) },
            fock_change: 0.0,
        })
    }

    /// Bytes held, for the memory budget.
    pub fn memory_bytes(&self) -> usize {
        let (n, a) = (self.fock.rows(), self.n_active);
        self.transform.memory_bytes() + self.scratch.byte_len() + (n * n + n * a + a * a + a.pow(4)) * size_of::<f64>()
    }

    /// The active-space Hamiltonian of `orbitals` (n x n_mo, sorted inactive | active | rest, of the sizes given to
    /// `new`), into this builder's result. With an active 1-RDM `gamma`, the transform also builds J and K of the
    /// active density (`transform().j_active`, `k_active`: a CASSCF's active Fock matrix); a CASCI passes `None`. With
    /// a point group, `F^I` is averaged over it before anything is built from it.
    pub fn build(
        &mut self,
        integrals: &IntegralInput,
        backend: &mut EriBackend<'_>,
        orbitals: &Matrix<f64>,
        gamma: Option<&Matrix<f64>>,
        symmetry: Option<PointGroup<'_>>,
    ) -> Result<&ActiveIntegrals, String> {
        let (n_i, n_a) = (self.n_inactive, self.n_active);
        self.transform.compute(backend, orbitals, gamma, &mut self.scratch.get_arena())?;
        let t = &self.transform;

        // F^I = h + 2 J_I - K_I, and E_core = E_nuc + tr(D_I (h + F^I)) (D, h and F^I symmetric: a trace of a
        // product is the dot of the data).
        self.fock.get_data_mut().copy_from_slice(integrals.h1.get_data());
        self.fock.add_scaled_in_place(&t.j_inactive, 2.0);
        self.fock.add_scaled_in_place(&t.k_inactive, -1.0);
        // F^I is complete here: averaged over the point group (J/K from direct ERIs carry screening error, which is
        // symmetric only if the screening is). The core energy below uses the averaged F^I, the same trace for a
        // totally symmetric D_I.
        self.fock_change = match symmetry {
            Some(group) => group.average(&mut self.fock)?,
            None => 0.0,
        };
        let d = t.d_inactive.get_data();
        self.result.core_energy = integrals.scalar_energy + vector_math::dot(d, integrals.h1.get_data()) + vector_math::dot(d, self.fock.get_data());

        let c_active = orbitals.view_columns(n_i..n_i + n_a);
        self.fock.matmul_prealloc(&c_active, &mut self.half);
        c_active.view_transposed().matmul_prealloc(&self.half, &mut self.result.h);

        // (tu|vw) from (pu|vw), stored (u, vw, p): the slab of p = n_i + t is (u, vw), and its column `vw` is the
        // fibre eri[(., t, v, w)] = (. t|vw) = (t .|vw). One contiguous copy per (t, v, w); the pair index of an
        // unordered (v, w) is the scattered part.
        for (w, mut eri_w) in self.result.eri.iter_mut().enumerate() {
            for (v, mut eri_vw) in eri_w.iter_mut().enumerate() {
                let vw = if v >= w { v * (v + 1) / 2 + w } else { w * (w + 1) / 2 + v };
                for (fibre, slab) in eri_vw.iter_mut().zip(t.puvw.iter().skip(n_i)) {
                    fibre.copy_from_slice(slab.get_col(vw));
                }
            }
        }
        Ok(&self.result)
    }

    /// The largest element change averaging `F^I` made in the last `build` (0 without a point group).
    pub fn inactive_fock_change(&self) -> f64 {
        self.fock_change
    }

    /// The result of the last `build`.
    pub fn integrals(&self) -> &ActiveIntegrals {
        &self.result
    }

    /// The inactive Fock matrix `F^I = h1 + 2 J_I - K_I` (AO) of the last `build`.
    pub fn inactive_fock(&self) -> &Matrix<f64> {
        &self.fock
    }

    /// The transform's outputs of the last `build`: J/K of the active density, `(pu|vw)` for every p.
    pub fn transform(&self) -> &ActiveSpaceTransform {
        &self.transform
    }

    /// The inactive density `D_I = C_I C_I^T` of the last `build` (AO; the inactive electrons' density is `2 D_I`).
    pub fn inactive_density(&self) -> &Matrix<f64> {
        &self.transform.d_inactive
    }

    /// The change of the last build's Hamiltonian when a one-electron operator `v` (AO, symmetric) is added to h1:
    /// h1 enters linearly (F^I gains `v` too), so `E_core` gains `2 tr(D_I v)` (returned) and `h_eff` gains
    /// `C_A^T v C_A` (into `h_shift`, n_act x n_act, overwritten), and the two-electron part is unchanged: no new
    /// transform. `orbitals` are the ones given to `build`; `half` is n x n_act scratch.
    pub fn one_electron_shift(&self, orbitals: &Matrix<f64>, v: &Matrix<f64>, half: &mut Matrix<f64>, h_shift: &mut Matrix<f64>) -> f64 {
        let (n_i, n_a) = (self.n_inactive, self.n_active);
        let c_active = orbitals.view_columns(n_i..n_i + n_a);
        v.matmul_prealloc(&c_active, half);
        c_active.view_transposed().matmul_prealloc(half, h_shift);
        2.0 * vector_math::dot(self.transform.d_inactive.get_data(), v.get_data())
    }

    /// `scale v` added to h1 in the last build's result, in place (`one_electron_shift`'s change, applied): F^I gains
    /// `scale v`, E_core `2 scale tr(D_I v)`, h_eff `scale C_A^T v C_A`. `v` is AO and symmetric; `orbitals` are the
    /// ones given to `build`. Allocates nothing.
    pub fn add_one_electron(&mut self, orbitals: &Matrix<f64>, v: &Matrix<f64>, scale: f64) {
        let (n_i, n_a) = (self.n_inactive, self.n_active);
        self.fock.add_scaled_in_place(v, scale);
        self.result.core_energy += 2.0 * scale * vector_math::dot(self.transform.d_inactive.get_data(), v.get_data());
        let c_active = orbitals.view_columns(n_i..n_i + n_a);
        v.matmul_prealloc(&c_active, &mut self.half);
        c_active.view_transposed().matmul_scaled_prealloc(&self.half, &mut self.result.h, scale, 1.0);
    }

    /// The spin-summed AO density of an active 1-RDM `gamma` (n_act x n_act) in the last build's orbitals,
    /// `D = 2 D_I + C_A gamma C_A^T`, into `density` (n x n, overwritten); `half` is n x n_act scratch.
    pub fn total_density(&self, orbitals: &Matrix<f64>, gamma: &Matrix<f64>, half: &mut Matrix<f64>, density: &mut Matrix<f64>) {
        let (n_i, n_a) = (self.n_inactive, self.n_active);
        let c_active = orbitals.view_columns(n_i..n_i + n_a);
        c_active.matmul_prealloc(gamma, half);
        half.matmul_prealloc(&c_active.view_transposed(), density);
        density.add_scaled_in_place(&self.transform.d_inactive, 2.0);
    }

    /// The result, keeping nothing else (for a single build).
    pub fn into_integrals(self) -> ActiveIntegrals {
        self.result
    }
}

/// The active-space Hamiltonian of `orbitals` (sorted inactive | active | rest) with the full-range interaction,
/// built once; a CASSCF keeps an `ActiveIntegralBuilder` instead.
pub fn active_integrals(integrals: &IntegralInput, backend: &mut EriBackend<'_>, orbitals: &Matrix<f64>, n_inactive: usize, n_active: usize) -> Result<ActiveIntegrals, String> {
    let mut builder = ActiveIntegralBuilder::new(backend, integrals.h1.rows(), orbitals.cols(), n_inactive, n_active, TwoElectronOperator::FullRange)?;
    builder.build(integrals, backend, orbitals, None, None)?;
    Ok(builder.into_integrals())
}
