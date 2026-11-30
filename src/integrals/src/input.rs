// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The integrals of a run as the methods read them, computed through Ädelsten: the one-electron Hamiltonian, the
// overlap, the stored ERIs.

use aedelsten::{AedelstenError, arrays::matrix::{Matrix, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixViewMut}};

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::Array4DView;

use crate::eri_source::{DirectEriSource, EriBackend, EriSource, EriStorage};
use crate::screening::Screening;
use report;

/// The integrals of a run: a bundle of Ädelsten's integrals that every method reads. It knows no method (SCF,
/// CASSCF, ...), so e.g. `nuclear_charge` is given as it is rather than as a method's electron count.
#[derive(Clone)]
pub struct IntegralInput {
    /// The contracted basis size; `overlap` and `h1` are n_cont x n_cont.
    pub n_cont: usize,
    /// The sum of the scalar terms: the nuclear repulsion and the nuclei's interaction with the environment.
    pub scalar_energy: f64,
    /// The total nuclear charge of the QM region; the electrons are `nuclear_charge` minus the total charge.
    pub nuclear_charge: f64,
    /// The AO overlap.
    pub overlap: Matrix<f64>,
    /// The one-electron Hamiltonian, the sum of every one-electron term.
    pub h1: Matrix<f64>,
    /// With `spin-orbit` (X2COptions::spin_orbit): the spin-orbit operator `h_SO = i sum_k sigma_k (x) A_k` as its three
    /// real antisymmetric planes A_x, A_y, A_z (n_cont x n_cont each): the potentials' p x Vp integrals, with
    /// `X2COptions::amfi` plus the atomic mean-field two-electron term (B. A. Heß, C. M. Marian, U. Wahlgren,
    /// O. Gropen, Chem. Phys. Lett. 251, 365 (1996)) in the same raw convention, folded through the spin-free
    /// decoupling's small-component transform (1/4c^2 included), contracted. `h1` stays spin-free: the SO part of an
    /// sf-X2C Hamiltonian. Persistent, `3 n^2`.
    pub spin_orbit: Option<[Matrix<f64>; 3]>,
    /// Stored or Direct. `eris` and `sr_eris` are dense (S1) n^4 tensors, flat: `eri_backend` wraps them in an
    /// `EriSource` and `dense_eris` hands out a zero-copy view of the full-range one. Both are `None` for Direct:
    /// nothing is materialized (`set_integrals`), and the backend is a `DirectEriSource` on the context.
    pub eri_storage: EriStorage,
    /// The full-range tensor, or the long-range one when range-separated.
    pub eris: Option<Box<[f64]>>,
    /// The short-range tensor, when range-separated.
    pub sr_eris: Option<Box<[f64]>>,
    /// The Direct Fock build's Cauchy-Schwarz threshold on the product of two pair bounds (the run's final Schwarz
    /// level, or `None` for none); unused by stored ERIs.
    pub pairwise_threshold: Option<f64>,
    /// The first Schwarz level of an iterative stage's walks (`eri_backend_stepped`).
    pub pairwise_start: Option<f64>,
}

impl IntegralInput {
    /// Bytes held by the matrices and stored ERIs in this bundle.
    pub fn memory_bytes(&self) -> usize {
        let f64_bytes = std::mem::size_of::<f64>();
        let stored: usize = [&self.eris, &self.sr_eris].iter().filter_map(|e| e.as_ref()).map(|e| e.len()).sum();
        let spin_orbit = self.spin_orbit.as_ref().map_or(0, |planes| planes.iter().map(|a| a.get_data().len()).sum());
        (self.overlap.get_data().len() + self.h1.get_data().len() + spin_orbit + stored) * f64_bytes
    }

    /// The ERI backend the Fock builds of one method run go through: `Stored` wraps the tensor(s)
    /// `set_integrals` materialized; `Direct` reborrows `ctx`, which must already have its ERI data
    /// (`ctx.set_eri_data`), shell pairs and scratch. `omega` is the range separation of the
    /// method's exchange (`None` for the full Coulomb operator); the Direct Fock build screens
    /// quartets with `pairwise_threshold`, the final Schwarz level (see Screening::schwarz).
    #[allow(dead_code)]
    pub fn eri_backend<'a>(&'a self, ctx: &'a aedelsten::AedelstenContext, omega: Option<f64>) -> Result<EriBackend<'a>, String> {
        self.backend_from(ctx, omega, self.pairwise_threshold)
    }

    /// `eri_backend` for an iterative stage (SCF, CASSCF): a Direct one starts at the first Schwarz level
    /// (`Screening::schwarz_start`), which the stage moves down to the final one.
    pub fn eri_backend_stepped<'a>(&'a self, ctx: &'a aedelsten::AedelstenContext, omega: Option<f64>) -> Result<EriBackend<'a>, String> {
        self.backend_from(ctx, omega, self.pairwise_start)
    }

    fn backend_from<'a>(&'a self, ctx: &'a aedelsten::AedelstenContext, omega: Option<f64>, start: Option<f64>) -> Result<EriBackend<'a>, String> {
        match self.eri_storage {
            EriStorage::Direct => Ok(EriBackend::Direct(DirectEriSource::new(ctx, self.n_cont, omega, start, self.pairwise_threshold))),
            EriStorage::Stored => {
                let eris = self.eris.as_deref().ok_or_else(|| "expected precomputed ERIs, found none".to_string())?;
                Ok(EriBackend::Stored(EriSource::new(self.n_cont, eris, self.sr_eris.as_deref())))
            }
        }
    }

    /// The full-range ERIs as a dense (S1) n x n x n x n view, for post-SCF methods (MP2) that want
    /// them as they are. Fails unless the run stored them and without range separation: Direct
    /// stores nothing, and with range separation `eris` holds only the long-range part.
    pub fn dense_eris(&self) -> Result<Array4DView<'_, f64>, String> {
        if self.eri_storage == EriStorage::Direct {
            return Err("this step needs stored (S1) ERIs, but the SCF ran Direct and stored none; rerun with --eri-storage s1".to_string());
        }
        if self.sr_eris.is_some() {
            return Err("this step needs full-range ERIs, but a range-separated run stores only the long- and short-range parts".to_string());
        }
        let eris = self.eris.as_deref().ok_or("internal error: stored ERIs selected but none were stored")?;
        let n = self.n_cont;
        Ok(Array4DView::new(n, n, n, n, eris))
    }

    /// The integrals of the context's input: the one-electron Hamiltonian (`one_electron_integrals`, with X2C when
    /// `x2c` is given), the overlap, and the ERIs as `eri_storage` says (stored here, or none for Direct), the
    /// screening thresholds kept for the Fock builds.
    pub fn set_integrals(
        ctx: &mut aedelsten::AedelstenContext,
        x2c: Option<X2COptions>,
        eri_storage: EriStorage,
        range_separation: bool,
        omega: f64,
        screening: Screening,
    ) -> Result<Self, aedelsten::AedelstenError> {

        // With symmetry set, aedelsten has cleaned S and h1 itself (strict for S, T, V and core AIMPs; averaged for the
        // embedding; X2C checked, then averaged); the driver prints its reports (point_group::print_integral_reports).
        // A V or pVp term built here for X2C would have to be averaged first, or X2C refuses it. The ERIs need
        // nothing: exact for a symmetric basis.
        let (scalar_energy, overlap, h1, spin_orbit) = one_electron_integrals(ctx, x2c, screening.overlap)?;

        // Direct: nothing to materialize here. The system's setup sets the context's ERI data, and a DirectEriSource
        // reads straight off the context every iteration instead of a buffer sitting in this struct.
        let span = (eri_storage == EriStorage::Stored).then(|| instrumentation::span(crate::phases::STORED_ERIS));
        let (eris, sr_eris) = match eri_storage {
            EriStorage::Direct => (None, None),
            EriStorage::Stored => {
                if !range_separation {
                    (Some(get_eri_vector(ctx, aedelsten::ERIRangeOperator::FullRange)?), None)
                } else {
                    (
                        Some(get_eri_vector(ctx, aedelsten::ERIRangeOperator::LongRange { omega })?),
                        Some(get_eri_vector(ctx, aedelsten::ERIRangeOperator::ShortRange { omega })?),
                    )
                }
            }
        };
        drop(span);

        Ok(Self {
            n_cont: ctx.get_n_cont(),
            scalar_energy,
            nuclear_charge: ctx.compute_nuclear_charge(),
            overlap,
            h1,
            spin_orbit,
            eri_storage,
            eris,
            sr_eris,
            pairwise_threshold: screening.schwarz,
            pairwise_start: screening.schwarz_start,
        })
    }
}

/// What goes into the X2C transformation besides the nuclear attraction. The defaults are spin-free X2C with
/// embedding AIMPs and external multipoles added after the transformation, non-relativistically.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct X2COptions {
    /// Also the one-electron spin-orbit integrals (`IntegralInput::spin_orbit`), for the stages that use them (state
    /// interaction); h1 stays spin-free. `spin-orbit`.
    pub spin_orbit: bool,
    /// With `spin_orbit`: the atomic mean-field two-electron spin-orbit term added to the one-electron one
    /// (`spin-orbit = amfi`; `spin-orbit = one-electron` leaves it out). Its density is each neutral atom's ground
    /// state, on every atom.
    pub amfi: bool,
    /// The external multipoles in the transformation; else added after it, non-relativistically.
    pub include_multipoles: bool,
    /// The embedding AIMPs' Coulomb part (the bare charge and the screen) in the transformation; their exchange
    /// (projector and spectrally resolved exchange) is added after it, non-relativistically.
    pub include_embedding_aimps: bool,
}

/// The one-electron Hamiltonian: `(scalar_energy, S, h1, spin-orbit planes)`, in the contracted basis; the planes with
/// `spin_orbit` (see `IntegralInput::spin_orbit`).
/// `scalar_energy` is the nuclear repulsion (core AIMPs included) plus the nuclear interaction with the embedding
/// AIMPs and external multipoles.
///
/// With `x2c_options`, S, T, V and pVp are formed in the decontracted (primitive) basis, X2C-transformed and
/// contracted; the primitive basis is set up and freed again in here. Embedding AIMPs and external multipoles enter
/// the transformation if the options say so, otherwise they are added to h1 afterwards, non-relativistically.
/// The nuclear model (point or finite) is whatever `ctx` was given before.
fn one_electron_integrals(
    ctx: &mut aedelsten::AedelstenContext,
    x2c_options: Option<X2COptions>,
    overlap_threshold: Option<f64>,
) -> Result<(f64, Matrix<f64>, Matrix<f64>, Option<[Matrix<f64>; 3]>), AedelstenError> {
    let x2c = x2c_options.is_some();
    let opts = x2c_options.unwrap_or_default();

    // An unsupported X2C combination, caught before any integrals are spent on it: core AIMPs would belong in the
    // transformation, which has no picture change for their exchange.
    if x2c && ctx.has_core_aimp() {
        return Err(AedelstenError::StringError("X2C with core AIMPs is not supported.".to_string()));
    }
    let aimps_in_x2c = x2c && opts.include_embedding_aimps && ctx.has_embedding_aimp();

    // X2C works in the decontracted basis, up to the contraction below.
    let decontracted = x2c;
    let n = if decontracted {
        ctx.set_primitive_shell_pairs(overlap_threshold)?;
        ctx.get_n_prim_unique()
    } else {
        ctx.get_n_cont()
    };
    // Allocated on first use, at the size of the basis the first contribution is computed in; see scratch_view.
    let mut scratch: Option<Matrix<f64>> = None;

    let mut s = Matrix::<f64>::new(n, n);
    report::timed(crate::phases::OVERLAP, || {
        ctx.compute_one_electron_integrals(s.get_data_mut(), aedelsten::OneElectronOperator::overlap(), decontracted)
    })?;

    let mut t = Matrix::<f64>::new(n, n);
    report::timed(crate::phases::KINETIC, || {
        ctx.compute_one_electron_integrals(t.get_data_mut(), aedelsten::OneElectronOperator::kinetic(), decontracted)
    })?;

    let mut scalar_energy = ctx.compute_nuclear_repulsion_energy();
    let mut v = Matrix::<f64>::new(n, n);
    report::timed(crate::phases::NUCLEAR_ATTRACTION, || {
        ctx.compute_one_electron_integrals(v.get_data_mut(), ctx.get_nuclear_attraction_operator(), decontracted)
    })?;
    let mut pvp = if x2c {
        let mut pvp = Matrix::<f64>::new(n, n);
        report::timed(crate::phases::NUCLEAR_ATTRACTION_PVP, || {
            ctx.compute_one_electron_picture_change_integrals(pvp.get_data_mut(), ctx.get_nuclear_attraction_operator(), false)
        })?;
        Some(pvp)
    } else {
        None
    };
    // The spin-orbit planes (x, y, z, then the scalar p.Vp, which h1 already has) of the potentials that enter the
    // decoupling: the nuclei, and the external multipoles and the embedding AIMPs' Coulomb part when they are
    // picture-changed too. Primitive basis, 4 n^2.
    let mut so_primitive = if x2c && opts.spin_orbit {
        let mut w = Array3D::<f64>::new(n, n, 4);
        report::timed(crate::phases::SPIN_ORBIT, || {
            ctx.compute_one_electron_picture_change_integrals(w.get_data_mut(), ctx.get_nuclear_attraction_operator(), true)
        })?;
        if ctx.has_external_multipoles() && opts.include_multipoles {
            let mut environment = Array3D::<f64>::new(n, n, 4);
            report::timed(crate::phases::SPIN_ORBIT, || {
                ctx.compute_one_electron_picture_change_integrals(environment.get_data_mut(), ctx.get_external_multipole_operator()?, true)
            })?;
            aedelsten::arrays::vector_math::add_in_place(w.get_data_mut(), environment.get_data());
        }
        if aimps_in_x2c {
            let mut environment = Array3D::<f64>::new(n, n, 4);
            report::timed(crate::phases::SPIN_ORBIT, || {
                ctx.compute_one_electron_picture_change_integrals(environment.get_data_mut(), ctx.get_embedding_aimp_coulomb_operator()?, true)
            })?;
            aedelsten::arrays::vector_math::add_in_place(w.get_data_mut(), environment.get_data());
        }
        // AMFI: six raw planes in the convention of the one-electron ones (spin-same-orbit x, y, z, then
        // spin-other-orbit x, y, z), so both parts add to plane k before the fold. Primitive basis, 6 n^2 while added.
        if opts.amfi {
            let n2 = n * n;
            let mut amfi = Array3D::<f64>::new(n, n, 6);
            report::timed(crate::phases::AMFI, || ctx.compute_amfi_integrals(amfi.get_data_mut()))?;
            let (same_orbit, other_orbit) = amfi.get_data().split_at(3 * n2);
            for ((plane, same), other) in w.get_data_mut().chunks_exact_mut(n2).zip(same_orbit.chunks_exact(n2)).zip(other_orbit.chunks_exact(n2)) {
                aedelsten::arrays::vector_math::add_in_place(plane, same);
                aedelsten::arrays::vector_math::add_in_place(plane, other);
            }
        }
        Some(w)
    } else {
        None
    };

    // Core AIMPs: never with X2C (checked above), so plain V. Their nuclear interaction is in
    // compute_nuclear_repulsion_energy.
    if ctx.has_core_aimp() {
        add_operator(ctx, aedelsten::AedelstenContext::get_core_aimp_coulomb_operator, crate::phases::CORE_AIMP_COULOMB,
            &mut v, decontracted, None, &mut scratch_view(&mut scratch, n))?;
        add_operator(ctx, aedelsten::AedelstenContext::get_core_aimp_exchange_operator, crate::phases::CORE_AIMP_EXCHANGE,
            &mut v, decontracted, None, &mut scratch_view(&mut scratch, n))?;
    }

    // Contributions that go into the X2C transformation, to V and pVp: the external multipoles, and the embedding
    // AIMPs' Coulomb part (their exchange after the transformation, below).
    if aimps_in_x2c {
        let picture_change = pvp.as_mut().map(|pvp| PictureChange {
            pvp,
            phase: crate::phases::EMBEDDING_AIMP_COULOMB_PVP,
            spin_orbit: false,
        });
        add_operator(ctx, aedelsten::AedelstenContext::get_embedding_aimp_coulomb_operator, crate::phases::EMBEDDING_AIMP_COULOMB,
            &mut v, decontracted, picture_change, &mut scratch_view(&mut scratch, n))?;
        scalar_energy += ctx.compute_nuclear_aimp_embedding_energy();
    }
    if ctx.has_external_multipoles() && opts.include_multipoles {
        let picture_change = pvp.as_mut().map(|pvp| PictureChange {
            pvp,
            phase: crate::phases::POINT_CHARGES_PVP,
            spin_orbit: false,
        });
        add_operator(ctx, aedelsten::AedelstenContext::get_external_multipole_operator, crate::phases::POINT_CHARGES,
            &mut v, decontracted, picture_change, &mut scratch_view(&mut scratch, n))?;
        scalar_energy += ctx.compute_nuclear_multipole_interaction_energy();
    }

    // h1 in the contracted basis; `n` is the contracted size from here on.
    let n_prim = n;
    let mut spin_orbit = None;
    let (n, s, mut h1) = if let Some(pvp) = &pvp {
        let (n, s, h1) = report::timed(crate::phases::X2C, || -> Result<_, AedelstenError> {
            let mut h1_prim = Matrix::<f64>::new(n, n);
            ctx.construct_x2c_one_electron_hamiltonian(
                h1_prim.get_data_mut(), s.get_data(), t.get_data(), v.get_data(), pvp.get_data(), None,
            )?;
            // For a primitive basis the contraction is a plain copy.
            let m = ctx.get_n_cont();
            debug_assert!(m <= n, "{m} contracted functions but only {n} primitives");
            let mut s_cont = Matrix::<f64>::new(m, m);
            let mut h1_cont = Matrix::<f64>::new(m, m);
            ctx.contract_one_electron_matrix(h1_prim.get_data(), h1_cont.get_data_mut())?;
            ctx.contract_one_electron_matrix(s.get_data(), s_cont.get_data_mut())?;
            Ok((m, s_cont, h1_cont))
        })?;
        // The spin-orbit planes x, y, z through the small-component transform (`U_S^T W_k U_S`, its 1/2c kinetic
        // balance squared the 1/4c^2 of sigma.p V sigma.p = p.Vp + i sigma.(pV x p); antisymmetric planes stay so),
        // then contracted.
        if let Some(w) = so_primitive.take() {
            let m = h1.rows();
            spin_orbit = Some(report::timed(crate::phases::SPIN_ORBIT, || -> Result<[Matrix<f64>; 3], AedelstenError> {
                let n2 = n_prim * n_prim;
                let mut folded = Array3D::<f64>::new(n_prim, n_prim, 3);
                ctx.transform_one_electron_spin_operator(&w.get_data()[..3 * n2], 3, folded.get_data_mut())?;
                let mut planes = [Matrix::<f64>::new(m, m), Matrix::<f64>::new(m, m), Matrix::<f64>::new(m, m)];
                for (plane, out) in folded.get_data().chunks_exact(n2).zip(planes.iter_mut()) {
                    ctx.contract_one_electron_matrix(plane, out.get_data_mut())?;
                }
                Ok(planes)
            })?);
        }
        // Nothing downstream of this function, in either ERI mode, touches the primitive basis again (unlike
        // shell_pairs/scratch, which a Direct solve keeps for the whole SCF loop).
        ctx.free_primitive_shell_pairs();
        ctx.free_primitive_shells();
        ctx.free_contraction_matrix();
        (n, s, h1)
    } else {
        t.add_in_place(&v);
        (n, s, t)
    };

    // Contributions added after the transformation (or without one), in the contracted basis: the embedding AIMPs'
    // exchange always, their Coulomb part unless it went into the transformation.
    if ctx.has_embedding_aimp() {
        if !aimps_in_x2c {
            add_operator(ctx, aedelsten::AedelstenContext::get_embedding_aimp_coulomb_operator, crate::phases::EMBEDDING_AIMP_COULOMB,
                &mut h1, false, None, &mut scratch_view(&mut scratch, n))?;
            scalar_energy += ctx.compute_nuclear_aimp_embedding_energy();
        }
        add_operator(ctx, aedelsten::AedelstenContext::get_embedding_aimp_exchange_operator, crate::phases::EMBEDDING_AIMP_EXCHANGE,
            &mut h1, false, None, &mut scratch_view(&mut scratch, n))?;
    }
    if ctx.has_external_multipoles() && !opts.include_multipoles {
        add_operator(ctx, aedelsten::AedelstenContext::get_external_multipole_operator, crate::phases::POINT_CHARGES,
            &mut h1, false, None, &mut scratch_view(&mut scratch, n))?;
        scalar_energy += ctx.compute_nuclear_multipole_interaction_energy();
    }

    Ok((scalar_energy, s, h1, spin_orbit))
}

/// Where add_operator puts the picture-change (pVp) integrals of its operator.
struct PictureChange<'a> {
    pvp: &'a mut Matrix<f64>,
    phase: &'static str,
    spin_orbit: bool,
}

/// Adds the integrals of `operator` to `target`, by way of `scratch`, and with `picture_change` also its pVp
/// integrals. `target` and `scratch` are in the basis `decontracted` picks.
fn add_operator<M: MatrixMathMut<f64>>(
    ctx: &aedelsten::AedelstenContext,
    operator: fn(&aedelsten::AedelstenContext) -> Result<aedelsten::OneElectronOperator<'_>, AedelstenError>,
    phase: &'static str,
    target: &mut M,
    decontracted: bool,
    picture_change: Option<PictureChange<'_>>,
    scratch: &mut MatrixViewMut<'_, f64>,
) -> Result<(), AedelstenError> {
    report::timed(phase, || ctx.compute_one_electron_integrals(scratch.get_data_mut(), operator(ctx)?, decontracted))?;
    target.add_in_place(scratch);
    if let Some(PictureChange { pvp, phase, spin_orbit }) = picture_change {
        report::timed(phase, || ctx.compute_one_electron_picture_change_integrals(scratch.get_data_mut(), operator(ctx)?, spin_orbit))?;
        pvp.add_in_place(scratch);
    }
    Ok(())
}

/// An `n x n` view of `scratch`, allocating it on first use. After the X2C contraction it is reused, at the
/// (smaller) contracted size, so one buffer serves both bases.
fn scratch_view(scratch: &mut Option<Matrix<f64>>, n: usize) -> MatrixViewMut<'_, f64> {
    let scratch = scratch.get_or_insert_with(|| Matrix::new(n, n));
    MatrixViewMut::new(n, n, &mut scratch.get_data_mut()[..n * n])
}

/// One dense (S1) n^4 ERI tensor for `range_operator`.
fn get_eri_vector(
    ctx: &mut aedelsten::AedelstenContext,
    range_operator: aedelsten::ERIRangeOperator,
) -> Result<Box<[f64]>, aedelsten::AedelstenError> {
    let n = ctx.get_n_cont();
    let mut buf = vec![0.0; n * n * n * n].into_boxed_slice();
    ctx.compute_eri_stored(&mut buf, aedelsten::ERIAOSymmetry::S1, range_operator)?;
    Ok(buf)
}