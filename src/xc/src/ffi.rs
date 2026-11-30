// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Minimal Rust binding to libxc (https://libxc.gitlab.io), for evaluating exchange-correlation functionals on a
// numerical grid: this program's, like the DFT grid, not the integral library's.
//
// Hand-written against libxc's small, stable public C API (the `xc_func_*`/`xc_{lda,gga,mgga}_exc_vxc` entry points
// from `xc.h`) rather than generated via bindgen: `xc_func_type` is used purely as an opaque handle (this module never
// reads its fields directly, only passes pointers to/from libxc's own functions), so there's no struct layout to keep
// in sync with libxc's headers, and no build-time include path is needed either (see build.rs).
//
// `functional_ids` names the handful of common combinations this codebase ships as built-in presets (see
// selection::XcSelection::builtin) -- it is NOT the limit of what's supported. Any functional libxc knows about can be
// selected by numeric id or canonical name (see functional_id_from_name), as long as it doesn't need the Laplacian
// (checked via `needs_laplacian`, since this binding never computes one) and its range separation, if any, is erf-based
// (a Yukawa-screened one is refused). `family_of` is what validates a caller-supplied id's family without
// hand-maintaining an id -> family table.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

#[repr(C)]
struct XcFuncType {
    _private: [u8; 0],
}

#[repr(C)]
struct XcFuncInfoType {
    _private: [u8; 0],
}

#[repr(C)]
struct XcFuncReferenceType {
    _private: [u8; 0],
}

// The length of a functional's reference list (xc.h's XC_MAX_REFERENCES); unused slots are null.
const XC_MAX_REFERENCES: c_int = 5;

const XC_UNPOLARIZED: c_int = 1;
const XC_POLARIZED: c_int = 2;
const XC_FLAGS_HAVE_FXC: c_int = 1 << 2;
const XC_FLAGS_NEEDS_LAPLACIAN: c_int = 1 << 15;
// Range separation via the error function (what the long- and short-range ERIs are; see
// integrals' EriSource); CAMY is the
// same idea but with a Yukawa screening function instead, which nothing in
// this codebase evaluates, so a CAMY functional is refused rather than
// silently mismatched against an erf-based ERI split.
const XC_FLAGS_HYB_CAM: c_int = 1 << 8;
const XC_FLAGS_HYB_CAMY: c_int = 1 << 9;

/// libxc's functional families (xc.h's `XC_FAMILY_*`).
pub mod family {
    #[cfg(test)]
    pub const LDA: i32 = 1;
    pub const GGA: i32 = 2;
    pub const MGGA: i32 = 4;
    pub const HYB_GGA: i32 = 32;
    pub const HYB_MGGA: i32 = 64;
    // XC_FAMILY_HYB_LDA (128) exists in libxc but isn't named here: a
    // hybrid-LDA functional needs no gradient/tau (same as plain LDA), so
    // family_needs_gradient/family_needs_tau below correctly fall through
    // to `false` for it without a dedicated constant.
}

/// Ids for the built-in presets (see selection::XcSelection::builtin): exchange + correlation pairs for "lda" (Slater,
/// PW), "pbe", "pbesol", "tpss" and "r2scan"; one bundled hybrid id each for "b3lyp", "pbe0" (PBEH), "hse06"
/// and "r2scan0" (libxc represents such a hybrid's exchange, correlation and exact exchange as one functional).
pub mod functional_ids {
    pub const LDA_X: i32 = 1;
    pub const LDA_C_PW: i32 = 12;
    pub const GGA_X_PBE: i32 = 101;
    pub const GGA_C_PBE: i32 = 130;
    pub const GGA_X_PBE_SOL: i32 = 116;
    pub const GGA_C_PBE_SOL: i32 = 133;
    pub const MGGA_X_TPSS: i32 = 202;
    pub const MGGA_C_TPSS: i32 = 231;
    pub const MGGA_X_R2SCAN: i32 = 497;
    pub const MGGA_C_R2SCAN: i32 = 498;
    pub const HYB_GGA_XC_B3LYP: i32 = 402;
    pub const HYB_GGA_XC_PBEH: i32 = 406; // a.k.a. PBE0
    pub const HYB_GGA_XC_HSE06: i32 = 428;
    pub const HYB_MGGA_XC_R2SCAN0: i32 = 660;
}

unsafe extern "C" {
    fn xc_func_alloc() -> *mut XcFuncType;
    fn xc_func_init(p: *mut XcFuncType, functional: c_int, nspin: c_int) -> c_int;
    fn xc_func_end(p: *mut XcFuncType);
    fn xc_func_free(p: *mut XcFuncType);
    fn xc_family_from_id(id: c_int, family: *mut c_int, number: *mut c_int) -> c_int;
    fn xc_func_get_info(p: *const XcFuncType) -> *const XcFuncInfoType;
    fn xc_func_info_get_flags(info: *const XcFuncInfoType) -> c_int;
    fn xc_hyb_exx_coef(p: *const XcFuncType) -> f64;
    fn xc_hyb_cam_coef(p: *const XcFuncType, omega: *mut f64, alpha: *mut f64, beta: *mut f64);
    fn xc_functional_get_number(name: *const c_char) -> c_int;
    fn xc_func_info_get_n_ext_params(info: *const XcFuncInfoType) -> c_int;
    fn xc_func_info_get_ext_params_name(info: *const XcFuncInfoType, number: c_int) -> *const c_char;
    fn xc_func_set_ext_params_name(p: *mut XcFuncType, name: *const c_char, par: f64);
    fn xc_func_info_get_references(info: *const XcFuncInfoType, number: c_int) -> *const XcFuncReferenceType;
    fn xc_func_reference_get_ref(reference: *const XcFuncReferenceType) -> *const c_char;
    fn xc_func_reference_get_doi(reference: *const XcFuncReferenceType) -> *const c_char;
    fn xc_reference() -> *const c_char;
    fn xc_reference_doi() -> *const c_char;

    fn xc_lda_exc_vxc(p: *const XcFuncType, np: usize, rho: *const f64, zk: *mut f64, vrho: *mut f64);
    fn xc_gga_exc_vxc(
        p: *const XcFuncType, np: usize,
        rho: *const f64, sigma: *const f64,
        zk: *mut f64, vrho: *mut f64, vsigma: *mut f64,
    );
    fn xc_mgga_exc_vxc(
        p: *const XcFuncType, np: usize,
        rho: *const f64, sigma: *const f64, lapl: *const f64, tau: *const f64,
        zk: *mut f64, vrho: *mut f64, vsigma: *mut f64, vlapl: *mut f64, vtau: *mut f64,
    );
    fn xc_lda_fxc(p: *const XcFuncType, np: usize, rho: *const f64, v2rho2: *mut f64);
    fn xc_gga_fxc(
        p: *const XcFuncType, np: usize,
        rho: *const f64, sigma: *const f64,
        v2rho2: *mut f64, v2rhosigma: *mut f64, v2sigma2: *mut f64,
    );
    fn xc_mgga_fxc(
        p: *const XcFuncType, np: usize,
        rho: *const f64, sigma: *const f64, lapl: *const f64, tau: *const f64,
        v2rho2: *mut f64, v2rhosigma: *mut f64, v2rholapl: *mut f64, v2rhotau: *mut f64,
        v2sigma2: *mut f64, v2sigmalapl: *mut f64, v2sigmatau: *mut f64, v2lapl2: *mut f64,
        v2lapltau: *mut f64, v2tau2: *mut f64,
    );
}

/// Looks up a libxc canonical functional name (e.g. "gga_x_pbe",
/// case-insensitive) and returns its id, or None if libxc doesn't
/// recognise it. libxc's names only, not names of combinations ("PBE" for
/// exchange and correlation): selection::XcSelection::builtin names the
/// combinations this program ships.
pub fn functional_id_from_name(name: &str) -> Option<i32> {
    let c_name = CString::new(name).ok()?;
    let id = unsafe { xc_functional_get_number(c_name.as_ptr()) };
    if id < 0 { None } else { Some(id) }
}

// A reference line as `cite_data` reads it: libxc's text, then its DOI.
fn reference_line(text: *const c_char, doi: *const c_char) -> Option<String> {
    let read = |p: *const c_char| (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().trim().to_string());
    let text = read(text).filter(|t| !t.is_empty())?;
    Some(match read(doi).filter(|d| !d.is_empty()) {
        Some(doi) => format!("{}. doi:{doi}", text.trim_end_matches('.')),
        None => text,
    })
}

/// libxc's own reference.
pub fn libxc_reference() -> Option<String> {
    reference_line(unsafe { xc_reference() }, unsafe { xc_reference_doi() })
}

/// A functional id libxc does not know.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnknownFunctional(pub i32);

impl std::fmt::Display for UnknownFunctional {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "libxc: unknown or unsupported functional id {}", self.0)
    }
}
impl std::error::Error for UnknownFunctional {}

/// A functional's exact-exchange mixing -- see `XcFunctional::exchange_mixing`.
/// `RangeSeparated`'s two coefficients are meant to scale K built from the
/// long-range (erf(omega r)/r) and short-range (erfc(omega r)/r) ERI
/// tensors respectively (see EriSource in integrals/eri_source.rs, which is what
/// actually builds K from them): summed, `coeff_long * K(long) +
/// coeff_short * K(short)` reproduces the CAM-mixed exact exchange this
/// functional wants. `Global` is the same idea degenerated to a single
/// range (no ERI split needed): a plain functional reports 0.0, a global
/// hybrid like B3LYP its fixed exx fraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExchangeMixing {
    Global(f64),
    RangeSeparated { omega: f64, coeff_long: f64, coeff_short: f64 },
}

/// Looks up a functional id's family (family::LDA / family::GGA /
/// family::MGGA), straight from libxc -- doesn't require the functional to
/// have been allocated/initialised first.
pub fn family_of(functional_id: i32) -> Result<i32, UnknownFunctional> {
    let mut family = 0;
    let mut number = 0;
    // Returns -1 (leaving family/number untouched) for an unknown id;
    // otherwise family/number are always filled in and the return value
    // itself isn't a plain status code (empirically, it just echoes
    // `family` back) -- checked directly against libxc 7.0.0 rather than
    // assumed, since this isn't documented in xc.h.
    let rc = unsafe { xc_family_from_id(functional_id, &mut family, &mut number) };
    if rc < 0 || number < 0 {
        return Err(UnknownFunctional(functional_id));
    }
    Ok(family)
}

/// One initialised libxc functional (e.g. Slater exchange, or PBE
/// correlation) -- most real exchange-correlation approximations combine
/// two or more of these (an exchange component and a correlation
/// component); summing their zk/vrho/vsigma/vtau outputs into a Fock matrix
/// is xc/restricted.rs/xc/unrestricted.rs's job, not this module's.
pub struct XcFunctional {
    ptr: *mut XcFuncType,
    polarized: bool,
}

impl XcFunctional {
    /// `polarized = false` for a restricted/closed-shell density (libxc's
    /// XC_UNPOLARIZED: one rho/sigma/tau/... value per grid point),
    /// `true` for unrestricted (XC_POLARIZED: two rho/tau values and three
    /// sigma values per point -- alpha, beta, and alpha-beta cross terms).
    /// `overrides` are applied after init, before anything else reads this
    /// functional's parameters (so `exchange_mixing` etc. see the override
    /// automatically) -- see `set_ext_params` for what names are valid and
    /// what happens on an unknown one.
    pub fn new(functional_id: i32, polarized: bool, overrides: &[(String, f64)]) -> Result<Self, String> {
        let ptr = unsafe { xc_func_alloc() };
        if ptr.is_null() {
            return Err(UnknownFunctional(functional_id).to_string());
        }
        let nspin = if polarized { XC_POLARIZED } else { XC_UNPOLARIZED };
        let rc = unsafe { xc_func_init(ptr, functional_id, nspin) };
        if rc != 0 {
            unsafe { xc_func_free(ptr) };
            return Err(UnknownFunctional(functional_id).to_string());
        }
        let mut functional = XcFunctional { ptr, polarized };
        for (name, value) in overrides {
            functional.set_ext_param(name, *value)?;
        }
        Ok(functional)
    }

    /// Every external parameter this functional exposes, by name -- e.g.
    /// "_omega"/"_alpha"/"_beta" for a CAM-style range-separated hybrid,
    /// libxc's own mixing-fraction name for a plain one. Used only to
    /// validate an override name in `set_ext_param`; not meant for display
    /// (libxc doesn't expose a stable ordering guarantee beyond "whatever
    /// `xc_func_info_get_ext_params_name` returns for index 0..n").
    fn ext_param_names(&self) -> Vec<String> {
        let info = unsafe { xc_func_get_info(self.ptr) };
        let n = unsafe { xc_func_info_get_n_ext_params(info) };
        (0..n)
            .map(|i| {
                let name = unsafe { xc_func_info_get_ext_params_name(info, i) };
                unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().into_owned()
            })
            .collect()
    }

    /// Overrides one of this functional's named external parameters (e.g.
    /// "_omega" for a range-separated hybrid's range-separation constant).
    /// Validated against `ext_param_names` first -- libxc's own
    /// `xc_func_set_ext_params_name` doesn't report an error for an unknown
    /// name (it's a void function), so silently accepting one here would
    /// mean a typo'd override is dropped on the floor rather than reported.
    fn set_ext_param(&mut self, name: &str, value: f64) -> Result<(), String> {
        let known = self.ext_param_names();
        if !known.iter().any(|k| k == name) {
            return Err(format!(
                "unknown external parameter '{name}' for this functional (known: {})",
                if known.is_empty() { "none".to_string() } else { known.join(", ") }
            ));
        }
        let c_name = std::ffi::CString::new(name).map_err(|_| format!("invalid parameter name '{name}'"))?;
        unsafe { xc_func_set_ext_params_name(self.ptr, c_name.as_ptr(), value) };
        Ok(())
    }

    /// The references libxc gives for this functional, one line each with its DOI.
    pub fn references(&self) -> Vec<String> {
        let info = unsafe { xc_func_get_info(self.ptr) };
        (0..XC_MAX_REFERENCES)
            .map(|i| unsafe { xc_func_info_get_references(info, i) })
            .take_while(|r| !r.is_null())
            .filter_map(|r| reference_line(unsafe { xc_func_reference_get_ref(r) }, unsafe { xc_func_reference_get_doi(r) }))
            .collect()
    }

    /// True if this functional needs the Laplacian of the density --
    /// `eval_mgga` here always passes an all-zero `lapl` array (see its own
    /// doc comment), so a functional that actually reads it would silently
    /// get a wrong answer; callers should check this at construction time
    /// and refuse rather than evaluate.
    pub fn needs_laplacian(&self) -> bool {
        let info = unsafe { xc_func_get_info(self.ptr) };
        let flags = unsafe { xc_func_info_get_flags(info) };
        flags & XC_FLAGS_NEEDS_LAPLACIAN != 0
    }

    /// True if libxc implements this functional's second derivatives (the kernel of linear response).
    pub fn has_second_derivatives(&self) -> bool {
        let info = unsafe { xc_func_get_info(self.ptr) };
        let flags = unsafe { xc_func_info_get_flags(info) };
        flags & XC_FLAGS_HAVE_FXC != 0
    }

    /// Fraction of exact (Hartree-Fock) exchange this functional mixes in
    /// -- 0.0 for a pure functional (LDA/GGA/meta-GGA with no exact
    /// exchange), e.g. 0.20 for B3LYP or 0.25 for PBE0. Global hybrids
    /// only: meaningless for a range-separated/CAM functional (see
    /// `exchange_mixing`, which handles both cases).
    pub fn exact_exchange_fraction(&self) -> f64 {
        unsafe { xc_hyb_exx_coef(self.ptr) }
    }

    /// This functional's exact-exchange mixing, in whichever shape it
    /// actually needs: a single fraction for a plain functional or global
    /// hybrid, or an (omega, long-range coefficient, short-range
    /// coefficient) triple for a range-separated one -- see
    /// `ExchangeMixing`'s own doc comment for where those two coefficients
    /// come from and how a Fock builder is meant to use them. Errors on a
    /// Yukawa-screened (CAMY) functional, which this codebase has no ERI
    /// support for.
    pub fn exchange_mixing(&self) -> Result<ExchangeMixing, String> {
        let info = unsafe { xc_func_get_info(self.ptr) };
        let flags = unsafe { xc_func_info_get_flags(info) };
        if flags & XC_FLAGS_HYB_CAMY != 0 {
            return Err(
                "Yukawa-screened (CAMY) range-separated functionals aren't supported; only the erf-based (CAM) split has ERI support".to_string(),
            );
        }
        if flags & XC_FLAGS_HYB_CAM == 0 {
            return Ok(ExchangeMixing::Global(self.exact_exchange_fraction()));
        }
        let (mut omega, mut alpha, mut beta) = (0.0, 0.0, 0.0);
        unsafe { xc_hyb_cam_coef(self.ptr, &mut omega, &mut alpha, &mut beta) };
        if omega == 0.0 {
            // A handful of libxc's global hybrids carry the CAM machinery
            // with omega pinned at 0 (degenerating to a fixed exact-
            // exchange fraction, no actual range separation) rather than
            // going through xc_hyb_exx_coef -- alpha alone is that
            // fraction in this case (cam_beta plays no role once erf(0)
            // makes the range-dependent term vanish everywhere).
            return Ok(ExchangeMixing::Global(alpha));
        }
        // libxc's convention (see cam_alpha/cam_beta's doc comment in
        // xc.h): the short-range (r -> 0) exact-exchange fraction is
        // alpha+beta, the long-range (r -> infinity) fraction is alpha.
        Ok(ExchangeMixing::RangeSeparated { omega, coeff_long: alpha, coeff_short: alpha + beta })
    }

    /// `np` grid points. `rho`/`vrho` are `np` long unpolarized, `2*np`
    /// polarized (rho_alpha, rho_beta interleaved per point -- libxc's own
    /// convention, not documented in xc.h itself). `zk` is always `np`
    /// long: libxc's convention is energy *per particle*, so the XC energy
    /// density at a point is `zk[g] * (total rho at g)`, not `zk[g]` alone.
    pub fn eval_lda(&self, rho: &[f64], zk: &mut [f64], vrho: &mut [f64]) {
        let np = zk.len();
        debug_assert_eq!(rho.len(), np * self.nspin_factor());
        debug_assert_eq!(vrho.len(), np * self.nspin_factor());
        unsafe { xc_lda_exc_vxc(self.ptr, np, rho.as_ptr(), zk.as_mut_ptr(), vrho.as_mut_ptr()) };
    }

    /// Same convention as eval_lda for rho/vrho/zk. `sigma`/`vsigma` are
    /// `np` long unpolarized (|grad rho|^2), `3*np` polarized (sigma_aa,
    /// sigma_ab, sigma_bb interleaved per point).
    pub fn eval_gga(&self, rho: &[f64], sigma: &[f64], zk: &mut [f64], vrho: &mut [f64], vsigma: &mut [f64]) {
        let np = zk.len();
        debug_assert_eq!(rho.len(), np * self.nspin_factor());
        debug_assert_eq!(sigma.len(), np * self.nsigma_factor());
        debug_assert_eq!(vrho.len(), rho.len());
        debug_assert_eq!(vsigma.len(), sigma.len());
        unsafe {
            xc_gga_exc_vxc(
                self.ptr, np,
                rho.as_ptr(), sigma.as_ptr(),
                zk.as_mut_ptr(), vrho.as_mut_ptr(), vsigma.as_mut_ptr(),
            )
        };
    }

    /// Same conventions as eval_gga for rho/sigma; `lapl`/`tau`/`vlapl`/
    /// `vtau` follow rho's layout (np unpolarized, 2*np polarized). `lapl`
    /// can be all zeros for Laplacian-free functionals (most modern ones,
    /// e.g. TPSS) -- libxc still expects the array, it just won't read a
    /// meaningful value out of it.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_mgga(
        &self,
        rho: &[f64], sigma: &[f64], lapl: &[f64], tau: &[f64],
        zk: &mut [f64], vrho: &mut [f64], vsigma: &mut [f64], vlapl: &mut [f64], vtau: &mut [f64],
    ) {
        let np = zk.len();
        debug_assert_eq!(rho.len(), np * self.nspin_factor());
        debug_assert_eq!(sigma.len(), np * self.nsigma_factor());
        debug_assert_eq!(lapl.len(), rho.len());
        debug_assert_eq!(tau.len(), rho.len());
        unsafe {
            xc_mgga_exc_vxc(
                self.ptr, np,
                rho.as_ptr(), sigma.as_ptr(), lapl.as_ptr(), tau.as_ptr(),
                zk.as_mut_ptr(), vrho.as_mut_ptr(), vsigma.as_mut_ptr(), vlapl.as_mut_ptr(), vtau.as_mut_ptr(),
            )
        };
    }

    /// The second derivative `v2rho2` at `np` points (`rho`'s layout as `eval_lda`'s; polarized, three per point:
    /// alpha-alpha, alpha-beta, beta-beta).
    pub fn eval_lda_second(&self, rho: &[f64], v2rho2: &mut [f64]) {
        let np = rho.len() / self.nspin_factor();
        debug_assert_eq!(v2rho2.len(), np * self.npair_factor(2));
        unsafe { xc_lda_fxc(self.ptr, np, rho.as_ptr(), v2rho2.as_mut_ptr()) };
    }

    /// The second derivatives of a GGA at `np` points, `rho` and `sigma` as `eval_gga`'s. Polarized, per point:
    /// `v2rho2` 3 (aa, ab, bb), `v2rhosigma` 6 (each rho's three sigmas, rho outer), `v2sigma2` 6 (the upper triangle
    /// of the 3 x 3 over aa, ab, bb, row by row); one each unpolarized.
    pub fn eval_gga_second(&self, rho: &[f64], sigma: &[f64], v2rho2: &mut [f64], v2rhosigma: &mut [f64], v2sigma2: &mut [f64]) {
        let np = rho.len() / self.nspin_factor();
        debug_assert_eq!(sigma.len(), np * self.nsigma_factor());
        debug_assert_eq!(v2rho2.len(), np * self.npair_factor(2));
        debug_assert_eq!(v2rhosigma.len(), np * self.nspin_factor() * self.nsigma_factor());
        debug_assert_eq!(v2sigma2.len(), np * self.npair_factor(3));
        unsafe { xc_gga_fxc(self.ptr, np, rho.as_ptr(), sigma.as_ptr(), v2rho2.as_mut_ptr(), v2rhosigma.as_mut_ptr(), v2sigma2.as_mut_ptr()) };
    }

    /// The second derivatives of a meta-GGA at `np` points without the Laplacian's (`lapl` all zeros, as
    /// `eval_mgga`; the functionals that read it are refused), `rho`, `sigma`, `tau` as `eval_mgga`'s. Beyond
    /// `eval_gga_second`'s, polarized per point: `v2rhotau` 4 (rho outer), `v2sigmatau` 6 (sigma outer), `v2tau2` 3.
    /// `lapl_scratch` holds the Laplacian terms libxc writes and is not read: at least `17 np` values polarized, `4 np`
    /// unpolarized.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_mgga_second(
        &self,
        rho: &[f64], sigma: &[f64], lapl: &[f64], tau: &[f64],
        v2rho2: &mut [f64], v2rhosigma: &mut [f64], v2rhotau: &mut [f64],
        v2sigma2: &mut [f64], v2sigmatau: &mut [f64], v2tau2: &mut [f64], lapl_scratch: &mut [f64],
    ) {
        let np = rho.len() / self.nspin_factor();
        let (n_rho, n_sigma) = (self.nspin_factor(), self.nsigma_factor());
        debug_assert_eq!(lapl.len(), rho.len());
        debug_assert_eq!(tau.len(), rho.len());
        debug_assert_eq!(v2rhotau.len(), np * n_rho * n_rho);
        debug_assert_eq!(v2sigmatau.len(), np * n_sigma * n_rho);
        debug_assert_eq!(v2tau2.len(), np * self.npair_factor(2));
        // The Laplacian terms, written and dropped: rho-lapl (n_rho^2), sigma-lapl (n_sigma n_rho), lapl^2 and
        // lapl-tau (n_rho (n_rho + 1)/2 and n_rho^2).
        let (rl, rest) = lapl_scratch.split_at_mut(np * n_rho * n_rho);
        let (sl, rest) = rest.split_at_mut(np * n_sigma * n_rho);
        let (ll, rest) = rest.split_at_mut(np * self.npair_factor(2));
        let lt = &mut rest[..np * n_rho * n_rho];
        unsafe {
            xc_mgga_fxc(
                self.ptr, np,
                rho.as_ptr(), sigma.as_ptr(), lapl.as_ptr(), tau.as_ptr(),
                v2rho2.as_mut_ptr(), v2rhosigma.as_mut_ptr(), rl.as_mut_ptr(), v2rhotau.as_mut_ptr(),
                v2sigma2.as_mut_ptr(), sl.as_mut_ptr(), v2sigmatau.as_mut_ptr(), ll.as_mut_ptr(),
                lt.as_mut_ptr(), v2tau2.as_mut_ptr(),
            )
        };
    }

    /// Per point, the symmetric pairs of `k` spin components when polarized (`k (k + 1)/2`), one unpolarized.
    fn npair_factor(&self, k: usize) -> usize {
        if self.polarized { k * (k + 1) / 2 } else { 1 }
    }

    fn nspin_factor(&self) -> usize {
        if self.polarized { 2 } else { 1 }
    }

    fn nsigma_factor(&self) -> usize {
        if self.polarized { 3 } else { 1 }
    }
}

impl Drop for XcFunctional {
    fn drop(&mut self) {
        unsafe {
            xc_func_end(self.ptr);
            xc_func_free(self.ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Sanity check that linking/FFI itself is sound, independent of any of
    // xc/restricted.rs/xc/unrestricted.rs's grid/density machinery: Slater exchange has a
    // closed-form energy per particle, eps_x(rho) = -(3/4)*(3/pi)^(1/3) *
    // rho^(1/3), so eps_x(1.0) is a known constant libxc should reproduce
    // exactly (to floating-point precision).
    #[test]
    fn references_come_with_their_doi() {
        let pbe = XcFunctional::new(functional_ids::GGA_X_PBE, false, &[]).unwrap();
        let references = pbe.references();
        assert!(references.iter().any(|r| r.ends_with("doi:10.1103/PhysRevLett.77.3865")), "{references:?}");
        let libxc = libxc_reference().expect("libxc's own reference");
        assert!(libxc.contains("doi:10.1016/j.softx.2017.11.002"), "{libxc}");
    }

    #[test]
    fn lda_x_matches_known_closed_form() {
        let func = XcFunctional::new(functional_ids::LDA_X, false, &[]).expect("LDA_X should be a known functional id");
        let rho = [1.0];
        let mut zk = [0.0];
        let mut vrho = [0.0];
        func.eval_lda(&rho, &mut zk, &mut vrho);

        let expected = -0.75 * (3.0 / std::f64::consts::PI).powf(1.0 / 3.0);
        assert!(
            (zk[0] - expected).abs() < 1e-12,
            "LDA_X eps_x(1.0): got {}, expected {}",
            zk[0], expected
        );
    }

    #[test]
    fn family_of_matches_expected_families() {
        assert_eq!(family_of(functional_ids::LDA_X).unwrap(), family::LDA);
        assert_eq!(family_of(functional_ids::LDA_C_PW).unwrap(), family::LDA);
        assert_eq!(family_of(functional_ids::GGA_X_PBE).unwrap(), family::GGA);
        assert_eq!(family_of(functional_ids::GGA_C_PBE).unwrap(), family::GGA);
        assert_eq!(family_of(functional_ids::MGGA_X_TPSS).unwrap(), family::MGGA);
        assert_eq!(family_of(functional_ids::MGGA_C_TPSS).unwrap(), family::MGGA);
    }

    // Cross-checked against PySCF 2.11.0's libxc binding
    // (pyscf.dft.libxc.eval_xc("LDA,PW", rho)) at the same five points, to
    // catch a marshaling bug (wrong stride/length) that a single-point
    // closed-form check like lda_x_matches_known_closed_form wouldn't
    // exercise.
    #[test]
    fn lda_pw_matches_pyscf_multi_point() {
        let x = XcFunctional::new(functional_ids::LDA_X, false, &[]).unwrap();
        let c = XcFunctional::new(functional_ids::LDA_C_PW, false, &[]).unwrap();
        let rho = [0.001, 0.01, 0.1, 1.0, 5.0];
        let expected_exc = [-0.09879198, -0.19681537, -0.39605966, -0.80975908, -1.34786198];
        let expected_vrho = [-0.1282879, -0.25603295, -0.51763229, -1.06420224, -1.77763911];

        let mut zk_x = [0.0; 5];
        let mut vrho_x = [0.0; 5];
        let mut zk_c = [0.0; 5];
        let mut vrho_c = [0.0; 5];
        x.eval_lda(&rho, &mut zk_x, &mut vrho_x);
        c.eval_lda(&rho, &mut zk_c, &mut vrho_c);

        for i in 0..5 {
            let exc = zk_x[i] + zk_c[i];
            let vrho = vrho_x[i] + vrho_c[i];
            assert!((exc - expected_exc[i]).abs() < 1e-7, "rho={}: exc {} vs pyscf {}", rho[i], exc, expected_exc[i]);
            assert!((vrho - expected_vrho[i]).abs() < 1e-7, "rho={}: vrho {} vs pyscf {}", rho[i], vrho, expected_vrho[i]);
        }
    }

    #[test]
    fn exact_exchange_fraction_and_laplacian_flag() {
        let pure = XcFunctional::new(functional_ids::LDA_X, false, &[]).unwrap();
        assert_eq!(pure.exact_exchange_fraction(), 0.0);
        assert!(!pure.needs_laplacian());

        let b3lyp = XcFunctional::new(functional_ids::HYB_GGA_XC_B3LYP, false, &[]).unwrap();
        assert!((b3lyp.exact_exchange_fraction() - 0.20).abs() < 1e-12);
        assert!(!b3lyp.needs_laplacian());

        let pbe0 = XcFunctional::new(functional_ids::HYB_GGA_XC_PBEH, false, &[]).unwrap();
        assert!((pbe0.exact_exchange_fraction() - 0.25).abs() < 1e-12);

        let tpss = XcFunctional::new(functional_ids::MGGA_X_TPSS, false, &[]).unwrap();
        assert!(!tpss.needs_laplacian());

        // A real positive case, not just negatives: id 208 is
        // mgga_x_tb09 (Tran-Blaha 09), a known Laplacian-dependent
        // meta-GGA exchange functional.
        let tb09 = XcFunctional::new(208, false, &[]).unwrap();
        assert!(tb09.needs_laplacian());
    }

    // Cross-checked against PySCF 2.11.0's libxc.rsh_coeff("CAM_B3LYP"),
    // which independently returns (omega, alpha, beta) = (0.33, 0.65,
    // -0.46) -- i.e. long-range coefficient alpha=0.65, short-range
    // alpha+beta=0.19, matching CAM-B3LYP's well-known literature
    // parameters (19% exact exchange at short range, 65% at long range).
    #[test]
    fn exchange_mixing_matches_pyscf_for_cam_b3lyp() {
        let cam_b3lyp = XcFunctional::new(433, false, &[]).unwrap();
        match cam_b3lyp.exchange_mixing().unwrap() {
            ExchangeMixing::RangeSeparated { omega, coeff_long, coeff_short } => {
                assert!((omega - 0.33).abs() < 1e-6, "omega: got {omega}");
                assert!((coeff_long - 0.65).abs() < 1e-6, "coeff_long: got {coeff_long}");
                assert!((coeff_short - 0.19).abs() < 1e-6, "coeff_short: got {coeff_short}");
            }
            other => panic!("expected RangeSeparated, got {other:?}"),
        }
    }

    #[test]
    fn exchange_mixing_matches_global_fraction_for_plain_hybrid() {
        let b3lyp = XcFunctional::new(functional_ids::HYB_GGA_XC_B3LYP, false, &[]).unwrap();
        assert_eq!(b3lyp.exchange_mixing().unwrap(), ExchangeMixing::Global(0.20));

        let pure = XcFunctional::new(functional_ids::LDA_X, false, &[]).unwrap();
        assert_eq!(pure.exchange_mixing().unwrap(), ExchangeMixing::Global(0.0));
    }

    // HYB_GGA_XC_CAMY_B3LYP (470): Yukawa-screened, not erf-based -- this
    // codebase's ERI machinery only computes the erf(omega r)/r split, so
    // this must be refused rather than silently treated as CAM.
    #[test]
    fn exchange_mixing_rejects_camy_functional() {
        let camy = XcFunctional::new(470, false, &[]).unwrap();
        assert!(camy.exchange_mixing().is_err());
    }

    // Tuning omega (e.g. for IP/optical-gap tuning) is the main motivating
    // use case for overrides -- this checks the override actually reaches
    // libxc's own parameter, not just that the call doesn't error.
    #[test]
    fn ext_param_override_changes_omega() {
        let tuned = XcFunctional::new(433, false, &[("_omega".to_string(), 0.4)]).unwrap();
        match tuned.exchange_mixing().unwrap() {
            ExchangeMixing::RangeSeparated { omega, .. } => {
                assert!((omega - 0.4).abs() < 1e-12, "omega: got {omega}");
            }
            other => panic!("expected RangeSeparated, got {other:?}"),
        }
    }

    #[test]
    fn ext_param_override_rejects_unknown_name() {
        let err = match XcFunctional::new(433, false, &[("_not_a_real_param".to_string(), 1.0)]) {
            Err(e) => e,
            Ok(_) => panic!("expected an error"),
        };
        assert!(err.contains("_not_a_real_param"), "error should name the bad parameter: {err}");
    }

    // LDA_X has no external parameters at all -- any override should be
    // refused, not silently accepted.
    #[test]
    fn ext_param_override_rejects_on_functional_with_no_params() {
        let err = match XcFunctional::new(functional_ids::LDA_X, false, &[("_omega".to_string(), 0.4)]) {
            Err(e) => e,
            Ok(_) => panic!("expected an error"),
        };
        assert!(err.contains("_omega"), "error should name the bad parameter: {err}");
    }

    #[test]
    fn functional_id_from_name_matches_known_ids() {
        assert_eq!(functional_id_from_name("gga_x_pbe"), Some(functional_ids::GGA_X_PBE));
        assert_eq!(functional_id_from_name("GGA_C_PBE"), Some(functional_ids::GGA_C_PBE));
        assert_eq!(functional_id_from_name("hyb_gga_xc_b3lyp"), Some(functional_ids::HYB_GGA_XC_B3LYP));
        assert_eq!(functional_id_from_name("not_a_real_functional"), None);
    }
}
