// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// DFT functional selection: which libxc functional(s) a run asked for, and
// initializing them into ready-to-evaluate XcComponents. See xc/grid.rs for
// the grid/math machinery those components get evaluated against, and
// xc/restricted.rs/xc/unrestricted.rs for the two Fock-builder consumers.

use crate::ffi::{self, functional_ids, ExchangeMixing, XcFunctional};

/// One functional id plus any external-parameter overrides requested for
/// it (see `XcSelection::parse` for the CLI syntax, and
/// `XcFunctional::new`/`set_ext_param` for how they're applied and
/// validated). Empty for every component except one a caller explicitly
/// asked to override -- e.g. tuning omega on a CAM-style hybrid.
#[derive(Debug, Clone)]
pub(crate) struct ComponentSpec {
    pub(crate) id: i32,
    overrides: Vec<(String, f64)>,
}

/// A DFT exchange-correlation setup: one or more libxc functional
/// components (e.g. exchange + correlation, or a single bundled global
/// hybrid like B3LYP) summed together. Selected either by a built-in
/// convenience name or by an arbitrary comma-separated list of libxc
/// functional ids/names -- see `parse`.
#[derive(Debug, Clone)]
pub struct XcSelection {
    pub(crate) components: Vec<ComponentSpec>,
}

impl XcSelection {
    /// Built-in convenience names for common combinations -- not the only thing `parse` accepts. LDA, PBE, PBEsol,
    /// TPSS and r2SCAN are exchange + correlation pairs, summed by this module; B3LYP, PBE0, HSE06 (short-range
    /// exact exchange only, erf-screened) and r2SCAN0 are libxc's own bundled hybrid ids (exchange, correlation and
    /// exact exchange fixed as one functional definition -- see XcFunctional::exchange_mixing). No override syntax
    /// reaches these -- a caller wanting to override a parameter selects the underlying functional id/name directly
    /// instead (see `parse`).
    fn builtin(name: &str) -> Option<Vec<i32>> {
        use functional_ids::*;
        match name.to_ascii_lowercase().as_str() {
            "lda" => Some(vec![LDA_X, LDA_C_PW]),
            "pbe" => Some(vec![GGA_X_PBE, GGA_C_PBE]),
            "pbesol" => Some(vec![GGA_X_PBE_SOL, GGA_C_PBE_SOL]),
            "tpss" => Some(vec![MGGA_X_TPSS, MGGA_C_TPSS]),
            "r2scan" => Some(vec![MGGA_X_R2SCAN, MGGA_C_R2SCAN]),
            "b3lyp" => Some(vec![HYB_GGA_XC_B3LYP]),
            "pbe0" => Some(vec![HYB_GGA_XC_PBEH]),
            "hse06" => Some(vec![HYB_GGA_XC_HSE06]),
            "r2scan0" => Some(vec![HYB_MGGA_XC_R2SCAN0]),
            _ => None,
        }
    }

    /// Parses a functional spec from the CLI: either a built-in name
    /// above, or a comma-separated list of libxc functional ids or
    /// canonical names (e.g. "gga_x_pbe,gga_c_pbe", or
    /// "hyb_gga_xc_cam_b3lyp" for a range-separated hybrid) -- anything
    /// else libxc knows about is fair game, short of a functional that
    /// needs the Laplacian or is Yukawa-screened (CAMY) rather than
    /// erf-based range separation (both refused at RestrictedXc::new/
    /// UnrestrictedXc::new time, once it's known whether this is the
    /// restricted or unrestricted case).
    ///
    /// Any component can carry external-parameter overrides after a `:`,
    /// semicolon-separated as `name=value` -- e.g.
    /// "hyb_gga_xc_cam_b3lyp:_omega=0.4" tunes just the range-separation
    /// constant, "hyb_gga_xc_cam_b3lyp:_omega=0.4;_alpha=0.7" tunes two.
    /// Parameter names are libxc's own (see XcFunctional::set_ext_param --
    /// unknown ones are refused once the functional is actually
    /// initialised, not here, since validating them needs libxc's per-
    /// functional parameter list).
    pub fn parse(spec: &str) -> Result<Self, String> {
        if let Some(ids) = Self::builtin(spec) {
            return Ok(XcSelection { components: ids.into_iter().map(|id| ComponentSpec { id, overrides: Vec::new() }).collect() });
        }
        let components: Vec<ComponentSpec> = spec
            .split(',')
            .map(Self::parse_component)
            .collect::<Result<Vec<_>, String>>()?;
        if components.is_empty() {
            return Err("empty functional selection".to_string());
        }
        Ok(XcSelection { components })
    }

    fn parse_component(part: &str) -> Result<ComponentSpec, String> {
        let part = part.trim();
        let (id_part, overrides_part) = match part.split_once(':') {
            Some((id_part, rest)) => (id_part, Some(rest)),
            None => (part, None),
        };
        let id_part = id_part.trim();
        let id = id_part
            .parse::<i32>()
            .ok()
            .or_else(|| ffi::functional_id_from_name(id_part))
            .ok_or_else(|| format!("unknown libxc functional '{id_part}'"))?;
        let overrides = match overrides_part {
            None => Vec::new(),
            Some(rest) => rest.split(';').map(Self::parse_override).collect::<Result<Vec<_>, String>>()?,
        };
        Ok(ComponentSpec { id, overrides })
    }

    fn parse_override(part: &str) -> Result<(String, f64), String> {
        let part = part.trim();
        let (name, value) = part.split_once('=').ok_or_else(|| format!("invalid parameter override '{part}' (expected name=value)"))?;
        let value: f64 = value.trim().parse().map_err(|_| format!("invalid parameter value in override '{part}'"))?;
        Ok((name.trim().to_string(), value))
    }

    /// The exact exchange this selection mixes in (`ExchangeMixing`).
    pub fn exchange_mixing(&self) -> Result<ExchangeMixing, String> {
        combined_exchange_mixing(&init_components(self, false)?)
    }

    /// The range-separation constant this selection needs, if any -- `None`
    /// for a plain functional or global hybrid, `Some(omega)` for a
    /// range-separated one (e.g. CAM-B3LYP). Cheap: only allocates the raw
    /// libxc functionals themselves (via `init_components`), not the DFT
    /// grid RestrictedXc::new/UnrestrictedXc::new would also build -- meant
    /// to be called before ERI computation, so the SCF driver knows whether
    /// to ask for long-/short-range ERIs (and at what omega) before it's
    /// otherwise committed to building the DFT grid. `polarized` doesn't
    /// affect any of this (a functional's CAM parameters don't depend on
    /// spin polarization), so `false` is passed unconditionally.
    pub fn range_separation_omega(&self) -> Result<Option<f64>, String> {
        let components = init_components(self, false)?;
        match combined_exchange_mixing(&components)? {
            ExchangeMixing::Global(_) => Ok(None),
            ExchangeMixing::RangeSeparated { omega, .. } => Ok(Some(omega)),
        }
    }
}

/// Whether a functional of `family` needs the density's gradient.
pub fn family_needs_gradient(family: i32) -> bool {
    family == ffi::family::GGA
        || family == ffi::family::HYB_GGA
        || family == ffi::family::MGGA
        || family == ffi::family::HYB_MGGA
}

/// Whether a functional of `family` needs tau.
pub fn family_needs_tau(family: i32) -> bool {
    family == ffi::family::MGGA || family == ffi::family::HYB_MGGA
}

/// One initialised libxc functional plus the family it reported -- tracked
/// per component (not once for the whole selection) so an arbitrary,
/// possibly family-heterogeneous combination evaluates correctly: each
/// component is called through whichever of eval_lda/eval_gga/eval_mgga
/// its own family needs, and contributes only the derivatives it produces
/// (`FunctionalValues` sums them).
pub struct XcComponent {
    /// The initialised functional.
    pub functional: XcFunctional,
    /// The family libxc reported for it.
    pub family: i32,
}

/// Initialises every component of `selection`, checking each id's family
/// via libxc itself (xc_family_from_id, through XcComponent's construction)
/// and refusing any component that needs the Laplacian -- this binding
/// never computes one (see XcFunctional::needs_laplacian), so evaluating
/// such a functional would silently produce a wrong answer rather than
/// erroring.
pub fn init_components(selection: &XcSelection, polarized: bool) -> Result<Vec<XcComponent>, String> {
    selection
        .components
        .iter()
        .map(|component| {
            let id = component.id;
            let family = ffi::family_of(id).map_err(|e| e.to_string())?;
            let functional = XcFunctional::new(id, polarized, &component.overrides)?;
            if functional.needs_laplacian() {
                return Err(format!(
                    "functional id {id} needs the Laplacian of the density, which isn't supported"
                ));
            }
            Ok(XcComponent { functional, family })
        })
        .collect()
}

/// The citation topic of libxc and the functionals' own references.
const FUNCTIONALS_TOPIC: &str = "Exchange-correlation functionals";

/// Cites libxc and each component's references, as libxc gives them.
pub fn cite(components: &[XcComponent]) {
    for line in ffi::libxc_reference().into_iter().chain(components.iter().flat_map(|c| c.functional.references())) {
        instrumentation::cite_data(FUNCTIONALS_TOPIC, &line);
    }
}

/// Sums every component's exact-exchange mixing into one `ExchangeMixing`
/// for the whole selection -- e.g. a plain two-component selection like
/// "lda" (exchange + correlation, neither hybrid) sums to `Global(0.0)`;
/// "b3lyp" (one bundled hybrid component) sums to its `Global(0.20)`
/// unchanged; a range-separated selection sums to one `RangeSeparated` with
/// the long-/short-range coefficients added across components (`Global(f)`
/// contributes `f` to both, since a plain hybrid's exchange fraction
/// doesn't vary with range). Errors if two components disagree on omega --
/// only one range-separation constant can be used for the whole SCF run
/// (it's baked into which long-/short-range ERI tensors get computed), and
/// a selection mixing two different nonzero omegas has no single consistent
/// answer.
pub fn combined_exchange_mixing(components: &[XcComponent]) -> Result<ExchangeMixing, String> {
    let mut omega: Option<f64> = None;
    let mut coeff_long = 0.0;
    let mut coeff_short = 0.0;
    for component in components {
        match component.functional.exchange_mixing()? {
            ExchangeMixing::Global(f) => {
                coeff_long += f;
                coeff_short += f;
            }
            ExchangeMixing::RangeSeparated { omega: w, coeff_long: l, coeff_short: s } => {
                match omega {
                    None => omega = Some(w),
                    Some(existing) if (existing - w).abs() > 1e-12 => {
                        return Err(format!(
                            "functional selection mixes two different range-separation constants ({existing} and {w}), which isn't supported"
                        ));
                    }
                    Some(_) => {}
                }
                coeff_long += l;
                coeff_short += s;
            }
        }
    }
    Ok(match omega {
        None => ExchangeMixing::Global(coeff_long),
        Some(omega) => ExchangeMixing::RangeSeparated { omega, coeff_long, coeff_short },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every built-in name is the libxc functionals it claims (by libxc's own names), with the exact exchange they
    /// carry: none for the pure ones, 25% for PBE0 and r2SCAN0, 20% for B3LYP, short-range 25% at omega = 0.11 for
    /// HSE06.
    #[test]
    fn the_built_in_names_are_the_libxc_functionals_they_claim() {
        assert!(XcSelection::builtin("scan").is_none());
        let cases: [(&str, &[&str], ExchangeMixing); 9] = [
            ("lda", &["lda_x", "lda_c_pw"], ExchangeMixing::Global(0.0)),
            ("pbe", &["gga_x_pbe", "gga_c_pbe"], ExchangeMixing::Global(0.0)),
            ("pbesol", &["gga_x_pbe_sol", "gga_c_pbe_sol"], ExchangeMixing::Global(0.0)),
            ("tpss", &["mgga_x_tpss", "mgga_c_tpss"], ExchangeMixing::Global(0.0)),
            ("r2scan", &["mgga_x_r2scan", "mgga_c_r2scan"], ExchangeMixing::Global(0.0)),
            ("b3lyp", &["hyb_gga_xc_b3lyp"], ExchangeMixing::Global(0.2)),
            ("pbe0", &["hyb_gga_xc_pbeh"], ExchangeMixing::Global(0.25)),
            ("hse06", &["hyb_gga_xc_hse06"], ExchangeMixing::RangeSeparated { omega: 0.11, coeff_long: 0.0, coeff_short: 0.25 }),
            ("R2SCAN0", &["hyb_mgga_xc_r2scan0"], ExchangeMixing::Global(0.25)),
        ];
        for (name, libxc, mixing) in cases {
            let ids: Vec<i32> = XcSelection::builtin(name).unwrap();
            let named: Vec<i32> = libxc.iter().map(|n| ffi::functional_id_from_name(n).unwrap()).collect();
            assert_eq!(ids, named, "{name}");
            assert_eq!(XcSelection::parse(name).unwrap().exchange_mixing().unwrap(), mixing, "{name}");
        }
    }

    #[test]
    fn parse_accepts_a_single_override() {
        let selection = XcSelection::parse("hyb_gga_xc_cam_b3lyp:_omega=0.4").unwrap();
        assert_eq!(selection.range_separation_omega().unwrap(), Some(0.4));
    }

    #[test]
    fn parse_accepts_multiple_overrides_on_one_component() {
        let selection = XcSelection::parse("433:_omega=0.4;_alpha=0.7").unwrap();
        let components = init_components(&selection, false).unwrap();
        match components[0].functional.exchange_mixing().unwrap() {
            ExchangeMixing::RangeSeparated { omega, coeff_long, .. } => {
                assert!((omega - 0.4).abs() < 1e-12, "omega: got {omega}");
                assert!((coeff_long - 0.7).abs() < 1e-12, "coeff_long: got {coeff_long}");
            }
            other => panic!("expected RangeSeparated, got {other:?}"),
        }
    }

    // Without an override, an unadorned component still parses -- the ':'
    // syntax is purely additive.
    #[test]
    fn parse_still_accepts_plain_components_without_overrides() {
        let selection = XcSelection::parse("lda_x,lda_c_pw").unwrap();
        assert_eq!(selection.range_separation_omega().unwrap(), None);
    }

    #[test]
    fn parse_rejects_malformed_override() {
        assert!(XcSelection::parse("hyb_gga_xc_cam_b3lyp:_omega").is_err());
        assert!(XcSelection::parse("hyb_gga_xc_cam_b3lyp:_omega=not_a_number").is_err());
    }

    #[test]
    fn range_separation_omega_rejects_unknown_override_name() {
        let selection = XcSelection::parse("hyb_gga_xc_cam_b3lyp:_not_a_real_param=1.0").unwrap();
        assert!(selection.range_separation_omega().is_err());
    }
}
