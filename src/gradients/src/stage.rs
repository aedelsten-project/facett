// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The parameters every stage that moves atoms shares (`gradient`, `optimize`): which coordinates are frozen, and
// whether a free molecule's rigid motions are projected out; and the `optimize` stage's own.

use mcscf::{Key, KeyKind};

use crate::frozen::{FrozenCoordinates, FrozenSpec};
use crate::optimizer::Convergence;

/// Whether translations and rotations are projected out of the gradient, the steps and the Hessian.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RigidMotions {
    /// Projected exactly when nothing fixes the frame: no environment, nothing frozen, no ghost centres.
    #[default]
    Auto,
    /// Projected; refused when something fixes the frame.
    Project,
    /// Never projected.
    Keep,
}

/// The parameters every stage that moves atoms shares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GradientParameters {
    /// The `frozen` key: which coordinates do not move.
    pub frozen: FrozenSpec,
    /// Whether the rigid motions are projected out.
    pub rigid_motions: RigidMotions,
}

impl GradientParameters {
    /// The keys of these parameters, for the job file and `facett help`.
    pub const KEYS: &'static [Key] = &[
        Key {
            name: "frozen",
            kind: KeyKind::Text,
            default: "none",
            help: "zero-based centres or ranges, each optionally with components: \"2-3, 5z, 7-9xy\"",
        },
        Key {
            name: "rigid-motions",
            kind: KeyKind::Text,
            default: "auto",
            help: "auto, project or keep: translations and rotations projected out (auto: for a free molecule with nothing frozen)",
        },
    ];

    /// Sets one key from its text value. Unknown keys and bad values are errors, never ignored.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "frozen" => self.frozen = FrozenSpec::parse(value)?,
            "rigid-motions" => {
                self.rigid_motions = match value.trim() {
                    "auto" => RigidMotions::Auto,
                    "project" => RigidMotions::Project,
                    "keep" => RigidMotions::Keep,
                    other => return Err(format!("rigid-motions: '{other}' is not auto, project or keep")),
                }
            }
            _ => {
                let known: Vec<&str> = GradientParameters::KEYS.iter().map(|k| k.name).collect();
                return Err(format!("no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }

    /// Whether the rigid motions are projected out, for a system with `environment` (any point charge, multipole,
    /// embedding AIMP or polarizable site) and these frozen coordinates. `project` where something fixes the frame is
    /// an error: there the rigid motions are not zero modes.
    pub fn project_rigid_motions(&self, frozen: &FrozenCoordinates, environment: bool) -> Result<bool, String> {
        let fixed = environment || frozen.fixes_frame();
        match self.rigid_motions {
            RigidMotions::Auto => Ok(!fixed),
            RigidMotions::Keep => Ok(false),
            RigidMotions::Project if fixed => Err(
                "rigid-motions = \"project\": the environment, a frozen coordinate or a ghost centre fixes the frame, so translations and rotations are not zero modes (use auto or keep)"
                    .to_string(),
            ),
            RigidMotions::Project => Ok(true),
        }
    }
}

/// The `optimize` stage's parameters: the coordinates that move (as the gradient's), the steps allowed, the starting
/// trust radius (bohr) and the convergence thresholds.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeParameters {
    /// The coordinates that move.
    pub moving: GradientParameters,
    /// The steps allowed.
    pub max_steps: usize,
    /// The starting trust radius (bohr).
    pub trust_radius: f64,
    /// The convergence thresholds.
    pub convergence: Convergence,
}

impl Default for OptimizeParameters {
    fn default() -> Self {
        OptimizeParameters { moving: GradientParameters::default(), max_steps: 100, trust_radius: 0.3, convergence: Convergence::default() }
    }
}

impl OptimizeParameters {
    /// The keys of the `optimize` stage, for the job file and `facett help`.
    pub const KEYS: &'static [Key] = &[
        GradientParameters::KEYS[0],
        GradientParameters::KEYS[1],
        Key { name: "max-geometries", kind: KeyKind::Integer, default: "100", help: "geometries whose gradient is computed, at most" },
        Key { name: "trust-radius", kind: KeyKind::Number, default: "0.3", help: "the first step's largest length (bohr); then from the ratio of the actual to the predicted energy change" },
        Key { name: "max-gradient", kind: KeyKind::Number, default: "4.5e-4", help: "convergence: the gradient's largest element (Eh/bohr)" },
        Key { name: "rms-gradient", kind: KeyKind::Number, default: "3e-4", help: "convergence: the gradient's RMS element (Eh/bohr)" },
        Key { name: "max-step", kind: KeyKind::Number, default: "1.8e-3", help: "convergence: the next step's largest element (bohr)" },
        Key { name: "rms-step", kind: KeyKind::Number, default: "1.2e-3", help: "convergence: the next step's RMS element (bohr)" },
        Key { name: "energy-change", kind: KeyKind::Number, default: "1e-6", help: "convergence: the last step's energy change (Eh)" },
    ];

    /// Sets one key from its text value. Unknown keys and bad values are errors, never ignored.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let positive = |what: &str| -> Result<f64, String> {
            match value.trim().parse::<f64>() {
                Ok(x) if x > 0.0 && x.is_finite() => Ok(x),
                _ => Err(format!("{what}: '{}' is not a positive number", value.trim())),
            }
        };
        match key {
            "frozen" | "rigid-motions" => return self.moving.set(key, value),
            "max-geometries" => {
                self.max_steps = match value.trim().parse::<usize>() {
                    Ok(k) if k > 0 => k,
                    _ => return Err(format!("max-geometries: '{}' is not a positive whole number", value.trim())),
                }
            }
            "trust-radius" => {
                let radius = positive(key)?;
                if !(crate::optimizer::MIN_TRUST_RADIUS..=crate::optimizer::MAX_TRUST_RADIUS).contains(&radius) {
                    return Err(format!("trust-radius: {radius} is outside {}-{} bohr", crate::optimizer::MIN_TRUST_RADIUS, crate::optimizer::MAX_TRUST_RADIUS));
                }
                self.trust_radius = radius;
            }
            "max-gradient" => self.convergence.max_gradient = positive(key)?,
            "rms-gradient" => self.convergence.rms_gradient = positive(key)?,
            "max-step" => self.convergence.max_step = positive(key)?,
            "rms-step" => self.convergence.rms_step = positive(key)?,
            "energy-change" => self.convergence.energy_change = positive(key)?,
            _ => {
                let known: Vec<&str> = OptimizeParameters::KEYS.iter().map(|k| k.name).collect();
                return Err(format!("no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_set_and_bad_values_are_errors() {
        let mut p = GradientParameters::default();
        p.set("frozen", "0, 2z").unwrap();
        p.set("rigid-motions", "keep").unwrap();
        assert_eq!(p.rigid_motions, RigidMotions::Keep);
        assert!(p.set("rigid-motions", "maybe").is_err());
        assert!(p.set("frozen", "2q").is_err());
        assert!(p.set("unknown", "1").is_err());
    }

    #[test]
    fn rigid_motions_are_projected_only_for_a_free_molecule() {
        let free = FrozenSpec::default().resolve(&[true; 3]).unwrap();
        let pinned = FrozenSpec::parse("1z").unwrap().resolve(&[true; 3]).unwrap();
        let auto = GradientParameters::default();
        assert!(auto.project_rigid_motions(&free, false).unwrap());
        assert!(!auto.project_rigid_motions(&free, true).unwrap());
        assert!(!auto.project_rigid_motions(&pinned, false).unwrap());
        let project = GradientParameters { rigid_motions: RigidMotions::Project, ..Default::default() };
        assert!(project.project_rigid_motions(&free, false).unwrap());
        assert!(project.project_rigid_motions(&free, true).is_err());
        assert!(project.project_rigid_motions(&pinned, false).is_err());
    }

    #[test]
    fn optimize_keys_set_and_bad_values_are_errors() {
        let mut p = OptimizeParameters::default();
        p.set("frozen", "1-2").unwrap();
        p.set("max-geometries", "30").unwrap();
        p.set("trust-radius", "0.1").unwrap();
        p.set("max-gradient", "1e-5").unwrap();
        p.set("energy-change", "1e-8").unwrap();
        assert_eq!((p.max_steps, p.trust_radius, p.convergence.max_gradient, p.convergence.energy_change), (30, 0.1, 1e-5, 1e-8));
        assert_eq!(p.moving.frozen, FrozenSpec::parse("1-2").unwrap());
        assert!(p.set("max-geometries", "0").is_err());
        assert!(p.set("trust-radius", "5").is_err());
        assert!(p.set("rms-step", "-1").is_err());
        assert!(p.set("hessian", "unit").is_err());
    }
}
