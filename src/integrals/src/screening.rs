// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! The screening thresholds of a run, resolved from the command line (see system.rs's `resolve_screening`) into the
//! form the integral code takes: `None` = that screening is off, so the check is not run at all, rather than run with a
//! threshold of 0.

/// The screening thresholds of a run, `None` where a screening is off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Screening {
    /// The Schwarz threshold the direct walks of an iterative stage (SCF, CASSCF) start at, stepping down by factors of
    /// 10 to `schwarz`; equal to `schwarz` for a run without steps.
    pub schwarz_start: Option<f64>,
    /// The final Schwarz threshold. `set_eri_data` drops shell pairs whose bound is below it, an iterative stage
    /// converges with its walks at it, and the stages after the SCF (MP2, CASPT2/NEVPT2, a state interaction) screen
    /// with it: a quartet is skipped when its bound times the density elements it touches is below it.
    pub schwarz: Option<f64>,
    /// Overlap threshold: primitive pairs whose overlap is below it are dropped when shell pairs
    /// are formed -- the contracted ones and, for X2C, the decontracted (primitive) ones.
    pub overlap: Option<f64>,
}

impl Screening {
    /// One Schwarz threshold throughout, and the overlap threshold; 0 means off.
    pub fn from_thresholds(schwarz: f64, overlap: f64) -> Self {
        Screening::from_levels(SchwarzLevels { start: schwarz, last: schwarz }, overlap)
    }

    /// The Schwarz levels and the overlap threshold; 0 means off.
    pub fn from_levels(levels: SchwarzLevels, overlap: f64) -> Self {
        let on = |x: f64| (x > 0.0).then_some(x);
        Screening { schwarz_start: on(levels.start), schwarz: on(levels.last), overlap: on(overlap) }
    }
}

/// The Schwarz thresholds of a run: the walks of an iterative stage start at `start` and step down by factors of 10 to
/// `last`. Both 0 turns Schwarz screening off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchwarzLevels {
    /// The first level of an iterative stage's walks.
    pub start: f64,
    /// The final level.
    pub last: f64,
}

impl SchwarzLevels {
    /// `start` and `last`, refused if `last` is above `start` or one of them alone is 0.
    pub fn new(start: f64, last: f64) -> Result<SchwarzLevels, String> {
        if last > start {
            return Err(format!("the Schwarz thresholds {start:e},{last:e} rise: the second (final) one must not be above the first"));
        }
        if (start == 0.0) != (last == 0.0) {
            return Err(format!("the Schwarz thresholds {start:e},{last:e}: 0 turns Schwarz screening off, so it is both or neither"));
        }
        Ok(SchwarzLevels { start, last })
    }
}

/// The Schwarz level an iterative stage's next walks use, from the `current` one and the convergence `measure` just
/// reached (the SCF's largest error element, the CASSCF's largest gradient element): `current` while the measure is at
/// least `k` times it, else the largest of `current / 10^j` with `k` times it at most the measure, never below `last`;
/// `last` once the measure is below the stage's `convergence` threshold. The screening's error in the measure is about
/// proportional to the level, so `k` times the level is where further iterations at it no longer resolve the measure.
pub fn next_screening_level(current: f64, last: f64, measure: f64, k: f64, convergence: f64) -> f64 {
    // A level within rounding of `last` (decades from `current` are inexact in binary) is `last`.
    let reached = |level: f64| level <= last * (1.0 + 1e-9);
    if reached(current) || measure < convergence {
        return last;
    }
    let mut level = current;
    while !reached(level) && measure < k * level {
        level /= 10.0;
    }
    if reached(level) { last } else { level }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_level_steps_by_tens_to_the_last_and_jumps_there_once_converged() {
        let next = |current, measure| next_screening_level(current, 1e-11, measure, 1e4, 1e-7);
        assert_eq!(next(1e-9, 1e-3), 1e-9, "the measure far above k L: stays");
        assert_eq!(next(1e-9, 1e-5), 1e-9, "exactly k L: stays");
        assert!((next(1e-9, 5e-6) - 1e-10).abs() < 1e-24, "below k L: one decade down");
        assert_eq!(next(1e-9, 2e-7), 1e-11, "two decades down, clamped to the last");
        assert_eq!(next(1e-9, 5e-8), 1e-11, "below the convergence threshold: the last");
        assert_eq!(next(1e-11, 1e-3), 1e-11, "at the last: stays");
        assert!((next_screening_level(3e-9, 1e-11, 5e-6, 1e4, 1e-7) - 3e-10).abs() < 1e-24, "a ratio that is not a power of ten");
        assert_eq!(next_screening_level(3e-9, 1e-11, 5e-8, 1e4, 1e-9), 1e-11, "three decades from 3e-9 overshoot: the last");
        assert_eq!(next(1e-10 * (1.0 + 1e-12), 2e-7), 1e-11, "a level a rounding above a decade");
    }

    #[test]
    fn zero_turns_a_screening_off_and_anything_else_is_kept() {
        assert_eq!(Screening::from_thresholds(0.0, 0.0), Screening { schwarz_start: None, schwarz: None, overlap: None });
        assert_eq!(Screening::from_thresholds(1e-9, 0.0), Screening { schwarz_start: Some(1e-9), schwarz: Some(1e-9), overlap: None });
        assert_eq!(Screening::from_thresholds(0.0, 1e-11), Screening { schwarz_start: None, schwarz: None, overlap: Some(1e-11) });
        let levels = SchwarzLevels::new(1e-9, 1e-11).unwrap();
        assert_eq!(Screening::from_levels(levels, 1e-13), Screening { schwarz_start: Some(1e-9), schwarz: Some(1e-11), overlap: Some(1e-13) });
    }

    #[test]
    fn rising_levels_and_a_lone_zero_are_refused() {
        assert!(SchwarzLevels::new(1e-11, 1e-9).unwrap_err().contains("rise"));
        assert!(SchwarzLevels::new(1e-9, 0.0).unwrap_err().contains("both or neither"));
        assert!(SchwarzLevels::new(0.0, 1e-9).is_err());
        assert_eq!(SchwarzLevels::new(0.0, 0.0), Ok(SchwarzLevels { start: 0.0, last: 0.0 }));
        assert_eq!(SchwarzLevels::new(1e-9, 1e-9), Ok(SchwarzLevels { start: 1e-9, last: 1e-9 }));
    }
}
