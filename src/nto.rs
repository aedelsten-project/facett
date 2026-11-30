// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The `nto` stage: natural transition orbitals (`properties::nto`) from a states file (a state interaction's or a
// response's `.states.h5`), from one initial state to the states chosen, by degenerate level; and the starting orbitals
// for a CASSCF of those states, written as an orbital file with type indices.

use std::path::Path;

use aedelsten::arrays::matrix::{Matrix, MatrixTrait};
use mcscf::{Key, KeyKind};
use orbitals::SpinOrbitals;
use properties::levels::{group_levels, HARTREE_IN_EV};
use properties::nto::{averaged_densities, natural_transition_orbitals, shares, starting_orbitals, Lowdin};

use crate::system::System;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NtoParameters {
    /// The states file; `None`: the last one the job wrote.
    pub(crate) from: Option<String>,
    /// The initial state, from 1 (a response's file: its reference, 1, only).
    pub(crate) initial: usize,
    /// The final states, from 1; `None`: every state but the initial one.
    pub(crate) states: Option<Vec<usize>>,
    /// Eh: final states within this of a level's lowest are one level.
    pub(crate) degeneracy: f64,
    /// Sets of hole and of particle orbitals (a degenerate set counts once) printed per level at most, those of
    /// weight 0.01 and up.
    pub(crate) pairs: usize,
    /// The cumulative weight of hole and of particle orbitals the starting orbitals' active space takes.
    pub(crate) active_weight: f64,
    /// Natural occupations of the initial state within this of 0 and 2 are not fractional.
    pub(crate) occupation_window: f64,
    /// Whether the starting orbitals are written.
    pub(crate) orbitals: bool,
}

impl Default for NtoParameters {
    fn default() -> Self {
        NtoParameters { from: None, initial: 1, states: None, degeneracy: 1e-5, pairs: 3, active_weight: 0.95, occupation_window: 0.02, orbitals: true }
    }
}

/// The orbitals made per side, this many times the sets printed, so that a set at the end is whole.
const SETS_ROOM: usize = 5;

/// NTO weights below this are not printed.
const SHOWN_WEIGHT: f64 = 0.01;

/// NTO weights within this fraction of each other are one degenerate set, printed once (the components of a level
/// differ by about the solver's convergence).
const EQUAL_WEIGHT: f64 = 1e-3;

impl NtoParameters {
    pub(crate) const KEYS: &'static [Key] = &[
        Key { name: "from", kind: KeyKind::Text, default: "the job's last states file", help: "a states file (.states.h5) of a state interaction or a response" },
        Key { name: "initial", kind: KeyKind::Integer, default: "1", help: "the initial state, from 1 (a response's file: 1, its reference)" },
        Key { name: "states", kind: KeyKind::Text, default: "every other state", help: "the final states, from 1, comma-separated (ranges as 2-5)" },
        Key { name: "degeneracy", kind: KeyKind::Number, default: "1e-5", help: "final states within this energy (Eh) of a level's lowest are one level" },
        Key { name: "pairs", kind: KeyKind::Integer, default: "3", help: "hole and particle orbitals printed per level at most (a degenerate set counts once)" },
        Key { name: "active-weight", kind: KeyKind::Number, default: "0.95", help: "the cumulative weight of hole and of particle orbitals in the starting orbitals' active space" },
        Key { name: "occupation-window", kind: KeyKind::Number, default: "0.02", help: "initial-state natural occupations within this of 0 and 2 are not fractional (not active)" },
        Key { name: "no-orbitals", kind: KeyKind::Switch, default: "off", help: "write no file of starting orbitals (the NTOs as a CASSCF's start)" },
    ];

    /// Sets one key from its text value. Unknown keys and bad values are errors, never ignored.
    pub(crate) fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let number = |what: &str, low: f64, high: f64| -> Result<f64, String> {
            match value.trim().parse::<f64>() {
                Ok(x) if x.is_finite() && x >= low && x <= high => Ok(x),
                _ => Err(format!("{what}: '{value}' is not a number from {low} to {high}")),
            }
        };
        let count = |what: &str| -> Result<usize, String> {
            match value.trim().parse::<usize>() {
                Ok(k) if k >= 1 => Ok(k),
                _ => Err(format!("{what}: '{value}' is not a number from 1")),
            }
        };
        match key {
            "from" => self.from = Some(value.trim().to_string()),
            "initial" => self.initial = count("initial")?,
            "states" => {
                let mut states = Vec::new();
                for part in value.split(',') {
                    let part = part.trim();
                    let bad = || format!("states: '{part}' is not a state from 1 or a range like 2-5");
                    match part.split_once('-') {
                        Some((a, b)) => {
                            let (a, b) = (a.trim().parse::<usize>().map_err(|_| bad())?, b.trim().parse::<usize>().map_err(|_| bad())?);
                            if a == 0 || b < a {
                                return Err(bad());
                            }
                            states.extend(a..=b);
                        }
                        None => states.push(part.parse::<usize>().ok().filter(|&k| k >= 1).ok_or_else(bad)?),
                    }
                }
                self.states = Some(states);
            }
            "degeneracy" => self.degeneracy = number("degeneracy", 0.0, 1.0)?,
            "pairs" => self.pairs = count("pairs")?,
            "active-weight" => self.active_weight = number("active-weight", 0.0, 1.0)?,
            "occupation-window" => self.occupation_window = number("occupation-window", 0.0, 1.0)?,
            "no-orbitals" => self.orbitals = !runtime::keys::switch(key, value)?,
            _ => {
                let known: Vec<&str> = NtoParameters::KEYS.iter().map(|k| k.name).collect();
                return Err(format!("no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

/// The stage: the NTOs of the transitions from `params.initial` to the chosen states of the states file `file`, by
/// level, and with `orbital_file` the starting orbitals written there. Every rank computes; the root prints and writes.
pub(crate) fn run(system: &System, params: &NtoParameters, file: &Path, orbital_file: Option<&Path>) -> Result<(), String> {
    report::section("Natural transition orbitals");
    let states = hdf5::StatesOnFile::open(file, &system.ctx).map_err(|e| format!("nto: {}: {e}", file.display()))?;
    let n_states = states.n_states();
    report::kv("States file", format!("{} ({}, {n_states} states)", file.display(), states.source));
    let response = states.source.starts_with("response");
    if params.initial > n_states {
        return Err(format!("nto: initial = {}, the file holds {n_states} states", params.initial));
    }
    if response && params.initial != 1 {
        return Err(format!("nto: initial = {}: a response's file holds transitions from its reference (state 1) only", params.initial));
    }
    let initial = params.initial - 1;
    let mut finals: Vec<usize> = match &params.states {
        Some(list) => {
            if let Some(&bad) = list.iter().find(|&&k| k > n_states || k == params.initial) {
                return Err(format!("nto: state {bad} is the initial state or not in the file ({n_states} states)"));
            }
            list.iter().map(|k| k - 1).collect()
        }
        None => (0..n_states).filter(|&k| k != initial).collect(),
    };
    // Spin-free transition densities vanish between spins: those states are left out.
    let other_spin: Vec<usize> = finals.iter().copied().filter(|&k| states.multiplicities[k] != states.multiplicities[initial]).collect();
    if !other_spin.is_empty() {
        report::warn(format!("nto: states {} have another spin than state {}: no spin-free transition, left out", other_spin.iter().map(|k| (k + 1).to_string()).collect::<Vec<_>>().join(", "), params.initial));
        finals.retain(|k| !other_spin.contains(k));
    }
    if finals.is_empty() {
        return Err("nto: no final state".to_string());
    }
    finals.sort_by(|&a, &b| states.energies[a].total_cmp(&states.energies[b]).then(a.cmp(&b)));
    finals.dedup();
    let initial_irrep = states.state_irreps.as_ref().and_then(|irreps| irreps.get(initial)).map_or(String::new(), |name| format!(" ({name})"));
    report::kv("Transitions", format!("from state {}{initial_irrep} to {}", params.initial, finals.iter().map(|k| (k + 1).to_string()).collect::<Vec<_>>().join(", ")));
    report::kv("Levels", format!("final states within {} Eh of a level's lowest; a level's NTOs from its summed hole and particle densities", report::short_e(params.degeneracy)));

    // `<f|E|i>` for every final state: the stored [min, max] pair is `<max|E|min>`.
    let mut densities = Vec::with_capacity(finals.len());
    for &f in &finals {
        let d = if initial < f { states.density(&system.ctx, initial, f)? } else { states.density(&system.ctx, f, initial)?.transpose() };
        densities.push(d);
    }
    let lowdin = Lowdin::of(&system.integrals.overlap);
    let overlap = &system.integrals.overlap;
    let energies: Vec<f64> = finals.iter().map(|&f| states.energies[f]).collect();
    let levels = group_levels(&energies, params.degeneracy);
    for (k, level) in levels.iter().enumerate() {
        let members: Vec<&Matrix<f64>> = densities[level.states.clone()].iter().collect();
        // Room for whole degenerate sets beyond the sets printed.
        let ntos = natural_transition_orbitals(&members, &lowdin, SETS_ROOM * params.pairs);
        let names: Vec<String> = finals[level.states.clone()].iter().map(|f| (f + 1).to_string()).collect();
        // A response's transition irrep; a state interaction's final states' (the transition's is theirs times the
        // initial state's, printed with the transitions).
        let irrep = match (&states.transition_irreps, &states.state_irreps, response) {
            (Some(irreps), _, true) => irreps.get(finals[level.states.start] - 1).map_or(String::new(), |name| format!(", {name}")),
            (_, Some(irreps), false) => irreps.get(finals[level.states.start]).map_or(String::new(), |name| format!(", {name}")),
            _ => String::new(),
        };
        let delta = level.energy - states.energies[initial];
        report::say!("\n  Level {}: state{} {}{irrep}, dE {:.5} eV, |gamma|^2 {:.4}", k + 1, if names.len() > 1 { "s" } else { "" }, names.join(", "), delta * HARTREE_IN_EV, ntos.norm);
        // Holes, then particles; orbitals of equal weight (a degenerate set: any mixture of it is as good) printed
        // once, their shares averaged.
        for (side, weights, orbitals) in [("holes", &ntos.hole_weights, &ntos.holes), ("particles", &ntos.particle_weights, &ntos.particles)] {
            let (mut j, mut sets) = (0, 0);
            let mut first = true;
            while j < weights.len() && weights[j] >= SHOWN_WEIGHT && sets < params.pairs {
                let mut end = j + 1;
                while end < weights.len() && (weights[end] - weights[j]).abs() <= EQUAL_WEIGHT * weights[j] {
                    end += 1;
                }
                let set: Vec<&[f64]> = (j..end).map(|k| orbitals.get_col(k)).collect();
                let described = shares(&system.ctx, overlap, &set, 3)?.join(", ");
                let weight = if end - j > 1 { format!("{} x {:.4}", end - j, weights[j]) } else { format!("{:.4}", weights[j]) };
                report::say!("    {:<9}  {weight:>10}  {described}", if first { side } else { "" });
                first = false;
                j = end;
                sets += 1;
            }
        }
    }
    report::say!("  Weights: each orbital's share of the level's |gamma|^2 (k x w: a degenerate set of k orbitals); for one state hole k and particle k form a pair. Orbitals by their Mulliken shares (atom, l), averaged over a set.");

    if let Some(path) = orbital_file {
        let members: Vec<&Matrix<f64>> = densities.iter().collect();
        let (holes, particles) = averaged_densities(&members, &lowdin);
        let reference = states.density(&system.ctx, initial, initial)?;
        let start = starting_orbitals(&lowdin, &holes, &particles, &reference, &system.integrals.h1, params.active_weight, params.occupation_window);
        let n_active = start.types.iter().filter(|&&t| t == '2').count();
        report::kv(
            "Starting orbitals",
            format!(
                "CAS({}, {n_active}): hole and particle orbitals to a weight of {} ({} and {}) and {} fractionally occupied natural orbitals of state {}, their overlaps removed",
                start.active_electrons,
                params.active_weight,
                start.holes,
                start.particles,
                start.fractional,
                params.initial
            ),
        );
        if runtime::communicator::is_root() {
            let n = start.orbitals.cols();
            let set = SpinOrbitals { orbitals: start.orbitals.clone(), occupations: start.occupations.clone().into_boxed_slice(), energies: vec![0.0; n].into_boxed_slice(), labels: None };
            hdf5::write_natural(path, &system.ctx, "NTO", None, &set, &start.types, None).map_err(|e| format!("could not write the orbital file {}: {e}", path.display()))?;
            report::kv("Orbital file", format!("{} (inactive I, active 2, secondary S: a CASSCF's start)", path.display()));
        }
    }
    properties::nto::cite(orbital_file.is_some());
    Ok(())
}
