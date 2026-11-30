// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! `facett help [stage]`: the stages and their options, from the key tables the stages read their options through,
//! as text for the terminal and as Markdown for the manual's option tables (`manual/options/`).

use gradients::{GradientParameters, OptimizeParameters};
use mcscf::{CasciParameters, Key, KeyKind, McscfParameters};
use response::stage::ResponseParameters;
use rspt2::mp2_stage::Mp2Parameters;
use rspt2::stage::Caspt2Parameters;
use scf::SCFParameters;
use state_interaction::StateInteractionParameters;

use crate::cli::{GuessParameters, ScfStart, SystemArgs};
use crate::nto::NtoParameters;
use crate::scei_stage::{SceiSettings, SiteSpec};

/// A table of options: its name (a stage's name, the command line's stage and the job file's `method`; or `system`),
/// whether it is given on the command line or only in a job, a line on what it does, and its keys (a CASSCF's include
/// the CASCI's).
pub(crate) struct StageHelp {
    pub(crate) name: &'static str,
    pub(crate) command_line: bool,
    pub(crate) summary: &'static str,
    pub(crate) keys: Vec<&'static [Key]>,
}

/// The system's options and every stage's, in the order of a typical job.
pub(crate) fn stages() -> Vec<StageHelp> {
    let stage = |name, command_line, summary, keys| StageHelp { name, command_line, summary, keys };
    vec![
        stage("system", true, "the options every stage takes: the system file, the resources, the Hamiltonian, the embedding, the screening and the point group", vec![SystemArgs::KEYS]),
        stage("scf", true, "Hartree-Fock and Kohn-Sham, restricted or unrestricted (the default stage)", vec![SCFParameters::KEYS, ScfStart::KEYS]),
        stage("guess", true, "the guess orbitals only, written to an orbital file to inspect or edit", vec![GuessParameters::KEYS]),
        stage("symmetry", true, "the point group of the system, reported without computing anything", Vec::new()),
        stage("casci", true, "the CI of an active space in given orbitals", vec![CasciParameters::KEYS]),
        stage("casscf", true, "the CI and its orbitals optimized together, state-averaged over the roots", vec![McscfParameters::KEYS, CasciParameters::KEYS]),
        stage("caspt2", true, "second-order perturbation theory on CASSCF states (single- or multi-state)", vec![Caspt2Parameters::KEYS]),
        stage("nevpt2", true, "the n-electron valence-state PT2 on CASSCF states (single- or quasi-degenerate); the caspt2 keys", vec![Caspt2Parameters::KEYS]),
        stage("mp2", true, "second-order Moller-Plesset energy and natural orbitals of an SCF", vec![Mp2Parameters::KEYS]),
        stage("si", true, "the state interaction of CASSCF or PT2 states, with spin-orbit coupling", vec![StateInteractionParameters::KEYS]),
        stage("response", false, "linear response of an SCF or a CASSCF: excitation energies, polarizabilities", vec![ResponseParameters::KEYS]),
        stage("nto", false, "natural transition orbitals of the transitions in a states file", vec![NtoParameters::KEYS]),
        stage("gradient", false, "the nuclear gradient of an SCF", vec![GradientParameters::KEYS]),
        stage("optimize", false, "a geometry optimization on the SCF's gradient", vec![OptimizeParameters::KEYS]),
        stage("scei", false, "the embedding AIMP optimization of a Geod project's ions, a job of its own; besides its keys, every SCF key, for the ions' SCFs", vec![SceiSettings::KEYS]),
        stage("scei-site", false, "a site of an scei job, each in a [[site]] table", vec![SiteSpec::KEYS]),
    ]
}

fn kind(kind: KeyKind) -> &'static str {
    match kind {
        KeyKind::Integer => "integer",
        KeyKind::Number => "number",
        KeyKind::Text => "text",
        KeyKind::Switch => "switch",
    }
}

/// The table of that name.
pub(crate) fn stage(name: &str) -> Option<StageHelp> {
    stages().into_iter().find(|stage| stage.name == name)
}

/// The list of stages, for `facett help`.
pub(crate) fn overview() -> String {
    let mut out = String::from("facett [stage] --system <file> [--key value | --switch ...]   one stage from the command line\n\
                                facett job <file.toml>                                         the stages of a job file\n\
                                facett help [stage | system]                                   this list, or the options of a stage or of the system\n\n\
                                Stages:\n");
    for stage in stages().iter().filter(|s| s.name != "system" && s.name != "scei-site") {
        let place = if stage.command_line { "" } else { " (in a job only)" };
        out.push_str(&format!("  {:<10}{}{place}\n", stage.name, stage.summary));
    }
    out.push_str("\nEvery stage also takes the system's options: facett help system. An scei job's [[site]] tables: facett help scei-site.\n");
    out
}

/// Where a table's keys are given.
fn where_given(stage: &StageHelp) -> String {
    let place = match (stage.name, stage.command_line) {
        ("system", _) => "in a job file's `[system]`",
        (_, true) => "in a job file's stage",
        ("scei-site", _) => return "In a job file's `[[site]]`, `key = value`; a switch `key = true`.".to_string(),
        (_, false) => return "In a job file's stage, `key = value`; a switch `key = true`.".to_string(),
    };
    format!("On the command line `--key value`, a switch `--key` alone; {place} `key = value`, a switch `key = true`.")
}

/// A table's options as text: each key, what it takes, its default and its meaning.
pub(crate) fn text(stage: &StageHelp) -> String {
    if stage.keys.iter().all(|keys| keys.is_empty()) {
        return format!("{}: {}.\nIt has no options of its own: facett help system.\n", stage.name, stage.summary);
    }
    let mut out = format!("{}: {}.\n{}\n\n", stage.name, stage.summary, where_given(stage));
    for key in stage.keys.iter().flat_map(|keys| keys.iter()) {
        let takes = if key.kind == KeyKind::Switch { String::new() } else { format!(" <{}>", kind(key.kind)) };
        out.push_str(&format!("  {}{takes}   default: {}\n      {}\n", key.name, key.default, key.help));
    }
    out
}

/// A table's options as the manual's Markdown table.
#[cfg(test)]
pub(crate) fn markdown(stage: &StageHelp) -> String {
    let title = if stage.name == "system" { "# The system's options".to_string() } else { format!("# Options of `{}`", stage.name) };
    let header = format!(
        "<!-- Generated from the key tables by `facett help`'s test: edit the tables in the code, not this file. -->\n\n\
         {title}\n\n{}{}.",
        stage.summary[..1].to_uppercase(),
        &stage.summary[1..],
    );
    if stage.keys.iter().all(|keys| keys.is_empty()) {
        return format!("{header} It has no options of its own: [the system's](system.md).\n");
    }
    let mut out = format!("{header} {}\n\n| Key | Takes | Default | Meaning |\n|---|---|---|---|\n", where_given(stage));
    for key in stage.keys.iter().flat_map(|keys| keys.iter()) {
        let cell = |text: &str| text.replace('|', "\\|");
        out.push_str(&format!("| `{}` | {} | {} | {} |\n", key.name, kind(key.kind), cell(key.default), cell(key.help)));
    }
    out
}

/// `facett help [stage | system]`: the overview, or the options of a stage or of the system.
pub(crate) fn run(stage_name: Option<&str>) -> Result<String, String> {
    match stage_name {
        None => Ok(overview()),
        Some(name) => match stage(name) {
            Some(stage) => Ok(text(&stage)),
            None => Err(format!("no stage '{name}'; the stages: {}, and the system's options: facett help system", stages().iter().filter(|s| s.name != "system").map(|s| s.name).collect::<Vec<_>>().join(", "))),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The manual's option tables are the key tables: `manual/options/<stage>.md` is what `markdown` makes of each.
    // With FACETT_WRITE_MANUAL=1 the test writes them instead of comparing.
    #[test]
    fn the_manuals_option_tables_are_the_key_tables() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("manual").join("options");
        let write = std::env::var("FACETT_WRITE_MANUAL").is_ok_and(|v| v == "1");
        for stage in stages() {
            let path = dir.join(format!("{}.md", stage.name));
            let expected = markdown(&stage);
            if write {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(&path, &expected).unwrap();
                continue;
            }
            let found = std::fs::read_to_string(&path).unwrap_or_default();
            assert!(found == expected, "{} is not the key table of '{}': run `FACETT_WRITE_MANUAL=1 cargo test --release help::` and commit it", path.display(), stage.name);
        }
    }

    #[test]
    fn every_stage_is_listed_and_the_system_is_pointed_to() {
        let overview = overview();
        assert!(stages().iter().all(|stage| overview.contains(stage.name)));
        assert!(run(Some("casscf")).unwrap().contains("max-orbital-gradient"));
        assert!(run(Some("casscf")).unwrap().contains("roots"), "a CASSCF's keys include the CASCI's");
        assert!(run(Some("scf")).unwrap().contains("  stability   default: off"), "a switch shows no value");
        assert!(run(Some("system")).unwrap().contains("eri-storage <text>"));
        assert!(run(Some("nothing")).unwrap_err().contains("facett help system"));
    }
}
