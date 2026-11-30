// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The job file: a documented subset of TOML, read by the parser below, so that every job
// file is valid TOML for standard tools and anything outside the subset is an error with its line number, never
// misread. A `[system]` table holds the shared settings, `[[stage]]` tables the stages in the order they run:
//
//   [system]
//   system = "water.inp"
//   x2c = true
//
//   [[stage]]
//   method = "scf"
//
//   [[stage]]
//   method = "casscf"
//   cas = [6, 6]
//   roots = 3
//
// The subset: comments (`#` to the end of a line, outside strings); bare keys (letters, digits, `_` and `-`); the
// tables `[system]` and `[[stage]]`; values that are basic strings ("..." with \", \\, \n, \t), integers, floats,
// booleans, and one-line arrays of them. Not supported, an error if used: dotted keys, inline tables, literal and
// multi-line strings, dates and times, other tables, keys outside a table, a key twice in a table.
//
// A key means what the command-line option of that name means (`x2c = true` is `--x2c`, `cas = [8, 5]` is `--cas 8,5`):
// both are read through the same key tables (`job_from`), so there is one set of keys to keep. A switch takes a
// boolean, every other key a string, a number or an array.

use crate::cli::{GuessParameters, ScfStart, Stage, SystemArgs};
use runtime::keys::{Key, KeyKind};
use mcscf::{CasciParameters, McscfParameters};
use orbitals::StartFrom;
use scf::SCFParameters;
use state_interaction::StateInteractionParameters;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Array(Vec<Value>),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Entry {
    pub(crate) key: String,
    pub(crate) value: Value,
    pub(crate) line: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Table {
    pub(crate) line: usize,
    pub(crate) entries: Vec<Entry>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct JobFile {
    pub(crate) system: Option<Table>,
    pub(crate) stages: Vec<Table>,
    /// `[[site]]` tables: the Wyckoff sites of an `scei` job (`scei_stage`), refused in any other job.
    pub(crate) sites: Vec<Table>,
}

/// Parses a job file's text; errors name the line.
pub(crate) fn parse(text: &str) -> Result<JobFile, String> {
    let mut job = JobFile::default();
    // Which table the keys go into: None before the first header.
    enum Current {
        None,
        System,
        Stage,
        Site,
    }
    let mut current = Current::None;
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let at = |message: String| format!("line {line}: {message}");
        let content = strip_comment(raw).map_err(at)?;
        let content = content.trim();
        if content.is_empty() {
            continue;
        }
        if content.starts_with("[[") {
            let name = content.strip_prefix("[[").and_then(|s| s.strip_suffix("]]")).ok_or_else(|| at("an array-of-tables header is [[name]]".to_string()))?;
            match name.trim() {
                "stage" => {
                    job.stages.push(Table { line, entries: Vec::new() });
                    current = Current::Stage;
                }
                "site" => {
                    job.sites.push(Table { line, entries: Vec::new() });
                    current = Current::Site;
                }
                other => return Err(at(format!("unknown array of tables [[{other}]] (the job file has [system], [[stage]] and, for scei, [[site]])"))),
            }
            continue;
        }
        if content.starts_with('[') {
            let name = content.strip_prefix('[').and_then(|s| s.strip_suffix(']')).ok_or_else(|| at("a table header is [name]".to_string()))?;
            match name.trim() {
                "system" => {
                    if job.system.is_some() {
                        return Err(at("[system] appears twice".to_string()));
                    }
                    job.system = Some(Table { line, entries: Vec::new() });
                    current = Current::System;
                }
                "stage" => return Err(at("stages are an array of tables: [[stage]], not [stage]".to_string())),
                other => return Err(at(format!("unknown table [{other}] (the job file has [system] and [[stage]])"))),
            }
            continue;
        }
        let (key, value) = content.split_once('=').ok_or_else(|| at(format!("expected key = value, a [table] or a [[stage]], found '{content}'")))?;
        let key = key.trim();
        if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            let why = if key.contains('.') { "dotted keys are not supported" } else { "a bare key is letters, digits, _ and -" };
            return Err(at(format!("'{key}': {why}")));
        }
        let value = parse_value(value.trim()).map_err(at)?;
        let table = match current {
            Current::None => return Err(at(format!("'{key}' outside a table: put it under [system] or a [[stage]]"))),
            Current::System => job.system.as_mut().expect("set with Current::System"),
            Current::Stage => job.stages.last_mut().expect("set with Current::Stage"),
            Current::Site => job.sites.last_mut().expect("set with Current::Site"),
        };
        if table.entries.iter().any(|e| e.key == key) {
            return Err(at(format!("'{key}' appears twice in this table")));
        }
        table.entries.push(Entry { key: key.to_string(), value, line });
    }
    Ok(job)
}

/// The line without its comment: a `#` outside a basic string starts one.
fn strip_comment(line: &str) -> Result<String, String> {
    let (mut out, mut in_string, mut escaped) = (String::with_capacity(line.len()), false, false);
    for c in line.chars() {
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
        } else if c == '#' {
            break;
        } else {
            if c == '"' {
                in_string = true;
            }
            out.push(c);
        }
    }
    if in_string { Err("unterminated string".to_string()) } else { Ok(out) }
}

fn parse_value(text: &str) -> Result<Value, String> {
    if text.is_empty() {
        return Err("a key needs a value".to_string());
    }
    if text.starts_with("\"\"\"") {
        return Err("multi-line strings are not supported".to_string());
    }
    if text.starts_with('\'') {
        return Err("literal strings ('...') are not supported: use \"...\"".to_string());
    }
    if text.starts_with('{') {
        return Err("inline tables are not supported".to_string());
    }
    if text.starts_with('"') {
        let (value, rest) = parse_string(text)?;
        if !rest.trim().is_empty() {
            return Err(format!("unexpected '{}' after a string", rest.trim()));
        }
        return Ok(Value::Str(value));
    }
    if text.starts_with('[') {
        let inner = text.strip_prefix('[').and_then(|s| s.strip_suffix(']')).ok_or("an array is [a, b, ...] on one line")?;
        let mut items = Vec::new();
        for item in split_array(inner)? {
            let item = item.trim();
            if item.is_empty() {
                continue; // a trailing comma
            }
            if item.starts_with('[') {
                return Err("nested arrays are not supported".to_string());
            }
            items.push(parse_value(item)?);
        }
        return Ok(Value::Array(items));
    }
    match text {
        "true" => return Ok(Value::Bool(true)),
        "false" => return Ok(Value::Bool(false)),
        _ => {}
    }
    if let Ok(i) = text.parse::<i64>() {
        return Ok(Value::Int(i));
    }
    let looks_numeric = text.chars().all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '.' | 'e' | 'E'));
    if looks_numeric {
        if let Ok(x) = text.parse::<f64>() {
            return Ok(Value::Float(x));
        }
    }
    if text.contains(':') || (text.len() >= 10 && text.as_bytes()[4] == b'-' && text.as_bytes()[7] == b'-') {
        return Err(format!("'{text}': dates and times are not supported"));
    }
    Err(format!("'{text}' is not a value of the subset (a \"string\", a number, true/false or [array]); strings need quotes"))
}

/// A basic string at the start of `text`: its value and what follows.
fn parse_string(text: &str) -> Result<(String, &str), String> {
    let mut value = String::new();
    let mut chars = text.char_indices().skip(1);
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Ok((value, &text[i + 1..])),
            '\\' => match chars.next().map(|(_, e)| e) {
                Some('"') => value.push('"'),
                Some('\\') => value.push('\\'),
                Some('n') => value.push('\n'),
                Some('t') => value.push('\t'),
                Some(other) => return Err(format!("the escape \\{other} is not supported (\\\", \\\\, \\n, \\t)")),
                None => return Err("unterminated string".to_string()),
            },
            _ => value.push(c),
        }
    }
    Err("unterminated string".to_string())
}

/// The items of a one-line array's inside, split at commas outside strings.
fn split_array(inner: &str) -> Result<Vec<&str>, String> {
    let (mut items, mut start, mut in_string, mut escaped) = (Vec::new(), 0, false, false);
    for (i, c) in inner.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
        } else if c == '"' {
            in_string = true;
        } else if c == ',' {
            items.push(&inner[start..i]);
            start = i + 1;
        }
    }
    if in_string {
        return Err("unterminated string in an array".to_string());
    }
    items.push(&inner[start..]);
    Ok(items)
}

/// A value as the command line writes it: strings as they are, numbers in full, arrays comma-separated.
fn flag_value(value: &Value) -> String {
    match value {
        Value::Str(s) => s.clone(),
        Value::Int(i) => i.to_string(),
        Value::Float(x) => format!("{x:e}"),
        Value::Bool(b) => b.to_string(),
        Value::Array(items) => items.iter().map(flag_value).collect::<Vec<_>>().join(","),
    }
}

/// The text value of a job-file entry for `key`, as `set` takes it: a switch takes a boolean (`"true"` or `"false"`),
/// every other key a string, a number or an array (comma-separated).
pub(crate) fn text_value(key: &Key, value: &Value) -> Result<String, String> {
    match (key.kind, value) {
        (KeyKind::Switch, Value::Bool(on)) => Ok(on.to_string()),
        (KeyKind::Switch, _) => Err(format!("'{}' is a switch: {} = true or false", key.name, key.name)),
        (_, Value::Bool(_)) => Err(format!("'{}' takes a value, not true or false", key.name)),
        (_, value) => Ok(flag_value(value)),
    }
}

/// Whether the job is an embedding AIMP optimization: a stage with `method = "scei"` (`scei_stage::job_from` reads it).
pub(crate) fn is_scei(file: &JobFile) -> bool {
    file.stages.iter().any(|table| table.entries.iter().any(|e| e.key == "method" && matches!(&e.value, Value::Str(m) if m.eq_ignore_ascii_case("scei"))))
}

/// The system arguments and the stages of a job file, through the command line's parsers; errors name the line.
/// A job's ERIs serve all its stages, so a job does not mix a range-separated SCF with a stage that needs full-range
/// ERIs (CASCI, CASSCF, CASPT2, NEVPT2, MP2): refused when the job is read, before anything runs. Such work is two
/// jobs, the second from the first's files.
pub(crate) fn check_range_separation(stages: &[Stage]) -> Result<(), String> {
    let mut omega = None;
    for stage in stages {
        if let Stage::Scf { params, .. } = stage {
            if let Some(w) = params.range_separation_omega()? {
                omega = Some(w);
            }
        }
    }
    let Some(omega) = omega else { return Ok(()) };
    let full_range = stages.iter().find_map(|stage| match stage {
        Stage::Casci(_) => Some("casci".to_string()),
        Stage::Casscf(_) => Some("casscf".to_string()),
        Stage::Caspt2(params) => Some(params.method.name().to_lowercase()),
        Stage::Mp2(_) => Some("mp2".to_string()),
        _ => None,
    });
    match full_range {
        Some(name) => Err(format!(
            "a range-separated SCF (omega {omega}) and a {name} stage in one job: the job's ERIs serve every stage, and \
             {name} needs full-range ones; run them as two jobs, the {name} from the SCF's file"
        )),
        None => Ok(()),
    }
}

pub(crate) fn job_from(file: &JobFile) -> Result<(SystemArgs, Vec<Stage>), String> {
    let mut errors = Vec::new();
    if let Some(site) = file.sites.first() {
        errors.push(format!("line {}: [[site]] tables belong to an scei job", site.line));
    }
    let mut system = SystemArgs::default();
    let system_table = file.system.as_ref().ok_or("the job file has no [system] table (with system = \"<file>\")")?;
    for entry in &system_table.entries {
        let result = match runtime::keys::find(&[SystemArgs::KEYS], &entry.key) {
            Some(key) => text_value(key, &entry.value).and_then(|value| system.set(&entry.key, &value)),
            None => Err(format!("'{}' is not a system setting (stage settings go in a [[stage]])", entry.key)),
        };
        if let Err(e) = result {
            errors.push(format!("line {}: {e}", entry.line));
        }
    }
    if system.file.is_empty() {
        errors.push(format!("line {}: [system] needs system = \"<file>\"", system_table.line));
    }
    if file.stages.is_empty() {
        errors.push("the job file has no [[stage]]".to_string());
    }

    let mut stages = Vec::new();
    for (k, table) in file.stages.iter().enumerate() {
        let method = match table.entries.iter().find(|e| e.key == "method") {
            Some(Entry { value: Value::Str(m), .. }) => m.to_lowercase(),
            Some(e) => {
                errors.push(format!("line {}: method is a string (\"scf\", \"casci\", \"casscf\", \"si\")", e.line));
                continue;
            }
            None => {
                errors.push(format!("line {}: stage {} needs method = \"scf\", \"casci\", \"casscf\", \"si\", \"caspt2\", \"nevpt2\", \"mp2\" or \"guess\"", table.line, k + 1));
                continue;
            }
        };
        let mut stage = match method.as_str() {
            "scf" => Stage::Scf { params: SCFParameters::default(), start: ScfStart::default() },
            "casci" => Stage::Casci(CasciParameters::default()),
            "casscf" => Stage::Casscf(McscfParameters::default()),
            "si" => Stage::StateInteraction(StateInteractionParameters::default()),
            "caspt2" => Stage::Caspt2(rspt2::stage::Caspt2Parameters::default()),
            "nevpt2" => Stage::Caspt2(rspt2::stage::Caspt2Parameters { method: rspt2::stage::Method::Nevpt2, ..rspt2::stage::Caspt2Parameters::default() }),
            "mp2" => Stage::Mp2(rspt2::mp2_stage::Mp2Parameters::default()),
            "response" => Stage::Response(response::stage::ResponseParameters::default()),
            "nto" => Stage::Nto(crate::nto::NtoParameters::default()),
            "gradient" => Stage::Gradient(gradients::GradientParameters::default()),
            "optimize" => Stage::Optimize(gradients::OptimizeParameters::default()),
            // On its own only (the runner refuses it beside other stages): the job's [system] for `facett guess`.
            "guess" => Stage::Guess(GuessParameters::default()),
            other => {
                errors.push(format!("line {}: unknown method '{other}' (scf, casci, casscf, si, caspt2, nevpt2, mp2, response, nto, gradient, optimize, guess)", table.line));
                continue;
            }
        };
        let keys = stage.keys();
        for entry in table.entries.iter().filter(|e| e.key != "method") {
            let result = if runtime::keys::find(&[SystemArgs::KEYS], &entry.key).is_some() {
                Err(format!("'{}' is a system setting: put it under [system]", entry.key))
            } else {
                match runtime::keys::find(&keys, &entry.key) {
                    Some(key) => text_value(key, &entry.value).and_then(|value| stage.set(&entry.key, &value)),
                    None => Err(format!("'{}' is not a setting of {method}", entry.key)),
                }
            };
            if let Err(e) = result {
                errors.push(format!("line {}: {e}", entry.line));
            }
        }
        stage.check_in_job(k > 0, &mut errors);
        stages.push((stage, table.line));
    }
    check_named_files(&system.file, &stages, &mut errors);
    check_state_interactions(&stages, &mut errors);
    check_caspt2(&stages, &mut errors);
    check_response(&stages, &mut errors);
    check_gradient(&stages, &mut errors);
    let stages = stages.into_iter().map(|(stage, _)| stage).collect();
    system.check_job_consistency(&mut errors);
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    Ok((system, stages))
}

/// The files a job names (`start`, `from`, `runs`) are read before its first stage, so they come from outside it: a
/// file of the kind one of its stages writes, with its input's name in the directory it runs in
/// (`<stem>.<kind>[.<n>][.restart].h5`), is refused, since the job would read it before writing it (missing, or an
/// earlier run's). A stage takes an earlier stage's result by order instead.
fn check_named_files(input: &str, stages: &[(Stage, usize)], errors: &mut Vec<String>) {
    let Some(stem) = std::path::Path::new(input).file_stem().and_then(|s| s.to_str()) else { return };
    // The kinds of file the job's stages write, by stage.
    let mut written: Vec<(&str, &str)> = Vec::new();
    for (stage, _) in stages {
        match stage {
            Stage::Scf { .. } => written.push(("scf", "scf")),
            Stage::Casscf(p) => {
                written.push(("casscf", "casscf"));
                if p.ci.roots > 1 {
                    written.push(("states", "casscf"));
                }
            }
            Stage::Caspt2(p) => {
                let name = p.method.name().to_lowercase();
                written.push(("pt2", if name == "nevpt2" { "nevpt2" } else { "caspt2" }));
                written.push(("nat", if name == "nevpt2" { "nevpt2" } else { "caspt2" }));
            }
            Stage::Mp2(_) => written.push(("mp2", "mp2")),
            Stage::StateInteraction(_) => written.push(("states", "si")),
            Stage::Response(_) => written.push(("states", "response")),
            Stage::Nto(_) => written.push(("nto", "nto")),
            _ => {}
        }
    }
    // A name's kind: `<stem>.` and `.h5` stripped, then `.restart`, a count `.<n>`, and for natural orbitals the method
    // before `.nat`.
    let kind_of = |name: &str| -> Option<String> {
        let rest = name.strip_prefix(stem)?.strip_prefix('.')?.strip_suffix(".h5")?;
        let rest = rest.strip_suffix(".restart").unwrap_or(rest);
        let rest = match rest.rsplit_once('.') {
            Some((head, count)) if !count.is_empty() && count.bytes().all(|b| b.is_ascii_digit()) => head,
            _ => rest,
        };
        Some(if rest.ends_with(".nat") { "nat".to_string() } else { rest.to_string() })
    };
    let here = std::env::current_dir().ok();
    for (stage, line) in stages {
        let named: Vec<(&str, &str)> = match stage {
            Stage::Scf { start, .. } => start.start.as_ref().and_then(StartFrom::file).map(|f| ("start", f)).into_iter().collect(),
            Stage::Casci(p) => p.start.as_ref().and_then(StartFrom::file).map(|f| ("start", f)).into_iter().collect(),
            Stage::Casscf(p) => p.ci.start.as_ref().and_then(StartFrom::file).map(|f| ("start", f)).into_iter().collect(),
            Stage::Caspt2(p) => p.from.as_deref().map(|f| ("from", f)).into_iter().collect(),
            Stage::Mp2(p) => p.from.as_deref().map(|f| ("from", f)).into_iter().collect(),
            Stage::Nto(p) => p.from.as_deref().map(|f| ("from", f)).into_iter().collect(),
            Stage::StateInteraction(p) => p.runs.iter().map(|f| ("runs", f.as_str())).collect(),
            _ => Vec::new(),
        };
        for (key, file) in named {
            let path = std::path::Path::new(file);
            let in_run_directory = path.parent().is_none_or(|d| d.as_os_str().is_empty() || d == std::path::Path::new(".") || here.as_deref() == Some(d));
            let kind = path.file_name().and_then(|n| n.to_str()).and_then(kind_of);
            if let Some(writer) = kind.filter(|_| in_run_directory).and_then(|k| written.iter().find(|(w, _)| *w == k).map(|(_, stage)| *stage)) {
                errors.push(format!(
                    "line {line}: {key} = \"{file}\" is a file this job writes (its {writer} stage), and a job reads the files it names before its first stage; a stage takes an earlier stage's result by order: leave out {key}"
                ));
            }
        }
    }
}

/// A `caspt2` stage without `from` takes the states of the last `casscf` stage before it: there has to be one.
fn check_caspt2(stages: &[(Stage, usize)], errors: &mut Vec<String>) {
    let mut casscf_before = false;
    for (stage, line) in stages {
        match stage {
            Stage::Casscf(_) => casscf_before = true,
            Stage::Caspt2(p) if p.from.is_none() && !casscf_before => {
                errors.push(format!("line {line}: {} takes the states of a casscf stage before it, or of a file (from = \"mol.casscf.h5\"); there is neither", p.method.name().to_lowercase()))
            }
            _ => {}
        }
    }
}

/// A `response` stage takes the last `scf` stage before it: there has to be one.
fn check_response(stages: &[(Stage, usize)], errors: &mut Vec<String>) {
    let mut reference_before = false;
    for (stage, line) in stages {
        match stage {
            Stage::Scf { .. } | Stage::Casscf(_) => reference_before = true,
            Stage::Response(_) if !reference_before => errors.push(format!("line {line}: response takes the SCF or CASSCF of a stage before it; there is none")),
            _ => {}
        }
    }
}

/// A `gradient` or `optimize` stage takes the SCF of the stage right before it: an `scf` stage, or an `optimize` stage
/// (its final geometry's SCF).
fn check_gradient(stages: &[(Stage, usize)], errors: &mut Vec<String>) {
    for (k, (stage, line)) in stages.iter().enumerate() {
        let method = match stage {
            Stage::Gradient(_) => "gradient",
            Stage::Optimize(_) => "optimize",
            _ => continue,
        };
        if !matches!(k.checked_sub(1).map(|j| &stages[j].0), Some(Stage::Scf { .. } | Stage::Optimize(_))) {
            errors.push(format!("line {line}: {method} takes the SCF of the stage right before it; that is not an scf or optimize stage"));
        }
    }
}

/// Each `si` stage takes the states of the CASSCF stages since the previous `si` (or the job's start), then the runs of
/// its `runs` files: one run of more than one root, or several runs (any spins) with the same active space and charge.
/// What cannot be told here (the spaces a CASSCF takes from its type indices, what a file holds) is checked when the
/// files are read or the SI runs.
///
/// With perturbative `energies` (EJOB or HEFF; CASPT2, PC- or SC-NEVPT2) every one of those CASSCF stages is followed,
/// before the next casscf, by a caspt2 or nevpt2 stage that runs the method on its states (no `from`), the last such
/// stage treating every root of them; each file must hold that method's energies (a `.pt2.h5`).
fn check_state_interactions(stages: &[(Stage, usize)], errors: &mut Vec<String>) {
    use rspt2::stage::Method;
    let mut runs: Vec<(&McscfParameters, usize)> = Vec::new();
    // Per run: whether the last stage that ran CASPT2, and NEVPT2, on its states treated all its roots.
    let mut treated_by: Vec<[bool; 2]> = Vec::new();
    let slot = |method: Method| usize::from(method == Method::Nevpt2);
    for (stage, line) in stages {
        match stage {
            Stage::Casscf(p) => {
                runs.push((p, *line));
                treated_by.push([false; 2]);
            }
            Stage::Caspt2(p) if p.from.is_none() => {
                if let (Some((run, _)), Some(treated)) = (runs.last(), treated_by.last_mut()) {
                    let all = match &p.roots {
                        None => true,
                        Some(roots) => (1..=run.ci.roots).all(|k| roots.contains(&k)),
                    };
                    treated[slot(p.method)] = all;
                }
            }
            Stage::StateInteraction(si) => {
                if si.energies.perturbative() {
                    let (method, stage_name) = if si.energies == state_interaction::Energies::Caspt2 { (Method::Caspt2, "caspt2") } else { (Method::Nevpt2, "nevpt2") };
                    for ((_, run_line), treated) in runs.iter().zip(&treated_by) {
                        if !treated[slot(method)] {
                            errors.push(format!(
                                "line {line}: si with energies = \"{}\": the casscf at line {run_line} needs a {stage_name} stage after it (before the next casscf) that treats every root",
                                si.energies.key()
                            ));
                        }
                    }
                }
                match runs.as_slice() {
                    [] if si.runs.is_empty() => errors.push(format!("line {line}: si takes the states of the casscf stages before it (since the previous si), or of files (runs = [\"mol.pt2.h5\", ...]); there are neither")),
                    [] => {}
                    [(p, run_line)] if p.ci.roots < 2 && si.runs.is_empty() => errors.push(format!("line {line}: si: the casscf at line {run_line} has one root, nothing to interact with")),
                    [_] => {}
                    several => {
                        for (k, (a, line_a)) in several.iter().enumerate() {
                            for (b, line_b) in &several[k + 1..] {
                                if a.ci.cas.is_some() && b.ci.cas.is_some() && a.ci.cas != b.ci.cas {
                                    errors.push(format!("line {line}: si: the casscf stages at lines {line_a} and {line_b} have different active spaces"));
                                }
                                if a.ci.charge != b.ci.charge {
                                    errors.push(format!("line {line}: si: the casscf stages at lines {line_a} and {line_b} have different charges"));
                                }
                            }
                        }
                    }
                }
                runs.clear();
                treated_by.clear();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WATER_JOB: &str = r#"
# Water: SCF, then a state-averaged CASSCF
[system]
system = "water.inp"   # the centres and their basis sets
symmetry = "auto"

[[stage]]
method = "scf"

[[stage]]
method = "casscf"
cas = [4, 4]
roots = 3
weights = [2, 1, 1,]
energy-change = 1e-10
"#;

    #[test]
    fn the_subset_parses_into_tables_in_order() {
        let job = parse(WATER_JOB).unwrap();
        let system = job.system.unwrap();
        assert_eq!(system.entries[0], Entry { key: "system".into(), value: Value::Str("water.inp".into()), line: 4 });
        assert_eq!(job.stages.len(), 2);
        let casscf = &job.stages[1];
        assert_eq!(casscf.entries[1].value, Value::Array(vec![Value::Int(4), Value::Int(4)]));
        assert_eq!(casscf.entries[3].value, Value::Array(vec![Value::Int(2), Value::Int(1), Value::Int(1)]));
        assert_eq!(casscf.entries[4].value, Value::Float(1e-10));
        assert_eq!(parse_value("\"a \\\"quoted\\\" # not a comment\"").unwrap(), Value::Str("a \"quoted\" # not a comment".into()));
        assert_eq!(parse_value("-3").unwrap(), Value::Int(-3));
        assert_eq!(parse_value("true").unwrap(), Value::Bool(true));
    }

    #[test]
    fn anything_outside_the_subset_is_an_error_with_its_line() {
        let error = |text: &str| parse(text).err().expect("an error");
        assert!(error("[system]\na.b = 1").contains("line 2") && error("[system]\na.b = 1").contains("dotted"));
        assert!(error("[system]\nx = {a = 1}").contains("inline tables"));
        assert!(error("[system]\nx = 'lit'").contains("literal strings"));
        assert!(error("[system]\nx = \"\"\"long\"\"\"").contains("multi-line"));
        assert!(error("[system]\nx = 2026-10-09").contains("dates"));
        assert!(error("[system]\nx = pbe").contains("need quotes"));
        assert!(error("x = 1").contains("outside a table"));
        assert!(error("[molecule]").contains("unknown table"));
        assert!(error("[stage]").contains("[[stage]]"));
        assert!(error("[system]\nx = 1\nx = 2").contains("line 3") && error("[system]\nx = 1\nx = 2").contains("twice"));
        assert!(error("[system]\nx = [[1], [2]]").contains("nested"));
        assert!(error("[system]\nx = \"open").contains("unterminated"));
    }

    #[test]
    fn keys_are_the_command_line_flags() {
        let (system, stages) = job_from(&parse(WATER_JOB).unwrap()).unwrap();
        assert_eq!(system.file, "water.inp");
        assert_eq!(system.symmetry, crate::cli::SymmetryChoice::Highest);
        assert!(matches!(stages[0], Stage::Scf { .. }));
        match &stages[1] {
            Stage::Casscf(p) => {
                assert_eq!((p.ci.cas, p.ci.roots), (Some((4, 4)), 3));
                assert_eq!(p.ci.weights.as_deref(), Some(&[2.0, 1.0, 1.0][..]));
                assert_eq!(p.optimization.energy_threshold, 1e-10);
            }
            _ => panic!("expected casscf"),
        }
        // A boolean flag; a later stage without orbitals takes the previous stage's.
        let (system, _) = job_from(&parse("[system]\nsystem = \"x.inp\"\nx2c = true\nnucleus = \"point\"\n[[stage]]\nmethod = \"scf\"\nunrestricted = true\nmultiplicity = 3").unwrap()).unwrap();
        assert!(system.x2c);
    }

    /// The names of development are not keys (0.5.0 is the first release): an error like any unknown key, by stage;
    /// `max-iterations` is a CASSCF key and not the SCF's.
    #[test]
    fn a_development_name_is_an_unknown_key() {
        let error = |stage: &str| job_from(&parse(&format!("[system]\nsystem = \"x.inp\"\n[[stage]]\n{stage}")).unwrap()).err().expect("an error");
        for (stage, message) in [
            ("method = \"scf\"\nscf-convergence = 1e-8", "line 5: 'scf-convergence' is not a setting of scf"),
            ("method = \"scf\"\nmax-iterations = 50", "'max-iterations' is not a setting of scf"),
            ("method = \"casscf\"\ncas = [2, 2]\ngradient-threshold = 1e-6", "'gradient-threshold' is not a setting of casscf"),
            ("method = \"casci\"\ncas = [2, 2]\npolarization-threshold = 1e-6", "'polarization-threshold' is not a setting of casci"),
        ] {
            let e = error(stage);
            assert!(e.contains(message), "{e}");
        }
        let casscf = "[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"scf\"\n[[stage]]\nmethod = \"casscf\"\ncas = [2, 2]\nmax-iterations = 50";
        assert!(job_from(&parse(casscf).unwrap()).is_ok());
    }

    /// A range-separated SCF and a stage needing full-range ERIs are refused in one job; each alone, or with a stage
    /// that does not need them, is not.
    #[test]
    fn a_job_does_not_mix_range_separated_and_full_range_stages() {
        let stages = |text: &str| job_from(&parse(&format!("[system]\nsystem = \"x.inp\"\n{text}")).unwrap()).unwrap().1;
        let hse = "[[stage]]\nmethod = \"scf\"\nxc = \"hse06\"\n";
        for (second, name) in [("method = \"casscf\"\ncas = [2, 2]", "casscf"), ("method = \"casci\"\ncas = [2, 2]", "casci"), ("method = \"mp2\"", "mp2"), ("method = \"nevpt2\"\nfrom = \"x.casscf.h5\"", "nevpt2")] {
            let error = check_range_separation(&stages(&format!("{hse}[[stage]]\n{second}\n"))).expect_err(name);
            assert!(error.contains("range-separated") && error.contains(&format!("a {name} stage")), "{error}");
        }
        assert!(check_range_separation(&stages(&format!("{hse}[[stage]]\nmethod = \"response\"\nroots = 2\n"))).is_ok());
        assert!(check_range_separation(&stages("[[stage]]\nmethod = \"scf\"\nxc = \"pbe0\"\n[[stage]]\nmethod = \"casscf\"\ncas = [2, 2]\n")).is_ok());
    }

    /// The guess stage from a job file: the SCF's [system], `method = "guess"`, its charge and multiplicity.
    #[test]
    fn a_guess_stage_takes_its_keys_from_the_job_file() {
        let text = "[system]\nsystem = \"x.inp\"\nsymmetry = \"auto\"\n[[stage]]\nmethod = \"guess\"\nguess = \"core\"\ncharge = 25\nmultiplicity = 1";
        let (_, stages) = job_from(&parse(text).unwrap()).unwrap();
        match &stages[..] {
            [Stage::Guess(p)] => assert_eq!(*p, GuessParameters { guess: orbitals::GuessFock::Core, charge: 25.0, multiplicity: Some(1) }),
            _ => panic!("expected one guess stage"),
        }
        let e = job_from(&parse("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"guess\"\ncas = [2, 2]").unwrap()).err().expect("an error");
        assert!(e.contains("line 5") && e.contains("not a setting of guess"), "{e}");
    }

    #[test]
    fn a_job_may_not_name_a_file_it_writes() {
        let error = |text: &str| job_from(&parse(text).unwrap()).err().expect("an error");
        let head = "[system]\nsystem = \"water.inp\"\n[[stage]]\nmethod = \"scf\"\n";
        // The SCF writes water.scf.h5 and its restart file: neither can start a later stage.
        let e = error(&format!("{head}[[stage]]\nmethod = \"mp2\"\nfrom = \"water.scf.h5\""));
        assert!(e.contains("line 5") && e.contains("its scf stage") && e.contains("leave out from"), "{e}");
        let e = error(&format!("{head}[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\nstart = \"./water.scf.restart.h5\""));
        assert!(e.contains("start = \"./water.scf.restart.h5\""), "{e}");
        // A CASSCF's file, numbered; a states file of an SA-CASSCF; natural orbitals of a PT2 stage.
        let casscf = "[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\nroots = 2\n";
        assert!(error(&format!("{head}{casscf}{casscf}[[stage]]\nmethod = \"caspt2\"\nfrom = \"water.casscf.2.h5\"")).contains("its casscf stage"));
        assert!(error(&format!("{head}{casscf}[[stage]]\nmethod = \"nto\"\nfrom = \"water.states.h5\"")).contains("its casscf stage"));
        assert!(error(&format!("{head}{casscf}[[stage]]\nmethod = \"caspt2\"\n[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\nstart = \"water.caspt2.nat.h5\"")).contains("its caspt2 stage"));
        // Files from outside: another input's, another directory's, a kind no stage writes.
        for text in [
            format!("{head}[[stage]]\nmethod = \"mp2\"\nfrom = \"other.scf.h5\""),
            format!("{head}[[stage]]\nmethod = \"mp2\"\nfrom = \"../earlier/water.scf.h5\""),
            format!("{head}[[stage]]\nmethod = \"caspt2\"\nfrom = \"water.casscf.h5\""),
        ] {
            assert!(job_from(&parse(&text).unwrap()).is_ok(), "{text}");
        }
    }

    #[test]
    fn misplaced_and_unknown_keys_are_errors_with_their_lines() {
        let error = |text: &str| job_from(&parse(text).unwrap()).err().expect("an error");
        let e = error("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"casscf\"\nx2c = true\ncas = [2, 2]");
        assert!(e.contains("line 5") && e.contains("system setting"), "{e}");
        let e = error("[system]\nsystem = \"x.inp\"\ncas = [2, 2]\n[[stage]]\nmethod = \"scf\"");
        assert!(e.contains("line 3") && e.contains("not a system setting"), "{e}");
        let e = error("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"scf\"\nnonsense = 1");
        assert!(e.contains("line 5") && e.contains("not a setting of scf"), "{e}");
        let e = error("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"mp3\"");
        assert!(e.contains("unknown method"), "{e}");
        // The first stage has nothing to chain from: a correlated one needs a start.
        let e = error("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"casscf\"\ncas = [2, 2]");
        assert!(e.contains("--start"), "{e}");
        assert!(error("[[stage]]\nmethod = \"scf\"").contains("[system]"));
        // start-system names the system of a start file: with a guess it is an error.
        let e = error("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"casscf\"\ncas = [2, 2]\nstart = \"core\"\nstart-system = \"small.inp\"");
        assert!(e.contains("start-system") && e.contains("names none"), "{e}");
        let (_, stages) = job_from(&parse("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"casscf\"\nstart = \"small.scf.h5\"\nstart-system = \"small.inp\"").unwrap()).unwrap();
        match &stages[0] {
            Stage::Casscf(p) => assert_eq!(p.ci.start_input.as_deref(), Some("small.inp")),
            _ => panic!("expected casscf"),
        }
    }

    #[test]
    fn an_si_stage_takes_its_keys_and_one_casscf_of_several_roots() {
        const HEAD: &str = "[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"scf\"\n";
        const SA: &str = "[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\nroots = 3\n";
        let (_, stages) = job_from(&parse(&format!("{HEAD}{SA}[[stage]]\nmethod = \"si\"\nmin-oscillator-strength = 1e-3\ndegeneracy = 1e-4")).unwrap()).unwrap();
        match &stages[2] {
            Stage::StateInteraction(p) => assert_eq!((p.f_threshold, p.degeneracy), (1e-3, 1e-4)),
            _ => panic!("expected si"),
        }
        // Two si stages, each with its own CASSCF.
        assert!(job_from(&parse(&format!("{HEAD}{SA}[[stage]]\nmethod = \"si\"\n{SA}[[stage]]\nmethod = \"si\"")).unwrap()).is_ok());

        let error = |text: &str| job_from(&parse(text).unwrap()).err().expect("an error");
        let e = error(&format!("{HEAD}{SA}[[stage]]\nmethod = \"si\"\nroots = 2"));
        assert!(e.contains("line 11") && e.contains("not a setting of si"), "{e}");
        let e = error(&format!("{HEAD}[[stage]]\nmethod = \"si\""));
        assert!(e.contains("line 5") && e.contains("there are neither"), "{e}");
        let e = error(&format!("{HEAD}{SA}[[stage]]\nmethod = \"si\"\n[[stage]]\nmethod = \"si\""));
        assert!(e.contains("line 11") && e.contains("there are neither"), "{e}");
        let e = error(&format!("{HEAD}[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\n[[stage]]\nmethod = \"si\""));
        assert!(e.contains("line 8") && e.contains("line 5") && e.contains("one root"), "{e}");
        // Two runs of one spin: accepted (the Hamiltonian between them).
        assert!(job_from(&parse(&format!("{HEAD}{SA}{SA}[[stage]]\nmethod = \"si\"")).unwrap()).is_ok());
        // Runs of different spins: accepted.
        const TRIPLET: &str = "[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\nroots = 3\nmultiplicity = 3\n";
        const SINGLET: &str = "[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\nroots = 2\nmultiplicity = 1\n";
        let (_, stages) = job_from(&parse(&format!("{HEAD}{TRIPLET}{SINGLET}[[stage]]\nmethod = \"si\"")).unwrap()).unwrap();
        assert!(matches!(stages[3], Stage::StateInteraction(_)));
        let e = error(&format!("{HEAD}{TRIPLET}[[stage]]\nmethod = \"casscf\"\ncas = [2, 2]\nmultiplicity = 1\n[[stage]]\nmethod = \"si\""));
        assert!(e.contains("different active spaces"), "{e}");

        // Runs from files: an si of files alone, as the job's only stage, or after a casscf of one root; the files
        // themselves are read when the job runs.
        const FILES: &str = "[[stage]]\nmethod = \"si\"\nenergies = \"sc-nevpt2\"\nruns = [\"t/Ni.pt2.h5\", \"s/Ni.pt2.h5\"]\n";
        let (_, stages) = job_from(&parse(&format!("[system]\nsystem = \"x.inp\"\n{FILES}")).unwrap()).unwrap();
        match &stages[0] {
            Stage::StateInteraction(p) => assert_eq!(p.runs, vec!["t/Ni.pt2.h5".to_string(), "s/Ni.pt2.h5".to_string()]),
            _ => panic!("expected si"),
        }
        assert!(job_from(&parse(&format!("{HEAD}[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\n[[stage]]\nmethod = \"si\"\nruns = [\"a.casscf.h5\"]")).unwrap()).is_ok());
        let e = error("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"si\"");
        assert!(e.contains("--runs") && e.contains("there are neither"), "{e}");
        let e = error(&format!("{HEAD}{SA}[[stage]]\nmethod = \"si\"\nruns = \"a.h5,,b.h5\""));
        assert!(e.contains("empty file name"), "{e}");
    }

    /// EJOB and HEFF: an si with `energies = "caspt2"` needs, after every casscf it takes and before the next, a caspt2
    /// of every root, and with "pc-nevpt2" or "sc-nevpt2" a nevpt2; without the key no such stage is needed.
    #[test]
    fn an_si_with_pt2_energies_needs_that_pt2_of_every_run() {
        const HEAD: &str = "[system]\nsystem = \"x.inp\"\neri-storage = \"stored\"\n[[stage]]\nmethod = \"scf\"\n";
        const TRIPLET: &str = "[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\nroots = 3\nmultiplicity = 3\n";
        const SINGLET: &str = "[[stage]]\nmethod = \"casscf\"\ncas = [4, 4]\nroots = 2\nmultiplicity = 1\n";
        const PT2: &str = "[[stage]]\nmethod = \"caspt2\"\n";
        const EJOB: &str = "[[stage]]\nmethod = \"si\"\nenergies = \"caspt2\"";
        let job = |text: String| job_from(&parse(&text).unwrap());
        let (_, stages) = job(format!("{HEAD}{TRIPLET}{PT2}{SINGLET}{PT2}{EJOB}")).unwrap();
        match &stages[5] {
            Stage::StateInteraction(p) => assert_eq!(p.energies, state_interaction::Energies::Caspt2),
            _ => panic!("expected si"),
        }
        // Every root named is every root.
        assert!(job(format!("{HEAD}{SINGLET}{PT2}roots = \"2,1\"\n{EJOB}")).is_ok());
        // Without the key, no caspt2 is needed.
        assert!(job(format!("{HEAD}{TRIPLET}{SINGLET}[[stage]]\nmethod = \"si\"")).is_ok());

        let error = |text: String| job(text).err().expect("an error");
        // The triplets' caspt2 is missing (the one there treats the singlets).
        let e = error(format!("{HEAD}{TRIPLET}{SINGLET}{PT2}{EJOB}"));
        assert!(e.contains("casscf at line 6") && e.contains("caspt2") && !e.contains("line 12 needs"), "{e}");
        // A caspt2 of one root of two.
        let e = error(format!("{HEAD}{SINGLET}{PT2}roots = \"1\"\n{EJOB}"));
        assert!(e.contains("every root"), "{e}");
        // A caspt2 from a file treats no stage's states.
        let e = error(format!("{HEAD}{SINGLET}{PT2}from = \"other.casscf.h5\"\n{EJOB}"));
        assert!(e.contains("needs a caspt2"), "{e}");
        let e = error(format!("{HEAD}{SINGLET}[[stage]]\nmethod = \"si\"\nenergies = \"nevpt2\""));
        assert!(e.contains("pc-nevpt2 or sc-nevpt2"), "{e}");

        // NEVPT2 energies need a nevpt2 stage after every run; a CASPT2 does not count.
        const NEVPT2: &str = "[[stage]]\nmethod = \"nevpt2\"\nmultistate = \"ms\"\n";
        const SC: &str = "[[stage]]\nmethod = \"si\"\nenergies = \"sc-nevpt2\"";
        let (_, stages) = job(format!("{HEAD}{TRIPLET}{NEVPT2}{SINGLET}{PT2}{NEVPT2}{SC}")).unwrap();
        match &stages[6] {
            Stage::StateInteraction(p) => assert_eq!(p.energies, state_interaction::Energies::ScNevpt2),
            _ => panic!("expected si"),
        }
        assert!(job(format!("{HEAD}{SINGLET}{NEVPT2}[[stage]]\nmethod = \"si\"\nenergies = \"pc-nevpt2\"")).is_ok());
        let e = error(format!("{HEAD}{TRIPLET}{PT2}{SINGLET}{NEVPT2}{SC}"));
        assert!(e.contains("casscf at line 6") && e.contains("needs a nevpt2") && !e.contains("casscf at line 13"), "{e}");
        // ... nor does a NEVPT2 for CASPT2 energies.
        let e = error(format!("{HEAD}{SINGLET}{NEVPT2}{EJOB}"));
        assert!(e.contains("needs a caspt2"), "{e}");
    }

    /// An mp2 stage takes its keys; first in a job it needs an orbital file, after an scf it takes that stage's.
    #[test]
    fn an_mp2_stage_takes_its_keys_and_needs_orbitals() {
        use orbitals::core::Frozen;
        use rspt2::mp2_stage::Mp2Parameters;
        let job = |text: &str| job_from(&parse(text).unwrap());
        let (_, stages) = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"scf\"\n[[stage]]\nmethod = \"mp2\"\nfrozen = \"atomic\"\nimaginary-shift = 0.1\n").unwrap();
        match &stages[1] {
            Stage::Mp2(p) => assert_eq!(*p, Mp2Parameters { frozen: Frozen::Atomic, imaginary_shift: 0.1, ..Mp2Parameters::default() }),
            _ => panic!("expected mp2"),
        }
        assert!(job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"mp2\"\nfrom = \"x.scf.h5\"\n").is_ok());
        let e = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"mp2\"\n").err().expect("an error");
        assert!(e.contains("mp2 needs --from"), "{e}");
        let e = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"mp2\"\nfrom = \"x.scf.h5\"\nipea = 0.25\n").err().expect("an error");
        assert!(e.contains("'ipea' is not a setting of mp2"), "{e}");
    }

    /// An nto stage takes its keys; first in a job it needs its file.
    #[test]
    fn an_nto_stage_takes_its_keys_and_first_needs_a_file() {
        let job = |text: &str| job_from(&parse(text).unwrap());
        let (_, stages) = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"nto\"\nfrom = \"x.states.h5\"\ninitial = 2\nstates = \"1,3-5\"\npairs = 2\nactive-weight = 0.9\nno-orbitals = true\n").unwrap();
        match &stages[0] {
            Stage::Nto(p) => {
                assert_eq!((p.from.as_deref(), p.initial, p.states.as_deref(), p.pairs, p.active_weight, p.orbitals), (Some("x.states.h5"), 2, Some(&[1, 3, 4, 5][..]), 2, 0.9, false));
            }
            _ => panic!("expected nto"),
        }
        let e = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"nto\"\n").err().expect("an error");
        assert!(e.contains("nto needs from"), "{e}");
        let e = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"nto\"\nfrom = \"x.states.h5\"\nstates = \"3-1\"\n").err().expect("an error");
        assert!(e.contains("not a state"), "{e}");
    }

    /// A response stage takes its keys (frequencies as an array) and needs an scf or casscf stage before it.
    #[test]
    fn a_response_stage_takes_its_keys_and_needs_an_scf_or_casscf_before_it() {
        use response::stage::ResponseParameters;
        let job = |text: &str| job_from(&parse(text).unwrap());
        let (_, stages) = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"scf\"\n[[stage]]\nmethod = \"response\"\nroots = 8\nfrequencies = [0.0, 0.0656]\nresidual = 1e-6\n").unwrap();
        match &stages[1] {
            Stage::Response(p) => assert_eq!(*p, ResponseParameters { roots: 8, frequencies: vec![0.0, 0.0656], convergence: Some(1e-6), ..ResponseParameters::default() }),
            _ => panic!("expected response"),
        }
        let e = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"response\"\n").err().expect("an error");
        assert!(e.contains("response takes the SCF or CASSCF"), "{e}");
        assert!(job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"scf\"\n[[stage]]\nmethod = \"casscf\"\ncas = [2, 2]\n[[stage]]\nmethod = \"response\"\n").is_ok());
        let e = job("[system]\nsystem = \"x.inp\"\n[[stage]]\nmethod = \"scf\"\n[[stage]]\nmethod = \"response\"\nfrequencies = [-0.1]\n").err().expect("an error");
        assert!(e.contains("not a frequency"), "{e}");
    }
}
