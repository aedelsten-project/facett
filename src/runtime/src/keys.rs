// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The options of a stage, the system's included, as a table of keys: one name, used on the command line as `--name`
// and in a job file as `name = ...`. A switch is bare on the command line (`--x2c`) and a boolean in a job file
// (`x2c = true`); every other key takes a value. The parsers look a key's kind up here, the stages set their fields
// from the text value (`"true"` or `"false"` for a switch), and `facett help` and the manual's option tables print the
// same tables.

/// What kind of value a key takes, for help and job-file checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyKind {
    /// A whole number.
    Integer,
    /// A real number.
    Number,
    /// Text: a name, a path, a list.
    Text,
    /// On or off: bare on the command line, a boolean in a job file.
    Switch,
}

/// One option: its name (`--name` on the command line, `name = ...` in a job file), what it takes, its default, and a
/// line of help.
#[derive(Debug, Clone, Copy)]
pub struct Key {
    /// The name.
    pub name: &'static str,
    /// What it takes.
    pub kind: KeyKind,
    /// Its default, as text.
    pub default: &'static str,
    /// A line of help.
    pub help: &'static str,
}

/// The key `name` in any of `tables`.
pub fn find(tables: &[&'static [Key]], name: &str) -> Option<&'static Key> {
    tables.iter().flat_map(|table| table.iter()).find(|key| key.name == name)
}

/// Walks command-line options (`--key value`, a switch `--key` alone), each key looked up in `tables`, and hands each
/// to `set` with its text value (`"true"` for a switch). Every unknown key, missing value and error of `set` is
/// collected; `what` names the options' owner in the error of an unknown key.
pub fn walk(args: &[String], tables: &[&'static [Key]], what: &str, mut set: impl FnMut(&str, &str) -> Result<(), String>) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let Some(name) = args[i].strip_prefix("--") else {
            errors.push(format!("unexpected argument '{}' (options are --key value, or --key for a switch)", args[i]));
            i += 1;
            continue;
        };
        let Some(key) = find(tables, name) else {
            errors.push(format!("--{name} is not an option of {what}"));
            i += 1;
            continue;
        };
        let value = if key.kind == KeyKind::Switch {
            i += 1;
            "true"
        } else {
            match args.get(i + 1) {
                Some(value) => {
                    i += 2;
                    value.as_str()
                }
                None => {
                    errors.push(format!("--{name} needs a value"));
                    i += 1;
                    continue;
                }
            }
        };
        if let Err(e) = set(name, value) {
            errors.push(e);
        }
    }
    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

/// A switch's text value (`"true"` or `"false"`) as a boolean; `key` names it in the error.
pub fn switch(key: &str, value: &str) -> Result<bool, String> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(format!("{key} is a switch: --{key} on the command line, {key} = true or false in a job file")),
    }
}

/// The value of a key that takes one of `allowed`, or an error naming them.
pub fn one_of<'a>(key: &str, value: &'a str, allowed: &[&str]) -> Result<&'a str, String> {
    if allowed.contains(&value) {
        Ok(value)
    } else {
        Err(format!("{key}: '{value}' is not {}", list(allowed)))
    }
}

/// `a`, `a or b`, `a, b or c`.
fn list(items: &[&str]) -> String {
    match items {
        [] => String::new(),
        [one] => one.to_string(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A switch takes true or false only; a value from a list names the list.
    #[test]
    fn switches_and_lists() {
        assert_eq!(switch("x2c", "true"), Ok(true));
        assert_eq!(switch("x2c", "false"), Ok(false));
        assert!(switch("x2c", "yes").unwrap_err().contains("--x2c"));
        assert_eq!(one_of("nucleus", "point", &["point", "gaussian"]), Ok("point"));
        assert_eq!(one_of("nucleus", "finite", &["point", "gaussian"]).unwrap_err(), "nucleus: 'finite' is not point or gaussian");
        const TABLE: &[Key] = &[Key { name: "a", kind: KeyKind::Switch, default: "off", help: "" }];
        assert_eq!(find(&[TABLE], "a").map(|k| k.kind), Some(KeyKind::Switch));
        assert!(find(&[TABLE], "b").is_none());
    }

    /// The walker takes a switch alone and every other key with its value, and collects every error.
    #[test]
    fn the_walker_takes_switches_bare() {
        const TABLE: &[Key] = &[
            Key { name: "on", kind: KeyKind::Switch, default: "off", help: "" },
            Key { name: "n", kind: KeyKind::Integer, default: "1", help: "" },
        ];
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<String>>();
        let mut seen = Vec::new();
        walk(&args(&["--on", "--n", "3"]), &[TABLE], "the test", |k, v| Ok(seen.push(format!("{k}={v}")))).unwrap();
        assert_eq!(seen, ["on=true", "n=3"]);
        let errors = walk(&args(&["--off", "x", "--n"]), &[TABLE], "the test", |_, _| Ok(())).unwrap_err();
        assert_eq!(errors, ["--off is not an option of the test", "unexpected argument 'x' (options are --key value, or --key for a switch)", "--n needs a value"]);
    }
}
