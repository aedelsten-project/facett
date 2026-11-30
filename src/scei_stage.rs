// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The embedding AIMP optimization (SCEI): the ions of a Geod project (`aimp-optimization` mode, one input and one
// xfield per Wyckoff site), each in the embedding of the others' AIMPs, made self-consistent. Per cycle, every ion
// being optimized gets its SCF in the AIMPs of the cycle before (Jacobi), and a new AIMP from its orbitals (the `scei`
// crate); the cycle converges on the ions' spherically averaged densities. A job of its own:
//
//   [system]                      the system flags every ion's SCF shares (x2c, nucleus, threads, memory, ...)
//   [[stage]]
//   method = "scei"
//   geod = "aimp_prep/Sr2TaInO6.toml"
//   [[site]]
//   site = "Sr0"                  the CIF site label of Geod's file names and AIMP labels
//   charge = 2
//   basis = "Sr.ANO-RCC"          run uncontracted
//
// Each cycle writes the AIMPs to a library file of its own in the working directory (where Ädelsten looks for one),
// the ions' inputs to the temporary directory; the converged AIMPs go to the library file Geod's labels name, under
// those labels with their last part `{project}-{site}`.
//
// Polarizable sites come from Geod: where it wrote `{project}_{site}.polarizable` (its `[polarization]`, from the
// polarizabilities an earlier run wrote), that file is the ion's polarizable embedding in every cycle, fixed. A run
// writes the sites' polarizabilities in turn (`polarization-basis`), for the next Geod run.

use std::path::{Path, PathBuf};

use orbitals::SpinOrbitals;
use scf::{SCFParameters, SCFResult};

use crate::cli::{ScfStart, SystemArgs};
use crate::job::{self, JobFile, Value};
use runtime::keys::{Key, KeyKind};
use crate::stages::{self, Start};
use crate::system::{self, Header, JobNeeds, SystemSetup};

/// The stage's defaults.
const MAX_CYCLES: usize = 40;
/// The fraction of an ion's new averaged density its next AIMP is made from, the rest its previous one: the cycle's
/// changes alternate in sign (ions answering their neighbours), and mixing damps that.
const DENSITY_MIXING: f64 = 0.7;
const MAX_MACROITERATIONS: usize = 5;
const TARGET_TOLERANCE: f64 = 1e-3;
/// Below 0.5 a scaled Huzinaga constant, lambda (-2 eps), no longer lifts a frozen orbital above zero (it lands at
/// eps (1 - 2 lambda)): the computed ion's electrons could fall into the neighbours' cores. The default lower bound
/// keeps a margin.
const PROJECTOR_SCALE_BOUNDS: (f64, f64) = (0.55, 1.5);
/// The change of a projector scale for the finite differences of the fit's Jacobian.
const PROJECTOR_SCALE_STEP: f64 = 0.05;
/// The largest change of a projector scale in one macroiteration.
const PROJECTOR_SCALE_MAX_CHANGE: f64 = 0.2;
/// A target is out of the fit's reach when a scale change of this much would not move its polarizability by the
/// tolerance.
const INSENSITIVE_STEP: f64 = 0.1;
const DENSITY_CONVERGENCE: f64 = 1e-5;
const FIT_RMSD: f64 = 1e-4;
/// The fewest even-tempered terms a job may ask for (the reduction's minimum).
const MIN_SERIES_TERMS: usize = 6;
const MAX_SERIES_TERMS: usize = 40;
/// The terms a site's series gains at a time when even its free fit stays above `fit_rmsd` at convergence.
const TERMS_STEP: usize = 5;
/// The ions' SCF threshold (its largest orbital-gradient element), unless the job sets one, as a fraction of the
/// density threshold. An SCF whose start is within its threshold returns the start unchanged, so the ions' densities
/// resolve changes of their environment only down to about half that threshold: it must lie well below the density
/// threshold the cycle converges on.
const ION_SCF_FRACTION: f64 = 2e-2;
/// The ions' SCF threshold above this fraction of the density threshold is warned of.
const ION_SCF_WARNING: f64 = 0.2;
/// An ion's density counts as settled once it changes by less than this many times the density threshold: from then on
/// its screened Coulomb exponents are kept, and only the coefficients refitted (linear, so the AIMP follows the density
/// continuously; re-optimized exponents move slightly every cycle and leave a noise floor near 1e-6 in the densities).
const SETTLED_FACTOR: f64 = 100.0;

/// An AIMP optimization as its job file gives it.
pub(crate) struct AimpJob {
    /// The `[system]` table as (key, value) pairs, applied anew for every ion's input.
    system_flags: Vec<(String, String)>,
    /// The stage's SCF settings as (key, value) pairs (the SCF keys of the `[[stage]]` table), for every ion's SCF.
    scf_flags: Vec<(String, String)>,
    geod: GeodProject,
    max_cycles: usize,
    density_convergence: f64,
    fit_rmsd: f64,
    keep_all_terms: bool,
    /// The terms of the well-tempered series every site's screened Coulomb fit starts from (the seed of its free fit).
    series_terms: usize,
    /// The most terms a site's series is raised to when even its free fit stays above `fit_rmsd` at convergence.
    max_series_terms: usize,
    /// The groups of ranks that compute ions side by side (`ion-groups`).
    ion_groups: usize,
    /// The fraction of an ion's new averaged density its AIMP is made from (`density-mixing`).
    density_mixing: f64,
    /// The contraction of the polarization bases, a value of the system's `contraction` (`polarization-contraction`).
    polarization_contraction: String,
    /// Whether the polarizabilities are computed with X2C (`polarization-x2c`; `None`: as the system). Bases for
    /// polarizabilities are rarely made for X2C, so a run may want its AIMPs relativistic and its polarizabilities not.
    polarization_x2c: Option<bool>,
    /// The most macroiterations of the projector scales' fit to `targets`.
    max_macroiterations: usize,
    /// Target polarizabilities (isotropic, a.u.) of sites, from `target-polarizabilities`: the projector scales are
    /// fitted until every target site's polarizability (with the neighbours' dipoles frozen: the ion's own response,
    /// which a polarizable embedding couples to its neighbours itself) matches its target within `target_tolerance`
    /// (relative).
    targets: Vec<(String, f64)>,
    target_tolerance: f64,
    /// The interval the projector scales stay in.
    projector_scale_bounds: (f64, f64),
    sites: Vec<SiteSpec>,
}

/// One Wyckoff site of the job (`[[site]]`).
pub(crate) struct SiteSpec {
    site: String,
    /// The ion's charge (its SCF's).
    charge: f64,
    /// The charge its AIMP is written with; the ion's by default.
    aimp_charge: Option<f64>,
    multiplicity: usize,
    /// The ion's basis label, run uncontracted (none for a fixed site).
    basis: Option<String>,
    /// With it, the site's static polarizability after convergence, in this basis.
    polarization_basis: Option<String>,
    /// Whether its projector scale may be fitted (off with `no-fit-projector-scale`: it stays 1).
    fit_projector_scale: bool,
    /// A library AIMP (any element) to start from; for a fixed site, its AIMP throughout.
    start: Option<String>,
    fixed: bool,
}

impl SiteSpec {
    fn aimp_charge(&self) -> f64 {
        self.aimp_charge.unwrap_or(self.charge)
    }
}

/// A Geod project in `aimp-optimization` mode: its directory and project name.
struct GeodProject {
    dir: PathBuf,
    project: String,
}

impl GeodProject {
    /// From Geod's TOML input: its top-level `mode` (which must be `aimp-optimization`) and `project`.
    fn read(path: &str) -> Result<GeodProject, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("the Geod input {path}: {e}"))?;
        let (mut mode, mut project) = (None, None);
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.starts_with('[') {
                break;
            }
            if let Some((key, value)) = line.split_once('=') {
                let value = value.trim().trim_matches('"').to_string();
                match key.trim() {
                    "mode" => mode = Some(value),
                    "project" => project = Some(value),
                    _ => {}
                }
            }
        }
        if mode.as_deref() != Some("aimp-optimization") {
            return Err(format!("the Geod input {path} is not in mode = \"aimp-optimization\""));
        }
        let project = project.unwrap_or_else(|| "project".to_string());
        // The project names the AIMP entries (`...ECP.{project}-{site}`): a label's parts are separated by points.
        if project.is_empty() || project.contains(|c: char| c == '.' || c == '/' || c.is_whitespace()) {
            return Err(format!("the Geod input {path}: the project \"{project}\" names the AIMP labels, so it cannot hold a point, a slash or a space"));
        }
        let dir = Path::new(path).parent().map(Path::to_path_buf).unwrap_or_default();
        Ok(GeodProject { dir, project })
    }

    fn file(&self, site: &str, extension: &str) -> PathBuf {
        self.dir.join(format!("{}_{site}.{extension}", self.project))
    }

    /// The site an AIMP label's last part names: `{site}`, or `{project}-{site}` as the written entries are named.
    fn site_of<'a>(&self, label: &'a str) -> &'a str {
        let name = label.trim_end_matches('.').rsplit('.').next().unwrap_or("");
        name.strip_prefix(self.project.as_str()).and_then(|rest| rest.strip_prefix('-')).unwrap_or(name)
    }

    /// The label a site's AIMP is written under: Geod's label with its last part `{project}-{site}`, so that the
    /// entries of several projects can share one library file.
    fn output_label(&self, geod_label: &str, site: &str) -> String {
        let label = geod_label.trim_end_matches('.');
        let stem = label.rsplit_once('.').map_or("", |(stem, _)| stem);
        format!("{stem}.{}-{site}", self.project)
    }
}

/// The scei stage's own settings, from its key table (`SceiSettings::KEYS`); the rest of the stage's keys are its ions'
/// SCF's.
pub(crate) struct SceiSettings {
    /// Geod's input (`geod`).
    geod: Option<String>,
    max_cycles: usize,
    density_convergence: f64,
    fit_rmsd: f64,
    keep_all_terms: bool,
    series_terms: usize,
    max_series_terms: usize,
    ion_groups: usize,
    density_mixing: f64,
    polarization_contraction: String,
    polarization_x2c: Option<bool>,
    max_macroiterations: usize,
    targets: Vec<(String, f64)>,
    target_tolerance: f64,
    projector_scale_bounds: (f64, f64),
}

impl Default for SceiSettings {
    fn default() -> Self {
        SceiSettings {
            geod: None,
            max_cycles: MAX_CYCLES,
            density_convergence: DENSITY_CONVERGENCE,
            fit_rmsd: FIT_RMSD,
            keep_all_terms: false,
            series_terms: scei::ScreenedCoulombSettings::default().series_terms,
            max_series_terms: MAX_SERIES_TERMS,
            ion_groups: 1,
            density_mixing: DENSITY_MIXING,
            polarization_contraction: "general".to_string(),
            polarization_x2c: None,
            max_macroiterations: MAX_MACROITERATIONS,
            targets: Vec::new(),
            target_tolerance: TARGET_TOLERANCE,
            projector_scale_bounds: PROJECTOR_SCALE_BOUNDS,
        }
    }
}

/// A whole number of at least 1, or an error naming `key`.
fn count(key: &str, value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if n >= 1 => Ok(n),
        _ => Err(format!("{key}: '{value}' is not a whole number of at least 1")),
    }
}

/// A number, or an error naming `key`.
fn number(key: &str, value: &str) -> Result<f64, String> {
    value.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| format!("{key}: '{value}' is not a number"))
}

impl SceiSettings {
    /// The scei stage's keys; besides them it takes every SCF key, for its ions' SCFs.
    pub(crate) const KEYS: &'static [Key] = &[
        Key { name: "geod", kind: KeyKind::Text, default: "required", help: "Geod's input (in mode aimp-optimization); its directory holds the project's files" },
        Key { name: "max-cycles", kind: KeyKind::Integer, default: "40", help: "SCEI cycles at most, all phases together" },
        Key { name: "max-density-change", kind: KeyKind::Number, default: "1e-5", help: "converged once no ion's spherically averaged density changes by more than this" },
        Key { name: "density-mixing", kind: KeyKind::Number, default: "0.7", help: "the fraction of an ion's new averaged density its next AIMP is made from, the rest its previous one (above 0, at most 1)" },
        Key { name: "fit-rmsd", kind: KeyKind::Number, default: "1e-4", help: "the screened Coulomb fit's target RMSD: a free fit is reduced to as few terms as keep it, and a site whose free fit misses it at convergence gets a longer series" },
        Key { name: "keep-all-terms", kind: KeyKind::Switch, default: "off", help: "the free fits keep all the series' terms (no reduction)" },
        Key { name: "series-terms", kind: KeyKind::Integer, default: "25", help: "the terms of the well-tempered series every site's fit starts from (at least 6)" },
        Key { name: "max-series-terms", kind: KeyKind::Integer, default: "40", help: "the most terms a site's series is raised to when even its free fit misses fit-rmsd at convergence" },
        Key { name: "ion-groups", kind: KeyKind::Integer, default: "1", help: "groups of ranks that compute ions side by side" },
        Key { name: "polarization-contraction", kind: KeyKind::Text, default: "general", help: "the contraction of the sites' polarization bases: general, segmented or primitive" },
        Key { name: "polarization-x2c", kind: KeyKind::Switch, default: "as the system", help: "the polarizabilities with X2C (true) or without (false), whatever the system's x2c" },
        Key { name: "target-polarizabilities", kind: KeyKind::Text, default: "none", help: "a file of target polarizabilities (the stage's <stem>.polarizabilities.toml format): the sites' projector scales are fitted until each target site's polarizability matches" },
        Key { name: "target-tolerance", kind: KeyKind::Number, default: "1e-3", help: "the relative tolerance of the targets" },
        Key { name: "projector-scale-bounds", kind: KeyKind::Text, default: "0.55,1.5", help: "low,high: the interval the projector scales stay in, 0.5 < low <= 1 <= high (in a job file also [low, high])" },
        Key { name: "max-macroiterations", kind: KeyKind::Integer, default: "5", help: "macroiterations of the projector scales' fit at most" },
    ];

    /// Sets one key from its text value (`"true"` or `"false"` for a switch). Unknown keys and bad values are errors.
    pub(crate) fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "geod" => self.geod = Some(value.to_string()),
            "max-cycles" => self.max_cycles = count(key, value)?,
            "max-density-change" => match number(key, value)? {
                v if v > 0.0 => self.density_convergence = v,
                _ => return Err("max-density-change is positive".to_string()),
            },
            "density-mixing" => match number(key, value)? {
                v if v > 0.0 && v <= 1.0 => self.density_mixing = v,
                _ => return Err("density-mixing lies in (0, 1]".to_string()),
            },
            "fit-rmsd" => match number(key, value)? {
                v if v > 0.0 => self.fit_rmsd = v,
                _ => return Err("fit-rmsd is positive".to_string()),
            },
            "keep-all-terms" => self.keep_all_terms = runtime::keys::switch(key, value)?,
            "series-terms" => match count(key, value)? {
                v if v >= MIN_SERIES_TERMS => self.series_terms = v,
                _ => return Err(format!("series-terms is at least {MIN_SERIES_TERMS}")),
            },
            "max-series-terms" => self.max_series_terms = count(key, value)?,
            "ion-groups" => self.ion_groups = count(key, value)?,
            "polarization-contraction" => {
                SystemArgs::default().set("contraction", value).map_err(|e| format!("polarization-contraction: {e}"))?;
                self.polarization_contraction = value.to_string();
            }
            "polarization-x2c" => self.polarization_x2c = Some(runtime::keys::switch(key, value)?),
            "target-polarizabilities" => self.targets = read_targets(value)?,
            "target-tolerance" => match number(key, value)? {
                v if v > 0.0 => self.target_tolerance = v,
                _ => return Err("target-tolerance is positive".to_string()),
            },
            "projector-scale-bounds" => {
                let bounds: Vec<f64> = value.split(',').map(|v| v.trim().parse::<f64>()).collect::<Result<_, _>>().map_err(|_| format!("projector-scale-bounds: '{value}' is not low,high"))?;
                match bounds[..] {
                    [low, high] if low > 0.5 && low <= 1.0 && high >= 1.0 => self.projector_scale_bounds = (low, high),
                    _ => return Err("projector-scale-bounds = [low, high], 0.5 < low <= 1 <= high".to_string()),
                }
            }
            "max-macroiterations" => self.max_macroiterations = count(key, value)?,
            _ => return Err(format!("'{key}' is not a setting of scei or of its SCF")),
        }
        Ok(())
    }
}

impl SiteSpec {
    /// The keys of a `[[site]]` table.
    pub(crate) const KEYS: &'static [Key] = &[
        Key { name: "site", kind: KeyKind::Text, default: "required", help: "the CIF site label, as in Geod's file names and AIMP labels" },
        Key { name: "charge", kind: KeyKind::Number, default: "required", help: "the ion's charge (its SCF's)" },
        Key { name: "aimp-charge", kind: KeyKind::Number, default: "charge", help: "the charge the site's AIMP is written with" },
        Key { name: "multiplicity", kind: KeyKind::Integer, default: "1", help: "the ion's spin multiplicity; above 1 its SCF is unrestricted" },
        Key { name: "basis", kind: KeyKind::Text, default: "required unless fixed", help: "the ion's basis label, run uncontracted" },
        Key { name: "start", kind: KeyKind::Text, default: "from ANO-RCC", help: "a library AIMP (any element) to start from; for a fixed site, its AIMP throughout" },
        Key { name: "fixed", kind: KeyKind::Switch, default: "off", help: "the site's AIMP is start throughout, never optimized" },
        Key { name: "polarization-basis", kind: KeyKind::Text, default: "none", help: "with it, the site's static polarizability after convergence, in this basis" },
        Key { name: "no-fit-projector-scale", kind: KeyKind::Switch, default: "off", help: "the site's projector scale stays 1 in the fit to the target polarizabilities" },
    ];

    /// A site with nothing set yet.
    fn empty() -> SiteSpec {
        SiteSpec { site: String::new(), charge: f64::NAN, aimp_charge: None, multiplicity: 1, basis: None, polarization_basis: None, fit_projector_scale: true, start: None, fixed: false }
    }

    /// Sets one key from its text value (`"true"` or `"false"` for a switch). Unknown keys and bad values are errors.
    fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "site" => self.site = value.to_string(),
            "charge" => self.charge = number(key, value)?,
            "aimp-charge" => self.aimp_charge = Some(number(key, value)?),
            "multiplicity" => self.multiplicity = count(key, value)?,
            "basis" => self.basis = Some(value.to_string()),
            "start" => self.start = Some(value.to_string()),
            "fixed" => self.fixed = runtime::keys::switch(key, value)?,
            "polarization-basis" => self.polarization_basis = Some(value.to_string()),
            "no-fit-projector-scale" => self.fit_projector_scale = !runtime::keys::switch(key, value)?,
            _ => return Err(format!("'{key}' is not a site setting")),
        }
        Ok(())
    }
}

/// The AIMP optimization of a job file (`job::is_scei`): its only stage, its sites, the system flags; errors name the
/// line.
pub(crate) fn job_from(file: &JobFile) -> Result<AimpJob, String> {
    let mut errors = Vec::new();
    let [stage] = file.stages.as_slice() else {
        return Err("an scei job has one [[stage]], the scei stage".to_string());
    };

    // [system]: flags as for any job, but the ions' files are Geod's.
    let mut system_flags = Vec::new();
    if let Some(table) = &file.system {
        let mut probe = SystemArgs::default();
        for entry in &table.entries {
            let (key, line) = (entry.key.as_str(), entry.line);
            match key {
                "system" | "multipoles" | "pe-potential" | "polarizable-sites" => {
                    errors.push(format!("line {line}: '{key}' is not set in an scei job: every ion's system file and multipoles are Geod's"));
                    continue;
                }
                "contraction" => {
                    errors.push(format!("line {line}: an scei job always runs its ions uncontracted; leave 'contraction' out"));
                    continue;
                }
                _ => {}
            }
            let result = match runtime::keys::find(&[SystemArgs::KEYS], key) {
                Some(k) => job::text_value(k, &entry.value).and_then(|value| probe.set(key, &value).map(|()| value)),
                None => Err(format!("'{key}' is not a system setting")),
            };
            match result {
                Ok(value) => system_flags.push((key.to_string(), value)),
                Err(e) => errors.push(format!("line {line}: {e}")),
            }
        }
        probe.check_job_consistency(&mut errors);
    }

    // The stage.
    let mut settings = SceiSettings::default();
    let mut scf_flags = Vec::new();
    for entry in stage.entries.iter().filter(|e| e.key != "method") {
        let (key, line) = (entry.key.as_str(), entry.line);
        let result = if matches!(key, "charge" | "multiplicity" | "unrestricted") {
            Err(format!("'{key}' is a site's, not the stage's: put it in its [[site]]"))
        } else if let Some(k) = runtime::keys::find(&[SceiSettings::KEYS], key) {
            job::text_value(k, &entry.value).and_then(|value| settings.set(key, &value))
        } else if let Some(k) = runtime::keys::find(&[SCFParameters::KEYS], key) {
            // Any other key is an SCF setting, as an scf stage takes it.
            job::text_value(k, &entry.value).and_then(|value| SCFParameters::default().set(key, &value).map(|()| scf_flags.push((key.to_string(), value))))
        } else {
            Err(format!("'{key}' is not a setting of scei or of its SCF"))
        };
        if let Err(e) = result {
            errors.push(format!("line {line}: {e}"));
        }
    }
    let SceiSettings { geod, max_cycles, density_convergence, fit_rmsd, keep_all_terms, series_terms, max_series_terms, ion_groups, density_mixing, polarization_contraction, polarization_x2c, max_macroiterations, targets, target_tolerance, projector_scale_bounds } = settings;
    if max_series_terms < series_terms {
        errors.push(format!("line {}: max-series-terms ({max_series_terms}) is below series-terms ({series_terms})", stage.line));
    }

    // The sites.
    let mut sites: Vec<SiteSpec> = Vec::new();
    for table in file.sites.iter() {
        let mut spec = SiteSpec::empty();
        for entry in table.entries.iter() {
            let result = match runtime::keys::find(&[SiteSpec::KEYS], &entry.key) {
                Some(k) => job::text_value(k, &entry.value).and_then(|value| spec.set(&entry.key, &value)),
                None => Err(format!("'{}' is not a site setting", entry.key)),
            };
            if let Err(e) = result {
                errors.push(format!("line {}: {e}", entry.line));
            }
        }
        let at = table.line;
        if spec.site.is_empty() {
            errors.push(format!("line {at}: a [[site]] needs site = \"<CIF site label>\""));
        } else if sites.iter().any(|s| s.site == spec.site) {
            errors.push(format!("line {at}: site {} is listed twice", spec.site));
        }
        if spec.charge.is_nan() {
            errors.push(format!("line {at}: site {} needs its charge", spec.site));
        } else if spec.aimp_charge() == 0.0 {
            errors.push(format!("line {at}: site {}: an AIMP of charge zero cannot be written", spec.site));
        }
        if spec.fixed && spec.start.is_none() {
            errors.push(format!("line {at}: the fixed site {} needs start = \"<library AIMP label>\", the AIMP it keeps", spec.site));
        }
        if spec.fixed && spec.polarization_basis.is_some() {
            errors.push(format!("line {at}: the fixed site {} has no ion of its own computed: no polarization-basis", spec.site));
        }
        if !spec.fixed && spec.basis.is_none() {
            errors.push(format!("line {at}: site {} needs the ion's basis, basis = \"<label>\"", spec.site));
        }
        sites.push(spec);
    }
    for (site, _) in targets.iter() {
        match sites.iter().find(|s| &s.site == site) {
            None => errors.push(format!("target-polarizabilities: site {site} has no [[site]]")),
            Some(spec) if spec.fixed => errors.push(format!("target-polarizabilities: site {site} is fixed: nothing of it is computed")),
            Some(spec) if spec.polarization_basis.is_none() => errors.push(format!("target-polarizabilities: site {site} needs its polarization-basis")),
            Some(_) => {}
        }
    }
    if sites.iter().all(|s| s.fixed) {
        errors.push("an scei job needs at least one [[site]] that is not fixed".to_string());
    }

    let geod = match geod {
        Some(path) => match GeodProject::read(&path) {
            Ok(project) => Some(project),
            Err(e) => {
                errors.push(e);
                None
            }
        },
        None => {
            errors.push(format!("line {}: the scei stage needs geod = \"<Geod's input .toml>\"", stage.line));
            None
        }
    };
    match geod {
        Some(geod) if errors.is_empty() => Ok(AimpJob { system_flags, scf_flags, geod, max_cycles, density_convergence, fit_rmsd, keep_all_terms, series_terms, max_series_terms, ion_groups, density_mixing, polarization_contraction, polarization_x2c, max_macroiterations, targets, target_tolerance, projector_scale_bounds, sites }),
        _ => Err(errors.join("\n")),
    }
}

/// The target polarizabilities of a file in the format the stage writes (`<stem>.polarizabilities.toml`): `[[site]]`
/// tables with `site` and `isotropic` (other keys are ignored).
fn read_targets(path: &str) -> Result<Vec<(String, f64)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("target-polarizabilities {path}: {e}"))?;
    let file = job::parse(&text).map_err(|e| format!("target-polarizabilities {path}, {e}"))?;
    let mut targets = Vec::new();
    for table in file.sites.iter() {
        let value = |key: &str| table.entries.iter().find(|e| e.key == key).map(|e| &e.value);
        let site = match value("site") {
            Some(Value::Str(s)) => s.clone(),
            _ => return Err(format!("target-polarizabilities {path}, line {}: a [[site]] needs site = \"<label>\"", table.line)),
        };
        let isotropic = match value("isotropic") {
            Some(Value::Float(x)) => *x,
            Some(Value::Int(i)) => *i as f64,
            _ => return Err(format!("target-polarizabilities {path}, line {}: site {site} needs isotropic = <a.u.>", table.line)),
        };
        if !(isotropic > 0.0) {
            return Err(format!("target-polarizabilities {path}: site {site}: the target is positive"));
        }
        targets.push((site, isotropic));
    }
    if targets.is_empty() {
        return Err(format!("target-polarizabilities {path}: no [[site]] with a target"));
    }
    Ok(targets)
}

/// One site's Geod input, ready to be written with other AIMP labels and the ion's basis.
struct Template {
    lines: Vec<String>,
    /// The QM atom's basis label line, and its element.
    qm_label: usize,
    element: String,
    /// The AIMP blocks' label lines, each with its site's index in the job.
    aimp_labels: Vec<(usize, usize)>,
    /// The lines of the QM block alone (the ion without its embedding), as a range of `lines`.
    qm_block: std::ops::Range<usize>,
    /// The QM atom's position, in bohr.
    position: [f64; 3],
}

impl Template {
    /// Geod's input of `site`: the first block the QM atom, the others the AIMP sites, each named by the last part of
    /// its label (`{element}.EMB-AIMP.author.0s.0s.ECP.{site}`, or `...ECP.{project}-{site}`). `labels` collects each
    /// site's Geod label.
    fn read(path: &Path, geod: &GeodProject, sites: &[SiteSpec], labels: &mut [Option<String>]) -> Result<Template, String> {
        let shown = path.display();
        let text = std::fs::read_to_string(path).map_err(|e| format!("Geod's input {shown}: {e}"))?;
        let lines: Vec<String> = text.lines().map(str::to_string).collect();
        let mut blocks = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            if lines[i].trim().eq_ignore_ascii_case("basis set") {
                let label = (i + 1..lines.len()).find(|&j| !lines[j].trim().is_empty()).ok_or_else(|| format!("{shown}: a Basis set block without a label"))?;
                let end = (label..lines.len()).find(|&j| lines[j].trim().to_lowercase().starts_with("end of basis")).ok_or_else(|| format!("{shown}: a Basis set block without its end"))?;
                blocks.push((i, label, end));
                i = end;
            }
            i += 1;
        }
        let Some(&(qm_start, qm_label, qm_end)) = blocks.first() else {
            return Err(format!("{shown}: no Basis set block"));
        };
        let element = lines[qm_label].trim().split('.').next().unwrap_or("").to_string();
        let mut aimp_labels = Vec::new();
        for &(_, label_line, _) in blocks.iter().skip(1) {
            let label = lines[label_line].trim();
            let name = geod.site_of(label);
            let index = sites.iter().position(|s| s.site == name).ok_or_else(|| format!("{shown}: the AIMP {label} belongs to site {name}, which the job has no [[site]] for"))?;
            match &labels[index] {
                Some(known) if known != label => return Err(format!("site {name} has two AIMP labels in Geod's inputs: {known} and {label}")),
                _ => labels[index] = Some(label.to_string()),
            }
            aimp_labels.push((label_line, index));
        }
        // The QM atom: the line after the label (`label x y z [Angstrom]`; bohr unless said otherwise).
        let atom: Vec<&str> = lines.get(qm_label + 1).map(|l| l.split_whitespace().collect()).unwrap_or_default();
        let coordinate = |k: usize| atom.get(k).and_then(|v| v.parse::<f64>().ok()).ok_or_else(|| format!("{shown}: no position on the QM atom's line"));
        let scale = if atom.get(4).is_some_and(|unit| unit.to_lowercase().starts_with("ang")) { constants::ANGSTROM2AU } else { 1.0 };
        let position = [coordinate(1)? * scale, coordinate(2)? * scale, coordinate(3)? * scale];
        Ok(Template { lines, qm_label, element, aimp_labels, qm_block: qm_start..qm_end + 1, position })
    }

    /// The input with the QM atom in `basis` and each AIMP site's label from `label_of`.
    fn input(&self, basis: &str, label_of: &dyn Fn(usize) -> String) -> String {
        let mut lines = self.lines.clone();
        lines[self.qm_label] = format!("    {basis}");
        for &(line, site) in self.aimp_labels.iter() {
            lines[line] = format!("    {}", label_of(site));
        }
        lines.join("\n") + "\n"
    }

    /// The QM atom alone, in `basis`.
    fn ion_alone(&self, basis: &str) -> String {
        let mut lines: Vec<String> = self.lines[self.qm_block.clone()].to_vec();
        lines[self.qm_label - self.qm_block.start] = format!("    {basis}");
        lines.join("\n") + "\n"
    }
}

impl AimpJob {
    /// The system arguments of one ion's SCF: the job's `[system]` flags, the ion's input and Geod's xfield.
    fn system_args(&self, file: &Path, xfield: Option<&Path>) -> SystemArgs {
        let mut args = SystemArgs::default();
        for (key, value) in self.system_flags.iter() {
            args.set(key, value).expect("checked when the job was read");
        }
        args.file = file.to_string_lossy().into_owned();
        args.xfield = xfield.map(|x| x.to_string_lossy().into_owned());
        args
    }

    /// The SCF of a site's ion: the stage's SCF settings, its charge and multiplicity (unrestricted above 1).
    fn scf_parameters(&self, site: &SiteSpec) -> SCFParameters {
        let mut params = SCFParameters::default();
        for (key, value) in self.scf_flags.iter() {
            params.set(key, value).expect("checked when the job was read");
        }
        let mut own = vec![("charge", site.charge.to_string())];
        if self.scf_convergence().is_none() {
            own.push(("max-orbital-gradient", format!("{:e}", self.density_convergence * ION_SCF_FRACTION)));
        }
        if site.multiplicity > 1 {
            own.extend([("multiplicity", site.multiplicity.to_string()), ("unrestricted", "true".to_string())]);
        }
        for (key, value) in own {
            params.set(key, &value).expect("the SCF's own settings");
        }
        params
    }
}

impl AimpJob {
    /// The ions' SCF threshold if the job sets one (`max-orbital-gradient`).
    fn scf_convergence(&self) -> Option<f64> {
        self.scf_flags.iter().find(|(key, _)| key == "max-orbital-gradient").and_then(|(_, value)| value.parse().ok())
    }
}

/// This run's tag in its file names, the same on every rank: world rank 0's process and the run's number in it (runs
/// in one process do not share files). Collective over every rank.
fn run_tag() -> Result<String, String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static RUNS: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static RUN: usize = RUNS.fetch_add(1, Ordering::Relaxed);
    }
    let mut tag = [std::process::id() as f64, RUN.with(|run| *run) as f64];
    runtime::communicator::full_world().broadcast(&mut tag, 0).map_err(|e| e.to_string())?;
    Ok(format!("{}-{}", tag[0] as u64, tag[1] as u64))
}

/// The library file the cycles write their AIMPs to, in the working directory; removed when dropped.
struct CycleLibrary {
    name: String,
    path: PathBuf,
}

impl CycleLibrary {
    fn new(tag: &str) -> Result<CycleLibrary, String> {
        let name = format!("SCEI-{tag}");
        let path = std::env::current_dir().map_err(|e| e.to_string())?.join(&name);
        Ok(CycleLibrary { name, path })
    }

    fn label(&self, element: &str, site: &str) -> String {
        format!("{element}.{}.scei.0s.0s.ECP.{site}", self.name)
    }

    /// Writes the entries (world rank 0 writes; every rank waits for it).
    fn write(&self, text: &str) -> Result<(), String> {
        if runtime::communicator::is_root() {
            std::fs::write(&self.path, text).map_err(|e| format!("the cycle's AIMP library {}: {e}", self.path.display()))?;
        }
        runtime::communicator::full_world().barrier().map_err(|e| e.to_string())
    }
}

impl Drop for CycleLibrary {
    fn drop(&mut self) {
        if runtime::communicator::is_root() {
            std::fs::remove_file(&self.path).ok();
        }
    }
}

/// A site being optimized, over the cycles.
struct Ion {
    site: usize,
    template: Template,
    xfield: PathBuf,
    /// Its current AIMP (none before the first fit when it starts from a library label).
    aimp: Option<scei::Aimp>,
    /// Whether `aimp`'s screened Coulomb terms are a fit of this run (and so a warm start for the next).
    fitted: bool,
    /// Its last well-tempered series, fitted while its density still moved: the warm start of the next and the seed of
    /// its free fits.
    series: Option<scei::ScreenedCoulomb>,
    /// Whether its density has settled: its next fit is the free one, reduced (`reduce_next`); after that its exponents
    /// are kept and only the coefficients refitted (`exponents_fixed`).
    reduce_next: bool,
    exponents_fixed: bool,
    /// The electrons rounded away from its shells in its last fit (`scei::IonAimp::rounded`).
    rounded: f64,
    /// Geod's polarizable sites of its embedding (`{project}_{site}.polarizable`), if it wrote them.
    polarizable: Option<PathBuf>,
    /// The scale of its AIMP's projection constants, lambda (-2 eps), as its AIMP is written (1 unless fitted).
    lambda: f64,
    /// The terms of its well-tempered series.
    terms: usize,
    start: Option<Start>,
    density: Option<scei::SphericalDensity>,
    energy: Option<f64>,
}

/// What one ion's SCF of a cycle gave.
struct IonOutcome {
    aimp: scei::Aimp,
    /// The well-tempered series of this cycle, when the fit made one.
    series: Option<scei::ScreenedCoulomb>,
    rounded: f64,
    /// The largest change of its averaged density from the cycle before (none in its first).
    change: Option<f64>,
    /// Its basis' highest l, plus one.
    n_l: usize,
    density: scei::SphericalDensity,
    energy: f64,
    start: Start,
}

/// Runs the job: the starts, the cycles, the final AIMPs and their reconvergence, the library file.
pub(crate) fn run(job: AimpJob, bib: &Path) -> Result<(), String> {
    report::section("AIMP optimization (SCEI)");
    report::kv("Geod project", format!("{} in {}", job.geod.project, job.geod.dir.display()));
    report::kv("Convergence", format!("largest change of an ion's averaged density below {:e}", job.density_convergence));
    report::kv("Cycles", format!("at most {}", job.max_cycles));
    report::kv("Density mixing", format!("{:.2} of the new averaged density, {:.2} of the previous", job.density_mixing, 1.0 - job.density_mixing));
    report::kv(
        "Screened Coulomb",
        format!(
            "a well-tempered series of {} terms while a site's density moves; then free exponents{}, the series raised by {TERMS_STEP} up to {} where they miss an RMSD of {:e}",
            job.series_terms,
            if job.keep_all_terms { "" } else { ", reduced to as few terms as keep that RMSD" },
            job.max_series_terms,
            job.fit_rmsd
        ),
    );
    let scf_convergence = job.scf_convergence().unwrap_or(job.density_convergence * ION_SCF_FRACTION);
    report::kv("Ions' SCF convergence", format!("{scf_convergence:.1e}"));
    if scf_convergence > ION_SCF_WARNING * job.density_convergence {
        report::warn(format!(
            "the ions' SCF converge to {scf_convergence:e}, not well below the density threshold {:e}: an ion's density does not register \
             changes of its environment below about the SCF threshold, and the cycle may stop early",
            job.density_convergence
        ));
    }

    // Every site's Geod label, as the inputs name it.
    let mut geod_labels: Vec<Option<String>> = vec![None; job.sites.len()];
    let mut ions = Vec::new();
    for (index, spec) in job.sites.iter().enumerate() {
        if spec.fixed {
            continue;
        }
        let template = Template::read(&job.geod.file(&spec.site, "inp"), &job.geod, &job.sites, &mut geod_labels)?;
        let xfield = job.geod.file(&spec.site, "xfield");
        if !xfield.exists() {
            return Err(format!("Geod's xfield {} is missing", xfield.display()));
        }
        let polarizable = Some(job.geod.file(&spec.site, "polarizable")).filter(|path| path.exists());
        ions.push(Ion { site: index, template, xfield, aimp: None, fitted: false, series: None, reduce_next: false, exponents_fixed: false, rounded: 0.0, polarizable, lambda: 1.0, terms: job.series_terms, start: None, density: None, energy: None });
    }
    // Geod writes the polarizable sites for every site of a run or for none: some missing means another run's files.
    let with_sites: Vec<&str> = ions.iter().filter(|ion| ion.polarizable.is_some()).map(|ion| job.sites[ion.site].site.as_str()).collect();
    if !with_sites.is_empty() && with_sites.len() < ions.len() {
        let without: Vec<&str> = ions.iter().filter(|ion| ion.polarizable.is_none()).map(|ion| job.sites[ion.site].site.as_str()).collect();
        return Err(format!("Geod's polarizable sites are there for {} but not for {}: rerun Geod with [polarization]", with_sites.join(", "), without.join(", ")));
    }
    report::kv(
        "Polarizable sites",
        if with_sites.is_empty() { "none (Geod wrote no .polarizable files)".to_string() } else { format!("Geod's, fixed: {}", job.geod.file("{site}", "polarizable").display()) },
    );
    for spec in job.sites.iter() {
        let what = match (&spec.start, spec.fixed) {
            (Some(start), true) => format!("fixed: {start}"),
            (Some(start), false) => format!("charge {}, multiplicity {}, {}, from {start}", spec.charge, spec.multiplicity, spec.basis.as_deref().unwrap_or("")),
            (None, _) => format!("charge {}, multiplicity {}, {}, from ANO-RCC", spec.charge, spec.multiplicity, spec.basis.as_deref().unwrap_or("")),
        };
        report::kv(&format!("Site {}", spec.site), what);
    }

    let tag = run_tag()?;
    let groups = Groups::new(&job, &ions, &tag)?;
    if groups.count > 1 {
        let ranks = runtime::communicator::full_world().size();
        let of_group = |g: usize| ions.iter().enumerate().filter(|(i, _)| groups.owner[*i] == g).map(|(_, ion)| job.sites[ion.site].site.as_str()).collect::<Vec<_>>().join(", ");
        report::kv("Ion groups", format!("{} of {ranks} ranks", groups.count));
        for g in 0..groups.count {
            report::kv(&format!("  Group {}", g + 1), of_group(g));
        }
    }

    let mut settings = scei::ScreenedCoulombSettings::default();
    settings.reduction.rmsd_threshold = job.fit_rmsd;
    let fit = scei::ScreenedCoulombFit::new(settings);
    let library = CycleLibrary::new(&tag)?;

    // The ANO-RCC starts, each on its group, then on every rank.
    let mut starts: Vec<Option<Result<scei::Aimp, String>>> = Vec::with_capacity(ions.len());
    for (i, ion) in ions.iter().enumerate() {
        let spec = &job.sites[ion.site];
        starts.push((spec.start.is_none() && groups.is_mine(i)).then(|| ano_start(&job, spec, &ion.template, &fit, &groups, &tag)));
    }
    agree(&groups, &starts)?;
    for (i, start) in starts.into_iter().enumerate() {
        if job.sites[ions[i].site].start.is_none() {
            let numbers = groups.share(i, start.map(|r| r.expect("agreed").to_numbers()))?;
            ions[i].aimp = Some(scei::Aimp::from_numbers(&numbers));
        }
    }

    let ctx = Run { job: &job, groups: &groups, tag: &tag, fit: &fit, library: &library };
    let mut cycles = Cycles { done: 0, check_from: 2, final_fits: false };
    let converged = if !job.targets.is_empty() { macroiterations(&ctx, &mut ions, &mut cycles)? } else { run_cycles(&ctx, &mut ions, &mut cycles, true)? };
    if !converged {
        report::warn(format!("the AIMPs did not converge in {} cycles: the library holds those of the last cycle", job.max_cycles));
        if !cycles.final_fits {
            share_final_aimps(&job, &mut ions, &groups, &fit, false)?;
        }
    }
    for ion in ions.iter() {
        let rmsd = ion.aimp.as_ref().map_or(0.0, |a| a.screened_coulomb.rmsd);
        if rmsd > job.fit_rmsd {
            report::warn(format!(
                "site {}: its final screened Coulomb fit has an RMSD of {rmsd:.2e} with {} terms, above fit-rmsd {:e}",
                job.sites[ion.site].site,
                ion.aimp.as_ref().map_or(0, |a| a.screened_coulomb.exponents.len()),
                job.fit_rmsd
            ));
        }
    }

    write_output_library(&job, &ions, &geod_labels, converged)?;
    if job.sites.iter().any(|spec| spec.polarization_basis.is_some()) {
        if converged {
            let polarizabilities = compute_polarizabilities(&ctx, &ions)?;
            report_polarizabilities("Site polarizabilities", &job, &ions, &polarizabilities);
            write_polarizabilities(&job, &ions, &polarizabilities, bib)?;
        } else {
            report::warn("the AIMPs did not converge: no site polarizabilities".to_string());
        }
    }
    drop(library);
    report::print_timing_breakdown()?;
    report::print_references(bib);
    report::print_warning_summary();
    Ok(())
}

/// What the cycles of a run share.
struct Run<'a> {
    job: &'a AimpJob,
    groups: &'a Groups,
    tag: &'a str,
    fit: &'a scei::ScreenedCoulombFit,
    library: &'a CycleLibrary,
}

/// The cycles' count and convergence state, carried from one phase to the next.
struct Cycles {
    done: usize,
    /// The first cycle whose densities may count as converged: the second, and after the AIMPs' fits or the embedding
    /// change (more terms, the final fits, new polarizabilities), the second cycle after (the cycle that makes them,
    /// then one in which every ion sees them).
    check_from: usize,
    /// Whether every site has its final AIMP (free exponents, reduced unless keep-all-terms).
    final_fits: bool,
}

/// Cycles until the densities converge (true) or `max-cycles` are done in all. With `with_final_fits`, at the first
/// convergence every site takes its final AIMP and the cycles go on until they converge with it.
fn run_cycles(ctx: &Run, ions: &mut [Ion], cycles: &mut Cycles, with_final_fits: bool) -> Result<bool, String> {
    let (job, groups, fit) = (ctx.job, ctx.groups, ctx.fit);
    // With one group, each ion's row as it is done; with several, the rows once all groups are done.
    let stream = groups.count == 1;
    while cycles.done < job.max_cycles {
        let cycle = cycles.done + 1;
        cycles.done = cycle;
        write_cycle_library(ctx.library, job, ions)?;
        let labels = cycle_labels(ctx.library, job, ions);
        let label_of = |site: usize| labels[site].clone();
        report::section(&format!("SCEI cycle {cycle}"));
        print_table_header();
        let mut outcomes: Vec<Option<Result<IonOutcome, String>>> = Vec::with_capacity(ions.len());
        let mut shared: Vec<Option<Shared>> = (0..ions.len()).map(|_| None).collect();
        for (i, ion) in ions.iter().enumerate() {
            let outcome = groups.is_mine(i).then(|| compute_outcome(job, ion, &label_of, groups, ctx.tag, cycle, fit));
            outcomes.push(outcome);
            if stream {
                agree(groups, &outcomes[i..=i])?;
                shared[i] = Some(share_outcome(groups, i, outcomes[i].as_ref())?);
                print_shared(job, ion, shared[i].as_ref().expect("shared"));
            }
        }
        if !stream {
            agree(groups, &outcomes)?;
            for (i, ion) in ions.iter().enumerate() {
                shared[i] = Some(share_outcome(groups, i, outcomes[i].as_ref())?);
                print_shared(job, ion, shared[i].as_ref().expect("shared"));
            }
        }
        if cycle == 1 {
            report::kv(
                "Non-spherical part",
                "electrons of the averaged density outside its whole shells: the ion's deformation in its site, which a spherical AIMP drops; a more flexible (diffuse) basis describes, and shows, more of it",
            );
            for (ion, shared) in ions.iter().zip(shared.iter()) {
                let shared = shared.as_ref().expect("shared");
                report::kv(&format!("  {}", job.sites[ion.site].site), format!("{:.3} electrons outside whole shells, rounded away", shared.rounded));
                let empty: Vec<String> = (0..shared.n_l).filter(|l| !shared.aimp.shells.iter().any(|shell| shell.l == *l)).map(|l| l.to_string()).collect();
                if !empty.is_empty() {
                    report::warn(format!(
                        "site {}: the basis has functions of l = {} without occupied shells; they cost every SCF of the ion and do not enter its AIMP",
                        job.sites[ion.site].site,
                        empty.join(", ")
                    ));
                }
            }
        }
        // Jacobi: every ion's new AIMP only once all ions are done.
        let mut largest: Option<f64> = Some(0.0);
        for ((ion, outcome), shared) in ions.iter_mut().zip(outcomes).zip(shared) {
            let shared = shared.expect("shared");
            largest = match (largest, shared.change) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            };
            ion.aimp = Some(shared.aimp);
            ion.fitted = true;
            ion.rounded = shared.rounded;
            ion.energy = Some(shared.energy);
            if let Some(Ok(outcome)) = outcome {
                if outcome.series.is_some() {
                    ion.series = outcome.series;
                }
                ion.density = Some(outcome.density);
                ion.start = Some(outcome.start);
            }
            if ion.reduce_next {
                ion.reduce_next = false;
                ion.exponents_fixed = true;
            } else if !ion.exponents_fixed && shared.change.is_some_and(|c| c < SETTLED_FACTOR * job.density_convergence) {
                ion.reduce_next = true;
            }
        }
        if let Some(largest) = largest {
            report::kv("Largest density change", format!("{largest:.3e}"));
            if largest < job.density_convergence && cycle >= cycles.check_from {
                if cycles.final_fits || !with_final_fits {
                    let with = if cycles.final_fits { ", with the final AIMPs" } else { "" };
                    report::kv("Converged", format!("after {cycle} cycles{with}"));
                    return Ok(true);
                }
                // Converged. Every site's final AIMP: its series refitted to the converged shells, free exponents
                // from it, reduced unless keep-all-terms; the series raised where even that misses fit-rmsd (on the
                // same shells, so no cycle in between). Made on the ion's group.
                share_final_aimps(job, ions, groups, fit, true)?;
                cycles.check_from = cycle + 2;
                cycles.final_fits = true;
                report::kv("Converged; final AIMPs", "reconverging with them");
            }
        }
    }
    Ok(false)
}

/// The SCEI in macroiterations, the projector scales fitted to target polarizabilities (`target-polarizabilities`):
/// the cycles converged as without them, then in turn every site's polarizabilities in the converged embedding (Geod's
/// polarizable sites, if any, frozen), a step of the projector scales and the cycles converged again, until the
/// targets are met or `max-macroiterations` are done.
fn macroiterations(ctx: &Run, ions: &mut [Ion], cycles: &mut Cycles) -> Result<bool, String> {
    let job = ctx.job;
    if !run_cycles(ctx, ions, cycles, false)? {
        return Ok(false);
    }
    let targets: Vec<Option<f64>> = ions.iter().map(|ion| job.targets.iter().find(|(site, _)| *site == job.sites[ion.site].site).map(|(_, t)| *t)).collect();
    let mut fit = ScaleFit::default();
    for macroiteration in 1..=job.max_macroiterations {
        let polarizabilities = compute_polarizabilities(ctx, ions)?;
        report_polarizabilities(&format!("Macroiteration {macroiteration}: site polarizabilities"), job, ions, &polarizabilities);
        let frozen: Vec<Option<f64>> = polarizabilities.iter().map(|p| p.as_ref().map(|p| isotropic_mean(&p.frozen))).collect();
        if report_fit(job, ions, &targets, &frozen) < job.target_tolerance {
            report::kv("Macroiterations converged", format!("after {macroiteration}"));
            break;
        }
        if macroiteration == job.max_macroiterations {
            report::warn(format!("the macroiterations did not converge in {}", job.max_macroiterations));
            break;
        }
        step_projector_scales(ctx, ions, &targets, &frozen, &mut fit)?;
        report::section(&format!("Macroiteration {macroiteration}: the cycles again"));
        cycles.check_from = cycles.done + 2;
        if !run_cycles(ctx, ions, cycles, false)? {
            return Ok(false);
        }
    }
    report::section("The final AIMPs, in the macroiterations' embedding");
    cycles.check_from = cycles.done + 2;
    run_cycles(ctx, ions, cycles, true)
}

/// The fit of the projector scales across macroiterations: its Jacobian (the target sites' polarizabilities against
/// every site's scale) and the scales and deviations of its last step, for Broyden's update.
#[derive(Default)]
struct ScaleFit {
    jacobian: Option<aedelsten::arrays::matrix::Matrix<f64>>,
    last: Option<(Vec<f64>, Vec<f64>)>,
    /// The ions whose targets the scales cannot reach (warned of once).
    insensitive: Vec<usize>,
    /// The ions whose scales have stopped at a bound (warned of once).
    at_bound: Vec<usize>,
    /// Whether the underdetermined fit has been warned of.
    warned_underdetermined: bool,
}

/// Every site's projector scale and, for the target sites, polarizability, target and relative deviation; returns the
/// largest deviation.
fn report_fit(job: &AimpJob, ions: &[Ion], targets: &[Option<f64>], alphas: &[Option<f64>]) -> f64 {
    report::say!("  {:<10} {:>10} {:>12} {:>12} {:>12}", "Site", "scale", "alpha", "target", "deviation");
    let mut largest = 0.0_f64;
    for ((ion, target), alpha) in ions.iter().zip(targets.iter()).zip(alphas.iter()) {
        let site = &job.sites[ion.site].site;
        match (target, alpha) {
            (Some(target), Some(alpha)) => {
                let deviation = (alpha - target) / target;
                largest = largest.max(deviation.abs());
                report::say!("  {site:<10} {:>10.4} {alpha:>12.6} {target:>12.6} {deviation:>12.3e}", ion.lambda);
            }
            _ => report::say!("  {site:<10} {:>10.4}", ion.lambda),
        }
    }
    report::kv("Largest deviation from a target", format!("{largest:.3e} (relative)"));
    largest
}

/// One step of the projector scales towards the targets: every site's scale is an unknown, every target site's
/// polarizability an equation, and a site's polarizability depends mostly on its neighbours' scales. The Jacobian is
/// made once by finite differences in the current embedding (each scale moved by `PROJECTOR_SCALE_STEP`, the
/// densities kept), then updated by Broyden's rule; the step is its least-squares solution of least norm, limited to
/// `PROJECTOR_SCALE_MAX_CHANGE` per scale (the whole step shrunk) and kept within the bounds (with a warning at one).
/// Only the scales of sites without `no-fit-projector-scale` move.
fn step_projector_scales(ctx: &Run, ions: &mut [Ion], targets: &[Option<f64>], alphas: &[Option<f64>], fit: &mut ScaleFit) -> Result<(), String> {
    use aedelsten::arrays::matrix::{Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};
    let job = ctx.job;
    let (low, high) = job.projector_scale_bounds;
    let rows: Vec<usize> = (0..ions.len()).filter(|&i| targets[i].is_some()).collect();
    let deviation: Vec<f64> = rows.iter().map(|&i| alphas[i].expect("a target site's polarizability") - targets[i].expect("a target")).collect();
    let scales: Vec<f64> = ions.iter().map(|ion| ion.lambda).collect();
    match (&mut fit.jacobian, &fit.last) {
        (Some(jacobian), Some((last_scales, last_deviation))) => {
            // Broyden: J += (dr - J ds) ds^T / (ds^T ds).
            let ds: Vec<f64> = scales.iter().zip(last_scales.iter()).map(|(a, b)| a - b).collect();
            let norm = ds.iter().map(|d| d * d).sum::<f64>();
            if norm > 0.0 {
                for (row, (dr, _)) in deviation.iter().zip(last_deviation.iter()).map(|(a, b)| a - b).zip(rows.iter()).enumerate() {
                    let predicted: f64 = (0..scales.len()).map(|j| jacobian[(row, j)] * ds[j]).sum();
                    for (j, d) in ds.iter().enumerate() {
                        if job.sites[ions[j].site].fit_projector_scale {
                            jacobian[(row, j)] += (dr - predicted) * d / norm;
                        }
                    }
                }
            }
        }
        _ => {
            let free = ions.iter().filter(|ion| job.sites[ion.site].fit_projector_scale).count();
            report::kv("Projector scales", format!("the fit's Jacobian by finite differences ({free} polarizability rounds)"));
            let mut jacobian = Matrix::<f64>::new(rows.len(), scales.len());
            for j in 0..scales.len() {
                // A scale that is not fitted keeps a zero column: the step leaves it alone.
                if !job.sites[ions[j].site].fit_projector_scale {
                    continue;
                }
                let step = if scales[j] - PROJECTOR_SCALE_STEP >= low { -PROJECTOR_SCALE_STEP } else { PROJECTOR_SCALE_STEP };
                ions[j].lambda = scales[j] + step;
                let moved = compute_polarizabilities(ctx, ions);
                ions[j].lambda = scales[j];
                let moved = moved?;
                for (row, &i) in rows.iter().enumerate() {
                    let alpha = moved[i].as_ref().map(|p| isotropic_mean(&p.frozen)).expect("a target site's polarizability");
                    jacobian[(row, j)] = (alpha - alphas[i].expect("a target site's polarizability")) / step;
                }
            }
            fit.jacobian = Some(jacobian);
        }
    }
    // A target that a scale change of `INSENSITIVE_STEP` would not move by the tolerance cannot be reached: it is left
    // out of the step (its row zeroed), with a warning.
    let jacobian = fit.jacobian.as_mut().expect("made above");
    let mut fitted = 0;
    for (row, &i) in rows.iter().enumerate() {
        let target = targets[i].expect("a target");
        let reach = (0..scales.len()).map(|j| jacobian[(row, j)].abs()).fold(0.0_f64, f64::max) * INSENSITIVE_STEP;
        if reach < job.target_tolerance * target {
            if !fit.insensitive.contains(&i) {
                report::warn(format!(
                    "site {}: its polarizability barely depends on the projector scales (a change of {INSENSITIVE_STEP} moves it by {reach:.2e} a.u.): \
                     its target is left out of the fit (a compact ion, or a polarization basis without diffuse functions)",
                    job.sites[ions[i].site].site
                ));
                fit.insensitive.push(i);
            }
            for j in 0..scales.len() {
                jacobian[(row, j)] = 0.0;
            }
        } else {
            fitted += 1;
        }
    }
    if fitted == 0 {
        return Ok(());
    }
    let free = ions.iter().filter(|ion| job.sites[ion.site].fit_projector_scale).count();
    if free > fitted && !fit.warned_underdetermined {
        report::warn(format!(
            "{free} projector scales are fitted to {fitted} reachable targets: the fit is underdetermined, and its step of least norm divides the \
             softening between the scales by their sensitivities; no-fit-projector-scale on a site keeps its scale at 1"
        ));
        fit.warned_underdetermined = true;
    }
    let jacobian = fit.jacobian.as_ref().expect("made above");
    // The step of least norm: -(J^T J)^+ J^T r (rows left out are zero).
    let jt = jacobian.transpose();
    let normal = jt.matmul(jacobian).symmetric_pseudo_inverse(1e-10);
    let mut residual = Matrix::<f64>::new(rows.len(), 1);
    residual.get_data_mut().copy_from_slice(&deviation);
    let step = normal.matmul(&jt.matmul(&residual));
    fit.last = Some((scales.clone(), deviation));
    // The whole step shrunk until no scale changes by more than the limit (its direction kept), then each scale within
    // the bounds.
    let largest = step.get_data().iter().fold(0.0_f64, |m, c| m.max(c.abs()));
    let shrink = if largest > PROJECTOR_SCALE_MAX_CHANGE { PROJECTOR_SCALE_MAX_CHANGE / largest } else { 1.0 };
    for (i, (ion, (scale, change))) in ions.iter_mut().zip(scales.iter().zip(step.get_data().iter())).enumerate() {
        let change = -change * shrink;
        let new = (scale + change).clamp(low, high);
        if new != scale + change && !fit.at_bound.contains(&i) {
            report::warn(format!(
                "site {}: its projector scale stops at the bound {new} (projector-scale-bounds): its neighbours' targets may be out of reach",
                ctx.job.sites[ion.site].site
            ));
            fit.at_bound.push(i);
        }
        ion.lambda = new;
    }
    Ok(())
}

/// A site's polarizability: with the neighbours' induced dipoles frozen (the ion's own response: the fit's, and written
/// out for Geod's next polarizable sites), and with them responding (the neighbours' local field included, reported
/// only; without polarizable sites, the same). Both the ion's moment alone, without the effective external field.
struct Polarizability {
    frozen: [[f64; 3]; 3],
    responding: [[f64; 3]; 3],
}

fn isotropic_mean(tensor: &[[f64; 3]; 3]) -> f64 {
    (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0
}

fn anisotropy(tensor: &[[f64; 3]; 3]) -> f64 {
    let mean = isotropic_mean(tensor);
    let squares = tensor.iter().flatten().map(|x| x * x).sum::<f64>();
    ((3.0 * squares - 9.0 * mean * mean) / 2.0).max(0.0).sqrt()
}

fn upper(tensor: &[[f64; 3]; 3]) -> [f64; 6] {
    [tensor[0][0], tensor[0][1], tensor[0][2], tensor[1][1], tensor[1][2], tensor[2][2]]
}

/// The polarizabilities of the sites with a polarization basis (per ion; `None` without), each its ion in the current
/// embedding (the cycle library's AIMPs, Geod's polarizable sites if any), on its group and shared with every rank.
fn compute_polarizabilities(ctx: &Run, ions: &[Ion]) -> Result<Vec<Option<Polarizability>>, String> {
    let (job, groups) = (ctx.job, ctx.groups);
    write_cycle_library(ctx.library, job, ions)?;
    let labels = cycle_labels(ctx.library, job, ions);
    let label_of = |site: usize| labels[site].clone();
    let wanted = |i: usize| job.sites[ions[i].site].polarization_basis.is_some();
    let results: Vec<Option<Result<Polarizability, String>>> =
        (0..ions.len()).map(|i| (wanted(i) && groups.is_mine(i)).then(|| site_polarizability(job, &ions[i], &label_of, groups, ctx.tag))).collect();
    agree(groups, &results)?;
    let mut out = Vec::with_capacity(ions.len());
    for (i, result) in results.into_iter().enumerate() {
        if !wanted(i) {
            out.push(None);
            continue;
        }
        let mine = result.map(|r| {
            let p = r.expect("agreed");
            p.frozen.iter().flatten().chain(p.responding.iter().flatten()).copied().collect::<Vec<f64>>()
        });
        let a = groups.share(i, mine)?;
        let tensor = |k: usize| [[a[k], a[k + 1], a[k + 2]], [a[k + 3], a[k + 4], a[k + 5]], [a[k + 6], a[k + 7], a[k + 8]]];
        out.push(Some(Polarizability { frozen: tensor(0), responding: tensor(9) }));
    }
    Ok(out)
}

fn report_polarizabilities(title: &str, job: &AimpJob, ions: &[Ion], polarizabilities: &[Option<Polarizability>]) {
    report::section(title);
    report::say!("  {:<10} {:>12} {:>14} {:>12}   {}", "Site", "isotropic", "local field", "anisotropy", "tensor (a.u.; xx xy xz yy yz zz)");
    for (ion, p) in ions.iter().zip(polarizabilities.iter()) {
        let Some(p) = p else { continue };
        let values: Vec<String> = upper(&p.frozen).iter().map(|v| format!("{v:.6}")).collect();
        report::say!(
            "  {:<10} {:>12.6} {:>14.6} {:>12.6}   {}",
            job.sites[ion.site].site,
            isotropic_mean(&p.frozen),
            isotropic_mean(&p.responding),
            anisotropy(&p.frozen),
            values.join(" ")
        );
    }
    report::kv("Columns", "isotropic, anisotropy and tensor with the neighbours' dipoles frozen; local field: the isotropic mean with them responding");
}

/// `<stem>.polarizabilities.toml`, next to the run's other files, for Geod to place on the crystal's sites.
fn write_polarizabilities(job: &AimpJob, ions: &[Ion], polarizabilities: &[Option<Polarizability>], bib: &Path) -> Result<(), String> {
    let mut text = format!(
        "# Static dipole polarizabilities of the Wyckoff sites (atomic units), each its ion in its converged SCEI embedding\n\
         # (Facett {}, Geod project {}). Position: the ion's, in bohr, in Geod's Cartesian frame; tensor: xx xy xz yy yz zz,\n\
         # with the neighbours' induced dipoles (if any) frozen; isotropic-local-field: with them responding.\n",
        env!("CARGO_PKG_VERSION"),
        job.geod.project
    );
    for (ion, p) in ions.iter().zip(polarizabilities.iter()) {
        let Some(p) = p else { continue };
        let q = ion.template.position;
        text += &format!(
            "\n[[site]]\nsite = \"{}\"\nposition = [{:e}, {:e}, {:e}]\nisotropic = {:e}\nanisotropy = {:e}\ntensor = [{}]\nisotropic-local-field = {:e}\n",
            job.sites[ion.site].site,
            q[0],
            q[1],
            q[2],
            isotropic_mean(&p.frozen),
            anisotropy(&p.frozen),
            upper(&p.frozen).iter().map(|v| format!("{v:e}")).collect::<Vec<_>>().join(", "),
            isotropic_mean(&p.responding)
        );
    }
    let stem = bib.file_stem().and_then(|s| s.to_str()).unwrap_or("scei");
    let path = bib.with_file_name(format!("{stem}.polarizabilities.toml"));
    if runtime::communicator::is_root() {
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    report::kv("Written", path.display());
    Ok(())
}

/// A site's static dipole polarizabilities (atomic units): its ion in the current embedding (with Geod's polarizable
/// sites, if any), in its polarization basis (contracted as `polarization-contraction` says), an SCF
/// from the model Fockian and the static response, with the dipoles frozen and responding. On its group's ranks, its
/// report captured.
fn site_polarizability(job: &AimpJob, ion: &Ion, label_of: &dyn Fn(usize) -> String, groups: &Groups, tag: &str) -> Result<Polarizability, String> {
    let spec = &job.sites[ion.site];
    let basis = spec.polarization_basis.as_deref().expect("a site with a polarization basis");
    let input = RankInput::write(tag, &format!("{}_polarization", spec.site), &ion.template.input(basis, label_of))?;
    captured(&format!("site {}, its polarizability", spec.site), || {
        runtime::communicator::in_group(&groups.comm, || {
            let mut args = job.system_args(&input.0, Some(&ion.xfield));
            args.set("contraction", &job.polarization_contraction).expect("checked when the job was read");
            if let Some(x2c) = job.polarization_x2c {
                args.x2c = x2c;
            }
            args.polarizable = ion.polarizable.as_ref().map(|p| p.to_string_lossy().into_owned());
            // The ion's own moment, without the sites' dipoles its response induces.
            args.eef = false;
            let params = job.scf_parameters(spec);
            let setup = SystemSetup::new(args)?;
            let scf_input = stages::prepare_scf(&setup, &ScfStart::default())?;
            let start = scf_input.description.clone();
            let method = [("Method", "static polarizability of an embedded ion".to_string())];
            let header = Header { method: &method, electrons: setup.electrons(params.total_charge()), start: ("Start", &start) };
            let needs = JobNeeds { polarization_response: ion.polarizable.is_some(), ..JobNeeds::default() };
            let mut system = setup.build(needs, &header)?;
            let settings = stages::ScfSettings::of(&params)?;
            let outcome = stages::scf(&mut system, params, scf_input, None)?;
            if let Some(failure) = outcome.file_failure {
                return Err(failure);
            }
            if !outcome.result.converged {
                return Err("its SCF did not converge".to_string());
            }
            let response = response::stage::ResponseParameters { roots: 0, frequencies: vec![0.0], ..Default::default() };
            let tensor = |output: response::stage::ScfResponseOutput| output.polarizabilities.first().map(|(_, t)| *t).ok_or_else(|| "the response gave no polarizability".to_string());
            let frozen = tensor(stages::response(&mut system, &response, &outcome.result, &settings, None, false)?)?;
            let responding = if ion.polarizable.is_some() { tensor(stages::response(&mut system, &response, &outcome.result, &settings, None, true)?)? } else { frozen };
            Ok(Polarizability { frozen, responding })
        })
    })
}

/// Every rank agrees whether any of `results` (this rank's own, `None` for another group's ion) failed; if any did,
/// every rank returns an error, a failing rank its own.
fn agree<T>(groups: &Groups, results: &[Option<Result<T, String>>]) -> Result<(), String> {
    let own = results.iter().flatten().find_map(|r| r.as_ref().err().cloned());
    if groups.any_failed(own.is_some())? {
        return Err(own.unwrap_or_else(|| "an ion of another group of ranks failed (its report is on that group's standard error)".to_string()));
    }
    Ok(())
}

/// One ion's cycle on its group: its SCF in the cycle's embedding and its new AIMP.
fn compute_outcome(
    job: &AimpJob,
    ion: &Ion,
    label_of: &dyn Fn(usize) -> String,
    groups: &Groups,
    tag: &str,
    cycle: usize,
    fit: &scei::ScreenedCoulombFit,
) -> Result<IonOutcome, String> {
    let spec = &job.sites[ion.site];
    let scf = compute_ion(job, ion, label_of, groups, tag, cycle)?;
    let how = match (&ion.aimp, &ion.series) {
        (Some(aimp), _) if ion.exponents_fixed => scei::CoulombFit::Coefficients(&aimp.screened_coulomb),
        (_, Some(series)) => scei::CoulombFit::From(series, ion.terms),
        _ => scei::CoulombFit::Scan(ion.terms),
    };
    let scei::IonAimp { mut aimp, density, change, rounded } =
        scei::ion_aimp(&scf.basis, &scf.spin_sets(), spec.aimp_charge(), fit, how, ion.density.as_ref(), job.density_mixing)
            .map_err(|e| format!("site {}, cycle {cycle}: {e}", spec.site))?;
    // A series fit seeds the next; a settled ion's AIMP is its free fit from it, reduced unless keep-all-terms.
    let series = (!ion.exponents_fixed).then(|| aimp.screened_coulomb.clone());
    if ion.reduce_next {
        aimp = free_fit(&aimp, job, fit);
    }
    Ok(IonOutcome { aimp, series, rounded, change, n_l: scf.basis.n_l(), density, energy: scf.result.energy, start: scf.start()? })
}

/// An ion's outcome (on its group's ranks) as every rank learns it.
fn share_outcome(groups: &Groups, ion: usize, outcome: Option<&Result<IonOutcome, String>>) -> Result<Shared, String> {
    let numbers = outcome.map(|o| {
        let o = o.as_ref().expect("agreed");
        Shared { aimp: o.aimp.clone(), energy: o.energy, change: o.change, rounded: o.rounded, n_l: o.n_l }.to_numbers()
    });
    Ok(Shared::from_numbers(&groups.share(ion, numbers)?))
}

fn print_shared(job: &AimpJob, ion: &Ion, shared: &Shared) {
    print_row(&job.sites[ion.site].site, shared.energy, ion.energy, shared.change, &shared.aimp.screened_coulomb);
}

/// Every ion's final AIMP (`final_aimp`), made on its group and shared with every rank; reported when `report_each`.
fn share_final_aimps(job: &AimpJob, ions: &mut [Ion], groups: &Groups, fit: &scei::ScreenedCoulombFit, report_each: bool) -> Result<(), String> {
    for i in 0..ions.len() {
        let mine = groups.is_mine(i).then(|| {
            let (aimp, terms) = final_aimp(&ions[i], job, fit);
            let mut numbers = vec![terms as f64];
            numbers.extend(aimp.to_numbers());
            numbers
        });
        let numbers = groups.share(i, mine)?;
        let (terms, aimp) = (numbers[0] as usize, scei::Aimp::from_numbers(&numbers[1..]));
        let ion = &mut ions[i];
        if report_each {
            report::kv(
                &format!("  {}", job.sites[ion.site].site),
                format!(
                    "series of {terms} terms: final AIMP of {} terms, RMSD {:.2e}; {:.3} electrons outside whole shells",
                    aimp.screened_coulomb.exponents.len(),
                    aimp.screened_coulomb.rmsd,
                    ion.rounded
                ),
            );
        }
        ion.aimp = Some(aimp);
        ion.terms = terms;
        ion.reduce_next = false;
        ion.exponents_fixed = true;
    }
    Ok(())
}

/// `aimp` with free exponents from its screened Coulomb terms (a well-tempered series), reduced to as few terms as keep
/// `fit-rmsd` unless keep-all-terms.
fn free_fit(aimp: &scei::Aimp, job: &AimpJob, fit: &scei::ScreenedCoulombFit) -> scei::Aimp {
    if job.keep_all_terms { scei::with_free_exponents(aimp, fit) } else { scei::reduced(aimp, fit) }
}

/// A converged ion's final AIMP and the series terms it took: its series refitted to its converged shells (from its
/// last series), free exponents from it (`free_fit`); while that misses `fit-rmsd`, the series raised by `TERMS_STEP`
/// up to `max-series-terms`.
fn final_aimp(ion: &Ion, job: &AimpJob, fit: &scei::ScreenedCoulombFit) -> (scei::Aimp, usize) {
    let aimp = ion.aimp.as_ref().expect("every ion has its AIMP after a cycle");
    let n_electrons = aimp.shells.iter().flat_map(|shell| shell.occupations.iter()).sum::<f64>().round() as usize;
    let mut terms = ion.terms;
    loop {
        let series = fit.fit(&aimp.shells, n_electrons, ion.series.as_ref(), terms);
        let candidate = free_fit(&scei::Aimp { screened_coulomb: series, ..aimp.clone() }, job, fit);
        if candidate.screened_coulomb.rmsd <= job.fit_rmsd || terms >= job.max_series_terms {
            return (candidate, terms);
        }
        terms = (terms + TERMS_STEP).min(job.max_series_terms);
    }
}

/// Each site's label in a cycle's inputs: a fixed site's, and a site not yet fitted that starts from a library AIMP,
/// their `start`; every other the cycle library's.
fn cycle_labels(library: &CycleLibrary, job: &AimpJob, ions: &[Ion]) -> Vec<String> {
    (0..job.sites.len())
        .map(|site| {
            let spec = &job.sites[site];
            let ion = ions.iter().find(|ion| ion.site == site && ion.aimp.is_some());
            match (ion, &spec.start) {
                (Some(ion), _) => library.label(&ion.template.element, &spec.site),
                (None, Some(start)) => start.clone(),
                (None, None) => unreachable!("a site without start has its ANO-RCC AIMP"),
            }
        })
        .collect()
}

fn write_cycle_library(library: &CycleLibrary, job: &AimpJob, ions: &[Ion]) -> Result<(), String> {
    let mut text = String::new();
    for ion in ions.iter() {
        if let Some(aimp) = &ion.aimp {
            let spec = &job.sites[ion.site];
            let label = library.label(&ion.template.element, &spec.site);
            text += &scei::library_entry(&label, &as_written(aimp, ion.lambda), "SCEI cycle AIMP (Facett)", &format!("site {}", spec.site))
                .map_err(|e| format!("site {}: {e}", spec.site))?;
        }
    }
    library.write(&text)
}

/// An AIMP as it is written with the projector scale `lambda`: its projection constants, -2 eps, scaled (the shells'
/// orbital energies scaled, from which the writer makes them).
fn as_written(aimp: &scei::Aimp, lambda: f64) -> scei::Aimp {
    let mut written = aimp.clone();
    if lambda != 1.0 {
        for shell in written.shells.iter_mut() {
            shell.orbital_energies.iter_mut().for_each(|e| *e *= lambda);
        }
    }
    written
}

/// A scratch input of this rank (every rank writes and reads its own, so node-local scratch serves), removed when
/// dropped.
struct RankInput(PathBuf);

impl RankInput {
    fn write(tag: &str, name: &str, text: &str) -> Result<RankInput, String> {
        let rank = runtime::communicator::full_world().rank();
        let path = runtime::temporary::base_dir().join(format!("facett_scei_{tag}_r{rank}_{name}.inp"));
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(RankInput(path))
    }
}

impl Drop for RankInput {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

/// Runs `work` with its report captured; on failure the report is shown (on world rank 0, or on stderr for a rank
/// of another group) and the error named with `what`.
fn captured<R>(what: &str, work: impl FnOnce() -> Result<R, String>) -> Result<R, String> {
    let capture = report::capture();
    let result = work();
    let captured = capture.finish();
    result.map_err(|e| {
        if report::is_root() {
            report::replay(&captured);
        } else {
            eprintln!("{}", captured.text);
        }
        format!("{what}: {e}")
    })
}

/// One ion's SCF in a cycle's embedding, on its group's ranks, its report captured and shown only if it fails.
fn compute_ion(job: &AimpJob, ion: &Ion, label_of: &dyn Fn(usize) -> String, groups: &Groups, tag: &str, cycle: usize) -> Result<IonScf, String> {
    let spec = &job.sites[ion.site];
    let basis = spec.basis.as_deref().expect("a site being optimized has its basis");
    let input = RankInput::write(tag, &spec.site, &ion.template.input(basis, label_of))?;
    captured(&format!("site {}, cycle {cycle}", spec.site), || {
        runtime::communicator::in_group(&groups.comm, || {
            let mut args = job.system_args(&input.0, Some(&ion.xfield));
            args.polarizable = ion.polarizable.as_ref().map(|p| p.to_string_lossy().into_owned());
            ion_scf(args, job.scf_parameters(spec), ion.start.as_ref())
        })
    })
}

/// The AIMP a site without `start` begins with: its ion alone in its uncontracted basis, the model Fockian's orbitals
/// (the ANO-RCC orbitals and orbital energies) filled in aufbau order for its charge and multiplicity. On its group's
/// ranks.
fn ano_start(job: &AimpJob, spec: &SiteSpec, template: &Template, fit: &scei::ScreenedCoulombFit, groups: &Groups, tag: &str) -> Result<scei::Aimp, String> {
    let basis_label = spec.basis.as_deref().expect("a site being optimized has its basis");
    let input = RankInput::write(tag, &format!("{}_alone", spec.site), &template.ion_alone(basis_label))?;
    captured(&format!("site {}, the ANO-RCC start", spec.site), || {
        runtime::communicator::in_group(&groups.comm, || {
            let mut args = job.system_args(&input.0, None);
            args.contraction = aedelsten::ContractionType::Primitive;
            args.eri_storage_override = Some(integrals::EriStorage::Direct);
            let setup = SystemSetup::new(args)?;
            let basis = scei::IonBasis::from_context(&setup.ctx).map_err(|e| e.to_string())?;
            let electrons = setup.electrons(spec.charge);
            let n_electrons = system::whole_electrons(electrons)?;
            let n_open = spec.multiplicity - 1;
            if n_open > n_electrons || (n_electrons - n_open) % 2 != 0 {
                return Err(format!("multiplicity {} does not fit {n_electrons} electrons", spec.multiplicity));
            }
            let method = [("Method", "ANO-RCC start of an AIMP".to_string())];
            let header = Header { method: &method, electrons, start: ("Guess", "model Fockian") };
            let system = setup.build(JobNeeds::default(), &header)?;
            let orbitals = stages::model_orbitals(&system, n_electrons)?;
            let n_doubly = (n_electrons - n_open) / 2;
            let occupied = |n: usize, per: f64| -> Box<[f64]> { (0..orbitals.occupations.len()).map(|j| if j < n { per } else { 0.0 }).collect() };
            let set = |occupations: Box<[f64]>| SpinOrbitals { orbitals: orbitals.orbitals.clone(), occupations, energies: orbitals.energies.clone(), labels: None };
            let sets = if n_open == 0 { vec![set(occupied(n_doubly, 2.0))] } else { vec![set(occupied(n_doubly + n_open, 1.0)), set(occupied(n_doubly, 1.0))] };
            let refs: Vec<&SpinOrbitals> = sets.iter().collect();
            Ok(scei::ion_aimp(&basis, &refs, spec.aimp_charge(), fit, scei::CoulombFit::Scan(job.series_terms), None, 1.0).map_err(|e| e.to_string())?.aimp)
        })
    })
}

/// The ranks in groups that compute ions side by side: this rank's group, and each ion's group (an ion stays in its
/// group, which keeps its orbitals and series). Every rank holds every ion's AIMP: its group's world rank 0 broadcasts
/// it after each computation.
struct Groups {
    count: usize,
    /// This rank's group, and its index.
    comm: runtime::communicator::Communicator,
    mine: usize,
    /// Per ion, its group; per group, its world rank 0.
    owner: Vec<usize>,
    root: Vec<usize>,
}

impl Groups {
    /// `job.ion_groups` groups of contiguous ranks (at most one per ion and per rank); the ions dealt to them largest
    /// first, each to the group with the least work (an ion's work estimated as its uncontracted basis size cubed).
    fn new(job: &AimpJob, ions: &[Ion], tag: &str) -> Result<Groups, String> {
        let world = runtime::communicator::full_world();
        let (size, rank) = (world.size(), world.rank());
        let count = job.ion_groups.min(ions.len()).min(size).max(1);
        let color = |r: usize| r * count / size;
        let comm = world.split(Some(color(rank)), rank).map_err(|e| e.to_string())?.ok_or("no group for this rank")?;
        let root: Vec<usize> = (0..count).map(|g| (0..size).find(|&r| color(r) == g).expect("every group has a rank")).collect();
        let mut owner = vec![0; ions.len()];
        if count > 1 {
            let mut costs = Vec::with_capacity(ions.len());
            for ion in ions.iter() {
                let spec = &job.sites[ion.site];
                let input = RankInput::write(tag, &format!("{}_size", spec.site), &ion.template.ion_alone(spec.basis.as_deref().unwrap_or("")))?;
                let ctx = aedelsten::AedelstenContext::new(&input.0.to_string_lossy(), aedelsten::ContractionType::Primitive, &runtime::communicator::Communicator::single())
                    .map_err(|e| format!("site {}: {e}", spec.site))?;
                costs.push((ctx.get_n_cont() as f64).powi(3));
            }
            let mut order: Vec<usize> = (0..ions.len()).collect();
            order.sort_by(|a, b| costs[*b].total_cmp(&costs[*a]));
            let mut load = vec![0.0_f64; count];
            for i in order {
                let group = (0..count).min_by(|a, b| load[*a].total_cmp(&load[*b])).expect("a group");
                owner[i] = group;
                load[group] += costs[i];
            }
        }
        Ok(Groups { count, comm, mine: color(rank), owner, root })
    }

    fn is_mine(&self, ion: usize) -> bool {
        self.owner[ion] == self.mine
    }

    /// `numbers` of ion `ion` (given on its group's ranks) on every rank.
    fn share(&self, ion: usize, numbers: Option<Vec<f64>>) -> Result<Vec<f64>, String> {
        let world = runtime::communicator::full_world();
        let root = self.root[self.owner[ion]];
        let mut len = [numbers.as_ref().map_or(0.0, |n| n.len() as f64)];
        world.broadcast(&mut len, root).map_err(|e| e.to_string())?;
        let mut data = numbers.unwrap_or_else(|| vec![0.0; len[0] as usize]);
        data.resize(len[0] as usize, 0.0);
        world.broadcast(&mut data, root).map_err(|e| e.to_string())?;
        Ok(data)
    }

    /// Whether any rank failed (collective over every rank): a group that fails must not leave the others waiting.
    fn any_failed(&self, failed: bool) -> Result<bool, String> {
        let mut flag = [if failed { 1.0 } else { 0.0 }];
        runtime::communicator::full_world().sum(&mut flag).map_err(|e| e.to_string())?;
        Ok(flag[0] > 0.0)
    }
}

/// What every rank learns of one ion's cycle: its AIMP, energy, density change and the electrons rounded away.
struct Shared {
    aimp: scei::Aimp,
    energy: f64,
    change: Option<f64>,
    rounded: f64,
    /// Its basis' highest l, plus one.
    n_l: usize,
}

impl Shared {
    fn to_numbers(&self) -> Vec<f64> {
        let mut out = vec![self.energy, self.change.unwrap_or(f64::NAN), self.rounded, self.n_l as f64];
        out.extend(self.aimp.to_numbers());
        out
    }

    fn from_numbers(numbers: &[f64]) -> Shared {
        Shared {
            energy: numbers[0],
            change: (!numbers[1].is_nan()).then_some(numbers[1]),
            rounded: numbers[2],
            n_l: numbers[3] as usize,
            aimp: scei::Aimp::from_numbers(&numbers[4..]),
        }
    }
}

fn print_table_header() {
    report::say!("  {:<10} {:>20} {:>12} {:>14} {:>6} {:>10}", "Site", "SCF energy (Eh)", "Change", "Density change", "Terms", "Fit RMSD");
}

fn print_row(site: &str, energy: f64, previous: Option<f64>, change: Option<f64>, fit: &scei::ScreenedCoulomb) {
    let energy_change = previous.map_or("-".to_string(), |p| format!("{:.3e}", energy - p));
    let density_change = change.map_or("-".to_string(), |c| format!("{c:.3e}"));
    let (terms, rmsd) = (fit.exponents.len(), fit.rmsd);
    report::say!("  {site:<10} {energy:>20.10} {energy_change:>12} {density_change:>14} {terms:>6} {rmsd:>10.3e}");
}

/// The converged AIMPs under Geod's labels, in the library files those labels name (in the working directory). A
/// file that exists keeps its other entries; an entry of the same label is replaced.
fn write_output_library(job: &AimpJob, ions: &[Ion], geod_labels: &[Option<String>], converged: bool) -> Result<(), String> {
    let mut files: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut renamed: Vec<(String, String)> = Vec::new();
    for ion in ions.iter() {
        let spec = &job.sites[ion.site];
        let Some(geod_label) = &geod_labels[ion.site] else {
            report::warn(format!("site {} is no AIMP site in any of Geod's inputs: its AIMP is not written", spec.site));
            continue;
        };
        let label = &job.geod.output_label(geod_label, &spec.site);
        if label != geod_label.trim_end_matches('.') {
            renamed.push((geod_label.trim_end_matches('.').to_string(), label.clone()));
        }
        let aimp = ion.aimp.as_ref().expect("every ion has its AIMP after a cycle");
        let reference = format!("Self-consistent embedded ion (SCEI) AIMP, Facett {}", env!("CARGO_PKG_VERSION"));
        let description = format!(
            "Site {} of the Geod project {}, ion charge {}, projector scale {}, {}",
            spec.site,
            job.geod.project,
            spec.charge,
            ion.lambda,
            if converged { "converged" } else { "NOT converged" }
        );
        let entry = scei::library_entry(label, &as_written(aimp, ion.lambda), &reference, &description).map_err(|e| format!("site {}: {e}", spec.site))?;
        let file = label.split('.').nth(1).unwrap_or("EMB-AIMP").to_string();
        match files.iter_mut().find(|(name, _)| *name == file) {
            Some((_, entries)) => entries.push((label.clone(), entry)),
            None => files.push((file, vec![(label.clone(), entry)])),
        }
    }
    for spec in job.sites.iter().filter(|s| s.fixed) {
        report::warn(format!("site {} is fixed: its AIMP is not written; production inputs must name it as {}", spec.site, spec.start.as_deref().unwrap_or("")));
    }
    report::section("AIMP library");
    for (file, entries) in files.iter() {
        let path = std::env::current_dir().map_err(|e| e.to_string())?.join(file);
        let existing = if path.exists() { std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))? } else { String::new() };
        let labels: Vec<&str> = entries.iter().map(|(label, _)| label.as_str()).collect();
        let mut text = without_entries(&existing, &labels);
        for (_, entry) in entries.iter() {
            text += entry;
        }
        if runtime::communicator::is_root() {
            std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        report::kv("File", path.display());
        for label in labels.iter() {
            report::kv("  Entry", label);
        }
    }
    for (geod_label, label) in renamed.iter() {
        report::warn(format!(
            "Geod's inputs name the AIMP {geod_label}; it is written as {label}: production inputs must name it so (Geod's [basis] aimp = \"...ECP.{}-{{site}}\")",
            job.geod.project
        ));
    }
    Ok(())
}

/// A library file's text without the entries of `labels` (an entry runs from its `/label.` line to the next).
fn without_entries(text: &str, labels: &[&str]) -> String {
    let mut out = String::new();
    let mut keep = true;
    for line in text.lines() {
        if let Some(header) = line.trim().strip_prefix('/') {
            let header = header.trim_end_matches('.');
            keep = !labels.iter().any(|label| label.eq_ignore_ascii_case(header));
        }
        if keep {
            out += line;
            out.push('\n');
        }
    }
    out
}

/// One ion's converged SCF and the basis its orbitals are in.
pub(crate) struct IonScf {
    pub(crate) result: SCFResult,
    pub(crate) basis: scei::IonBasis,
}

impl IonScf {
    /// The occupied orbitals the AIMP is made from: the restricted set, or the alpha and the beta set.
    pub(crate) fn spin_sets(&self) -> Vec<&SpinOrbitals> {
        std::iter::once(&self.result.alpha).chain(self.result.beta.as_ref()).collect()
    }

    /// The orbitals the ion's next SCF starts from.
    pub(crate) fn start(&self) -> Result<Start, String> {
        Start::from_scf(&self.result)
    }
}

/// The SCF of the ion of `args.file` (one centre, its embedding AIMPs and point charges), always in its uncontracted
/// basis: from `previous` (the ion's orbitals of the cycle before, in the same basis) when given, else from the model
/// Fockian. Builds the system, solves, and drops the system again; nothing is written. An SCF that does not converge
/// is an error.
pub(crate) fn ion_scf(mut args: SystemArgs, params: SCFParameters, previous: Option<&Start>) -> Result<IonScf, String> {
    args.contraction = aedelsten::ContractionType::Primitive;
    let setup = SystemSetup::new(args)?;
    let basis = scei::IonBasis::from_context(&setup.ctx).map_err(|e| e.to_string())?;
    let mut input = stages::prepare_scf(&setup, &ScfStart::default())?;
    if let Some(previous) = previous {
        input.continue_from(previous, params.unrestricted());
    }
    let start = input.description.clone();
    let method = [("Method", "SCF of an embedded ion".to_string())];
    let header = Header { method: &method, electrons: setup.electrons(params.total_charge()), start: ("Start", &start) };
    let mut system = setup.build(JobNeeds::default(), &header)?;
    let outcome = stages::scf(&mut system, params, input, None)?;
    if let Some(failure) = outcome.file_failure {
        return Err(failure);
    }
    if !outcome.result.converged {
        return Err("the ion's SCF did not converge".to_string());
    }
    Ok(IonScf { result: outcome.result, basis })
}

#[cfg(test)]
mod tests {
    use super::*;

    // F- (bundled cc-pVDZ, run uncontracted: 9s4p1d) with six Mg2+ embedding AIMPs (tests/aimps, MgO from this
    // program's SCEI) octahedrally around it: an embedded anion as the SCEI computes one.
    fn fluoride(tag: &str) -> std::path::PathBuf {
        let input = std::env::temp_dir().join(format!("facett_scei_stage_{}_{tag}.inp", std::process::id()));
        let d = 5.0;
        let mut text = String::from("  Basis set\n    F.cc-pVDZ\n    F1 0.0 0.0 0.0\n  End of Basis\n  Basis set\n    Mg.EMB-AIMP.author.0s.0s.ECP.Mg0\n    pseudocharge\n");
        for (k, position) in [[d, 0.0, 0.0], [-d, 0.0, 0.0], [0.0, d, 0.0], [0.0, -d, 0.0], [0.0, 0.0, d], [0.0, 0.0, -d]].iter().enumerate() {
            text += &format!("    A{} {} {} {}\n", k + 1, position[0], position[1], position[2]);
        }
        text += "  End of Basis\n";
        std::fs::write(&input, text).unwrap();
        input
    }

    fn parameters(flags: &[&str]) -> SCFParameters {
        SCFParameters::from_flags(flags).expect("valid SCF options")
    }

    // A file in the working directory (where Ädelsten looks for basis libraries), removed when dropped.
    struct HereFile(std::path::PathBuf);
    impl HereFile {
        fn write(name: &str, text: &str) -> HereFile {
            let path = std::env::current_dir().unwrap().join(name);
            std::fs::write(&path, text).unwrap();
            HereFile(path)
        }
    }
    impl Drop for HereFile {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    // A toy Geod project in `dir`: Na+ (site Na0) and F- (site F1) on a rocksalt-like cell, each with six of the
    // other's AIMPs (labelled into the library `library`) at 4.4 bohr and two far point charges.
    fn toy_project(dir: &Path, library: &str) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let geod = dir.join("toy.toml");
        std::fs::write(&geod, "mode = \"aimp-optimization\"\ncif = \"toy.cif\"\nproject = \"toy\"\n\n[cluster]\nradius = 30.0\n").unwrap();
        let d = 4.4;
        let around = [[d, 0.0, 0.0], [-d, 0.0, 0.0], [0.0, d, 0.0], [0.0, -d, 0.0], [0.0, 0.0, d], [0.0, 0.0, -d]];
        for (site, element, other_site, other_element) in [("Na0", "Na", "F1", "F"), ("F1", "F", "Na0", "Na")] {
            let mut text = format!("  Basis set\n    {element}.ANO-S-MB\n    {element}1 0.0 0.0 0.0\n  End of Basis\n");
            text += &format!("  Basis set\n    {other_element}.{library}.author.0s.0s.ECP.{other_site}\n    pseudocharge\n");
            for (k, p) in around.iter().enumerate() {
                text += &format!("    A{} {} {} {}\n", k + 1, p[0], p[1], p[2]);
            }
            text += "  End of Basis\n";
            std::fs::write(dir.join(format!("toy_{site}.inp")), text).unwrap();
            std::fs::write(dir.join(format!("toy_{site}.xfield")), "2 0\n 30.0 0.0 0.0 0.5\n -30.0 0.0 0.0 -0.5\n").unwrap();
        }
        geod
    }

    // An uncontracted Na basis (7s4p) as a library entry.
    fn sodium_basis(name: &str) -> String {
        let s = [2500.0, 380.0, 85.0, 24.0, 7.5, 2.5, 0.8];
        let p = [45.0, 10.0, 2.8, 0.85];
        let mut text = format!("/Na.{name}.test.7s4p.7s4p.\ntest basis\ntest\n 11.0 1\n");
        for exponents in [&s[..], &p[..]] {
            let n = exponents.len();
            text += &format!("{n} {n}\n");
            for e in exponents {
                text += &format!("{e}\n");
            }
            for i in 0..n {
                let row: Vec<&str> = (0..n).map(|j| if i == j { "1.0" } else { "0.0" }).collect();
                text += &row.join(" ");
                text += "\n";
            }
        }
        text
    }

    fn aimp_job(text: &str) -> Result<AimpJob, String> {
        job_from(&job::parse(text).unwrap())
    }

    #[test]
    fn an_aimp_job_runs_its_cycles_and_writes_the_library_geod_names() {
        let pid = std::process::id();
        let (basis, library) = (format!("SCEIBASIS-{pid}"), format!("SCEIOUT-{pid}"));
        let _basis = HereFile::write(&basis, &sodium_basis(&basis));
        let output = HereFile(std::env::current_dir().unwrap().join(&library));
        let dir = std::env::temp_dir().join(format!("facett_scei_toy_{pid}"));
        let geod = toy_project(&dir, &library);
        let job = aimp_job(&format!(
            "[[stage]]\nmethod = \"scei\"\ngeod = \"{}\"\nmax-cycles = 6\nmax-density-change = 1e-4\n\n\
             [[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.{basis}.test.7s4p.7s4p\"\n\n\
             [[site]]\nsite = \"F1\"\ncharge = -1\nbasis = \"F.cc-pVDZ\"\n",
            geod.display()
        ))
        .unwrap();
        run(job, &dir.join("toy.bib")).unwrap();

        // The cycle library is gone; the output holds both sites under Geod's labels ending in {project}-{site}, and
        // Ädelsten reads them.
        assert!(!std::env::current_dir().unwrap().join(format!("SCEI-{}", run_tag().unwrap())).exists());
        let text = std::fs::read_to_string(&output.0).unwrap();
        let labels = [format!("Na.{library}.author.0s.0s.ECP.toy-Na0"), format!("F.{library}.author.0s.0s.ECP.toy-F1")];
        for label in labels.iter() {
            assert!(text.contains(&format!("/{label}.")), "{label} not written");
        }
        let probe = dir.join("probe.inp");
        std::fs::write(&probe, format!("  Basis set\n    F.cc-pVDZ\n    F1 0.0 0.0 0.0\n  End of Basis\n  Basis set\n    {}\n    pseudocharge\n    A1 4.4 0.0 0.0\n  End of Basis\n", labels[0])).unwrap();
        aedelsten::AedelstenContext::new(probe.to_str().unwrap(), aedelsten::ContractionType::General, &aedelsten_mpi::Communicator::single()).unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_label_names_its_site_bare_or_after_the_project_and_is_written_after_the_project() {
        let geod = GeodProject { dir: PathBuf::new(), project: "Al2O3".to_string() };
        assert_eq!(geod.site_of("Al.EMB-AIMP.author.0s.0s.ECP.Al0"), "Al0");
        assert_eq!(geod.site_of("Al.EMB-AIMP.author.0s.0s.ECP.Al2O3-Al0."), "Al0");
        // Another project's prefix is not this one's.
        assert_eq!(geod.site_of("Al.EMB-AIMP.author.0s.0s.ECP.MgO-Al0"), "MgO-Al0");
        assert_eq!(geod.output_label("Al.EMB-AIMP.author.0s.0s.ECP.Al0", "Al0"), "Al.EMB-AIMP.author.0s.0s.ECP.Al2O3-Al0");
        assert_eq!(geod.output_label("Al.EMB-AIMP.author.0s.0s.ECP.Al2O3-Al0.", "Al0"), "Al.EMB-AIMP.author.0s.0s.ECP.Al2O3-Al0");
    }

    #[test]
    fn a_project_that_cannot_name_a_label_is_refused() {
        let dir = std::env::temp_dir().join(format!("facett_scei_project_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("geod.toml");
        for (project, ok) in [("Al2O3", true), ("Al2O3.v2", false), ("my project", false)] {
            std::fs::write(&path, format!("mode = \"aimp-optimization\"\nproject = \"{project}\"\n")).unwrap();
            assert_eq!(GeodProject::read(path.to_str().unwrap()).is_ok(), ok, "{project}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    // The number of M1 terms of `label`'s entry in a library text.
    fn m1_terms(text: &str, label: &str) -> usize {
        let entry = &text[text.find(&format!("/{label}.")).unwrap()..];
        let mut lines = entry.lines().skip_while(|line| line.trim() != "M1");
        lines.next();
        lines.next().unwrap().trim().parse().unwrap()
    }

    #[test]
    fn a_site_above_the_fit_target_at_convergence_gets_more_terms() {
        let pid = std::process::id();
        let (basis, library) = (format!("SCEIBASISTERMS-{pid}"), format!("SCEIOUTTERMS-{pid}"));
        let _basis = HereFile::write(&basis, &sodium_basis(&basis));
        let output = HereFile(std::env::current_dir().unwrap().join(&library));
        let dir = std::env::temp_dir().join(format!("facett_scei_terms_{pid}"));
        let geod = toy_project(&dir, &library);
        // A target no fit reaches: at convergence both series are raised, 10 to 15 to 20 (the maximum), and with
        // keep-all-terms the final AIMPs keep all 20.
        let job = aimp_job(&format!(
            "[[stage]]\nmethod = \"scei\"\ngeod = \"{}\"\nmax-cycles = 12\nmax-density-change = 1e-4\nkeep-all-terms = true\nfit-rmsd = 1e-12\nseries-terms = 10\nmax-series-terms = 20\n\n\
             [[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.{basis}.test.7s4p.7s4p\"\n\n\
             [[site]]\nsite = \"F1\"\ncharge = -1\nbasis = \"F.cc-pVDZ\"\n",
            geod.display()
        ))
        .unwrap();
        run(job, &dir.join("toy.bib")).unwrap();
        let text = std::fs::read_to_string(&output.0).unwrap();
        if std::env::var("SCEI_DUMP").is_ok() {
            eprintln!("{text}");
        }
        assert_eq!(m1_terms(&text, &format!("Na.{library}.author.0s.0s.ECP.toy-Na0")), 20);
        assert_eq!(m1_terms(&text, &format!("F.{library}.author.0s.0s.ECP.toy-F1")), 20);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_sites_polarizabilities_are_written_for_geod() {
        let pid = std::process::id();
        let (basis, library) = (format!("SCEIBASISPOL-{pid}"), format!("SCEIOUTPOL-{pid}"));
        let _basis = HereFile::write(&basis, &sodium_basis(&basis));
        let _output = HereFile(std::env::current_dir().unwrap().join(&library));
        let dir = std::env::temp_dir().join(format!("facett_scei_pol_{pid}"));
        let geod = toy_project(&dir, &library);
        let job = aimp_job(&format!(
            "[[stage]]\nmethod = \"scei\"\ngeod = \"{}\"\nmax-density-change = 1e-4\n\n\
             [[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.{basis}.test.7s4p.7s4p\"\npolarization-basis = \"Na.{basis}.test.7s4p.7s4p\"\n\n\
             [[site]]\nsite = \"F1\"\ncharge = -1\nbasis = \"F.cc-pVDZ\"\npolarization-basis = \"F.cc-pVDZ\"\n",
            geod.display()
        ))
        .unwrap();
        let bib = dir.join("toy.bib");
        run(job, &bib).unwrap();
        let text = std::fs::read_to_string(dir.join("toy.polarizabilities.toml")).unwrap();
        // Both sites, at the origin of their inputs; positive, and isotropic on their octahedral sites (the far
        // charges' uniform field breaks that only at second order).
        for site in ["Na0", "F1"] {
            let entry = &text[text.find(&format!("site = \"{site}\"")).unwrap()..];
            let value = |key: &str| -> Vec<f64> {
                let line = entry.lines().find(|l| l.starts_with(key)).unwrap();
                line.split('=').nth(1).unwrap().trim().trim_matches(|c| c == '[' || c == ']').split(',').map(|v| v.trim().parse().unwrap()).collect()
            };
            assert_eq!(value("position"), vec![0.0, 0.0, 0.0]);
            let (iso, t) = (value("isotropic")[0], value("tensor"));
            assert!(iso > 0.0, "{site}: {iso}");
            for diagonal in [t[0], t[3], t[5]] {
                assert!((diagonal - iso).abs() < 1e-3 * iso, "{site}: {t:?}");
            }
            for off in [t[1], t[2], t[4]] {
                assert!(off.abs() < 1e-3 * iso, "{site}: {t:?}");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    // Geod's polarizable sites of `site` in the toy project: its six neighbours, each with the other site's tensor (a
    // diagonal one, in Geod's format: no unit, so bohr; no moments; anisotropic).
    fn geod_polarizable(dir: &Path, site: &str, alpha: f64) {
        let d = 4.4;
        let mut text = "6 -1 2\n".to_string();
        for p in [[d, 0.0, 0.0], [-d, 0.0, 0.0], [0.0, d, 0.0], [0.0, -d, 0.0], [0.0, 0.0, d], [0.0, 0.0, -d]] {
            text += &format!("{:16.6}{:16.6}{:16.6}{alpha:16.8}{:16.8}{:16.8}{alpha:16.8}{:16.8}{alpha:16.8}\n", p[0], p[1], p[2], 0.0, 0.0, 0.0);
        }
        std::fs::write(dir.join(format!("toy_{site}.polarizable")), text).unwrap();
    }

    #[test]
    fn geods_polarizable_sites_are_the_ions_embedding() {
        let pid = std::process::id();
        let (basis, library) = (format!("SCEIBASISIND-{pid}"), format!("SCEIOUTIND-{pid}"));
        let _basis = HereFile::write(&basis, &sodium_basis(&basis));
        let _output = HereFile(std::env::current_dir().unwrap().join(&library));
        let dir = std::env::temp_dir().join(format!("facett_scei_ind_{pid}"));
        let geod = toy_project(&dir, &library);
        let stage = format!("[[stage]]\nmethod = \"scei\"\ngeod = \"{}\"\nmax-density-change = 1e-5\n\n", geod.display());
        let sites = format!(
            "[[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.{basis}.test.7s4p.7s4p\"\npolarization-basis = \"Na.{basis}.test.7s4p.7s4p\"\n\n\
             [[site]]\nsite = \"F1\"\ncharge = -1\nbasis = \"F.cc-pVDZ\"\npolarization-basis = \"F.cc-pVDZ\"\n"
        );
        let value = |site: &str, key: &str| -> f64 {
            let text = std::fs::read_to_string(dir.join("toy.polarizabilities.toml")).unwrap();
            let entry = &text[text.find(&format!("site = \"{site}\"")).unwrap()..];
            entry.lines().find(|l| l.starts_with(key)).unwrap().split('=').nth(1).unwrap().trim().parse().unwrap()
        };

        // Only one site's file: another run's, refused.
        geod_polarizable(&dir, "Na0", 6.0);
        let error = run(aimp_job(&format!("{stage}{sites}")).unwrap(), &dir.join("toy.bib")).err().unwrap();
        assert!(error.contains("not for F1"), "{error}");

        // Both: Na+ sees six polarizable F- and F- six polarizable Na+. With the neighbours' dipoles responding, a
        // site's polarizability differs from the frozen one; both positive and isotropic on the octahedral sites.
        geod_polarizable(&dir, "F1", 1.0);
        run(aimp_job(&format!("{stage}{sites}")).unwrap(), &dir.join("toy.bib")).unwrap();
        for site in ["Na0", "F1"] {
            let (frozen, local) = (value(site, "isotropic "), value(site, "isotropic-local-field"));
            assert!(frozen > 0.0 && local > 0.0, "{site}: {frozen} {local}");
            assert!((local - frozen).abs() > 1e-4 * frozen, "{site}: the neighbours' dipoles respond: {frozen} {local}");
            assert!(value(site, "anisotropy") < 1e-3 * frozen, "{site}");
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_projector_scales_are_fitted_to_target_polarizabilities() {
        let pid = std::process::id();
        let (basis, library) = (format!("SCEIBASISFIT-{pid}"), format!("SCEIOUTFIT-{pid}"));
        let _basis = HereFile::write(&basis, &sodium_basis(&basis));
        let output = HereFile(std::env::current_dir().unwrap().join(&library));
        let dir = std::env::temp_dir().join(format!("facett_scei_fit_{pid}"));
        let geod = toy_project(&dir, &library);
        // F- in ANO-RCC 4s3p2d1f (diffuse primitives, so its density can follow softer walls): a target 4% above its
        // plain-AIMP polarizability (measured first) needs softer Na+ walls (with six neighbours, 0.55 gives about
        // +6%). Na+ keeps its own (out of the scales' reach: a compact ion).
        let targets = dir.join("targets.toml");
        let stage = format!(
            "[[stage]]\nmethod = \"scei\"\ngeod = \"{}\"\nmax-density-change = 1e-5\nmax-macroiterations = 8\ntarget-polarizabilities = \"{}\"\n\n",
            geod.display(),
            targets.display()
        );
        let sites = format!(
            "[[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.{basis}.test.7s4p.7s4p\"\npolarization-basis = \"Na.{basis}.test.7s4p.7s4p\"\n\n\
             [[site]]\nsite = \"F1\"\ncharge = -1\nbasis = \"F.cc-pVDZ\"\npolarization-basis = \"F.ANO-RCC...4s3p2d1f\"\n"
        );
        let isotropic = |site: &str| -> f64 {
            let text = std::fs::read_to_string(dir.join("toy.polarizabilities.toml")).unwrap();
            let entry = &text[text.find(&format!("site = \"{site}\"")).unwrap()..];
            entry.lines().find(|l| l.starts_with("isotropic ")).unwrap().split('=').nth(1).unwrap().trim().parse().unwrap()
        };
        // The plain AIMPs' values first (no targets).
        let plain_stage = format!("[[stage]]\nmethod = \"scei\"\ngeod = \"{}\"\nmax-density-change = 1e-5\n\n", geod.display());
        run(aimp_job(&format!("{plain_stage}{sites}")).unwrap(), &dir.join("toy.bib")).unwrap();
        let (plain_f, plain_na) = (isotropic("F1"), isotropic("Na0"));
        let goal = 1.04 * plain_f;
        std::fs::write(&targets, format!("[[site]]\nsite = \"F1\"\nisotropic = {goal}\n\n[[site]]\nsite = \"Na0\"\nisotropic = {plain_na}\n")).unwrap();
        run(aimp_job(&format!("{stage}{sites}")).unwrap(), &dir.join("toy.bib")).unwrap();
        let alpha = isotropic("F1");
        assert!((alpha - goal).abs() < 0.02 * goal, "F-: {alpha} against {goal} (plain {plain_f})");
        // The library records the scales, and a softened site's is below 1.
        let library_text = std::fs::read_to_string(&output.0).unwrap();
        let scale = |site: &str| -> f64 {
            let line = library_text.lines().find(|l| l.contains(&format!("Site {site} of"))).unwrap();
            line.split("projector scale ").nth(1).unwrap().split(',').next().unwrap().trim().parse().unwrap()
        };
        assert!(scale("Na0") < 1.0 || scale("F1") < 1.0, "Na0 {} F1 {}", scale("Na0"), scale("F1"));
        // With F-'s own scale kept, only Na+'s softens.
        let only_na = sites.replace("polarization-basis = \"F.ANO-RCC...4s3p2d1f\"\n", "polarization-basis = \"F.ANO-RCC...4s3p2d1f\"\nno-fit-projector-scale = true\n");
        run(aimp_job(&format!("{stage}{only_na}")).unwrap(), &dir.join("toy.bib")).unwrap();
        let library_text = std::fs::read_to_string(&output.0).unwrap();
        let scale_of = |site: &str| -> f64 {
            let line = library_text.lines().find(|l| l.contains(&format!("Site {site} of"))).unwrap();
            line.split("projector scale ").nth(1).unwrap().split(',').next().unwrap().trim().parse().unwrap()
        };
        assert_eq!(scale_of("F1"), 1.0);
        assert!(scale_of("Na0") < 1.0);
        assert!((isotropic("F1") - goal).abs() < 0.02 * goal);
        // A target for a site without a polarization basis is refused.
        let plain = sites.replace("polarization-basis = \"F.ANO-RCC...4s3p2d1f\"\n", "");
        let error = aimp_job(&format!("{stage}{plain}")).err().unwrap();
        assert!(error.contains("needs its polarization-basis"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[ignore]
    fn twenty_cycles_of_the_toy_project() {
        let pid = std::process::id();
        let (basis, library) = (format!("SCEIBASIS20-{pid}"), format!("SCEIOUT20-{pid}"));
        let _basis = HereFile::write(&basis, &sodium_basis(&basis));
        let _output = HereFile(std::env::current_dir().unwrap().join(&library));
        let dir = std::env::temp_dir().join(format!("facett_scei_toy20_{pid}"));
        let geod = toy_project(&dir, &library);
        let job = aimp_job(&format!(
            "[[stage]]\nmethod = \"scei\"\ngeod = \"{}\"\nmax-cycles = 20\nmax-density-change = 1e-9\nkeep-all-terms = true\nmax-orbital-gradient = 2e-11\n\n\
             [[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.{basis}.test.7s4p.7s4p\"\n\n\
             [[site]]\nsite = \"F1\"\ncharge = -1\nbasis = \"F.cc-pVDZ\"\n",
            geod.display()
        ))
        .unwrap();
        run(job, &dir.join("toy.bib")).unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_aimp_job_s_mistakes_are_reported_with_their_lines() {
        let dir = std::env::temp_dir().join(format!("facett_scei_mistakes_{}", std::process::id()));
        let geod = toy_project(&dir, "X");
        let stage = format!("[[stage]]\nmethod = \"scei\"\ngeod = \"{}\"\n", geod.display());
        let error = aimp_job(&format!("{stage}[[site]]\nsite = \"Na0\"\nbasis = \"Na.x\"\n")).err().unwrap();
        assert!(error.contains("needs its charge"), "{error}");
        let error = aimp_job(&format!("{stage}[[site]]\nsite = \"Na0\"\ncharge = 1\nfixed = true\n")).err().unwrap();
        assert!(error.contains("needs start"), "{error}");
        let error = aimp_job(&format!("[system]\nmultipoles = \"a.xfield\"\n{stage}[[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.x\"\n")).err().unwrap();
        assert!(error.contains("Geod's"), "{error}");
        let error = aimp_job(&format!("{stage}charge = 1\n[[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.x\"\n")).err().unwrap();
        assert!(error.contains("a site's"), "{error}");
        let error = aimp_job(&format!("{stage}max-orbital-gradient = 2e-8\nno-such-key = 2\n[[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.x\"\n")).err().unwrap();
        assert!(error.contains("no-such-key") && !error.contains("max-orbital-gradient"), "{error}");
        for old in ["scf-convergence", "density-convergence"] {
            let error = aimp_job(&format!("{stage}{old} = 1e-8\n[[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.x\"\n")).err().unwrap();
            assert!(error.contains(&format!("'{old}' is not a setting of scei or of its SCF")), "{error}");
        }
        let error = aimp_job(&format!("{stage}series-terms = 3\n[[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.x\"\n")).err().unwrap();
        assert!(error.contains("series-terms is at least 6"), "{error}");
        let job = aimp_job(&format!("{stage}series-terms = 28\n[[site]]\nsite = \"Na0\"\ncharge = 1\nbasis = \"Na.x\"\n[[site]]\nsite = \"F1\"\ncharge = -1\nbasis = \"F.x\"\n")).unwrap();
        assert_eq!(job.series_terms, 28);
        assert!(job::job_from(&job::parse("[system]\nsystem = \"a.inp\"\n[[stage]]\nmethod = \"scf\"\n[[site]]\nsite = \"A\"\n").unwrap()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_embedded_ion_s_scf_restarts_from_its_previous_orbitals_and_gives_its_aimp() {
        let input = fluoride("restart");
        let args = || SystemArgs { file: input.to_str().unwrap().to_string(), eri_storage_override: Some(integrals::EriStorage::Stored), ..SystemArgs::default() };
        let first = ion_scf(args(), parameters(&["--charge", "-1"]), None).unwrap();
        assert_eq!(first.basis.n_functions(), 9 + 3 * 4 + 5);
        let start = first.start().unwrap();
        let second = ion_scf(args(), parameters(&["--charge", "-1"]), Some(&start)).unwrap();
        assert!((first.result.energy - second.result.energy).abs() < 1e-8, "{} against {}", first.result.energy, second.result.energy);

        let fit = scei::ScreenedCoulombFit::new(scei::ScreenedCoulombSettings::default());
        let scei::IonAimp { aimp, density, .. } = scei::ion_aimp(&first.basis, &first.spin_sets(), -1.0, &fit, scei::CoulombFit::Scan(20), None, 1.0).unwrap();
        let again = scei::ion_aimp(&second.basis, &second.spin_sets(), -1.0, &fit, scei::CoulombFit::Scan(20), None, 1.0).unwrap().density;
        assert!(density.max_difference(&again) < 1e-6);
        // 1s2 2s2 2p6, bound.
        let shells: Vec<(usize, Vec<f64>)> = aimp.shells.iter().map(|shell| (shell.l, shell.occupations.clone())).collect();
        assert_eq!(shells, vec![(0, vec![2.0, 2.0]), (1, vec![6.0])]);
        assert!(aimp.shells.iter().flat_map(|shell| shell.orbital_energies.iter()).all(|e| *e < 0.0));
        // Unrestricted, the same closed shell: two spin sets, the same shells.
        let unrestricted = ion_scf(args(), parameters(&["--charge", "-1", "--unrestricted"]), None).unwrap();
        let u_aimp = scei::ion_aimp(&unrestricted.basis, &unrestricted.spin_sets(), -1.0, &fit, scei::CoulombFit::Scan(20), None, 1.0).unwrap().aimp;
        assert_eq!(unrestricted.spin_sets().len(), 2);
        for (r, u) in aimp.shells.iter().zip(u_aimp.shells.iter()) {
            assert_eq!(r.occupations, u.occupations);
            for (a, b) in r.orbital_energies.iter().zip(u.orbital_energies.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
        }
        std::fs::remove_file(&input).ok();
    }
}
