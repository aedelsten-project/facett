// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The command line: every flag this binary accepts, parsed in one pass into SystemArgs (the system and the
// resources, shared by every stage) and the stage's own parameters.

use std::env;

use integrals;
use mcscf::{CasciParameters, McscfParameters};
use runtime::keys::{Key, KeyKind};
use orbitals::{GuessFock, StartFrom};
use scf::SCFParameters;
use rspt2::mp2_stage::Mp2Parameters;
use rspt2::stage::Caspt2Parameters;
use response::stage::ResponseParameters;
use state_interaction::StateInteractionParameters;

/// The stage a run performs: the first argument names it (`scf`, `casci`, `casscf`, `symmetry`, `guess`); without one
/// it is the SCF.
pub(crate) enum Stage {
    Scf { params: SCFParameters, start: ScfStart },
    Casci(CasciParameters),
    /// The MCSCF with the CI as its solver: the CASCI's keys plus the orbital optimization's.
    Casscf(McscfParameters),
    /// State interaction between the states of the job's CASSCF stages since the previous `si` stage, and of the runs
    /// in its `runs` files (a CASSCF's `.casscf.h5`, a CASPT2 or NEVPT2 stage's `.pt2.h5`). On its own (`si --runs
    /// a.pt2.h5,b.pt2.h5`), of the files only.
    StateInteraction(StateInteractionParameters),
    /// SS-CASPT2 on a CASSCF's states: in a job, of the previous `casscf` stage; on
    /// its own (`caspt2 --from mol.casscf.h5`), of an earlier run's orbital file.
    Caspt2(Caspt2Parameters),
    /// MP2 on an SCF's orbitals (RMP2 on a closed-shell set, UMP2 on a UHF's): in a job, of the previous stage; on
    /// its own (`mp2 --orbitals mol.scf.h5`), of an orbital file.
    Mp2(Mp2Parameters),
    /// Linear response of the job's SCF (TDHF/RPA): excitations, transition moments, the polarizability. In a job only,
    /// after an `scf` stage.
    Response(ResponseParameters),
    /// Natural transition orbitals from a states file (a state interaction's or a response's): in a job, of its last
    /// states file unless `from` names one.
    Nto(crate::nto::NtoParameters),
    /// The nuclear gradient of the job's SCF (Hartree-Fock, restricted or unrestricted, in its embedding). In a job
    /// only, after an `scf` stage.
    Gradient(gradients::GradientParameters),
    /// The geometry optimization of the QM atoms from the job's SCF (Hartree-Fock or Kohn-Sham, in its embedding),
    /// each geometry's SCF with that stage's parameters. In a job only, after an `scf` stage.
    Optimize(gradients::OptimizeParameters),
    /// The dry run: detect the point group of the QM region, print it and exit.
    /// Only system flags.
    Symmetry,
    /// The guess orbitals only: the guess Fock matrix diagonalized and written to an orbital file to inspect and edit
    /// (pegamoid) before an SCF restarts from it. Runs on its own, like `symmetry`.
    Guess(GuessParameters),
}

/// The `guess` stage's flags: which guess Fock matrix, and the charge and multiplicity its aufbau occupations are for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GuessParameters {
    pub(crate) guess: GuessFock,
    pub(crate) charge: f64,
    /// `None`: the lowest the electron count allows (singlet or doublet).
    pub(crate) multiplicity: Option<usize>,
}

impl Default for GuessParameters {
    fn default() -> Self {
        GuessParameters { guess: GuessFock::default(), charge: 0.0, multiplicity: None }
    }
}

impl GuessParameters {
    /// The guess stage's keys.
    pub(crate) const KEYS: &'static [Key] = &[
        Key { name: "guess", kind: KeyKind::Text, default: "model", help: "The guess Fock matrix: `model` (the model Fockian), `core` (the one-electron Hamiltonian) or `sap` (with a superposition of atomic potentials)." },
        Key { name: "charge", kind: KeyKind::Number, default: "0", help: "The total charge the aufbau occupations are for." },
        Key { name: "multiplicity", kind: KeyKind::Integer, default: "lowest", help: "The spin multiplicity the aufbau occupations are for (default: 1 or 2, by the electron count)." },
    ];

    /// Sets one key from its text value. Unknown keys and bad values are errors.
    pub(crate) fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "guess" => self.guess = GuessFock::parse(value).ok_or_else(|| format!("guess: '{value}' is not model, core or sap"))?,
            "charge" => match value.parse::<f64>() {
                Ok(charge) if charge.is_finite() => self.charge = charge,
                _ => return Err(format!("charge: '{value}' is not a number")),
            },
            "multiplicity" => match value.parse::<usize>() {
                Ok(m) if m >= 1 => self.multiplicity = Some(m),
                _ => return Err(format!("multiplicity: '{value}' is not a positive integer")),
            },
            _ => return Err(format!("'{key}' is not an option of guess")),
        }
        Ok(())
    }
}

/// `--symmetry c1|auto|<name>`: the point group a run uses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum SymmetryChoice {
    /// No symmetry (the default): aedelsten's set_symmetry is never called.
    #[default]
    C1,
    /// `auto`: the molecule's full group (aedelsten::PointGroupRequest::Highest).
    Highest,
    /// A group by name, the full group or a subgroup, as given (aedelsten matches it case-insensitively).
    Named(String),
}

/// The nuclear charge distribution (`--nucleus`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Nucleus {
    Point,
    /// A Gaussian charge distribution (aedelsten::FiniteModel::VisscherDyall).
    Gaussian,
}

// The system's options, shared by every stage: what is computed on (the centres, the basis representation, the
// nucleus, relativity, embedding), the resources, and how the integrals are held and screened. Read through the key
// table `SystemArgs::KEYS` (`set`); a stage's own options are in its parameter struct.
#[derive(Clone)]
pub(crate) struct SystemArgs {
    /// `system`: the file of the centres and their basis sets or potentials.
    pub(crate) file: String,
    /// `eri-storage`: `None` (auto) leaves the choice to the system's setup (`integrals::choose_eri_storage`, direct
    /// under MPI).
    pub(crate) eri_storage_override: Option<integrals::EriStorage>,
    /// `memory`: the budget per rank every stage plans against.
    pub(crate) memory: runtime::budget::Budget,
    /// `integral-scratch`: the integral library's scratch per rank in bytes; `None`: the need measured from the basis.
    pub(crate) scratch: Option<usize>,
    /// `threads`: the BLAS threads per rank in the large products.
    pub(crate) threads: runtime::threads::Setting,
    /// `x2c`: the spin-free X2C one-electron Hamiltonian; with `x2c-picture-change` and `spin-orbit` in
    /// `x2c_picture_change`, read together through `x2c_options`.
    pub(crate) x2c: bool,
    /// The potentials transformed with the X2C Hamiltonian, and the spin-orbit integrals.
    pub(crate) x2c_picture_change: integrals::X2COptions,
    /// `nucleus`; `None`: Gaussian with X2C, point otherwise (`nucleus()`).
    pub(crate) nucleus: Option<Nucleus>,
    /// `sap-fit`; `None`: GRASP with X2C, HelFEM otherwise (`sap_fit()`).
    pub(crate) sap_fit: Option<aedelsten::SapFit>,
    /// `properties`: the population analyses after an SCF and for each CASSCF state.
    pub(crate) properties: properties::Analyses,
    /// `contraction`: how the basis sets' contractions are represented.
    pub(crate) contraction: aedelsten::ContractionType,
    /// `multipoles`: an xfield file of point charges and multipoles (`basis::charge_carriers::read_xfield`).
    pub(crate) xfield: Option<String>,
    /// `polarizable-sites`: an xfield file with polarizabilities (may be the `multipoles` file).
    pub(crate) polarizable: Option<String>,
    /// `pe-potential`: a potential file of the polarizable-embedding library (`potfile.rs`), converted to an xfield
    /// file that then serves as `multipoles` and `polarizable-sites`.
    pub(crate) pot: Option<String>,
    /// `schwarz-threshold`; `None`: the default (`resolve_screening`).
    pub(crate) schwarz_threshold: Option<integrals::SchwarzLevels>,
    /// `overlap-threshold`; `None`: the default.
    pub(crate) overlap_threshold: Option<f64>,
    /// Bad values found while parsing, a hard error once all options are in.
    pub(crate) argument_errors: Vec<String>,
    /// `damping = "thole"`.
    pub(crate) thole_damping: bool,
    /// `recompute-static-field`.
    pub(crate) recompute_static_field: bool,
    /// The effective external field in the dipole operators (off with `no-eef`).
    pub(crate) eef: bool,
    /// `symmetry`.
    pub(crate) symmetry: SymmetryChoice,
    /// `symmetry-axis`: the named subgroup's principal axis.
    pub(crate) symmetry_axis: Option<[f64; 3]>,
    /// `symmetry-tolerance` (bohr); `None`: the library's default.
    pub(crate) symmetry_tolerance: Option<f64>,
}

impl Default for SystemArgs {
    fn default() -> Self {
        SystemArgs {
            file: String::new(),
            eri_storage_override: None,
            memory: runtime::budget::Budget::default(),
            scratch: None,
            threads: runtime::threads::Setting::Auto,
            x2c: false,
            x2c_picture_change: integrals::X2COptions::default(),
            nucleus: None,
            sap_fit: None,
            properties: properties::Analyses::default(),
            contraction: aedelsten::ContractionType::General,
            xfield: None,
            polarizable: None,
            pot: None,
            schwarz_threshold: None,
            overlap_threshold: None,
            argument_errors: Vec::new(),
            thole_damping: false,
            recompute_static_field: false,
            eef: true,
            symmetry: SymmetryChoice::C1,
            symmetry_axis: None,
            symmetry_tolerance: None,
        }
    }
}

impl SystemArgs {
    /// The system's keys.
    pub(crate) const KEYS: &'static [Key] = &[
        Key { name: "system", kind: KeyKind::Text, default: "required", help: "The file of the centres and their basis sets or potentials: the QM atoms, ghost centres, embedding AIMPs (the manual's chapter on the system file)." },
        Key { name: "contraction", kind: KeyKind::Text, default: "general", help: "How the basis sets' contractions are represented: `general`, `segmented`, or `primitive` (the decontracted basis). With `start-system`, the start file's basis is taken to be in the same representation." },
        Key { name: "memory", kind: KeyKind::Number, default: "2", help: "The memory budget per MPI rank, in GiB." },
        Key { name: "integral-scratch", kind: KeyKind::Integer, default: "measured", help: "The integral library's scratch per rank, in whole MiB, instead of the need measured from the basis at setup (at least 1). The need follows the basis's largest shells and the job's stages, not the molecule; below it a warning, and a computation that needs more stops." },
        Key { name: "threads", kind: KeyKind::Text, default: "auto", help: "The BLAS threads per rank in the large products: `auto` or a count." },
        Key { name: "eri-storage", kind: KeyKind::Text, default: "auto", help: "The two-electron integrals: `stored` keeps the dense n^4 tensor (two with a range-separated functional), `direct` recomputes them in every Fock build. `auto` is `direct` under MPI; otherwise `stored` while the tensors fit both what `memory` leaves after the integral library's scratch and 3 GiB (about 126 basis functions under the 2 GiB default; 119 range-separated), `direct` beyond." },
        Key { name: "properties", kind: KeyKind::Text, default: "mulliken", help: "The population analyses printed after an SCF and for each CASSCF state: `mulliken` (with Mayer bond orders), `loprop` (with local dipoles and second moments), `both`, or `none`." },
        Key { name: "x2c", kind: KeyKind::Switch, default: "off", help: "The spin-free exact two-component (X2C) one-electron Hamiltonian, formed in the decontracted basis and contracted back. Not with core AIMPs. Embedding AIMPs and external multipoles are added after the transformation, non-relativistically, unless `x2c-picture-change` says otherwise." },
        Key { name: "x2c-picture-change", kind: KeyKind::Text, default: "none", help: "With `x2c`: comma-separated potentials that also go into the X2C transformation, with their picture change: `multipoles` (the `multipoles` file's), `aimps` (the embedding AIMPs' Coulomb part; their exchange stays outside, non-relativistic)." },
        Key { name: "spin-orbit", kind: KeyKind::Text, default: "none", help: "With `x2c`: the spin-orbit integrals. `amfi`: the one-electron term (the X2C picture change of the potentials' p x Vp) and the atomic mean-field two-electron term (each neutral atom's ground-state density, one-centre); `one-electron`: the one-electron term alone; `none`. The one-electron Hamiltonian stays spin-free; the state interaction uses them, spin-free stages ignore them." },
        Key { name: "nucleus", kind: KeyKind::Text, default: "gaussian with x2c, else point", help: "The nuclear charge distribution: `point` charges, or `gaussian` (Visscher-Dyall exponents). Changes the nuclear repulsion as well as the attraction." },
        Key { name: "sap-fit", kind: KeyKind::Text, default: "grasp with x2c, else helfem", help: "The atoms' fitted potentials of the `sap` start: from four-component (`grasp`) or nonrelativistic (`helfem`) atoms. Either works with either Hamiltonian; the potential is added after the X2C transformation, never picture-changed." },
        Key { name: "multipoles", kind: KeyKind::Text, default: "none", help: "An xfield file of external point charges and multipoles (any order) in the Hamiltonian." },
        Key { name: "polarizable-sites", kind: KeyKind::Text, default: "none", help: "An xfield file with polarizabilities: polarizable sites (may be the `multipoles` file)." },
        Key { name: "pe-potential", kind: KeyKind::Text, default: "none", help: "A potential file of the polarizable-embedding library (as Dalton's `-pot` takes it): its multipoles and polarizabilities, as `multipoles` and `polarizable-sites` would read them. Not with either." },
        Key { name: "damping", kind: KeyKind::Text, default: "none", help: "`thole`: Thole damping of the dipole-dipole coupling between polarizable sites; `none`." },
        Key { name: "recompute-static-field", kind: KeyKind::Switch, default: "off", help: "Do not keep the static field at the polarizable sites in memory; recompute it in every Fock build." },
        Key { name: "no-eef", kind: KeyKind::Switch, default: "off", help: "With polarizable sites: leave out the effective external field (the sites' response to the external field) from the dipole operators of the response and the state interaction." },
        Key { name: "schwarz-threshold", kind: KeyKind::Text, default: "1e-9,1e-11", help: "The Schwarz thresholds of the integral-direct builds, `A,B`: an iterative stage starts at `A` and tightens in steps of 10 to `B`, at which it converges; the integral setup and the later stages use `B`. One value is both; `0` turns the screening off. No effect on stored integrals. In a job file also `[1e-9, 1e-11]`." },
        Key { name: "overlap-threshold", kind: KeyKind::Number, default: "B / 100 (1e-13)", help: "Primitive pairs whose overlap falls below it are dropped when the shell pairs are formed; `0` turns it off." },
        Key { name: "symmetry", kind: KeyKind::Text, default: "c1", help: "The point group: `c1` (none), `auto` (the highest the centres have), or a group's name (the highest or one of its subgroups). The orbitals and states are labelled by irreps, the SCF's and CASSCF's solutions kept symmetric, a CASSCF level's roots rotated onto pure components, and `optimize` keeps the geometry's symmetry. A geometry outside the tolerance, or a group with complex characters, stops the run. `facett symmetry --system <file>` reports the group without computing anything." },
        Key { name: "symmetry-axis", kind: KeyKind::Text, default: "none", help: "The principal axis `x,y,z` of a named subgroup, to choose its orientation." },
        Key { name: "symmetry-tolerance", kind: KeyKind::Number, default: "1e-8", help: "How far a centre may be from its symmetric position (bohr)." },
    ];

    /// The X2C options, or `None` for a non-relativistic run.
    pub(crate) fn x2c_options(&self) -> Option<integrals::X2COptions> {
        self.x2c.then_some(self.x2c_picture_change)
    }

    /// The nuclear model: as given, otherwise Gaussian with X2C and point without.
    pub(crate) fn nucleus(&self) -> Nucleus {
        self.nucleus.unwrap_or(if self.x2c { Nucleus::Gaussian } else { Nucleus::Point })
    }

    /// The SAP guess's fits: as given, otherwise the four-component atoms' with X2C and the nonrelativistic ones'
    /// without.
    pub(crate) fn sap_fit(&self) -> aedelsten::SapFit {
        self.sap_fit.unwrap_or(if self.x2c { aedelsten::SapFit::Grasp } else { aedelsten::SapFit::HelFem })
    }

    /// Options that only make sense together, checked once all are in (so order does not matter). Recorded in
    /// argument_errors.
    fn check_consistency(&mut self) {
        if !self.x2c && self.x2c_picture_change.spin_orbit {
            self.argument_errors.push("spin-orbit needs x2c (the spin-orbit integrals come from its picture change)".to_string());
        }
        let picture_change = integrals::X2COptions { spin_orbit: false, amfi: false, ..self.x2c_picture_change };
        if !self.x2c && picture_change != integrals::X2COptions::default() {
            self.argument_errors.push("x2c-picture-change needs x2c".to_string());
        }
        if self.pot.is_some() && (self.xfield.is_some() || self.polarizable.is_some()) {
            self.argument_errors.push("pe-potential brings its own multipoles and polarizabilities: not with multipoles or polarizable-sites".to_string());
        }
        if self.symmetry_axis.is_some() && !matches!(self.symmetry, SymmetryChoice::Named(_)) {
            self.argument_errors.push("symmetry-axis needs a group name in symmetry (e.g. C2v)".to_string());
        }
    }

    /// Sets one key from its text value (`"true"` for a switch). Unknown keys and bad values are errors.
    pub(crate) fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        use runtime::keys::{one_of, switch};
        match key {
            "system" => self.file = value.to_string(),
            "contraction" => {
                self.contraction = match one_of(key, value, &["general", "segmented", "primitive"])? {
                    "general" => aedelsten::ContractionType::General,
                    "segmented" => aedelsten::ContractionType::Segmented,
                    _ => aedelsten::ContractionType::Primitive,
                }
            }
            "memory" => {
                let gib = value.parse::<f64>().map_err(|_| format!("memory: '{value}' is not a number of GiB"))?;
                self.memory = runtime::budget::Budget::given_gib(gib).map_err(|e| format!("memory: {e}"))?;
            }
            "integral-scratch" => match value.parse::<usize>() {
                Ok(mib) if mib > 0 => self.scratch = Some(mib << 20),
                _ => return Err(format!("integral-scratch: '{value}' is not a whole number of MiB above 0 (e.g. 128)")),
            },
            "threads" => self.threads = value.parse::<runtime::threads::Setting>().map_err(|e| format!("threads: {e}"))?,
            "eri-storage" => {
                self.eri_storage_override = match one_of(key, value, &["auto", "stored", "direct"])? {
                    "auto" => None,
                    "stored" => Some(integrals::EriStorage::Stored),
                    _ => Some(integrals::EriStorage::Direct),
                }
            }
            "properties" => {
                self.properties = properties::Analyses::parse(value).ok_or_else(|| format!("properties: '{value}' is not mulliken, loprop, both or none"))?
            }
            "x2c" => self.x2c = switch(key, value)?,
            "x2c-picture-change" => {
                for item in value.split(',').map(str::trim) {
                    match one_of(key, item, &["multipoles", "aimps"])? {
                        "multipoles" => self.x2c_picture_change.include_multipoles = true,
                        _ => self.x2c_picture_change.include_embedding_aimps = true,
                    }
                }
            }
            "spin-orbit" => {
                let (spin_orbit, amfi) = match one_of(key, value, &["none", "amfi", "one-electron"])? {
                    "none" => (false, false),
                    "amfi" => (true, true),
                    _ => (true, false),
                };
                self.x2c_picture_change.spin_orbit = spin_orbit;
                self.x2c_picture_change.amfi = amfi;
            }
            "nucleus" => {
                self.nucleus = Some(match one_of(key, value, &["point", "gaussian"])? {
                    "point" => Nucleus::Point,
                    _ => Nucleus::Gaussian,
                })
            }
            "sap-fit" => {
                self.sap_fit = Some(match one_of(key, value, &["grasp", "helfem"])? {
                    "grasp" => aedelsten::SapFit::Grasp,
                    _ => aedelsten::SapFit::HelFem,
                })
            }
            "multipoles" => self.xfield = Some(value.to_string()),
            "polarizable-sites" => self.polarizable = Some(value.to_string()),
            "pe-potential" => self.pot = Some(value.to_string()),
            "damping" => self.thole_damping = one_of(key, value, &["none", "thole"])? == "thole",
            "recompute-static-field" => self.recompute_static_field = switch(key, value)?,
            "no-eef" => self.eef = !switch(key, value)?,
            "schwarz-threshold" => self.schwarz_threshold = Some(parse_schwarz_levels(key, value)?),
            "overlap-threshold" => self.overlap_threshold = Some(parse_threshold(key, value)?),
            "symmetry" => {
                self.symmetry = match value.to_lowercase().as_str() {
                    "c1" => SymmetryChoice::C1,
                    "auto" => SymmetryChoice::Highest,
                    _ => SymmetryChoice::Named(value.to_string()),
                }
            }
            "symmetry-axis" => {
                let parsed: Result<Vec<f64>, _> = value.split(',').map(|t| t.trim().parse::<f64>()).collect();
                match parsed.as_deref() {
                    Ok(&[x, y, z]) if [x, y, z].iter().all(|c| c.is_finite()) && x * x + y * y + z * z > 0.0 => self.symmetry_axis = Some([x, y, z]),
                    _ => return Err(format!("symmetry-axis: '{value}' is not a non-zero direction x,y,z (e.g. 0,0,1)")),
                }
            }
            "symmetry-tolerance" => match value.parse::<f64>() {
                Ok(t) if t.is_finite() && t > 0.0 => self.symmetry_tolerance = Some(t),
                _ => return Err(format!("symmetry-tolerance: '{value}' is not a distance > 0 in bohr (e.g. 1e-6)")),
            },
            _ => return Err(format!("'{key}' is not a system option")),
        }
        Ok(())
    }
}

/// The SCF's start and restart file (`start`, `start-system`, `checkpoint`): the driver's part of the SCF's keys. A
/// CASCI or CASSCF has the first two in its own key table, a CASSCF the third.
pub(crate) struct ScfStart {
    /// `start`: a guess Fock matrix by name, or a file (a final `.scf.h5` or a raw restart file, see
    /// hdf5/restart.rs); `None`: the default guess.
    pub(crate) start: Option<StartFrom>,
    /// `start-system`: the system file the start file was written for, when that is not this calculation's.
    pub(crate) start_input: Option<String>,
    /// `checkpoint`: Fock builds between writes of the restart file next to the system file (0: none).
    pub(crate) checkpoint: usize,
}

impl Default for ScfStart {
    fn default() -> Self {
        ScfStart { start: None, start_input: None, checkpoint: ScfStart::CHECKPOINT }
    }
}

impl ScfStart {
    /// The keys of the SCF's start and restart file.
    pub(crate) const KEYS: &'static [Key] = &[
        Key { name: "start", kind: KeyKind::Text, default: "model", help: "Where the SCF starts: `model` (the model Fockian, projected from an ANO-RCC reference basis), `core` (the one-electron Hamiltonian), `sap` (the one-electron Hamiltonian plus a superposition of atomic potentials; all-electron only), or an orbital file (a `.scf.h5` or a restart file)." },
        Key { name: "start-system", kind: KeyKind::Text, default: "none", help: "The system file the start file was written for, when it differs from this one: the orbitals are projected onto this basis." },
        Key { name: "checkpoint", kind: KeyKind::Integer, default: "10", help: "Fock builds between writes of the restart file (0: none)." },
    ];
    /// Fock builds between checkpoints by default.
    pub(crate) const CHECKPOINT: usize = 10;

    /// From a guess.
    #[cfg(test)]
    pub(crate) fn guess(guess: GuessFock) -> ScfStart {
        ScfStart { start: Some(StartFrom::Guess(guess)), ..ScfStart::default() }
    }

    /// Sets one key from its text value. Unknown keys and bad values are errors.
    pub(crate) fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "start" => self.start = Some(StartFrom::parse(value)),
            "start-system" => self.start_input = Some(value.to_string()),
            "checkpoint" => self.checkpoint = value.parse::<usize>().map_err(|_| format!("checkpoint: '{value}' is not a count of Fock builds (0: no restart file)"))?,
            _ => return Err(format!("'{key}' is not an SCF option")),
        }
        Ok(())
    }
}

/// A screening threshold from the command line: a finite number >= 0 (0 turns that screening off),
/// written as the threshold itself (`1e-10`), not as an exponent. Anything else is an error: a
/// typo must not silently change how accurate the integrals are.
pub(crate) fn parse_threshold(flag: &str, value: &str) -> Result<f64, String> {
    match value.parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Ok(v),
        _ => Err(format!("invalid value '{value}' for {flag}: expected a number >= 0, written as the threshold itself (e.g. 1e-10)")),
    }
}

/// The Schwarz thresholds `A,B` of `--schwarz-threshold` (or one value, `A = B`), each as `parse_threshold` takes it,
/// checked by `SchwarzLevels::new` (B not above A, 0 for both or neither).
pub(crate) fn parse_schwarz_levels(flag: &str, value: &str) -> Result<integrals::SchwarzLevels, String> {
    let values = value.split(',').map(|v| parse_threshold(flag, v.trim())).collect::<Result<Vec<f64>, String>>()?;
    match values[..] {
        [one] => integrals::SchwarzLevels::new(one, one),
        [start, last] => integrals::SchwarzLevels::new(start, last).map_err(|e| format!("{flag}: {e}")),
        _ => Err(format!("invalid value '{value}' for {flag}: one threshold, or two (the first and the final), e.g. 1e-9,1e-11")),
    }
}

/// Parses the command line: an optional stage name, then the options, each from the system's key table or the
/// stage's (`--key value`, a switch `--key` alone). Anything else is an error.
pub(crate) fn parse_args() -> Result<(SystemArgs, Stage), String> {
    parse_args_from(&env::args().collect::<Vec<String>>())
}

pub(crate) fn parse_args_from(args: &[String]) -> Result<(SystemArgs, Stage), String> {
    let (mut stage, first) = match args.get(1).map(String::as_str) {
        Some("casci") => (Stage::Casci(CasciParameters::default()), 2),
        Some("casscf") => (Stage::Casscf(McscfParameters::default()), 2),
        Some("caspt2") => (Stage::Caspt2(Caspt2Parameters::default()), 2),
        Some("mp2") => (Stage::Mp2(Mp2Parameters::default()), 2),
        Some("si") => (Stage::StateInteraction(StateInteractionParameters::default()), 2),
        Some("nevpt2") => (Stage::Caspt2(Caspt2Parameters { method: rspt2::stage::Method::Nevpt2, ..Caspt2Parameters::default() }), 2),
        Some("symmetry") => (Stage::Symmetry, 2),
        Some("guess") => (Stage::Guess(GuessParameters::default()), 2),
        Some("scf") => (Stage::Scf { params: SCFParameters::default(), start: ScfStart::default() }, 2),
        _ => (Stage::Scf { params: SCFParameters::default(), start: ScfStart::default() }, 1),
    };
    let mut system = SystemArgs::default();
    let mut tables = vec![SystemArgs::KEYS];
    tables.extend(stage.keys());
    let what = format!("{} or of the system (facett help {})", stage.name(), stage.name());
    let mut errors = runtime::keys::walk(&args[first.min(args.len())..], &tables, &what, |key, value| {
        if runtime::keys::find(&[SystemArgs::KEYS], key).is_some() { system.set(key, value) } else { stage.set(key, value) }
    })
    .err()
    .unwrap_or_default();
    system.check_consistency();
    stage.check(&mut errors);
    errors.extend(system.argument_errors.iter().cloned());
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    Ok((system, stage))
}

impl Stage {
    /// The stage's name: the command line's stage and the job file's `method`.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Stage::Scf { .. } => "scf",
            Stage::Casci(_) => "casci",
            Stage::Casscf(_) => "casscf",
            Stage::StateInteraction(_) => "si",
            Stage::Caspt2(p) => match p.method {
                rspt2::stage::Method::Caspt2 => "caspt2",
                rspt2::stage::Method::Nevpt2 => "nevpt2",
            },
            Stage::Mp2(_) => "mp2",
            Stage::Response(_) => "response",
            Stage::Nto(_) => "nto",
            Stage::Gradient(_) => "gradient",
            Stage::Optimize(_) => "optimize",
            Stage::Symmetry => "symmetry",
            Stage::Guess(_) => "guess",
        }
    }

    /// The stage's key tables (the system's aside).
    pub(crate) fn keys(&self) -> Vec<&'static [Key]> {
        match self {
            Stage::Scf { .. } => vec![ScfStart::KEYS, SCFParameters::KEYS],
            Stage::Casci(_) => vec![CasciParameters::KEYS],
            Stage::Casscf(_) => vec![McscfParameters::KEYS, CasciParameters::KEYS],
            Stage::StateInteraction(_) => vec![StateInteractionParameters::KEYS],
            Stage::Caspt2(_) => vec![Caspt2Parameters::KEYS],
            Stage::Mp2(_) => vec![Mp2Parameters::KEYS],
            Stage::Response(_) => vec![ResponseParameters::KEYS],
            Stage::Nto(_) => vec![crate::nto::NtoParameters::KEYS],
            Stage::Gradient(_) => vec![gradients::GradientParameters::KEYS],
            Stage::Optimize(_) => vec![gradients::OptimizeParameters::KEYS],
            Stage::Symmetry => Vec::new(),
            Stage::Guess(_) => vec![GuessParameters::KEYS],
        }
    }

    /// Sets one of the stage's keys from its text value (`"true"` or `"false"` for a switch).
    pub(crate) fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match self {
            Stage::Scf { params, start } => {
                if runtime::keys::find(&[ScfStart::KEYS], key).is_some() { start.set(key, value) } else { params.set(key, value) }
            }
            Stage::Casci(casci) => casci.set(key, value),
            Stage::Casscf(casscf) => casscf.set(key, value),
            Stage::StateInteraction(si) => si.set(key, value),
            Stage::Caspt2(caspt2) => caspt2.set(key, value),
            Stage::Mp2(mp2) => mp2.set(key, value),
            Stage::Response(response) => response.set(key, value),
            Stage::Nto(nto) => nto.set(key, value),
            Stage::Gradient(gradient) => gradient.set(key, value),
            Stage::Optimize(optimize) => optimize.set(key, value),
            Stage::Symmetry => Err(format!("'{key}' is not an option of symmetry (it takes the system options only)")),
            Stage::Guess(guess) => guess.set(key, value),
        }
    }

    /// The stage's checks once all options are in (combinations, required options), into `errors`.
    fn check(&mut self, errors: &mut Vec<String>) {
        self.check_in_job(false, errors);
    }

    /// `check`, for a stage of a job: one after the first (`chained`) may leave out `orbitals` and `guess`, and then
    /// starts from the previous stage's orbitals.
    pub(crate) fn check_in_job(&mut self, chained: bool, errors: &mut Vec<String>) {
        match self {
            Stage::Scf { .. } => {}
            Stage::Casci(casci) => check_correlated_start(casci, "casci", chained, errors),
            Stage::Casscf(casscf) => check_correlated_start(&casscf.ci, "casscf", chained, errors),
            // On its own it needs files; in a job its states are checked against the other stages
            // (job::check_state_interactions).
            Stage::StateInteraction(si) => {
                if !chained && si.runs.is_empty() {
                    errors.push("si needs --runs <.casscf.h5 or .pt2.h5 files, comma-separated> (in a job, it may follow casscf stages instead)".to_string());
                }
            }
            // On its own it needs the file; in a job after a casscf stage it may take that stage's states instead.
            Stage::Caspt2(caspt2) => {
                if !chained && caspt2.from.is_none() {
                    let name = caspt2.method.name().to_lowercase();
                    errors.push(format!("{name} needs --from <a CASSCF's .casscf.h5> (in a job, it may follow a casscf stage instead)"));
                }
            }
            // On its own it needs the file; in a job it may take the previous stage's orbitals instead.
            Stage::Mp2(mp2) => {
                if !chained && mp2.from.is_none() {
                    errors.push("mp2 needs --from <an SCF's .scf.h5> (in a job, it may follow an scf stage instead)".to_string());
                }
            }
            // The SCF of the job (job::check_response).
            Stage::Response(_) => {
                if !chained {
                    errors.push("response takes the SCF of a job: put it after an scf stage in a job file".to_string());
                }
            }
            // In a job it may take the job's last states file; first in a job it needs its file.
            Stage::Nto(nto) => {
                if !chained && nto.from.is_none() {
                    errors.push("nto needs from = <a .states.h5 of a state interaction or a response> (in a job, it may follow an si or response stage instead)".to_string());
                }
            }
            // The SCF of the job (job::check_gradient).
            Stage::Gradient(_) => {
                if !chained {
                    errors.push("gradient takes the SCF of a job: put it after an scf stage in a job file".to_string());
                }
            }
            Stage::Optimize(_) => {
                if !chained {
                    errors.push("optimize takes the SCF of a job: put it after an scf stage in a job file".to_string());
                }
            }
            Stage::Symmetry | Stage::Guess(_) => {}
        }
    }
}

impl SystemArgs {
    /// `check_consistency` for a job file's `[system]`, its errors into `errors`.
    pub(crate) fn check_job_consistency(&mut self, errors: &mut Vec<String>) {
        self.check_consistency();
        errors.append(&mut self.argument_errors);
    }
}

/// The checks a correlated stage's CASCI parameters need once all flags are in: consistent weights, and at most one
/// source of starting orbitals, at least one unless the stage is `chained` (it then takes the previous stage's).
fn check_correlated_start(ci: &CasciParameters, stage: &str, chained: bool, errors: &mut Vec<String>) {
    if let Err(e) = ci.state_weights(ci.roots) {
        errors.push(e);
    }
    if ci.start_input.is_some() && ci.start.as_ref().and_then(StartFrom::file).is_none() {
        errors.push(format!("{stage}: start-system names the system of a start file, and start names none"));
    }
    if ci.start.is_none() && !chained {
        errors.push(format!("{stage} needs --start <an orbital file, or a guess: model, core or sap>"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The system options of `list`, bad values recorded in `argument_errors`.
    fn args(list: &[&str]) -> SystemArgs {
        let argv: Vec<String> = list.iter().map(|s| s.to_string()).collect();
        let mut system = SystemArgs::default();
        let errors = runtime::keys::walk(&argv, &[SystemArgs::KEYS], "the system", |key, value| system.set(key, value)).err().unwrap_or_default();
        system.argument_errors.extend(errors);
        system
    }

    /// The SCF's start keys of `list`.
    fn start(list: &[&str]) -> Result<ScfStart, String> {
        let argv: Vec<String> = list.iter().map(|s| s.to_string()).collect();
        let mut start = ScfStart::default();
        runtime::keys::walk(&argv, &[ScfStart::KEYS], "the SCF", |key, value| start.set(key, value)).map_err(|e| e.join("\n"))?;
        Ok(start)
    }

    fn argv(list: &[&str]) -> Vec<String> {
        std::iter::once("prog").chain(list.iter().copied()).map(String::from).collect()
    }

    /// The error of a command line that is not valid.
    fn error(list: &[&str]) -> String {
        parse_args_from(&argv(list)).err().expect("an error")
    }

    /// One name per option: no stage key is also a system key, and no key appears twice in a stage's tables.
    #[test]
    fn every_option_has_one_name() {
        let stages = [
            Stage::Scf { params: SCFParameters::default(), start: ScfStart::default() },
            Stage::Casci(CasciParameters::default()),
            Stage::Casscf(McscfParameters::default()),
            Stage::StateInteraction(StateInteractionParameters::default()),
            Stage::Caspt2(Caspt2Parameters::default()),
            Stage::Mp2(Mp2Parameters::default()),
            Stage::Response(ResponseParameters::default()),
            Stage::Nto(crate::nto::NtoParameters::default()),
            Stage::Gradient(gradients::GradientParameters::default()),
            Stage::Optimize(gradients::OptimizeParameters::default()),
            Stage::Guess(GuessParameters::default()),
        ];
        for stage in &stages {
            let mut names: Vec<&str> = SystemArgs::KEYS.iter().chain(stage.keys().into_iter().flatten()).map(|k| k.name).collect();
            let all = names.len();
            names.sort_unstable();
            names.dedup();
            assert_eq!(names.len(), all, "{}: a key twice", stage.name());
        }
    }

    /// Short forms and aliases are not options; neither are the names of development.
    #[test]
    fn short_forms_and_aliases_are_not_options() {
        assert!(error(&["-f", "x.inp"]).contains("unexpected argument '-f'"));
        assert!(error(&["--file", "x.inp"]).contains("--file is not an option"));
        assert!(error(&["--system", "x.inp", "--functional", "pbe"]).contains("--functional is not an option"));
        assert!(error(&["--system", "x.inp", "--scf-convergence", "1e-8"]).contains("--scf-convergence is not an option"));
        assert_eq!(args(&["--eri-storage", "s1"]).argument_errors, ["eri-storage: 's1' is not auto, stored or direct"]);
        assert_eq!(args(&["--nucleus", "finite"]).argument_errors.len(), 1);
        assert_eq!(args(&["--symmetry", "none"]).symmetry, SymmetryChoice::Named("none".to_string()));
    }

    /// The SCF warns about nothing: an unknown option is an error, as in every stage.
    #[test]
    fn an_unknown_scf_option_is_an_error() {
        assert_eq!(error(&["--system", "x.inp", "--no-such-option", "1"]), "--no-such-option is not an option of scf or of the system (facett help scf)\nunexpected argument '1' (options are --key value, or --key for a switch)");
    }

    /// A switch is bare: `--x2c`, never `--x2c yes`.
    #[test]
    fn a_switch_takes_no_value() {
        let (system, _) = parse_args_from(&argv(&["--system", "x.inp", "--x2c", "--stability"])).unwrap();
        assert!(system.x2c);
        assert!(error(&["--system", "x.inp", "--x2c", "yes"]).contains("unexpected argument 'yes'"));
    }

    #[test]
    fn the_effective_external_field_is_on_unless_turned_off() {
        assert!(args(&[]).eef);
        assert!(!args(&["--no-eef"]).eef);
    }

    #[test]
    fn the_start_key_takes_a_guess_by_name_and_anything_else_as_a_file() {
        assert_eq!(start(&["--start", "core"]).unwrap().start, Some(StartFrom::Guess(GuessFock::Core)));
        assert_eq!(start(&["--start", "Model"]).unwrap().start, Some(StartFrom::Guess(GuessFock::Model)));
        assert_eq!(start(&["--start", "SAP"]).unwrap().start, Some(StartFrom::Guess(GuessFock::Sap)));
        assert_eq!(start(&[]).unwrap().start, None);
        assert_eq!(start(&["--start", "x.scf.h5"]).unwrap().start, Some(StartFrom::File("x.scf.h5".to_string())));
    }

    #[test]
    fn the_scf_start_keys_are_the_scf_stages_not_the_systems() {
        for key in ScfStart::KEYS {
            assert!(runtime::keys::find(&[SystemArgs::KEYS], key.name).is_none(), "{}", key.name);
        }
        let s = start(&["--start", "r.h5", "--start-system", "r.inp"]).unwrap();
        assert_eq!((s.start.as_ref().and_then(StartFrom::file), s.start_input.as_deref()), (Some("r.h5"), Some("r.inp")));
        assert_eq!((start(&[]).unwrap().checkpoint, start(&["--checkpoint", "0"]).unwrap().checkpoint), (ScfStart::CHECKPOINT, 0));
        assert!(start(&["--checkpoint", "often"]).err().expect("an error").contains("checkpoint"));
        match parse_args_from(&argv(&["--system", "x.inp", "--start", "core", "--x2c"])).unwrap() {
            (system, Stage::Scf { start, .. }) => assert!(system.x2c && start.start == Some(StartFrom::Guess(GuessFock::Core))),
            _ => panic!("expected scf"),
        }
    }

    /// `pe-potential` takes a file; with `multipoles` or `polarizable-sites` beside it the combination is an error,
    /// alone it is not.
    #[test]
    fn a_potential_file_excludes_multipoles_and_polarizable_sites() {
        for other in ["--multipoles", "--polarizable-sites"] {
            let mut a = args(&["--pe-potential", "w.pot", other, "s.xfield"]);
            a.check_consistency();
            assert!(a.argument_errors.iter().any(|e| e.starts_with("pe-potential brings its own")), "{other}: {:?}", a.argument_errors);
        }
        let mut alone = args(&["--pe-potential", "w.pot"]);
        alone.check_consistency();
        assert_eq!((alone.pot.as_deref(), alone.argument_errors.len()), (Some("w.pot"), 0));
        let files = args(&["--multipoles", "m.xfield", "--polarizable-sites", "p.xfield"]);
        assert_eq!((files.xfield.as_deref(), files.polarizable.as_deref()), (Some("m.xfield"), Some("p.xfield")));
    }

    #[test]
    fn the_thresholds_are_parsed_and_bad_values_are_rejected() {
        let a = args(&["--schwarz-threshold", "1e-8", "--overlap-threshold", "1.0e-12"]);
        assert_eq!((a.schwarz_threshold, a.overlap_threshold), (Some(integrals::SchwarzLevels { start: 1e-8, last: 1e-8 }), Some(1e-12)));
        let pair = args(&["--schwarz-threshold", "1e-9,1e-11"]);
        assert_eq!(pair.schwarz_threshold, Some(integrals::SchwarzLevels { start: 1e-9, last: 1e-11 }));
        for bad in ["1e-11,1e-9", "1e-9,0", "0,1e-9", "1e-9,1e-10,1e-11", "1e-9,"] {
            let b = args(&["--schwarz-threshold", bad]);
            assert!(b.schwarz_threshold.is_none() && b.argument_errors.len() == 1, "{bad}: {:?}", b.argument_errors);
        }
        assert_eq!(args(&["--schwarz-threshold", "0"]).schwarz_threshold, Some(integrals::SchwarzLevels { start: 0.0, last: 0.0 }));
        let none = args(&[]);
        assert_eq!((none.schwarz_threshold, none.overlap_threshold), (None, None));
        assert_eq!(parse_threshold("x", "0"), Ok(0.0));
        assert!(a.argument_errors.is_empty());
        for bad in ["abc", "-1e-9", "-10", "nan", "inf", ""] {
            assert!(parse_threshold("x", bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn an_illegal_or_missing_threshold_is_recorded_as_an_error_not_defaulted() {
        let a = args(&["--overlap-threshold", "-10"]);
        assert_eq!(a.overlap_threshold, None);
        assert_eq!(a.argument_errors.len(), 1);
        assert!(a.argument_errors[0].contains("overlap-threshold") && a.argument_errors[0].contains("-10"));
        assert_eq!(args(&["--schwarz-threshold"]).argument_errors, ["--schwarz-threshold needs a value"]);
    }

    #[test]
    fn the_memory_budget_is_2_gib_per_rank_unless_given() {
        use runtime::budget::{Budget, BudgetSource};
        assert_eq!(args(&[]).memory, Budget::default());
        assert_eq!(args(&[]).memory.bytes(), 2 << 30);
        let given = args(&["--memory", "8"]);
        assert_eq!((given.memory.bytes(), given.memory.source()), (8 << 30, BudgetSource::Given));
        assert!(given.argument_errors.is_empty());
        for bad in [&["--memory", "0"][..], &["--memory", "lots"], &["--memory"]] {
            let a = args(bad);
            assert_eq!((a.memory, a.argument_errors.len()), (Budget::default(), 1), "{bad:?}");
        }
    }

    #[test]
    fn the_scratch_is_measured_unless_given_in_mib() {
        let default = None;
        assert_eq!(args(&[]).scratch, default);
        let given = args(&["--integral-scratch", "128"]);
        assert_eq!((given.scratch, given.argument_errors.len()), (Some(128 << 20), 0));
        for bad in [&["--integral-scratch", "0"][..], &["--integral-scratch", "1.5"], &["--integral-scratch", "lots"], &["--integral-scratch"]] {
            let a = args(bad);
            assert_eq!((a.scratch, a.argument_errors.len()), (default, 1), "{bad:?}");
        }
    }

    /// The BLAS threads per rank: "auto" unless given; a count below 1 or neither "auto" nor a count is an error, the
    /// default kept.
    #[test]
    fn the_blas_threads_are_auto_unless_given() {
        use runtime::threads::Setting;
        assert_eq!(args(&[]).threads, Setting::Auto);
        assert_eq!(args(&["--threads", "4"]).threads, Setting::Count(4));
        assert_eq!(args(&["--threads", "4", "--threads", "auto"]).threads, Setting::Auto);
        for bad in [&["--threads", "0"][..], &["--threads", "many"], &["--threads"]] {
            let a = args(bad);
            assert_eq!((a.threads, a.argument_errors.len()), (Setting::Auto, 1), "{bad:?}");
        }
    }

    #[test]
    fn the_eri_storage_is_auto_stored_or_direct() {
        assert_eq!(args(&[]).eri_storage_override, None);
        assert_eq!(args(&["--eri-storage", "stored"]).eri_storage_override, Some(integrals::EriStorage::Stored));
        assert_eq!(args(&["--eri-storage", "direct"]).eri_storage_override, Some(integrals::EriStorage::Direct));
        assert_eq!(args(&["--eri-storage", "direct", "--eri-storage", "auto"]).eri_storage_override, None);
    }

    #[test]
    fn the_nucleus_defaults_to_gaussian_with_x2c_and_point_without() {
        assert_eq!(args(&[]).nucleus(), Nucleus::Point);
        assert_eq!(args(&["--x2c"]).nucleus(), Nucleus::Gaussian);
        assert_eq!(args(&["--x2c", "--nucleus", "point"]).nucleus(), Nucleus::Point);
        assert_eq!(args(&["--nucleus", "gaussian"]).nucleus(), Nucleus::Gaussian);
        assert_eq!(args(&["--nucleus", "sphere"]).argument_errors.len(), 1);
    }

    #[test]
    fn the_sap_fits_default_to_grasp_with_x2c_and_helfem_without() {
        use aedelsten::SapFit;
        assert_eq!(args(&[]).sap_fit(), SapFit::HelFem);
        assert_eq!(args(&["--x2c"]).sap_fit(), SapFit::Grasp);
        assert_eq!(args(&["--x2c", "--sap-fit", "helfem"]).sap_fit(), SapFit::HelFem);
        assert_eq!(args(&["--sap-fit", "grasp"]).sap_fit(), SapFit::Grasp);
        assert_eq!(args(&["--sap-fit", "small"]).argument_errors.len(), 1);
    }

    #[test]
    fn properties_are_mulliken_unless_asked_for() {
        assert_eq!(args(&[]).properties, properties::Analyses::Mulliken);
        assert_eq!(args(&["--properties", "loprop"]).properties, properties::Analyses::LoProp);
        assert_eq!(args(&["--properties", "both"]).properties, properties::Analyses::Both);
        assert_eq!(args(&["--properties", "none"]).properties, properties::Analyses::None);
        assert_eq!(args(&["--properties", "esp"]).argument_errors.len(), 1);
    }

    #[test]
    fn x2c_picture_change_takes_a_list_and_needs_x2c() {
        assert_eq!(args(&[]).x2c_options(), None);
        assert_eq!(args(&["--x2c"]).x2c_options(), Some(integrals::X2COptions::default()));
        let both = args(&["--x2c-picture-change", "multipoles,aimps", "--x2c"]).x2c_options().unwrap();
        assert!(both.include_multipoles && both.include_embedding_aimps && !both.spin_orbit);
        assert_eq!(args(&["--x2c", "--x2c-picture-change", "dipoles"]).argument_errors.len(), 1);
        let mut alone = args(&["--x2c-picture-change", "multipoles"]);
        alone.check_consistency();
        assert!(alone.argument_errors[0].contains("needs x2c"));
    }

    #[test]
    fn spin_orbit_is_one_key_and_needs_x2c() {
        assert!(args(&["--x2c", "--spin-orbit", "amfi"]).x2c_options().is_some_and(|o| o.spin_orbit && o.amfi));
        assert!(args(&["--x2c", "--spin-orbit", "one-electron"]).x2c_options().is_some_and(|o| o.spin_orbit && !o.amfi));
        assert!(args(&["--x2c", "--spin-orbit", "amfi", "--spin-orbit", "none"]).x2c_options().is_some_and(|o| !o.spin_orbit && !o.amfi));
        assert_eq!(args(&["--spin-orbit", "full"]).argument_errors.len(), 1);
        let mut alone = args(&["--spin-orbit", "amfi"]);
        alone.check_consistency();
        assert_eq!(alone.argument_errors, ["spin-orbit needs x2c (the spin-orbit integrals come from its picture change)"]);
    }

    #[test]
    fn the_contraction_key_picks_the_contraction_type() {
        assert!(matches!(args(&[]).contraction, aedelsten::ContractionType::General));
        assert!(matches!(args(&["--contraction", "segmented"]).contraction, aedelsten::ContractionType::Segmented));
        assert!(matches!(args(&["--contraction", "primitive"]).contraction, aedelsten::ContractionType::Primitive));
        let bad = args(&["--contraction", "uncontracted"]);
        assert!(matches!(bad.contraction, aedelsten::ContractionType::General));
        assert_eq!(bad.argument_errors.len(), 1);
    }

    #[test]
    fn a_stage_name_selects_the_stage_and_none_means_scf() {
        assert!(matches!(parse_args_from(&argv(&["--system", "x.inp"])).unwrap().1, Stage::Scf { .. }));
        assert!(matches!(parse_args_from(&argv(&["scf", "--system", "x.inp"])).unwrap().1, Stage::Scf { .. }));
        let (system, stage) = parse_args_from(&argv(&["casci", "--system", "x.inp", "--start", "x.scf.h5", "--cas", "6,6", "--roots", "2"])).unwrap();
        assert_eq!(system.file, "x.inp");
        match stage {
            Stage::Casci(p) => assert_eq!((p.start.as_ref().and_then(StartFrom::file), p.cas, p.roots), (Some("x.scf.h5"), Some((6, 6)), 2)),
            _ => panic!("expected casci"),
        }
    }

    #[test]
    fn casci_refuses_unknown_keys_and_a_missing_start() {
        assert!(error(&["casci", "--system", "x.inp", "--start", "o.h5", "--xc", "pbe"]).contains("--xc is not an option of casci"));
        assert!(error(&["casci", "--system", "x.inp"]).contains("--start"));
        assert!(error(&["casci", "--system", "x.inp", "--start", "core", "--start-system", "small.inp"]).contains("names none"));
        assert!(error(&["casci", "--system", "x.inp", "--start", "o.h5", "--roots", "3", "--weights", "2,1"]).contains("one per root"));
        match parse_args_from(&argv(&["casci", "--system", "x.inp", "--start", "core", "--cas", "2,2"])).unwrap().1 {
            Stage::Casci(p) => assert_eq!(p.start, Some(StartFrom::Guess(GuessFock::Core))),
            _ => panic!("expected casci"),
        }
        assert!(error(&["casci", "--system", "x.inp", "--start", "o.h5", "--roots"]).contains("needs a value"));
    }

    #[test]
    fn symmetry_is_c1_unless_asked_for() {
        assert_eq!(args(&[]).symmetry, SymmetryChoice::C1);
        assert_eq!(args(&["--symmetry", "C1"]).symmetry, SymmetryChoice::C1);
        assert_eq!(args(&["--symmetry", "auto"]).symmetry, SymmetryChoice::Highest);
        let named = args(&["--symmetry", "C2v", "--symmetry-axis", "1, 0, 0", "--symmetry-tolerance", "1e-6"]);
        assert_eq!(named.symmetry, SymmetryChoice::Named("C2v".to_string()));
        assert_eq!((named.symmetry_axis, named.symmetry_tolerance), (Some([1.0, 0.0, 0.0]), Some(1e-6)));
    }

    #[test]
    fn bad_symmetry_options_are_errors() {
        for bad in [&["--symmetry-axis", "0,0"][..], &["--symmetry-axis", "0,0,0"], &["--symmetry-axis", "x,y,z"], &["--symmetry-tolerance", "0"], &["--symmetry"]] {
            assert_eq!(args(bad).argument_errors.len(), 1, "{bad:?}");
        }
        assert!(error(&["--system", "x.inp", "--symmetry-axis", "0,0,1"]).contains("needs a group name"));
        assert!(error(&["--system", "x.inp", "--symmetry", "auto", "--symmetry-axis", "0,0,1"]).contains("needs a group name"));
    }

    #[test]
    fn casscf_takes_the_casci_keys_and_its_own() {
        let (system, stage) = parse_args_from(&argv(&["casscf", "--system", "x.inp", "--start", "x.scf.h5", "--cas", "4,4", "--max-iterations", "50", "--checkpoint", "5", "--symmetry", "auto"])).unwrap();
        assert_eq!(system.symmetry, SymmetryChoice::Highest);
        match stage {
            Stage::Casscf(p) => assert_eq!((p.ci.cas, p.optimization.max_iterations, p.optimization.checkpoint, p.file_labels), (Some((4, 4)), 50, 5, false)),
            _ => panic!("expected casscf"),
        }
        match parse_args_from(&argv(&["casscf", "--system", "x.inp", "--start", "core", "--labels", "file"])).unwrap().1 {
            Stage::Casscf(p) => assert!(p.file_labels),
            _ => panic!("expected casscf"),
        }
        assert!(error(&["casscf", "--system", "x.inp"]).contains("casscf needs --start"));
        assert!(error(&["casscf", "--system", "x.inp", "--start", "core", "--checkpoint", "-1"]).contains("checkpoint"));
        assert!(error(&["casscf", "--system", "x.inp", "--start", "core", "--xc", "pbe"]).contains("--xc is not an option of casscf"));
        assert!(error(&["casscf", "--system", "x.inp", "--start", "core", "--labels", "irreps"]).contains("none or file"));
    }

    #[test]
    fn the_guess_stage_takes_the_guess_the_charge_and_the_multiplicity() {
        let (system, stage) = parse_args_from(&argv(&["guess", "--system", "x.inp", "--guess", "core", "--charge", "1", "--multiplicity", "2", "--symmetry", "auto"])).unwrap();
        assert_eq!(system.symmetry, SymmetryChoice::Highest);
        match stage {
            Stage::Guess(p) => assert_eq!(p, GuessParameters { guess: GuessFock::Core, charge: 1.0, multiplicity: Some(2) }),
            _ => panic!("expected guess"),
        }
        match parse_args_from(&argv(&["guess", "--system", "x.inp"])).unwrap().1 {
            Stage::Guess(p) => assert_eq!(p, GuessParameters::default()),
            _ => panic!("expected guess"),
        }
        assert!(error(&["guess", "--system", "x.inp", "--guess", "huckel"]).contains("not model, core or sap"));
        assert!(error(&["guess", "--system", "x.inp", "--multiplicity", "0"]).contains("positive integer"));
        assert!(error(&["guess", "--system", "x.inp", "--start", "x.scf.h5"]).contains("--start is not an option of guess"));
    }

    #[test]
    fn the_symmetry_stage_takes_only_system_options() {
        let (system, stage) = parse_args_from(&argv(&["symmetry", "--system", "x.inp", "--symmetry", "Cs", "--symmetry-axis", "0,1,0"])).unwrap();
        assert!(matches!(stage, Stage::Symmetry));
        assert_eq!(system.symmetry, SymmetryChoice::Named("Cs".to_string()));
        assert!(error(&["symmetry", "--system", "x.inp", "--cas", "2,2"]).contains("--cas is not an option of symmetry"));
    }
}
