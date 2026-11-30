// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The CASPT2 stage: SS-CASPT2 for roots of a CASSCF (or CASCI), from what its orbital file holds (`Reference`: orbitals
// with type indices, the CI vectors with engine-independent keys, the root energies), so it runs the same in a job
// after a `casscf` stage (in memory) and in a later run from the `.casscf.h5` (staged). Per root:
//
//   1. gamma1, Gamma2 of the root (the CI engine of the stored basis, read by key: `mcscf::fit_stored`);
//   2. f = F^I + F^A over the correlated orbitals (inactive, active, secondary; frozen ones only in F^I's density),
//      F^A of the root's own density (state-specific); with a point group projected onto its totally symmetric part,
//      so the components of a degenerate level (each root some mixture of them) share one H0, for a complete level
//      that of the level's averaged density;
//   3. pseudocanonical orbitals (`pseudocanonical`): the correlated orbitals rotated, f diagonal within each space;
//   4. gamma3 and F4 (with the active block of f) from the engine, then all densities rotated to those orbitals;
//   5. the integral classes in those orbitals (from their half-transformed ERIs) and `caspt2::caspt2`;
//   6. with `multistate = "ms"` (MS-CASPT2), still in the root's orbitals: the densities of the pair (root,
//      other root) for every other root treated, rotated alike, and the coupling <other|H|Psi1_root>; after the last
//      root the effective Hamiltonian H_IJ = (E_I + E2_I) delta_IJ + (<I|H|Psi1_J> + <J|H|Psi1_I>) / 2 (E2 the
//      variational one) and its eigenvalues and vectors.
//
// With `method` NEVPT2 step 5 is PC- and SC-NEVPT2 instead (`nevpt2_root`): Dyall's active integrals (F^I's active
// block, (tu|vw)) and their intermediates; `Kollmar` from the root's CI vector, so in the CASSCF's active orbitals with
// (tu|vw) rotated back there, its tensors then rotated to the pseudocanonical ones.
//
// Needs the context's direct ERI data (`set_eri_data`), stored ERIs or not: step 5's classes come from X(p, nu, r,
// sigma) over the inactive and active orbitals (aedelsten's `compute_eri_half_transformed`), made per root in its
// pseudocanonical orbitals, whole in one walk when it fits, else batch by batch over the AO index sigma (runs of whole
// shells, `compute_eri_half_transformed_sigma`; their size a knob of the memory plan), each batch's share added into
// the classes. Collective under MPI (the CI engine, the Fock builds and the walks, partitioned over the ranks; the
// classes with no two secondary indices split over the ranks by their r and summed); every rank computes the same.
//
// Memory: once the CI engine is bound and the stored vectors read, the stage's plan is made against the budget less
// what the process holds then (measured: the system, the engine, the vectors, the context's scratch, sized at setup
// for the walk's half transform, `half_transform_orbitals`), printed, and checked before X is allocated. The
// 3-RDM's tu batch is sized from what the plan leaves.

use std::cell::RefCell;

use aedelsten::arrays::array3d::{Array3D, Array3DTrait, Array3DTraitMut};
use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DTraitMut};
use aedelsten::arrays::array6d::Array6DTraitMut;
use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math;
use aedelsten::arrays::scratch::{Arena, Scratch, ByteUnit};
use ci::csf::CsfEngine;
use ci::determinant::DeterminantEngine;
use ci::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors};
use aedelsten::{AedelstenContext, AtomKind, CentreGeometry, ModelFunction};
use integrals::EriBackend;
use mcscf::{fit_stored, CiVectorsOnFile, Key, KeyKind, StoredFit};
use orbitals::core::{AtomicCore, CentreCore, CoreOverrides, Deleted, Frozen, Marked, ModelOrbital};
use runtime::budget::{Budget, Plan};
use runtime::communicator::Communicator;

use crate::caspt2::{caspt2, coupling_bytes, solution_bytes, solve_bytes, Caspt2Result, Settings};
use crate::densities::{rotate_tensor, Densities};
use crate::dyall::{ActiveIntegrals, ActiveVectors, Inserted, Kollmar};
use crate::groups::{read_caspt2, read_nevpt2, write_caspt2, write_nevpt2, GroupSetting, RootGroups};
use crate::integrals::{rank_pairs, IntegralClasses};
use crate::natural::{within_spaces, NaturalOrbitals, Space};
use crate::nevpt2::{nevpt2, Nevpt2Bases, Nevpt2Result};
use crate::second_order::WithinSpace;
use crate::orthonormal::LinearDependence;
use crate::pseudocanonical::pseudocanonical;

/// The timed phases of this crate: the labels of their spans.
pub mod phases {
    pub const DENSITIES: &str = "CASPT2 densities (3-RDM, F4)";
    pub const HALF_TRANSFORM: &str = "CASPT2 half-transformed ERIs (direct walk)";
    pub const INTEGRALS: &str = "CASPT2 integral classes";
    pub const SOLVE: &str = "CASPT2 solve";
    pub const PCG: &str = "PCG iterations";
    pub const NEVPT2: &str = "NEVPT2";
    pub const KOLLMAR: &str = "4-RDM intermediates (Kollmar)";
    pub const COUPLINGS: &str = "MS-CASPT2 couplings";
}

/// The most the 3-RDM's scratch takes (its scratch is n^2 D per tu in a batch, the batch cut down to fit); within it,
/// what the stage's memory plan leaves.
const RDM3_SCRATCH_CAP: usize = 2 << 30;

/// Which MRPT2 the stage runs (one stage, the reference handling shared).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Caspt2,
    /// PC- and SC-NEVPT2.
    Nevpt2,
}

impl Method {
    /// The method's name in reports.
    pub fn name(self) -> &'static str {
        match self {
            Method::Caspt2 => "CASPT2",
            Method::Nevpt2 => "NEVPT2",
        }
    }
}

/// How the CASPT2/NEVPT2 stage runs. Filled through `set` from the key table `Caspt2Parameters::KEYS`.
#[derive(Debug, Clone)]
pub struct Caspt2Parameters {
    /// The method the stage runs: CASPT2 or NEVPT2, one per stage.
    pub method: Method,
    /// CASPT2's IPEA and imaginary shifts (Eh): every combination is solved (`variants`), sharing everything else.
    pub ipea: Vec<f64>,
    /// The imaginary shifts.
    pub imaginary_shift: Vec<f64>,
    /// A CASSCF's orbital file to take the reference from (a staged run); in a job without it, the previous stage's.
    pub from: Option<String>,
    /// The roots to treat, numbered from 1; all of the reference's when `None`.
    pub roots: Option<Vec<usize>>,
    /// Single-state or multistate.
    pub multistate: Multistate,
    /// CASPT2's solve settings (the shifts set per variant).
    pub settings: Settings,
    /// Frozen and deleted orbitals beyond those the reference's file marks; `core` the per-element cores of
    /// `Frozen::Atomic`.
    pub frozen: Frozen,
    /// The per-element cores of `Frozen::Atomic`.
    pub core: CoreOverrides,
    /// Deleted orbitals beyond the file's.
    pub deleted: Deleted,
    /// At most this many basis functions of sigma per batch of the half-transformed ERIs (whole shells, at least one);
    /// `None`: as the memory plan chooses.
    pub x_batch: Option<usize>,
    /// The natural orbitals within the inactive and the secondary orbitals of the second-order density averaged over
    /// the roots treated, per method (CASPT2, PC-NEVPT2): for whether to enlarge the active space.
    pub natural: bool,
    /// The (ai|bj) integrals on disk: when the memory budget does not hold them (`false`), or always (`true`).
    pub aibj_on_disk: bool,
    /// The ranks in groups, each group its share of the roots over its own ranks (`groups`); one group: every rank on
    /// each root in turn.
    pub root_groups: GroupSetting,
    /// With a point group, each root's Fock operator projected onto the group's totally symmetric part (`true`);
    /// `false`, the default, keeps each root's own. The natural orbitals' densities are projected either way.
    pub symmetrize: bool,
}

/// Whether the roots treated are coupled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Multistate {
    /// SS-CASPT2 per root.
    None,
    /// MS-CASPT2 (J. Finley, P.-Å. Malmqvist, B. O. Roos, L. Serrano-Andrés, Chem. Phys. Lett. 288, 299 (1998)): each
    /// root's own Fock operator, the effective Hamiltonian over the roots.
    Ms,
}

impl Default for Caspt2Parameters {
    fn default() -> Self {
        Caspt2Parameters {
            method: Method::Caspt2,
            ipea: vec![0.0],
            imaginary_shift: vec![0.0],
            from: None,
            roots: None,
            multistate: Multistate::None,
            settings: Settings::default(),
            frozen: Frozen::None,
            core: CoreOverrides::default(),
            deleted: Deleted::None,
            x_batch: None,
            natural: false,
            aibj_on_disk: false,
            root_groups: GroupSetting::Count(1),
            symmetrize: false,
        }
    }
}

impl Caspt2Parameters {
    /// CASPT2's settings, one per combination of IPEA and imaginary shift (IPEA slowest).
    pub fn variants(&self) -> Vec<Settings> {
        self.ipea.iter().flat_map(|&ipea| self.imaginary_shift.iter().map(move |&imaginary_shift| Settings { ipea, imaginary_shift, ..self.settings.clone() })).collect()
    }

    /// The CASPT2/NEVPT2 keys.
    pub const KEYS: &'static [Key] = &[
        Key { name: "from", kind: KeyKind::Text, default: "the previous stage", help: "a CASSCF's .casscf.h5 to take the reference from (a separate run)" },
        Key { name: "roots", kind: KeyKind::Text, default: "all", help: "the roots to treat, from 1 (e.g. 1,3)" },
        Key { name: "multistate", kind: KeyKind::Text, default: "none", help: "none (SS-CASPT2 per root) or ms (MS-CASPT2 over the roots treated)" },
        Key { name: "linear-dependence", kind: KeyKind::Number, default: "1e-8", help: "eigenvalues of the diagonally scaled metric below this are dropped (OpenMolcas's THRSHS)" },
        Key { name: "small-norm", kind: KeyKind::Number, default: "1e-10", help: "functions whose metric diagonal is at or below this are dropped (OpenMolcas's THRSHN)" },
        Key { name: "residual", kind: KeyKind::Number, default: "1e-6", help: "residual norm at which the first-order equation is solved" },
        Key { name: "max-iterations", kind: KeyKind::Integer, default: "200", help: "conjugate-gradient iteration limit" },
        Key { name: "ipea", kind: KeyKind::Text, default: "0", help: "the IPEA shift of CASPT2's zeroth-order Hamiltonian, Eh (OpenMolcas's IPEA); a list runs each" },
        Key { name: "imaginary-shift", kind: KeyKind::Text, default: "0", help: "CASPT2's imaginary level shift, Eh (OpenMolcas's IMAGINARY), E2 corrected for it; a list runs each" },
        Key { name: "frozen", kind: KeyKind::Text, default: "none", help: "orbitals not correlated beyond the file's F: none, a number (the lowest doubly occupied by energy) or atomic (the atomic cores by overlap)" },
        Key { name: "core", kind: KeyKind::Text, default: "semi-core correlated", help: "with frozen = atomic, the core per element in electrons (e.g. Ni:18, O:0)" },
        Key { name: "deleted", kind: KeyKind::Integer, default: "0", help: "the highest secondary orbitals by energy left out, beyond the file's D" },
        Key { name: "x-batch", kind: KeyKind::Integer, default: "as the memory allows", help: "at most this many basis functions of sigma per batch of the half-transformed ERIs (whole shells, at least one; fewer than all: batches of sigma instead of one symmetric walk)" },
        Key { name: "natural-orbitals", kind: KeyKind::Switch, default: "off", help: "the natural orbitals within the inactive and the secondary orbitals of the second-order density averaged over the roots treated (whether to enlarge the active space), written to <stem>.caspt2.nat.h5 or <stem>.nevpt2.nat.h5 (PC-NEVPT2's)" },
        Key { name: "aibj-on-disk", kind: KeyKind::Switch, default: "when the memory budget does not hold them", help: "the (ai|bj) integrals (case H) in a file of each rank's in the temporary directory, whatever the memory budget" },
        Key { name: "root-groups", kind: KeyKind::Text, default: "1", help: "the ranks in this many groups of equal size, or nodes (a group per node), each group its share of the roots over its own ranks; 1: every rank on each root in turn. A group is part of one node or whole nodes" },
        Key { name: "symmetrize", kind: KeyKind::Switch, default: "off", help: "with a point group: each root's Fock operator, and so H0, projected onto the group's totally symmetric part (one H0 for the components of a degenerate level); off, each root's own (the CASSCF's pure components make a level of partners that are images of each other degenerate)" },
        Key { name: "deleted-above", kind: KeyKind::Number, default: "none", help: "secondary orbitals above this energy (Eh) left out, beyond the file's D" },
    ];

    /// Sets one key from its text value. Unknown keys and bad values are errors, never ignored.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let number = || match value.trim().parse::<f64>() {
            Ok(x) if x.is_finite() && x > 0.0 => Ok(x),
            _ => Err(format!("{key}: '{value}' is not a number > 0")),
        };
        let shifts = || -> Result<Vec<f64>, String> {
            let list = value
                .split(',')
                .map(|x| match x.trim().parse::<f64>() {
                    Ok(x) if x.is_finite() && x >= 0.0 => Ok(x),
                    _ => Err(format!("{key}: '{}' is not a number >= 0", x.trim())),
                })
                .collect::<Result<Vec<f64>, String>>()?;
            if list.iter().enumerate().any(|(k, x)| list[..k].contains(x)) {
                return Err(format!("{key}: '{value}' repeats a value"));
            }
            Ok(list)
        };
        match key {
            "from" => self.from = Some(value.to_string()),
            "roots" => {
                let roots = value
                    .split(',')
                    .map(|r| match r.trim().parse::<usize>() {
                        Ok(k) if k >= 1 => Ok(k),
                        _ => Err(format!("roots: '{r}' is not a root number (from 1)")),
                    })
                    .collect::<Result<Vec<usize>, String>>()?;
                self.roots = Some(roots);
            }
            "linear-dependence" => self.settings.linear_dependence.eigenvalue = number()?,
            "small-norm" => self.settings.linear_dependence.norm = number()?,
            "residual" => self.settings.residual = number()?,
            "multistate" => {
                self.multistate = match value.trim().to_lowercase().as_str() {
                    "none" => Multistate::None,
                    "ms" => Multistate::Ms,
                    _ => return Err(format!("multistate: '{value}' is not none or ms")),
                }
            }
            "ipea" => self.ipea = shifts()?,
            "imaginary-shift" => self.imaginary_shift = shifts()?,
            "frozen" => {
                self.frozen = match value.trim().to_lowercase().as_str() {
                    "none" => Frozen::None,
                    "atomic" => Frozen::Atomic,
                    count => Frozen::Count(count.parse().map_err(|_| format!("frozen: '{value}' is not none, atomic or a number of orbitals"))?),
                }
            }
            "core" => self.core = CoreOverrides::parse(value)?,
            "deleted" | "deleted-above" if self.deleted != Deleted::None => return Err("deleted and deleted-above: give one of them".to_string()),
            "deleted" => self.deleted = Deleted::Count(value.trim().parse().map_err(|_| format!("deleted: '{value}' is not a number of orbitals"))?),
            "deleted-above" => match value.trim().parse::<f64>() {
                Ok(e) if e.is_finite() => self.deleted = Deleted::Above(e),
                _ => return Err(format!("deleted-above: '{value}' is not an energy")),
            },
            "aibj-on-disk" => self.aibj_on_disk = runtime::keys::switch(key, value)?,
            "root-groups" => self.root_groups = GroupSetting::parse(value)?,
            "symmetrize" => self.symmetrize = runtime::keys::switch(key, value)?,
            "natural-orbitals" => self.natural = runtime::keys::switch(key, value)?,
            "x-batch" => match value.trim().parse::<usize>() {
                Ok(k) if k >= 1 => self.x_batch = Some(k),
                _ => return Err(format!("x-batch: '{value}' is not a number of basis functions (from 1)")),
            },
            "max-iterations" => self.settings.max_iterations = value.trim().parse().map_err(|_| format!("max-iterations: '{value}' is not a count"))?,
            _ => {
                let known: Vec<&str> = Caspt2Parameters::KEYS.iter().map(|k| k.name).collect();
                return Err(format!("no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

/// The reference a CASPT2 starts from, as a CASSCF's orbital file holds it.
pub struct Reference<'a> {
    /// AO x MO, with `type_indices` (F, I, 2, S; D left out).
    pub orbitals: &'a Matrix<f64>,
    /// Their type indices.
    pub type_indices: &'a [char],
    /// One per orbital: the file's orbital energies (the frozen and deleted counts go by them).
    pub orbital_energies: &'a [f64],
    /// One per root, ascending.
    pub energies: &'a [f64],
    /// The roots' CI vectors.
    pub ci: &'a CiVectorsOnFile,
}

/// One root's CASPT2.
#[derive(Debug, Clone)]
pub struct StateResult {
    /// From 1.
    pub root: usize,
    /// The root's reference energy.
    pub reference_energy: f64,
    /// Its CASPT2.
    pub caspt2: Caspt2Result,
}

/// MS-CASPT2's effective Hamiltonian over the roots treated.
#[derive(Debug, Clone)]
pub struct MultistateResult {
    /// From 1, in the order of the matrices' rows.
    pub roots: Vec<usize>,
    /// `coupling[(I, J)] = <I|H|Psi1_J>`.
    pub coupling: Matrix<f64>,
    /// The effective Hamiltonian.
    pub heff: Matrix<f64>,
    /// H_eff's eigenvalues (the MS-CASPT2 energies), ascending, and eigenvectors (columns, over `roots`).
    pub energies: Vec<f64>,
    /// H_eff's eigenvectors.
    pub vectors: Matrix<f64>,
    /// With a point group, each state's irrep ("?" for a level the roots treated cut); empty without.
    pub irreps: Vec<String>,
}

/// One root's NEVPT2.
#[derive(Debug, Clone)]
pub struct Nevpt2State {
    /// From 1.
    pub root: usize,
    /// The root's reference energy.
    pub reference_energy: f64,
    /// Its NEVPT2.
    pub nevpt2: Nevpt2Result,
}

/// One CASPT2 setting's results: each root's CASPT2 and with `multistate` the effective Hamiltonian.
#[derive(Debug, Clone)]
pub struct Caspt2Variant {
    /// The settings.
    pub settings: Settings,
    /// Each root's result.
    pub states: Vec<StateResult>,
    /// With `multistate`, the effective Hamiltonian.
    pub multistate: Option<MultistateResult>,
}

/// What the stage gives: per CASPT2 setting its results (`caspt2`, empty without CASPT2), and each root's NEVPT2 with
/// `multistate` QD-NEVPT2 (empty or `None` without NEVPT2).
#[derive(Debug, Clone)]
pub struct Caspt2Output {
    /// Per CASPT2 setting its results.
    pub caspt2: Vec<Caspt2Variant>,
    /// Each root's NEVPT2.
    pub nevpt2: Vec<Nevpt2State>,
    /// With `multistate` and NEVPT2: QD-PC- and QD-SC-NEVPT2.
    pub qd_nevpt2: Option<(MultistateResult, MultistateResult)>,
    /// With `natural`: the natural orbitals within the inactive and the secondary orbitals of the method's second-order
    /// density (PC-NEVPT2's for NEVPT2) averaged over the roots (`Caspt2Parameters::natural`).
    pub natural: Option<NaturalOrbitals>,
}

/// What the stage needs of the system: h1 and the overlap (AO), the ERI backend (F^I and F^A) and the context with its
/// direct ERI data resident (the half-transformed ERIs of the classes), with the pairwise Schwarz threshold of that
/// walk; its scratch sized for the walk (`half_transform_orbitals`).
pub struct SystemIntegrals<'a, 'b> {
    /// The AO one-electron Hamiltonian.
    pub h1: &'a Matrix<f64>,
    /// The AO overlap.
    pub overlap: &'a Matrix<f64>,
    /// The ERI backend.
    pub backend: &'a mut EriBackend<'b>,
    /// The context.
    pub ctx: &'a AedelstenContext,
    /// The walk's pairwise Schwarz threshold.
    pub pairwise_threshold: Option<f64>,
}

/// SS-CASPT2 of the chosen roots of `reference`, reported as it goes. With several `groups` each group treats its roots
/// over its ranks (the context's walks over the group's ranks too) and every rank ends with every root's results, the
/// roots' reports printed in root order. Collective over `groups.world`.
pub fn run(params: &Caspt2Parameters, reference: &Reference<'_>, integrals: &mut SystemIntegrals<'_, '_>, groups: &RootGroups, budget: &Budget) -> Result<Caspt2Output, String> {
    let comm = &groups.group;
    let ci = reference.ci;
    if let Some(t) = reference.type_indices.iter().find(|t| !matches!(t, 'F' | 'I' | '2' | 'S' | 'D')) {
        return Err(format!("CASPT2 takes a CAS (type indices F, I, 2, S, D); the orbitals have type {t}"));
    }
    if params.frozen != Frozen::Atomic && params.core != CoreOverrides::default() {
        return Err("core sets the atomic cores: it needs frozen = \"atomic\"".to_string());
    }
    let mut types = reference.type_indices.to_vec();
    // frozen = atomic: the doubly occupied orbitals of atomic core character marked F (a selection; no orbital
    // changes).
    let orbitals = reference.orbitals;
    let atomic = match params.frozen {
        Frozen::Atomic => Some(atomic_frozen_core(integrals.ctx, orbitals, reference.orbital_energies, &mut types, &params.core)?),
        _ => None,
    };
    let frozen_by_mark = if atomic.is_some() { Frozen::None } else { params.frozen };
    let marked = orbitals::core::mark(&mut types, reference.orbital_energies, &frozen_by_mark, params.deleted)?;
    report_marked(&types, &marked, atomic.as_ref().map(|(core, by_element)| (core, by_element.as_str())));
    let of_type = |t: char| -> Vec<usize> { (0..types.len()).filter(|&j| types[j] == t).collect() };
    let (frozen, inactive, active, secondary) = (of_type('F'), of_type('I'), of_type('2'), of_type('S'));
    let (ni, na, ns) = (inactive.len(), active.len(), secondary.len());
    if na != ci.n_orbitals {
        return Err(format!("the CI vectors are over {} active orbitals; the orbitals have {na}", ci.n_orbitals));
    }
    if reference.energies.len() != ci.roots {
        return Err(format!("{} root energies for {} CI vectors", reference.energies.len(), ci.roots));
    }
    let roots: Vec<usize> = match &params.roots {
        Some(r) => r.clone(),
        None => (1..=ci.roots).collect(),
    };
    if let Some(&k) = roots.iter().find(|&&k| k > ci.roots) {
        return Err(format!("root {k} asked for; the reference has {}", ci.roots));
    }
    let multistate = params.multistate == Multistate::Ms;
    let method = params.method;
    let (with_caspt2, with_nevpt2) = (method == Method::Caspt2, method == Method::Nevpt2);
    let shifted = params.ipea.iter().chain(&params.imaginary_shift).any(|&x| x != 0.0);
    if !with_caspt2 && (shifted || params.ipea.len() > 1 || params.imaginary_shift.len() > 1) {
        return Err("NEVPT2 takes no IPEA or imaginary shift (they are CASPT2's)".to_string());
    }
    let variants = if with_caspt2 { params.variants() } else { Vec::new() };
    if params.natural && variants.len() > 1 {
        return Err("natural-orbitals takes one CASPT2 setting (one IPEA and one imaginary shift)".to_string());
    }
    if multistate && roots.len() < 2 {
        return Err("multistate = \"ms\" couples the roots treated: it needs at least two".to_string());
    }
    let columns = |which: &[usize]| mcscf::spaces::OrbitalSpaces::columns(orbitals, which);
    let correlated: Vec<usize> = inactive.iter().chain(&active).chain(&secondary).copied().collect();
    let c_doubly = columns(&frozen.iter().chain(&inactive).copied().collect::<Vec<_>>());
    let (c_active, c_correlated) = (columns(&active), columns(&correlated));

    // The frozen and inactive density 2 C C^T, for F^I = h1 + J - K/2 (`root_fock_matrices`).
    let n = orbitals.rows();
    let mut doubly_density = c_doubly.matmul(&c_doubly.view_transposed());
    doubly_density.scale_in_place(2.0);

    // The CI engine of the stored basis; the densities need no Hamiltonian (a zero one binds it).
    let two_ms = if ci.csfs { ci.two_s as i64 } else { ci.two_ms };
    let space = CiSpace::cas(ci.n_electrons, na, ci.two_s + 1)?.with_ms(two_ms)?;
    // Per CASPT2 setting its states; NEVPT2's states.
    let mut results: Vec<Vec<StateResult>> = variants.iter().map(|_| Vec::with_capacity(roots.len())).collect();
    let mut nevpt2_results = Vec::new();
    // With `natural`: the within-space blocks summed over the roots in the CASSCF's orbitals, and the AO Fock matrices
    // summed (for the natural orbitals' degenerate sets and energies).
    let mut averaged = params.natural.then(|| WithinSpace::new(ni, ns));
    let mut fock_sum = Matrix::<f64>::new(if params.natural { orbitals.rows() } else { 0 }, if params.natural { orbitals.rows() } else { 0 });
    // MS and QD: <I|H|Psi1_J> over the roots treated, per CASPT2 setting and for PC and SC; the densities of one pair
    // at a time (2 n^6, reused), each pair's computed once for all of them.
    let k = roots.len();
    let mut coupling: Vec<Matrix<f64>> = variants.iter().map(|_| Matrix::<f64>::new(k, k)).collect();
    let (mut coupling_pc, mut coupling_sc) = (Matrix::<f64>::new(k, k), Matrix::<f64>::new(k, k));
    let mut pair = if multistate { Some(Densities::new(na)) } else { None };
    report::kv("Method", if with_caspt2 { "CASPT2" } else { "PC- and SC-NEVPT2 (Dyall's H0)" });
    if multistate {
        let what = if with_caspt2 { "MS-CASPT2" } else { "QD-NEVPT2 (PC and SC)" };
        report::kv("Multistate", format!("{what} over roots {}", roots.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", ")));
    }
    if groups.count > 1 {
        report::kv("Root groups", groups.describe(&roots)?);
    }
    let list = |values: &[f64]| values.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
    if with_caspt2 {
        report::kv("IPEA shift", list(&params.ipea));
        report::kv("Imaginary shift", list(&params.imaginary_shift));
        if variants.len() > 1 {
            report::kv("CASPT2 settings", format!("{} (every combination; IPEA slowest)", variants.len()));
        }
    }
    let several = variants.len() > 1;
    let title = |settings: &Settings, what: &str| if several { format!("{what} (IPEA {}, imaginary shift {})", settings.ipea, settings.imaginary_shift) } else { what.to_string() };
    // X over the inactive and active orbitals, m^2 n^2 whole, made in batches per root.
    let m = ni + na;
    let dims = [ni, na, ns];
    // The shells' first functions (then n): batches of sigma are runs of whole shells, at least the largest.
    let shells = shell_bounds(integrals.ctx)?;
    let s_max = shells.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(1);
    // For the reports' expected reference weight: the electrons of the inactive and active orbitals.
    let n_correlated = 2 * ni + ci.n_electrons;
    // On one node (several ranks, the context's walks over the same ranks) the ranks hold one X in the node's shared
    // memory and each takes a part of the classes' last index; else each rank its own X.
    let node_ranks = node_sharing(comm, integrals.ctx)?;
    // With a point group and `symmetrize`, each root's Fock operator is projected onto its totally symmetric part (a
    // component's density has less than the molecule's symmetry): every component of a degenerate level gets one H0.
    // The natural orbitals' densities, averaged over the roots, are projected with any point group.
    let point_group = orbitals::PointGroup::of(integrals.ctx);
    let symmetry = point_group.filter(|_| params.symmetrize);
    if let Some(group) = symmetry {
        report::kv("Symmetrize", format!("yes: each root's Fock operator projected onto {}'s totally symmetric part", group.name()));
    }
    // With several groups: the report of each root this rank's group treats, as its first rank captured it.
    let mut captured: Vec<(usize, report::Captured)> = Vec::new();
    let treated_here = (0..roots.len()).filter(|&j| groups.owns(j)).count();
    let mut each = |bound: &dyn RootDensities, whole: &dyn RootDensities, vectors: &CiVectors, integrals: &mut SystemIntegrals<'_, '_>| -> Result<(), String> {
        // F^I and the J - K/2 of each treated root's active density, from one walk; held before the plan measures.
        let owned: Vec<usize> = roots.iter().enumerate().filter(|(j, _)| groups.owns(*j)).map(|(_, &root)| root).collect();
        let (inactive_fock, active_focks) = root_fock_matrices(integrals, bound, vectors, &owned, &doubly_density, &c_active)?;
        let mut active_focks = active_focks.into_iter();
        // The plan, with the engine, the vectors and the walk's scratch held: before the classes.
        let sizes = Sizes { n, dims, multistate, variants: variants.len(), nevpt2: with_nevpt2, x_batch: params.x_batch, s_max, ranks: comm.size(), node_ranks, natural: params.natural, disk: params.aibj_on_disk };
        let budget = budget.held_now();
        // (ai|bj) in memory if the plan fits so, else on disk (or as asked); on disk if any rank needs it, and the
        // batch the least any rank takes (the walk is collective).
        let (mut plan, mut rdm3_cap, mut batch) = memory_plan(&sizes, bound, whole, &budget);
        // The least memory with (ai|bj) in memory, for the report when it goes to disk unasked.
        let in_memory = (!sizes.disk).then(|| report::least_memory(&plan, &budget));
        let mut disk = sizes.disk || !plan.fits(&budget);
        let mut ours = [f64::from(u8::from(disk)), batch as f64];
        let mut all = vec![0.0; 2 * comm.size()];
        comm.all_gather(&ours, &mut all).map_err(|e| e.to_string())?;
        disk = all.chunks_exact(2).any(|r| r[0] > 0.0);
        if disk != sizes.disk {
            (plan, rdm3_cap, batch) = memory_plan(&Sizes { disk, ..sizes }, bound, whole, &budget);
            ours[1] = batch as f64;
            comm.all_gather(&ours, &mut all).map_err(|e| e.to_string())?;
        }
        batch = all.chunks_exact(2).map(|r| r[1] as usize).min().unwrap_or(batch).max(1);
        report::memory_plan(&plan, &budget);
        if let (true, Some(least)) = (disk, in_memory) {
            report::memory_note("(ai|bj) in memory", format!("with --memory {least} or more (no disk)"));
        }
        if !plan.fits(&budget) {
            return Err(report::memory_overrun(&plan, &budget));
        }
        // The classes, per root in its pseudocanonical orbitals, from X whole (the library's symmetric walk) or batch
        // by batch over sigma, each batch's share added (`accumulate`); the classes with no two secondary indices split
        // over the ranks by their r and summed.
        let (pairs, fock0) = (rank_pairs(ni, ns, comm.rank(), comm.size()), Matrix::<f64>::new(ni + na + ns, ni + na + ns));
        let mut classes = if disk {
            let path = runtime::temporary::base_dir().join(format!("facett_{}_rank{}_aibj.bin", std::process::id(), comm.rank()));
            report::kv("(ai|bj) on disk", format!("{} a rank (this rank's), in {}", report::bytes(IntegralClasses::aibj_bytes(ni, pairs.len())), runtime::temporary::base_dir().display()));
            IntegralClasses::zeros_on_disk(dims, pairs, fock0, &path, crate::pair_store::AIBJ_WINDOW).map_err(|e| format!("CASPT2 integrals: {e}"))?
        } else {
            IntegralClasses::zeros(dims, pairs, fock0)
        };
        // Runs of whole shells of at most `batch` functions (a shell larger alone); one run of all n is X whole.
        let bounds = sigma_batches(&shells, batch);
        let batches = bounds.len() - 1;
        let widest = bounds.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(n);
        // One X for the node in its shared memory, or this rank's own.
        let (mut own_x, mut node_x) = (Vec::new(), None);
        if node_ranks > 1 {
            node_x = Some(comm.shared_array(m * n * m * widest).map_err(|e| format!("CASPT2 integrals: X in the node's shared memory: {e}"))?);
        } else {
            own_x = vec![0.0; m * n * m * widest];
        }
        let x_batch: &mut [f64] = match &mut node_x {
            Some(shared) => shared.as_mut_slice(),
            None => &mut own_x,
        };
        let part = (comm.rank(), comm.size());
        // With X whole it is kept from root to root and rotated to the next root's pseudocanonical orbitals (a rotation
        // within the inactive and the active orbitals): one walk for the stage. In batches, the batches' walks per
        // root.
        let keep = batches == 1 && treated_here > 1;
        let mut rotation_temp = if keep { vec![0.0; m * n * m] } else { Vec::new() };
        let mut x_orbitals: Option<Matrix<f64>> = None;
        let per = if batches == 1 { "one walk for all roots, rotated per root" } else { "per root" };
        let held = if node_ranks > 1 { format!("one for the node's {node_ranks} ranks in its shared memory") } else { "each rank its own".to_string() };
        report_sigma_batches(batches, widest, m, "inactive and active orbitals", 8 * x_batch.len(), &held, per, n);
        let finish = if disk { IntegralClasses::finish_scratch(dims, &classes.pairs, widest) } else { 0 };
        let bytes = IntegralClasses::accumulate_scratch(widest, dims, &classes.pairs, disk).max(finish) + 1024;
        let mut scratch = Scratch::new(bytes.div_ceil(1024), ByteUnit::KiB).map_err(|e| format!("CASPT2 integrals: a scratch buffer of {bytes} bytes: {e:?}"))?;
        let mut written_before = 0;
        for (j, &root) in roots.iter().enumerate().filter(|(j, _)| groups.owns(*j)) {
            let capture = (groups.count > 1 && groups.is_leader()).then(report::capture);
            report::section(&format!("{}, root {root}", method.name()));
            report::reset_peak();
            let x = vectors.col(root - 1);
            let mut d = Densities::new(na);
            bound.rdm12(x, &mut d)?;
            let mut total_fock = active_focks.next().ok_or("CASPT2: a root without its Fock matrix")?;
            total_fock.add_in_place(&inactive_fock);
            if let Some(group) = symmetry {
                let removed = group.average(&mut total_fock)?;
                report::kv("Fock operator", format!("averaged over {} (largest element removed {})", group.name(), report::short_e(removed)));
            }
            let f = total_fock.congruence_transform(&c_correlated);
            let p = pseudocanonical(&f, [ni, na, ns]);
            let f_pseudo = p.rotation.view_transposed().matmul(&f.matmul(&p.rotation));
            // The active blocks of f and of the rotation.
            let (mut f_active, mut u_active) = (Matrix::<f64>::new(na, na), Matrix::<f64>::new(na, na));
            for ((f_t, u_t), (f_source, u_source)) in f_active.iter_mut().zip(u_active.iter_mut()).zip(f.view_columns(ni..ni + na).iter().zip(p.rotation.view_columns(ni..ni + na).iter())) {
                f_t.copy_from_slice(&f_source[ni..ni + na]);
                u_t.copy_from_slice(&u_source[ni..ni + na]);
            }
            report::timed(phases::DENSITIES, || runtime::threads::threaded(|| bound.rdm3(x, &f_active, &u_active, &mut d, rdm3_cap)))?;

            // The classes in this root's pseudocanonical orbitals (the rotation stays within each space).
            let c_root = c_correlated.matmul(&p.rotation);
            classes.inactive_fock = inactive_fock.congruence_transform(&c_root);
            let right = c_root.view_columns(0..m);
            let right = right.get_data();
            // The walk into this rank's X, or with the node's ranks into the node's one: X whole (`None`) or a batch of
            // sigma.
            let half = |sigma: Option<std::ops::Range<usize>>, x: &mut [f64]| {
                report::timed(phases::HALF_TRANSFORM, || half_transform(integrals.ctx, integrals.pairwise_threshold, right, m, sigma, node_ranks > 1, x)).map_err(|e| format!("CASPT2 integrals: {e}"))
            };
            classes.zero();
            if batches == 1 {
                // The occupied block of this root's rotation; X from the walk (the first root) or from the last root's
                // X, rotated by W = U_last^T U (both orthogonal, so C_last W = C_root on the occupied orbitals).
                let mut u = Matrix::<f64>::new(m, m);
                for (target, source) in u.iter_mut().zip(p.rotation.view_columns(0..m).iter()) {
                    target.copy_from_slice(&source[..m]);
                }
                let x = &mut x_batch[..n * m * m * n];
                match &x_orbitals {
                    None => half(None, x)?,
                    Some(last) => {
                        // On a node each rank rotates its share of X's sigma slabs, once every rank is done reading X.
                        let w = last.view_transposed().matmul(&u);
                        let slab = m * n * m;
                        let sigma = if node_ranks > 1 { n * comm.rank() / comm.size()..n * (comm.rank() + 1) / comm.size() } else { 0..n };
                        let barrier = || comm.shared_memory_barrier().map_err(|e| format!("CASPT2 integrals: {e}"));
                        if node_ranks > 1 {
                            barrier()?;
                        }
                        report::timed(phases::HALF_TRANSFORM, || crate::integrals::rotate_half_transformed(&mut x[slab * sigma.start..slab * sigma.end], (n, m), &w.view(), &mut rotation_temp));
                        if node_ranks > 1 {
                            barrier()?;
                        }
                    }
                }
                if keep {
                    x_orbitals = Some(u);
                }
                report::timed(phases::INTEGRALS, || classes.accumulate(x, 0..n, &c_root.view(), &mut scratch.get_arena(), part)).map_err(|e| format!("CASPT2 integrals: {e}"))?;
            }
            for sigma in bounds.windows(2).map(|w| w[0]..w[1]).filter(|_| batches > 1) {
                let x = &mut x_batch[..m * n * m * sigma.len()];
                half(Some(sigma.clone()), x)?;
                report::timed(phases::INTEGRALS, || classes.accumulate(x, sigma, &c_root.view(), &mut scratch.get_arena(), part)).map_err(|e| format!("CASPT2 integrals: {e}"))?;
            }
            if disk {
                report::timed(phases::INTEGRALS, || classes.finish_pairs(&c_root.view(), &bounds, &mut scratch.get_arena()))?;
            }
            if comm.size() > 1 {
                report::timed(phases::INTEGRALS, || classes.sum_parted(comm))?;
            }
            report::memory_note("Heap with the classes", report::Heap::Stage);
            if let Some([written, _]) = classes.disk_traffic() {
                let mut total = [(written - written_before) as f64];
                comm.sum(&mut total).map_err(|e| e.to_string())?;
                report::kv("Written to disk", format!("{} this rank, {} over the ranks: this root's (ai|bj) and its third quarter", report::bytes(written - written_before), report::bytes(total[0] as usize)));
                written_before = written;
            }
            // Every CASPT2 setting, then NEVPT2, on the same densities, orbitals and classes. The first-order wave
            // functions only for this root's couplings (MS and QD), dropped with them.
            let mut solved = Vec::with_capacity(variants.len());
            let mut solutions = Vec::with_capacity(variants.len());
            let mut density = averaged.is_some().then(|| WithinSpace::new(ni, ns));
            for settings in &variants {
                let (result, solution) = report::timed(phases::SOLVE, || runtime::threads::threaded(|| caspt2(&d, &classes, &f_pseudo, settings, comm, density.as_mut())))?;
                if multistate {
                    solutions.push(solution);
                }
                let state = StateResult { root, reference_energy: reference.energies[root - 1], caspt2: result };
                if several {
                    report::kv("CASPT2", title(settings, "settings"));
                }
                print(&state, settings.imaginary_shift > 0.0, n_correlated);
                solved.push(state);
            }
            let (nevpt2, nevpt2_bases) = if with_nevpt2 {
                let (nevpt2, nevpt2_bases) = report::timed(phases::NEVPT2, || runtime::threads::threaded(|| nevpt2_root(bound, whole, comm, x, &d, &classes, &f_pseudo, &u_active, &params.settings.linear_dependence, density.as_mut())))?;
                let state = Nevpt2State { root, reference_energy: reference.energies[root - 1], nevpt2 };
                print_nevpt2(&state, n_correlated);
                (Some(state), multistate.then_some(nevpt2_bases))
            } else {
                (None, None)
            };
            // The root's within-space blocks to the CASSCF's orbitals (its rotation's inactive and secondary blocks: U
            // B U^T), into the sums.
            if params.natural {
                fock_sum.add_in_place(&total_fock);
                if let (Some(density), Some(sum)) = (density, averaged.as_mut()) {
                    let back = |block: &Matrix<f64>, range: std::ops::Range<usize>| {
                            if range.is_empty() {
                                return block.clone();
                            }
                            let mut u = Matrix::<f64>::new(range.len(), range.len());
                            for (to, from) in u.iter_mut().zip(p.rotation.view_columns(range.clone()).iter()) {
                                to.copy_from_slice(&from[range.clone()]);
                            }
                            u.matmul(&block.matmul(&u.view_transposed()))
                    };
                    sum.holes.add_in_place(&back(&density.holes, 0..ni));
                    sum.particles.add_in_place(&back(&density.particles, ni + na..ni + na + ns));
                }
            }
            report::kv("Heap, root solved", report::Heap::Since("this root"));
            if let Some(pair) = pair.as_mut() {
                // <I|H|Psi1_J> for every root I, in J's orbitals (I = J: V . c for CASPT2, the E2 for NEVPT2); the
                // pair densities once per I, for every setting and both NEVPT2s.
                for (i, &other) in roots.iter().enumerate() {
                    if other == root {
                        for (c, state) in coupling.iter_mut().zip(&solved) {
                            c[(i, j)] = state.caspt2.e2_nonvariational;
                        }
                        if let Some(state) = &nevpt2 {
                            coupling_pc[(i, j)] = Nevpt2Result::total(&state.nevpt2.pc);
                            coupling_sc[(i, j)] = Nevpt2Result::total(&state.nevpt2.sc);
                        }
                        continue;
                    }
                    let y = vectors.col(other - 1);
                    let mut overlap = [vector_math::dot(x, y)];
                    comm.sum(&mut overlap).map_err(|e| e.to_string())?;
                    report::timed(phases::DENSITIES, || runtime::threads::threaded(|| bound.pair(x, y, &u_active, pair, rdm3_cap)))?;
                    pair.gamma0 = overlap[0];
                    report::timed(phases::COUPLINGS, || -> Result<(), String> {
                        for (c, solution) in coupling.iter_mut().zip(&solutions) {
                            c[(i, j)] = solution.coupling(pair, &classes)?;
                        }
                        if let Some(bases) = &nevpt2_bases {
                            (coupling_pc[(i, j)], coupling_sc[(i, j)]) = bases.couplings(&d, pair, &classes)?;
                        }
                        Ok(())
                    })?;
                }
            }
            for (states, state) in results.iter_mut().zip(solved) {
                states.push(state);
            }
            nevpt2_results.extend(nevpt2);
            drop((solutions, nevpt2_bases));
            report::kv("Heap, root kept", report::Heap::Since("this root"));
            if let Some(capture) = capture {
                captured.push((j, capture.finish()));
            }
        }
        if let Some([written, read]) = classes.disk_traffic() {
            let mut total = [written as f64, read as f64];
            comm.sum(&mut total).map_err(|e| e.to_string())?;
            let over = if groups.count > 1 { "over the group's ranks" } else { "over the ranks" };
            report::kv("Disk, the stage's (ai|bj)", format!("written {} and read {} this rank; {} and {} {over}", report::bytes(written), report::bytes(read), report::bytes(total[0] as usize), report::bytes(total[1] as usize)));
        }
        Ok(())
    };
    // NEVPT2's Kollmar setup on several ranks also takes an engine over the whole space per rank (`EngineVectors`).
    let whole = with_nevpt2 && comm.size() > 1;
    let outcome = (|| -> Result<(), String> {
        if ci.csfs {
            let whole = if whole { Some(CsfEngine::new(&space, &Communicator::single())?) } else { None };
            with_engine(CsfEngine::new(&space, comm)?, whole, ci, integrals, &mut each)
        } else {
            let whole = if whole { Some(DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single())?) } else { None };
            with_engine(DeterminantEngine::new(&space, CiBasis::Determinants, comm)?, whole, ci, integrals, &mut each)
        }
    })();
    groups.agree(outcome)?;
    if groups.count > 1 {
        // Every root's results from its group's first rank, in root order, its report printed as captured there.
        let mine: Vec<usize> = (0..k).filter(|&j| groups.owns(j)).collect();
        let mut all_results: Vec<Vec<StateResult>> = variants.iter().map(|_| Vec::with_capacity(k)).collect();
        let mut all_nevpt2 = Vec::with_capacity(k);
        for (j, &root) in roots.iter().enumerate() {
            let mut data = Vec::new();
            if let Some(at) = mine.iter().position(|&m| m == j) {
                for states in &results {
                    write_caspt2(&states[at].caspt2, &mut data);
                }
                if let Some(state) = nevpt2_results.get(at) {
                    write_nevpt2(&state.nevpt2, &mut data);
                }
                if multistate {
                    for c in coupling.iter().chain([&coupling_pc, &coupling_sc]) {
                        data.extend_from_slice(c.get_col(j));
                    }
                }
            }
            let mut read = groups.share(j, &data)?.into_iter();
            let reference_energy = reference.energies[root - 1];
            for states in &mut all_results {
                states.push(StateResult { root, reference_energy, caspt2: read_caspt2(&mut read)? });
            }
            if with_nevpt2 {
                all_nevpt2.push(Nevpt2State { root, reference_energy, nevpt2: read_nevpt2(&mut read)? });
            }
            if multistate {
                for c in coupling.iter_mut().chain([&mut coupling_pc, &mut coupling_sc]) {
                    for (target, value) in c.get_col_mut(j).iter_mut().zip(&mut read) {
                        *target = value;
                    }
                }
            }
            let report = captured.iter().find(|(c, _)| *c == j).map(|(_, r)| r.clone()).unwrap_or_default();
            let text = groups.share_text(j, &report.text)?;
            let warnings = groups.share_text(j, &report.warnings.join("\u{1f}"))?;
            let warnings = if warnings.is_empty() { Vec::new() } else { warnings.split('\u{1f}').map(str::to_string).collect() };
            report::replay(&report::Captured { text, warnings });
        }
        (results, nevpt2_results) = (all_results, all_nevpt2);
        // The natural orbitals' sums over the groups (each whole on its group's ranks, so from each group's first).
        for data in averaged.iter_mut().flat_map(|sum| [sum.holes.get_data_mut(), sum.particles.get_data_mut()]).chain([fock_sum.get_data_mut()]) {
            if !groups.is_leader() {
                data.fill(0.0);
            }
            groups.world.sum(data).map_err(|e| e.to_string())?;
        }
    }
    // With a point group, the operations' matrices over the CASSCF roots, from which the multistate states' irreps
    // follow.
    let root_operations = match (multistate, orbitals::PointGroup::of(integrals.ctx)) {
        (true, Some(group)) => {
            let active: Vec<usize> = reference.type_indices.iter().enumerate().filter(|(_, t)| **t == '2').map(|(k, _)| k).collect();
            let active = mcscf::spaces::OrbitalSpaces::columns(orbitals, &active);
            match mcscf::components::operation_matrices(&group, integrals.overlap, &active, ci) {
                Ok(operations) => Some((group, operations)),
                Err(e) => {
                    report::warn(format!("the multistate states' irreps: {e}"));
                    None
                }
            }
        }
        _ => None,
    };
    // H_eff = (C + C^T) / 2 with the reference energies plus the E2 on the diagonal; its energies and vectors.
    let effective = |coupling: Matrix<f64>, diagonal: Vec<f64>, title: &str| {
        let mut heff = coupling.transpose();
        heff.add_in_place(&coupling);
        heff.scale_in_place(0.5);
        for (k, value) in diagonal.into_iter().enumerate() {
            heff[(k, k)] = value;
        }
        let (energies, vectors) = heff.eigenvectors();
        let mut result = MultistateResult { roots: roots.clone(), coupling, heff, energies: energies.to_vec(), vectors, irreps: Vec::new() };
        if let Some((group, operations)) = &root_operations {
            result.irreps = multistate_irreps(group, operations, &result);
        }
        print_multistate(&result, title);
        result
    };
    let caspt2_results = variants
        .iter()
        .zip(results)
        .zip(coupling)
        .map(|((settings, states), coupling)| {
            let multistate = multistate.then(|| {
                let diagonal = states.iter().map(|state| state.reference_energy + state.caspt2.e2).collect();
                effective(coupling, diagonal, &title(settings, "MS-CASPT2"))
            });
            Caspt2Variant { settings: *settings, states, multistate }
        })
        .collect();
    let qd_nevpt2 = (multistate && with_nevpt2).then(|| {
        let reference = |e2: fn(&Nevpt2Result) -> f64| nevpt2_results.iter().map(|state| state.reference_energy + e2(&state.nevpt2)).collect::<Vec<f64>>();
        let pc = effective(coupling_pc, reference(|r| Nevpt2Result::total(&r.pc)), "QD-PC-NEVPT2");
        let sc = effective(coupling_sc, reference(|r| Nevpt2Result::total(&r.sc)), "QD-SC-NEVPT2");
        (pc, sc)
    });
    if with_caspt2 {
        crate::citations::caspt2(params.ipea.iter().any(|&x| x != 0.0), params.imaginary_shift.iter().any(|&x| x != 0.0), multistate);
    }
    if with_nevpt2 {
        crate::citations::nevpt2(multistate);
    }
    // The natural orbitals within the inactive (2 - H) and the secondary (D) orbitals of the averaged density,
    // the frozen, active and deleted orbitals kept; pseudo-canonical within degenerate sets in the averaged Fock
    // matrix.
    let natural = match averaged {
        None => None,
        Some(mut sum) => {
            let scale = 1.0 / roots.len() as f64;
            fock_sum.scale_in_place(scale);
            let fock_mo = fock_sum.congruence_transform(orbitals);
            sum.holes.scale_in_place(-scale);
            for k in 0..ni {
                sum.holes[(k, k)] += 2.0;
            }
            sum.particles.scale_in_place(scale);
            let what = if with_nevpt2 { "PC-NEVPT2" } else { method.name() };
            if let Some(group) = point_group {
                let holes = crate::natural::symmetrize_block(group, &columns(&inactive), integrals.overlap, &mut sum.holes)?;
                let particles = crate::natural::symmetrize_block(group, &columns(&secondary), integrals.overlap, &mut sum.particles)?;
                report::kv(&format!("{what} density"), format!("averaged over {} (largest AO element removed: inactive {}, secondary {})", group.name(), report::short_e(holes), report::short_e(particles)));
            }
            let spaces = [
                Space { columns: frozen.clone(), density: None, occupation: 2.0, type_index: 'I', name: "frozen" },
                Space { columns: inactive.clone(), density: Some(&sum.holes), occupation: 2.0, type_index: 'I', name: "Inactive" },
                Space { columns: active.clone(), density: None, occupation: 1.0, type_index: '2', name: "active" },
                Space { columns: secondary.clone(), density: Some(&sum.particles), occupation: 0.0, type_index: 'S', name: "Secondary" },
                Space { columns: of_type('D'), density: None, occupation: 0.0, type_index: 'D', name: "deleted" },
            ];
            let mut orbitals_natural = within_spaces(orbitals, &fock_mo, &spaces);
            let title = format!("{what} natural orbitals within spaces, averaged over roots {}", roots.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", "));
            crate::natural::label(&mut orbitals_natural, integrals.ctx, integrals.overlap, &title);
            crate::natural::report(&orbitals_natural, integrals.ctx, &title, 2.0);
            Some(orbitals_natural)
        }
    };
    report::kv("Heap at the end", report::Heap::Stage);
    Ok(Caspt2Output { caspt2: caspt2_results, nevpt2: nevpt2_results, qd_nevpt2, natural })
}

/// `frozen = atomic`: of the doubly occupied orbitals (`F` and `I` in `types`), those of atomic core character
/// (`orbitals::core::atomic_core`, from the context's free-atom reference orbitals) marked `F`; the orbitals are not
/// changed. Orbitals the file froze must be among them. Returns the choice and its count per element for the
/// report. One-shot.
pub(crate) fn atomic_frozen_core(ctx: &AedelstenContext, orbitals: &Matrix<f64>, energies: &[f64], types: &mut [char], overrides: &CoreOverrides) -> Result<(AtomicCore, String), String> {
    let error = |e: aedelsten::AedelstenError| format!("frozen = atomic: {e}");
    let n = ctx.get_n_cont();
    let n_model = ctx.get_n_model_functions().map_err(error)?;
    let mut functions = vec![ModelFunction::default(); n_model];
    ctx.get_model_functions(&mut functions).map_err(error)?;
    let (mut s_mw, mut s_mm) = (Matrix::<f64>::new(n_model, n), Matrix::<f64>::new(n_model, n_model));
    ctx.compute_model_basis_overlaps(s_mw.get_data_mut(), Some(s_mm.get_data_mut())).map_err(error)?;
    let n_centres = ctx.get_n_centres();
    let mut charges = vec![0.0; n_centres];
    ctx.get_nuclear_charges(&mut charges).map_err(error)?;
    let mut geometry = vec![CentreGeometry { atomic_number: 0, position: [0.0; 3], kind: AtomKind::Real }; n_centres];
    ctx.get_centre_geometry(&mut geometry).map_err(error)?;
    let centres = geometry
        .iter()
        .zip(&charges)
        .enumerate()
        .map(|(k, (g, &charge))| {
            let replaced = f64::from(g.atomic_number) - charge;
            let real = g.kind == AtomKind::Real;
            if real && (replaced < -1e-8 || (replaced - replaced.round()).abs() > 1e-8) {
                return Err(format!("frozen = atomic: centre {} has charge {charge}, not Z = {} minus a whole core", k + 1, g.atomic_number));
            }
            Ok(CentreCore { atomic_number: g.atomic_number, aimp_electrons: if real { replaced.round() as u32 } else { 0 }, real })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let model: Vec<ModelOrbital> = functions.iter().map(ModelOrbital::from).collect();
    let doubly: Vec<usize> = (0..types.len()).filter(|&j| matches!(types[j], 'F' | 'I')).collect();
    let c_doubly = mcscf::spaces::OrbitalSpaces::columns(orbitals, &doubly);
    let doubly_energies: Vec<f64> = doubly.iter().map(|&j| energies[j]).collect();
    let core = orbitals::core::atomic_core(&c_doubly.view(), &doubly_energies, &s_mw, &s_mm, &model, &centres, overrides)?;
    // An orbital the file froze stays frozen: it must be among the chosen.
    for (k, &j) in doubly.iter().enumerate() {
        if types[j] == 'F' && !core.chosen.contains(&k) {
            return Err(format!("frozen = atomic: orbital {} is frozen in the file but is not of atomic core character (projection {:.3})", j + 1, core.projections[k]));
        }
    }
    let mut frozen = Vec::with_capacity(core.chosen.len());
    for &k in &core.chosen {
        types[doubly[k]] = 'F';
        frozen.push(doubly[k] + 1);
    }
    let mut by_element: Vec<(u8, usize)> = Vec::new();
    for &(centre, count) in &core.per_centre {
        let z = centres[centre].atomic_number;
        match by_element.iter_mut().find(|(other, _)| *other == z) {
            Some((_, total)) => *total += count,
            None => by_element.push((z, count)),
        }
    }
    let by_element = by_element.iter().map(|&(z, count)| format!("{} {count}", orbitals::core::element_symbol(z).unwrap_or("?"))).collect::<Vec<_>>().join(", ");
    let frozen = frozen.iter().map(|j| j.to_string()).collect::<Vec<_>>().join(", ");
    Ok((core, format!("{by_element}; orbitals {frozen}")))
}

/// How many of a reference's `doubly` doubly occupied orbitals a stage will freeze, estimated before it marks them (for
/// the memory estimates made before the stage runs): `frozen = atomic` the cores per element (`core`'s, else
/// `orbitals::core::default_core_electrons`) of the context's real centres, less what an AIMP replaces; `frozen = n`
/// n; and at least the `file_frozen` the file marks. Unknown elements count no core.
pub fn frozen_estimate(ctx: &AedelstenContext, frozen: Frozen, core: &CoreOverrides, file_frozen: usize, doubly: usize) -> Result<usize, String> {
    let marked = match frozen {
        Frozen::None => 0,
        Frozen::Count(n) => n,
        Frozen::Atomic => {
            let n_centres = ctx.get_n_centres();
            let mut charges = vec![0.0; n_centres];
            ctx.get_nuclear_charges(&mut charges).map_err(|e| e.to_string())?;
            let mut geometry = vec![CentreGeometry { atomic_number: 0, position: [0.0; 3], kind: AtomKind::Real }; n_centres];
            ctx.get_centre_geometry(&mut geometry).map_err(|e| e.to_string())?;
            geometry
                .iter()
                .zip(&charges)
                .filter(|(g, _)| g.kind == AtomKind::Real)
                .map(|(g, &charge)| {
                    let replaced = (f64::from(g.atomic_number) - charge).round().max(0.0) as u32;
                    (core.electrons(g.atomic_number).unwrap_or(0).saturating_sub(replaced) / 2) as usize
                })
                .sum()
        }
    };
    Ok(marked.max(file_frozen).min(doubly))
}

/// The frozen and deleted orbitals, those of the file and those the stage's keys added (`atomic` its core, per
/// element, and the projections that decided it).
pub(crate) fn report_marked(types: &[char], marked: &Marked, atomic: Option<(&AtomicCore, &str)>) {
    let count = |t: char| types.iter().filter(|&&x| x == t).count();
    let list = |which: &[usize]| which.iter().map(|j| (j + 1).to_string()).collect::<Vec<_>>().join(", ");
    if let Some((core, by_element)) = atomic {
        let other = core.largest_other.map_or("none".to_string(), |p| format!("{p:.4}"));
        report::kv("Frozen", format!("{} orbital(s) by frozen = atomic ({by_element})", core.chosen.len()));
        report::kv("Core projection", format!("chosen down to {:.4}, the others up to {other} (on the free-atom cores)", core.smallest_chosen));
    }
    for (t, added, what) in [('F', &marked.frozen, "Frozen"), ('D', &marked.deleted, "Deleted")] {
        let total = count(t);
        if total > 0 && !(t == 'F' && atomic.is_some()) {
            let by_key = if added.is_empty() { String::new() } else { format!(", {} by the stage (orbitals {})", added.len(), list(added)) };
            report::kv(what, format!("{total} orbital(s): {} marked in the file{by_key}", total - added.len()));
        }
    }
}

/// The sizes of a stage its memory plan needs: `n` basis functions, the correlated spaces (`dims`: inactive, active,
/// secondary), MS and QD or not, the CASPT2 settings (0 without CASPT2), NEVPT2 or not, the batch's cap (`x-batch`,
/// functions of sigma), the largest shell's function count (the smallest batch), the ranks (the classes' secondary
/// pairs split over them), the ranks that share one X in their node's memory (1: each holds its own), whether the
/// natural orbitals are made, and whether (ai|bj) is on disk.
struct Sizes {
    n: usize,
    dims: [usize; 3],
    multistate: bool,
    variants: usize,
    nevpt2: bool,
    x_batch: Option<usize>,
    s_max: usize,
    ranks: usize,
    node_ranks: usize,
    natural: bool,
    disk: bool,
}

/// The phase that makes the classes with batches of `n_sigma` functions of sigma over `n` basis functions on `ranks`
/// ranks, in bytes a rank: a batch's X (m^2 n n_sigma), a share of it when `node_ranks` ranks hold one X in their
/// node's memory, and the scratch of `IntegralClasses::accumulate` and `finish_pairs`, the most of any rank (the batch
/// is the same on every rank: the walk is collective).
fn batch_bytes(n: usize, n_sigma: usize, dims @ [ni, na, _]: [usize; 3], ranks: usize, disk: bool, node_ranks: usize) -> usize {
    let m = ni + na;
    (8 * m * n * m * n_sigma).div_ceil(node_ranks.max(1)) + IntegralClasses::most_accumulate_scratch(n_sigma, dims, ranks, disk)
}

/// X(p, nu, r, sigma) of the `m` orbitals `c` (n x m, column-major) on both sides, one basis: whole (`sigma` None, the
/// library's symmetric walk) or for a batch of sigma (a run of whole shells), into `x`; by the node's ranks into one X
/// in its shared memory (`node`) or with the quartets split over the context's ranks, every rank getting the whole X.
/// Collective over the context's communicator.
pub(crate) fn half_transform(ctx: &AedelstenContext, threshold: Option<f64>, c: &[f64], m: usize, sigma: Option<std::ops::Range<usize>>, node: bool, x: &mut [f64]) -> Result<(), aedelsten::AedelstenError> {
    match (sigma, node) {
        (None, true) => ctx.compute_eri_half_transformed_on_node(c, m, c, m, x, None, threshold),
        (None, false) => ctx.compute_eri_half_transformed(c, m, c, m, x, None, threshold, true),
        (Some(sigma), true) => ctx.compute_eri_half_transformed_sigma_on_node(c, m, c, m, sigma.start, sigma.end, x, None, threshold),
        (Some(sigma), false) => ctx.compute_eri_half_transformed_sigma(c, m, c, m, sigma.start, sigma.end, x, None, threshold, true),
    }
}

/// The batches of sigma over the shells `shells` (each shell's first function, ascending, then n): runs of whole
/// shells of at most `batch` functions each (a larger shell alone), as their first functions followed by n.
pub(crate) fn sigma_batches(shells: &[usize], batch: usize) -> Vec<usize> {
    let mut bounds = vec![0];
    for (&start, &end) in shells.iter().zip(&shells[1..]) {
        let open = *bounds.last().expect("the first bound");
        if end - open > batch && start > open {
            bounds.push(start);
        }
    }
    bounds.push(*shells.last().expect("n"));
    bounds
}

/// The first function of every shell of the context's basis, ascending, then n.
pub(crate) fn shell_bounds(ctx: &AedelstenContext) -> Result<Vec<usize>, String> {
    let mut shells = vec![aedelsten::ShellInfo::default(); ctx.get_n_shells()];
    ctx.get_shells(&mut shells).map_err(|e| e.to_string())?;
    let mut bounds: Vec<usize> = shells.iter().map(|shell| shell.first_ao).chain([ctx.get_n_cont()]).collect();
    bounds.sort_unstable();
    Ok(bounds)
}

/// The line of the half-transformed ERIs of the stages that batch sigma (CASPT2/NEVPT2, MP2): X of the `m` orbitals
/// (`what`) whole in one symmetric walk, or in `batches` batches of sigma of up to `widest` functions, `bytes` each,
/// held as `held` says; `per` how often it is made (none if empty); `n` basis functions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn report_sigma_batches(batches: usize, widest: usize, m: usize, what: &str, bytes: usize, held: &str, per: &str, n: usize) {
    let shape = if batches <= 1 { format!("all {m} {what} in one batch, one symmetric walk, {}", report::bytes(bytes)) } else { format!("{batches} batches of up to {widest} of the {n} functions of sigma, {} each", report::bytes(bytes)) };
    let per = if per.is_empty() { String::new() } else { format!(", {per}") };
    report::kv("Half-transformed ERIs", format!("{shape} ({held}){per}; n = {n}"));
}

/// F^I = h1 + J - K/2 of `doubly_density` (AO) and, for each of `roots` (1-based, of `vectors`), J - K/2 of its active
/// density `C_a gamma C_a^T` (`c_active` n x n_a, gamma from `bound`): all the densities in one direct walk
/// (`EriBackend::build_j_and_k_general_multi`), each matrix symmetrized (the general K of a symmetric density is so to
/// rounding). Its densities, J and K are `3 (roots + 1) n^2` doubles while it runs; it returns `roots + 1` n x n.
fn root_fock_matrices(integrals: &mut SystemIntegrals<'_, '_>, bound: &dyn RootDensities, vectors: &CiVectors, roots: &[usize], doubly_density: &Matrix<f64>, c_active: &Matrix<f64>) -> Result<(Matrix<f64>, Vec<Matrix<f64>>), String> {
    let (n, na) = (c_active.rows(), c_active.cols());
    let count = roots.len() + 1;
    let stack = || Array3D::<f64>::new(n, n, count);
    let (mut densities, mut j, mut k) = (stack(), stack(), stack());
    densities.view_sub_matrix_mut(0).get_data_mut().copy_from_slice(doubly_density.get_data());
    let mut d = Densities::new(na);
    let mut half = Matrix::<f64>::new(n, na);
    for (slab, &root) in roots.iter().enumerate() {
        bound.rdm12(vectors.col(root - 1), &mut d)?;
        c_active.matmul_prealloc(&d.gamma1, &mut half);
        half.matmul_prealloc(&c_active.view_transposed(), &mut densities.view_sub_matrix_mut(slab + 1));
    }
    let mut scratch = Matrix::<f64>::new(n, n);
    integrals.backend.build_j_and_k_general_multi(count, densities.get_data(), j.get_data_mut(), k.get_data_mut(), &mut scratch, 1.0, -0.5, -0.5);
    let mut focks = (0..count).map(|slab| {
        let mut f = Matrix::<f64>::new(n, n);
        f.get_data_mut().copy_from_slice(j.view_sub_matrix(slab).get_data());
        f.add_in_place(&k.view_sub_matrix(slab));
        f.symmetrize_in_place(0.5);
        f
    });
    let mut inactive = focks.next().expect("the inactive density's");
    inactive.add_in_place(integrals.h1);
    Ok((inactive, focks.collect()))
}

/// The plan's persistent items: the integral classes, a root's densities (an MS pair's are held already), with MS one
/// root's CASPT2 solutions (held until its couplings; a root's results keep no solution).
fn persistent_plan(sizes: &Sizes) -> Plan {
    let Sizes { dims, multistate, variants, ranks, disk, .. } = *sizes;
    let na = dims[1];
    let mut plan = Plan::new("CASPT2/NEVPT2 stage");
    let (classes, note) = if disk {
        let on_disk = (0..ranks.max(1)).map(|r| IntegralClasses::aibj_bytes(dims[0], rank_pairs(dims[0], dims[2], r, ranks.max(1)).len())).max().unwrap_or(0);
        (IntegralClasses::most_bytes_on_disk(dims, ranks), format!("each root's in turn; (ai|bj) on disk, {} a rank at most", report::bytes(on_disk)))
    } else {
        (IntegralClasses::most_bytes(dims, ranks), "each root's in turn; the secondary pairs split over the ranks".to_string())
    };
    plan.persistent("Integral classes", classes, note)
        .persistent("Densities", 8 * (na.pow(2) + na.pow(4) + 2 * na.pow(6)), "gamma1-3, F4");
    if multistate && variants > 0 {
        plan.persistent("CASPT2 solutions", variants * solution_bytes(dims, ranks), format!("one root's, {variants} setting(s), at most; until its couplings"));
    }
    plan
}

/// The functions of sigma per batch the classes are made in, within `available` bytes (`batch_bytes`): all n at once if
/// X fits whole (the library's symmetric walk), else as many as fit, at least the largest shell's; `x-batch` caps it.
fn choose_batch(sizes: &Sizes, available: usize) -> usize {
    let Sizes { n, dims, x_batch, s_max, ranks, node_ranks, disk, .. } = *sizes;
    let fits = |b: usize| batch_bytes(n, b, dims, ranks, disk, node_ranks) <= available;
    let least = s_max.clamp(1, n.max(1));
    let batch = if fits(n) { n } else { (least..n).rev().find(|&b| fits(b)).unwrap_or(least) };
    match x_batch {
        Some(cap) if cap < batch => cap.max(1),
        _ => batch,
    }
}

/// The stage's memory plan against `budget` (with what is already held measured: the walk's row buffers among it),
/// the density scratch cap and the batch of left orbitals it leaves. Persistent for the stage: `persistent_plan`.
/// Phases: the classes' batches (a knob, `choose_batch`), their per-root rotation, the densities (a knob of the
/// reference's: what the budget leaves after the persistent items, at most `RDM3_SCRATCH_CAP`), the CASPT2 solve,
/// NEVPT2, with MS and QD the couplings (NEVPT2's solutions held). The CASPT2 and NEVPT2 sizes are bounds
/// (`solve_bytes`, `nevpt2_bytes`).
fn memory_plan(sizes: &Sizes, bound: &dyn RootDensities, whole: &dyn RootDensities, budget: &Budget) -> (Plan, usize, usize) {
    let Sizes { n, dims, multistate, variants, nevpt2, ranks, node_ranks, natural, disk, .. } = *sizes;
    let [_, na, _] = dims;
    let mut plan = persistent_plan(sizes);
    let available = budget.available().saturating_sub(plan.persistent_bytes());
    let batch = choose_batch(sizes, available);
    let note = if batch >= n { "X whole, one walk (symmetric)".to_string() } else { format!("X in batches of up to {batch} of the {n} functions of sigma; whole would need {}", report::bytes(batch_bytes(n, n, dims, ranks, disk, node_ranks))) };
    let what = if node_ranks > 1 { format!("X batch (a share of the node's one, {node_ranks} ranks) and its quarters") } else { "X batch and its quarters".to_string() };
    plan.phase_knob("integrals", &what, [batch_bytes(n, sizes.s_max.min(n), dims, ranks, disk, node_ranks), batch_bytes(n, batch, dims, ranks, disk, node_ranks), batch_bytes(n, n, dims, ranks, disk, node_ranks)], note);
    let cap = available.min(RDM3_SCRATCH_CAP);
    let (sizes, note) = bound.density_scratch(cap);
    plan.phase_knob("densities", "density scratch", sizes, note);
    if variants > 0 {
        plan.phase("CASPT2 solve", "amplitudes, metrics, couplings", solve_bytes(dims, ranks), "at most");
    }
    if nevpt2 {
        let singles = bound.singles_scratch_bytes() + whole.singles_of_scratch_bytes((2 * na).saturating_sub(1));
        plan.phase("NEVPT2", "Kollmar, Dyall's H0, cases", nevpt2_bytes(dims, bound.local_len(), whole.local_len(), ranks) + singles, "estimate");
    }
    if natural {
        plan.phase("natural orbitals", "rounds, small cases, NEVPT2's amplitudes but H's", crate::second_order::over_ranks_bytes(dims, ranks), "at most");
    }
    if multistate {
        let bytes = coupling_bytes(dims, ranks).max(if nevpt2 { crate::nevpt2::couplings_bytes(dims) } else { 0 });
        plan.phase("couplings", "a pair, the largest case", bytes, "at most");
    }
    (plan, cap, batch)
}

/// What `nevpt2_root` holds on a rank, in bytes, roughly (memory plans), over `ranks` ranks, `local_len` and
/// `whole_len` the lengths of a local and a whole vector: `Kollmar` while built, the largest of its steps (E_rs|0> and
/// Z local, n^2 local vectors each; Z local beside the whole Z_wp this rank takes, at most n ceil(n / ranks) for its w
/// and ceil(3 n^2 / ranks) densities, and the exchange's buffers; the whole Z_wp beside U, U' (n each per w) and 2n - 1
/// singles, then beside the singles of |0> and n of a ket's for the densities), three sets of n^4 + n^6 densities,
/// and kept (2 n^6); `Inserted` (n^6 + n^4 + n^2); the rotation scratch
/// (n^6) and (tu|vw) twice; `dyall_block`'s S, K and product copies (about 5 n^6); the cases' bases and a chunk's
/// work (`nevpt2::cases_bytes`).
fn nevpt2_bytes([ni, na, ns]: [usize; 3], local_len: usize, whole_len: usize, ranks: usize) -> usize {
    let (t2, t4, t6) = (na * na, na.pow(4), na.pow(6));
    let per_w = na * na.div_ceil(ranks.max(1));
    let z_whole = (per_w + (3 * t2).div_ceil(ranks.max(1))).min(t2);
    let steps = [
        2 * t2 * local_len,
        t2 * local_len + (z_whole + 1) * whole_len + 4 * na * local_len,
        (z_whole + 2 * per_w + 2 * na + 1) * whole_len,
        (z_whole + 2 * per_w + t2 + na + 1) * whole_len,
    ];
    let kollmar = steps.into_iter().max().unwrap_or(0) + 3 * (t4 + t6) + 2 * t6;
    let rest = (t6 + t4 + t2) + t6 + 2 * t4 + 5 * t6;
    8 * (kollmar + rest) + crate::nevpt2::cases_bytes([ni, na, ns])
}

/// The least a CASPT2/NEVPT2 stage takes, estimated before any integral for the job's check, over `n` basis functions
/// and the spaces `dims` (inactive, frozen ones included, active, secondary) on `ranks` ranks: the integral classes
/// with (ai|bj) on disk and the smallest batch of X with its quarters, the most of any rank. The stage plans exactly
/// when it runs; this only keeps room for it.
pub fn minimum_bytes(n: usize, dims: [usize; 3], ranks: usize) -> usize {
    IntegralClasses::most_bytes_on_disk(dims, ranks) + batch_bytes(n, 1.min(n), dims, ranks, true, 1)
}

/// The orbitals the stage's walk half-transforms (the integral scratch's `HalfTransform`): the inactive and active
/// ones as estimated (the doubly occupied orbitals of `type_indices` less those it will freeze, `frozen_estimate`).
pub fn half_transform_orbitals(ctx: &AedelstenContext, params: &Caspt2Parameters, type_indices: &[char]) -> Result<usize, String> {
    let count = |kinds: &[char]| type_indices.iter().filter(|t| kinds.contains(t)).count();
    let doubly = count(&['F', 'I']);
    let frozen = frozen_estimate(ctx, params.frozen, &params.core, count(&['F']), doubly)?;
    Ok(doubly - frozen + count(&['2']))
}

/// The ranks that share one X in their node's memory: all of `comm`'s when they are several on one node and the
/// context's walks are over the same ranks, else 1 (each rank its own X). Collective.
pub fn node_sharing(comm: &Communicator, ctx: &AedelstenContext) -> Result<usize, String> {
    if comm.size() == 1 || ctx.communicator().size() != comm.size() {
        return Ok(1);
    }
    Ok(if comm.is_one_node().map_err(|e| e.to_string())? { comm.size() } else { 1 })
}

/// PC- and SC-NEVPT2 of one root (`x` its CI vector) whose densities `d`, integral classes and Fock matrix `f` are in
/// its pseudocanonical orbitals, `u_active` the rotation of the active ones from the CASSCF's; `whole` the engine over
/// the whole space on this rank (`EngineVectors`); with the first-order wave functions.
#[allow(clippy::too_many_arguments)]
fn nevpt2_root(bound: &dyn RootDensities, whole: &dyn RootDensities, comm: &Communicator, x: &[f64], d: &Densities, classes: &IntegralClasses, f: &Matrix<f64>, u_active: &Matrix<f64>, cut: &LinearDependence, density: Option<&mut WithinSpace>) -> Result<(Nevpt2Result, Nevpt2Bases), String> {
    let (ni, na) = (classes.inactive, classes.active);
    // Dyall's active integrals in the pseudocanonical orbitals: F^I's active block and (tu|vw).
    let mut k = Matrix::<f64>::new(na, na);
    for (target, source) in k.iter_mut().zip(classes.inactive_fock.view_columns(ni..ni + na).iter()) {
        target.copy_from_slice(&source[ni..ni + na]);
    }
    let h = ActiveIntegrals { k: &k, g: &classes.tuvw };
    let inserted = Inserted::new(d, &h);
    // Kollmar from the CI vector: in the CASSCF's active orbitals, (tu|vw) rotated back there (by u^T), the
    // intermediates rotated forward (by u).
    let bytes = 8 * na.pow(6) + 1024;
    let mut scratch = Scratch::new(bytes.div_ceil(1024), ByteUnit::KiB).map_err(|e| format!("NEVPT2: a scratch buffer of {bytes} bytes: {e:?}"))?;
    let back = u_active.transpose();
    let mut g_casscf = Array4D::new_from_vec(na, na, na, na, classes.tuvw.get_data().to_vec().into_boxed_slice());
    rotate_tensor(g_casscf.get_data_mut(), na, 4, &back.view(), &scratch.get_arena()).map_err(|e| format!("NEVPT2: {e}"))?;
    let vectors = EngineVectors::new(bound, whole, comm, na)?;
    let mut kollmar = report::timed(phases::KOLLMAR, || Kollmar::new(&vectors, x, &g_casscf))?;
    kollmar.rotate(&u_active.view(), &scratch.get_arena()).map_err(|e| format!("NEVPT2: {e}"))?;
    let energies: Vec<f64> = (0..f.rows()).map(|p| f[(p, p)]).collect();
    nevpt2(d, classes, &energies, &h, &inserted, &kollmar, cut, comm, density)
}

/// `dyall::ActiveVectors` on two bound engines: `bound`, its vectors spread over the ranks of `comm`, for the local
/// vectors; `whole`, over the whole space on this rank alone (`bound` itself on one rank), for the whole ones. Each
/// with one scratch for its singles, sized once (`whole`'s for 2n - 1 pairs).
struct EngineVectors<'a> {
    bound: &'a dyn RootDensities,
    whole: &'a dyn RootDensities,
    comm: Communicator,
    /// Per rank, the position in a whole vector of each of its local basis functions (matched by key).
    positions: Vec<Vec<usize>>,
    scratch: RefCell<Scratch>,
    whole_scratch: RefCell<Scratch>,
}

impl<'a> EngineVectors<'a> {
    /// One-shot: the keys of both engines matched, every rank's positions gathered. Collective.
    fn new(bound: &'a dyn RootDensities, whole: &'a dyn RootDensities, comm: &Communicator, n: usize) -> Result<EngineVectors<'a>, String> {
        let (len, whole_len, ranks) = (bound.local_len(), whole.local_len(), comm.size());
        let mut keys = vec![0u64; 3 * whole_len];
        whole.basis_keys(&mut keys)?;
        let index: std::collections::HashMap<&[u64], usize> = keys.chunks_exact(3).enumerate().map(|(i, key)| (key, i)).collect();
        let mut local_keys = vec![0u64; 3 * len];
        bound.basis_keys(&mut local_keys)?;
        let mine = local_keys.chunks_exact(3).map(|key| index.get(key).copied().ok_or_else(|| "NEVPT2: a basis function missing from the whole space".to_string())).collect::<Result<Vec<usize>, String>>()?;
        // Every rank's positions, as doubles (exact below 2^53), padded to the longest.
        let mut lens = vec![0.0; ranks];
        comm.all_gather(&[len as f64], &mut lens).map_err(|e| e.to_string())?;
        let longest = lens.iter().fold(0.0f64, |a, &b| a.max(b)) as usize;
        let mut padded: Vec<f64> = mine.iter().map(|&i| i as f64).collect();
        padded.resize(longest, 0.0);
        let mut all = vec![0.0; ranks * longest];
        comm.all_gather(&padded, &mut all).map_err(|e| e.to_string())?;
        let positions = all.chunks_exact(longest.max(1)).zip(&lens).map(|(part, &l)| part[..l as usize].iter().map(|&i| i as usize).collect()).collect();

        let scratch = |bytes: usize| Scratch::new(bytes.div_ceil(1024) + 1, ByteUnit::KiB).map_err(|e| format!("NEVPT2 singles: a scratch buffer of {bytes} bytes: {e:?}"));
        Ok(EngineVectors {
            bound,
            whole,
            comm: comm.clone(),
            positions,
            scratch: RefCell::new(scratch(bound.singles_scratch_bytes())?),
            whole_scratch: RefCell::new(scratch(whole.singles_of_scratch_bytes((2 * n).saturating_sub(1)))?),
        })
    }
}

impl ActiveVectors for EngineVectors<'_> {
    fn local_len(&self) -> usize {
        self.bound.local_len()
    }
    fn whole_len(&self) -> usize {
        self.whole.local_len()
    }
    fn rank(&self) -> usize {
        self.comm.rank()
    }
    fn ranks(&self) -> usize {
        self.comm.size()
    }
    fn singles(&self, x: &[f64], out: &mut [f64]) -> Result<(), String> {
        self.bound.singles(x, &self.scratch.borrow_mut().get_arena(), out)
    }
    /// One all-to-all: to each rank the local parts of the columns it takes; each received part scattered to its
    /// positions. The buffers (about the columns' local parts, sent and received) are made per call.
    fn to_whole(&self, local: &[f64], k: usize, take: &dyn Fn(usize, usize) -> bool, out: &mut [f64]) -> Result<(), String> {
        let (me, ranks, whole) = (self.comm.rank(), self.comm.size(), self.whole_len());
        let lens: Vec<usize> = self.positions.iter().map(Vec::len).collect();
        let len = lens[me];
        let count = |r: usize| (0..k).filter(|&j| take(r, j)).count();
        let to_i32 = |v: usize| i32::try_from(v).map_err(|_| format!("NEVPT2: {v} values in one all-to-all"));
        let (mut send, mut send_counts, mut send_displs) = (Vec::new(), Vec::with_capacity(ranks), Vec::with_capacity(ranks));
        for r in 0..ranks {
            send_displs.push(to_i32(send.len())?);
            for j in (0..k).filter(|&j| take(r, j)) {
                send.extend_from_slice(&local[j * len..(j + 1) * len]);
            }
            send_counts.push(to_i32(send.len())? - send_displs[r]);
        }
        let mine = count(me);
        let (mut recv_counts, mut recv_displs, mut total) = (Vec::with_capacity(ranks), Vec::with_capacity(ranks), 0);
        for &l in &lens {
            recv_displs.push(to_i32(total)?);
            recv_counts.push(to_i32(mine * l)?);
            total += mine * l;
        }
        let mut recv = vec![0.0; total];
        self.comm.all_to_all(&send, &send_counts, &send_displs, &mut recv, &recv_counts, &recv_displs).map_err(|e| e.to_string())?;
        let mut offset = 0;
        for (positions, &l) in self.positions.iter().zip(&lens) {
            for column in out.chunks_exact_mut(whole.max(1)).take(mine) {
                for (&i, &value) in positions.iter().zip(&recv[offset..offset + l]) {
                    column[i] = value;
                }
                offset += l;
            }
        }
        Ok(())
    }
    fn singles_of(&self, x: &[f64], pairs: &[usize], out: &mut [f64]) -> Result<(), String> {
        self.whole.singles_of(x, pairs, &self.whole_scratch.borrow_mut().get_arena(), out)
    }
    fn sum(&self, values: &mut [f64]) -> Result<(), String> {
        self.comm.sum(values).map_err(|e| e.to_string())
    }
}

/// What a root's densities come from: a CI engine bound to a zero Hamiltonian (object-safe, so `run` is written once
/// for both bases).
trait RootDensities {
    fn rdm12(&self, x: &[f64], d: &mut Densities) -> Result<(), String>;
    fn local_len(&self) -> usize;
    fn singles(&self, x: &[f64], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String>;
    fn singles_scratch_bytes(&self) -> usize;
    fn singles_of(&self, x: &[f64], pairs: &[usize], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String>;
    fn singles_of_scratch_bytes(&self, count: usize) -> usize;
    /// This rank's basis functions by key (`CiHamiltonian::basis_keys`).
    fn basis_keys(&self, out: &mut [u64]) -> Result<(), String>;
    /// gamma1-3 of the pair (`bra`, `ket`), rotated by `u_active` (gamma0 and fock4 left to the caller), the 3-RDM's
    /// scratch within `cap` bytes where it can be.
    fn pair(&self, bra: &[f64], ket: &[f64], u_active: &Matrix<f64>, d: &mut Densities, cap: usize) -> Result<(), String>;
    /// gamma3 and F4 with the active Fock matrix `f_active`, then every density rotated by `u_active`; scratch as
    /// `pair`.
    fn rdm3(&self, x: &[f64], f_active: &Matrix<f64>, u_active: &Matrix<f64>, d: &mut Densities, cap: usize) -> Result<(), String>;
    /// The scratch of the density work (`rdm3`, `pair`), in bytes: `[least, within cap, preferred]`, and what the
    /// chosen size means, for the memory plan. The reference's own business: a CI engine's is the 3-RDM's tu batch.
    fn density_scratch(&self, cap: usize) -> ([usize; 3], String);
}

impl<H: CiHamiltonian> RootDensities for H {
    fn rdm12(&self, x: &[f64], d: &mut Densities) -> Result<(), String> {
        self.rdm12(x, x, &mut d.gamma1.view_mut(), Some(&mut d.gamma2.view_mut()))
    }

    fn local_len(&self) -> usize {
        self.local_dimension()
    }

    fn singles(&self, x: &[f64], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String> {
        CiHamiltonian::singles(self, x, arena, out)
    }

    fn singles_scratch_bytes(&self) -> usize {
        CiHamiltonian::singles_scratch_bytes(self)
    }

    fn singles_of(&self, x: &[f64], pairs: &[usize], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String> {
        CiHamiltonian::singles_of(self, x, pairs, arena, out)
    }

    fn singles_of_scratch_bytes(&self, count: usize) -> usize {
        CiHamiltonian::singles_of_scratch_bytes(self, count)
    }

    fn basis_keys(&self, out: &mut [u64]) -> Result<(), String> {
        CiHamiltonian::basis_keys(self, out)
    }

    fn pair(&self, bra: &[f64], ket: &[f64], u_active: &Matrix<f64>, d: &mut Densities, cap: usize) -> Result<(), String> {
        let n = u_active.rows();
        self.rdm12(bra, ket, &mut d.gamma1.view_mut(), Some(&mut d.gamma2.view_mut()))?;
        let (_, bytes) = rdm3_batch(self, false, n, cap);
        let mut scratch = Scratch::new(bytes.div_ceil(1024), ByteUnit::KiB).map_err(|e| format!("CASPT2 pair densities: a scratch buffer of {bytes} bytes: {e:?}"))?;
        self.rdm3(bra, ket, &scratch.get_arena(), &mut d.gamma3.view_mut(), None)?;
        d.rotate(&u_active.view(), &scratch.get_arena()).map_err(|e| format!("CASPT2 pair densities: {e}"))
    }

    fn rdm3(&self, x: &[f64], f_active: &Matrix<f64>, u_active: &Matrix<f64>, d: &mut Densities, cap: usize) -> Result<(), String> {
        let n = f_active.rows();
        let (_, bytes) = rdm3_batch(self, true, n, cap);
        let mut scratch = Scratch::new(bytes.div_ceil(1024), ByteUnit::KiB).map_err(|e| format!("CASPT2 densities: a scratch buffer of {bytes} bytes: {e:?}"))?;
        self.rdm3(x, x, &scratch.get_arena(), &mut d.gamma3.view_mut(), Some((&f_active.view(), &mut d.fock4.view_mut())))?;
        d.rotate(&u_active.view(), &scratch.get_arena()).map_err(|e| format!("CASPT2 densities: {e}"))
    }

    fn density_scratch(&self, cap: usize) -> ([usize; 3], String) {
        let n = self.space().n_orbitals();
        let (_, least) = rdm3_batch(self, true, n, 0);
        let (batch, chosen) = rdm3_batch(self, true, n, cap);
        let (_, preferred) = rdm3_batch(self, true, n, RDM3_SCRATCH_CAP);
        ([least, chosen, preferred.max(chosen)], format!("3-RDM: {batch} of {} tu at once", n * n))
    }
}

/// The tu batch of `engine`'s 3-RDM (with F4 if `fock`) over `n` active orbitals within `cap` bytes of scratch (at
/// least one tu, at most all n^2), and the scratch made for it: the batch's scratch, at least the n^6 of the
/// densities' rotation.
fn rdm3_batch<H: CiHamiltonian>(engine: &H, fock: bool, n: usize, cap: usize) -> (usize, usize) {
    let fixed = engine.rdm3_scratch_bytes(false, fock, 1);
    let per_tu = engine.rdm3_scratch_bytes(false, fock, 2) - fixed;
    let batch = (cap.saturating_sub(fixed) / per_tu.max(1)).clamp(1, n * n);
    (batch, engine.rdm3_scratch_bytes(false, fock, batch).max(8 * n.pow(6) + 1024))
}

/// Binds `engine` (and `whole`, an engine over the whole space on this rank, if given) to a zero Hamiltonian, reads the
/// stored vectors into it by key, and hands them to `each` (`engine` as the whole one too when `whole` is `None`).
fn with_engine<E: CiEngine>(
    mut engine: E,
    mut whole: Option<E>,
    ci: &CiVectorsOnFile,
    integrals: &mut SystemIntegrals<'_, '_>,
    each: &mut dyn FnMut(&dyn RootDensities, &dyn RootDensities, &CiVectors, &mut SystemIntegrals<'_, '_>) -> Result<(), String>,
) -> Result<(), String> {
    let n = ci.n_orbitals;
    let (h, eri) = (Matrix::<f64>::new(n, n), aedelsten::arrays::array4d::Array4D::<f64>::new(n, n, n, n));
    let hamiltonian = ActiveHamiltonian::new(0.0, &h, &eri);
    let bound = engine.bind(&hamiltonian)?;
    let whole_bound = match whole.as_mut() {
        Some(w) => Some(w.bind(&hamiltonian)?),
        None => None,
    };
    let positions = match fit_stored(&bound, ci)? {
        StoredFit::Positions(positions) => positions,
        StoredFit::Mismatch(reason) => return Err(format!("the CI vectors do not fit the space they name: {reason}")),
    };
    let mut vectors = CiVectors::with_capacity(positions.len(), ci.roots);
    let mut local = vec![0.0; positions.len()];
    for k in 0..ci.roots {
        let root = ci.root(k);
        for (v, &i) in local.iter_mut().zip(&positions) {
            *v = root[i];
        }
        vectors.push(&local);
    }
    match &whole_bound {
        Some(w) => each(&bound, w, &vectors, integrals),
        None => each(&bound, &bound, &vectors, integrals),
    }
}

/// The usual guess of the average correlation per electron pair, `alpha` in `expected_reference_weight`, and the range
/// the report gives with it.
const PAIR_ALPHA: f64 = 0.015;
const PAIR_ALPHA_RANGE: [f64; 2] = [0.01, 0.02];

/// The reference weight to expect from the size of the system alone: `w = (1 + alpha)^(-N/2)` for `n_correlated`
/// electrons (frozen ones not counted), `alpha` a constant of the order of the correlation per electron pair. It is
/// the weight of a product of N/2 independent electron pairs, each with reference weight `1 / (1 + alpha)`: the
/// reference weight falls exponentially with the number of electrons even when nothing is wrong (T. Helgaker, P.
/// Jørgensen, J. Olsen, Molecular Electronic-Structure Theory, Wiley, Chichester, 2000, on size-extensivity). A
/// heuristic: `alpha` is chosen, not computed, so a weight far from the estimate is a reason to look at the
/// contributions, not proof of a problem, and one close to it no proof of their absence.
pub fn expected_reference_weight(n_correlated: usize, alpha: f64) -> f64 {
    (1.0 + alpha).powf(-(n_correlated as f64) / 2.0)
}

/// The report line beside the reference weight: `expected_reference_weight` for `PAIR_ALPHA` and its range.
fn print_expected_weight(n_correlated: usize) {
    let [low, high] = PAIR_ALPHA_RANGE;
    report::kv(
        "Expected weight",
        format!(
            "{:.2} ({:.2} to {:.2}): (1 + a)^(-N/2), N = {n_correlated} correlated electrons, a = {PAIR_ALPHA} ({high} to {low}); a rough guide, not a test",
            expected_reference_weight(n_correlated, PAIR_ALPHA),
            expected_reference_weight(n_correlated, high),
            expected_reference_weight(n_correlated, low),
        ),
    );
}

/// The report of one root: the energies, the reference weight and the weight to expect for the system's size, E2 per
/// case; with the imaginary shift, also the shifted equation's E2 and the correction.
fn print(state: &StateResult, imaginary_shift: bool, n_correlated: usize) {
    let r = &state.caspt2;
    let diagonal: f64 = r.diagonal.iter().map(|(_, e)| e).sum();
    report::kv("Reference energy", format!("{:.10}", state.reference_energy));
    if imaginary_shift {
        report::kv("E2 (non-variational)", format!("{:.10}", r.e2_nonvariational));
        report::kv("Shift correction", format!("{:.10}", r.e2 - r.e2_nonvariational));
    }
    report::kv("E2 (CASPT2)", format!("{:.10}", r.e2));
    report::kv("CASPT2 energy", format!("{:.10}", state.reference_energy + r.e2));
    report::kv("Reference weight", format!("{:.6}", r.reference_weight));
    print_expected_weight(n_correlated);
    report::kv("E2 without couplings", format!("{diagonal:.10}"));
    report::kv("Iterations", format!("{} (residual {})", r.iterations, report::short_e(r.residual)));
    if !r.converged {
        report::warn(format!("CASPT2, root {}: not converged in {} iterations (residual {}); the energies above are the last iterate's", state.root, r.iterations, report::short_e(r.residual)));
    }
    report::say!("  {:<6} {:>16} {:>16}", "Case", "E2", "uncoupled");
    for ((case, e), (_, e_diagonal)) in r.per_case.iter().zip(&r.diagonal) {
        report::say!("  {:<6} {:>16.10} {:>16.10}", case.name(), e, e_diagonal);
    }
}

/// The irreps of a multistate method's states, the eigenvectors V of H_eff over the CASSCF roots `ms.roots`: each
/// operation's matrix over them is `V^T D(R) V`, D(R) the matrix over the roots (`operations`, over every CASSCF root).
/// Empty, warned of, if the group cannot name them.
fn multistate_irreps(group: &orbitals::PointGroup<'_>, operations: &[Matrix<f64>], ms: &MultistateResult) -> Vec<String> {
    let n = ms.roots.len();
    let rotated: Vec<Matrix<f64>> = operations
        .iter()
        .map(|d| {
            let mut over_roots = Matrix::<f64>::new(n, n);
            for (column, &j) in over_roots.iter_mut().zip(&ms.roots) {
                for (value, &i) in column.iter_mut().zip(&ms.roots) {
                    *value = d[(i - 1, j - 1)];
                }
            }
            ms.vectors.view_transposed().matmul(&over_roots.matmul(&ms.vectors))
        })
        .collect();
    group.state_irreps(&rotated).unwrap_or_else(|e| {
        report::warn(format!("the multistate states' irreps: {e}"));
        Vec::new()
    })
}

/// The report of a multistate method (`title`): the effective Hamiltonian, its energies, with a point group the states'
/// irreps, and the roots' weights in each.
fn print_multistate(ms: &MultistateResult, title: &str) {
    report::section(title);
    report::say!("  Effective Hamiltonian (Eh), rows and columns roots {}", ms.roots.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", "));
    for i in 0..ms.roots.len() {
        let row: Vec<String> = (0..ms.roots.len()).map(|j| format!("{:>18.10}", ms.heff[(i, j)])).collect();
        report::say!("  {}", row.join(""));
    }
    let irreps = Some(&ms.irreps[..]).filter(|names| names.len() == ms.energies.len());
    let irrep_header = if irreps.is_some() { format!(" {:>8}", "Irrep") } else { String::new() };
    report::say!("\n  {:<6}{irrep_header} {:>20}  coefficients over roots {}", "State", "Energy (Eh)", ms.roots.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", "));
    for (k, e) in ms.energies.iter().enumerate() {
        let c: Vec<String> = ms.vectors.get_col(k).iter().map(|x| format!("{x:>10.6}")).collect();
        let irrep = irreps.map_or(String::new(), |names| format!(" {:>8}", names[k]));
        report::say!("  {:<6}{irrep} {:>20.10}  {}", k + 1, e, c.join(""));
    }
    if irreps.is_some_and(|names| names.iter().any(|name| name == "?")) {
        report::say!("  Irrep ?: a degenerate level cut by the roots treated; treat all its roots.");
    }
}

/// The report of one root's NEVPT2: the energies, the reference weights and the weight to expect for the system's size,
/// E2 per case.
fn print_nevpt2(state: &Nevpt2State, n_correlated: usize) {
    let r = &state.nevpt2;
    let (pc, sc, sc_external) = (Nevpt2Result::total(&r.pc), Nevpt2Result::total(&r.sc), Nevpt2Result::total(&r.sc_external));
    report::kv("Reference energy", format!("{:.10}", state.reference_energy));
    report::kv("E2 (PC-NEVPT2)", format!("{pc:.10}"));
    report::kv("E2 (SC-NEVPT2)", format!("{sc:.10}  (per case)"));
    report::kv("E2 (SC-NEVPT2)", format!("{sc_external:.10}  (per external indices, + and - together)"));
    report::kv("PC-NEVPT2 energy", format!("{:.10}", state.reference_energy + pc));
    report::kv("SC-NEVPT2 energy", format!("{:.10}", state.reference_energy + sc));
    report::kv("Reference weight", format!("{:.6} (PC), {:.6} (SC, per case)", r.pc_reference_weight, r.sc_reference_weight));
    print_expected_weight(n_correlated);
    report::say!("  {:<6} {:>16} {:>16} {:>16}", "Case", "PC", "SC", "SC (+ and -)");
    for ((case, pc), (_, sc)) in r.pc.iter().zip(&r.sc) {
        let merged = r.sc_external.iter().find(|(c, _)| c == case).map_or(String::new(), |(_, e)| format!("{e:>16.10}"));
        report::say!("  {:<6} {:>16.10} {:>16.10} {merged}", case.name(), pc, sc);
    }
}


#[cfg(test)]
mod tests {
    /// The expected reference weight: one for no correlated electrons, `1 / (1 + alpha)` for one pair, the product of
    /// independent pairs for more; about 0.5 for 90 electrons at alpha = 0.015.
    #[test]
    fn the_expected_reference_weight_is_that_of_independent_pairs() {
        use super::expected_reference_weight as w;
        assert_eq!(w(0, 0.015), 1.0);
        assert!((w(2, 0.015) - 1.0 / 1.015).abs() < 1e-15);
        assert!((w(10, 0.02) - w(2, 0.02).powi(5)).abs() < 1e-15);
        assert!((w(90, 0.015) - 0.512).abs() < 1e-3, "{}", w(90, 0.015));
    }

    use super::*;

    /// The Kollmar intermediates with the vectors spread over the ranks (`EngineVectors` on the world) equal those of
    /// one rank holding everything, for CSFs and determinants. One rank under `cargo test`; every rank under
    /// `mpirun -n k <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn kollmar_over_the_ranks_equals_one_rank_on_all_ranks() {
        let space = CiSpace::cas(6, 6, 1).unwrap();
        let n = space.n_orbitals();
        let (h, eri) = (Matrix::<f64>::new(n, n), Array4D::<f64>::new(n, n, n, n));
        let zero = ActiveHamiltonian::new(0.0, &h, &eri);
        let mut rng = crate::test_support::Lcg(5);
        let mut g = Array4D::<f64>::new(n, n, n, n);
        g.get_data_mut().iter_mut().for_each(|v| *v = rng.next());
        let csfs = (CsfEngine::new(&space, &runtime::communicator::world_for_tests()).unwrap(), CsfEngine::new(&space, &Communicator::single()).unwrap());
        kollmar_both_ways("CSFs", csfs, &zero, &g);
        let determinants = (
            DeterminantEngine::new(&space, CiBasis::Determinants, &runtime::communicator::world_for_tests()).unwrap(),
            DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap(),
        );
        kollmar_both_ways("determinants", determinants, &zero, &g);
    }

    fn kollmar_both_ways<E: CiEngine>(label: &str, (mut spread, mut whole): (E, E), zero: &ActiveHamiltonian<'_>, g: &Array4D<f64>) {
        use aedelsten::arrays::array6d::Array6DTrait;
        let n = g.dim0();
        let (spread, whole) = (spread.bind(zero).unwrap(), whole.bind(zero).unwrap());
        // The same vector on every rank (the same seed), and this rank's part of it, matched by key.
        let mut rng = crate::test_support::Lcg(11);
        let c: Vec<f64> = (0..whole.local_dimension()).map(|_| rng.next()).collect();
        let mut keys = vec![0u64; 3 * c.len()];
        RootDensities::basis_keys(&whole, &mut keys).unwrap();
        let index: std::collections::HashMap<&[u64], usize> = keys.chunks_exact(3).enumerate().map(|(i, key)| (key, i)).collect();
        let mut local_keys = vec![0u64; 3 * spread.local_dimension()];
        RootDensities::basis_keys(&spread, &mut local_keys).unwrap();
        let c_local: Vec<f64> = local_keys.chunks_exact(3).map(|key| c[index[key]]).collect();

        let one = EngineVectors::new(&whole, &whole, &Communicator::single(), n).unwrap();
        let many = EngineVectors::new(&spread, &whole, &runtime::communicator::world_for_tests(), n).unwrap();
        let (expected, got) = (Kollmar::new(&one, &c, g).unwrap(), Kollmar::new(&many, &c_local, g).unwrap());
        let ((tc0, ta0), (tc, ta)) = (expected.tensors(), got.tensors());
        for (name, a, b) in [("TC", tc0, tc), ("TA", ta0, ta)] {
            let scale = a.get_data().iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let worst = a.get_data().iter().zip(b.get_data()).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(worst <= 1e-12 * scale.max(1.0), "{label}: {name} over {} ranks differs by {worst:.3e} (largest {scale:.3e})", many.ranks());
        }
    }

    /// The classes' batch of sigma: all n functions when X fits whole, else as many as fit, at least the largest
    /// shell's; `x-batch` caps it. Its batches are runs of whole shells of at most that many functions (a larger shell
    /// alone), covering 0..n in order.
    #[test]
    fn the_batch_of_sigma_is_as_many_functions_as_fit() {
        let dims = [8, 2, 30];
        let n = 40;
        let sizes = |x_batch: Option<usize>| Sizes { n, dims, multistate: false, variants: 1, nevpt2: false, x_batch, s_max: 3, ranks: 1, node_ranks: 1, natural: false, disk: false };
        assert_eq!(choose_batch(&sizes(None), usize::MAX), n);
        let between = (batch_bytes(n, 7, dims, 1, false, 1) + batch_bytes(n, 8, dims, 1, false, 1)) / 2;
        assert_eq!(choose_batch(&sizes(None), between), 7);
        assert_eq!(choose_batch(&sizes(None), 0), 3, "at least the largest shell");
        assert_eq!(choose_batch(&sizes(Some(5)), usize::MAX), 5);
        // Shells of 1, 3, 5, 1, 3 functions.
        let shells = [0, 1, 4, 9, 10, 13];
        assert_eq!(sigma_batches(&shells, 13), vec![0, 13]);
        assert_eq!(sigma_batches(&shells, 4), vec![0, 4, 9, 13]);
        assert_eq!(sigma_batches(&shells, 1), vec![0, 1, 4, 9, 10, 13]);
        assert_eq!(sigma_batches(&shells, 6), vec![0, 4, 10, 13]);
    }

    /// `natural-orbitals` is a switch, off by default; a value other than a switch's is refused.
    #[test]
    fn natural_orbitals_is_a_switch() {
        let mut p = Caspt2Parameters::default();
        assert!(!p.natural);
        p.set("natural-orbitals", "true").unwrap();
        assert!(p.natural);
        p.set("natural-orbitals", "false").unwrap();
        assert!(!p.natural);
        assert!(p.set("natural-orbitals", "yes").is_err());
    }

    /// `x-batch` takes a number of functions from 1; anything else is refused.
    #[test]
    fn the_batch_cap_is_a_number_of_functions() {
        let mut p = Caspt2Parameters::default();
        assert_eq!(p.x_batch, None);
        p.set("x-batch", "3").unwrap();
        assert_eq!(p.x_batch, Some(3));
        for bad in ["0", "-1", "half", ""] {
            assert!(p.set("x-batch", bad).is_err(), "{bad}");
        }
    }

    /// `ipea` and `imaginary-shift` as lists: CASPT2's settings every combination with IPEA slowest; repeats refused.
    /// One method per stage: `methods` is no key.
    #[test]
    fn shift_lists_give_the_stage_its_runs() {
        let mut p = Caspt2Parameters::default();
        p.set("ipea", "0, 0.25").unwrap();
        p.set("imaginary-shift", "0.1,0.2").unwrap();
        let runs: Vec<(f64, f64)> = p.variants().iter().map(|s| (s.ipea, s.imaginary_shift)).collect();
        assert_eq!(runs, vec![(0.0, 0.1), (0.0, 0.2), (0.25, 0.1), (0.25, 0.2)]);
        for (key, value) in [("methods", "caspt2,nevpt2"), ("ipea", "0.1, 0.1"), ("ipea", "-1"), ("imaginary-shift", "x")] {
            assert!(Caspt2Parameters::default().set(key, value).is_err(), "{key} = {value}");
        }
    }
}
