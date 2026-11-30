// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The MP2 stage: MP2 on an SCF's orbitals, in memory or from its orbital file. A restricted set must be closed-shell
// (type indices F, I, S, D: an active orbital, or an ROHF's singly occupied one, is refused) and gets RMP2
// (`mp2::rmp2`); an unrestricted SCF's (its natural orbitals with its alpha and beta orbitals) gets UMP2
// (`ump2::ump2`) on the spin orbitals. The orbitals must be canonical: the SCF's Fock matrices (of the doubly
// occupied density, or the UHF's per spin) are built in them, their diagonals taken as the orbital energies, and a set
// with an off-diagonal element above `CANONICAL` within its occupied or its unoccupied orbitals is refused. Frozen and
// deleted orbitals as the CASPT2 stage takes them, per spin for UMP2, by those energies.
//
// Needs the context's direct ERI data (`set_eri_data`), stored ERIs or not, and its scratch sized for the walk's
// half transform (the driver's integral scratch, for `half_transform_orbitals`). Memory: the plan is made against the
// budget less what the process holds then (measured), printed and checked before the walk; the batch is its knob, its
// row buffers within those grown. Collective under MPI.

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixMathMut, MatrixTrait};
use aedelsten::AedelstenContext;
use mcscf::{Key, KeyKind};
use orbitals::core::{CoreOverrides, Deleted, Frozen};
use runtime::budget::{Budget, Plan};
use runtime::communicator::Communicator;

use crate::mp2::{Rmp2, Walk};
use crate::natural::{self, NaturalOrbitals, Space};
use crate::ump2::{Ump2, ALPHA, BETA};
use crate::stage::{atomic_frozen_core, report_marked, SystemIntegrals};

/// The largest off-diagonal Fock element within the occupied or within the secondary orbitals of a canonical set.
const CANONICAL: f64 = 1e-6;
/// The largest occupied-secondary Fock element before the stage warns that the SCF is not converged.
const BRILLOUIN: f64 = 1e-5;

/// How the MP2 stage runs. Filled through `set` from the key table `Mp2Parameters::KEYS`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mp2Parameters {
    /// An SCF's .scf.h5 to take the reference from; in a job without it, the previous stage's orbitals.
    pub from: Option<String>,
    /// Frozen and deleted orbitals beyond those the orbitals' type indices mark; `core` the per-element cores of
    /// `Frozen::Atomic`.
    pub frozen: Frozen,
    /// The per-element cores of `Frozen::Atomic`.
    pub core: CoreOverrides,
    /// Deleted orbitals beyond the type indices.
    pub deleted: Deleted,
    /// The imaginary level shift (Eh; 0 for none).
    pub imaginary_shift: f64,
    /// At most this many basis functions of sigma per batch of the half-transformed ERIs (whole shells, at least one);
    /// `None`: as the memory plan chooses.
    pub x_batch: Option<usize>,
    /// The (ia|jb) integrals on disk: when the memory budget does not hold them (`false`), or always (`true`).
    pub aibj_on_disk: bool,
}

impl Default for Mp2Parameters {
    fn default() -> Self {
        Mp2Parameters { from: None, frozen: Frozen::None, core: CoreOverrides::default(), deleted: Deleted::None, imaginary_shift: 0.0, x_batch: None, aibj_on_disk: false }
    }
}

impl Mp2Parameters {
    /// The MP2 keys.
    pub const KEYS: &'static [Key] = &[
        Key { name: "from", kind: KeyKind::Text, default: "the previous stage", help: "an SCF's .scf.h5 to take the reference from (a separate run)" },
        Key { name: "frozen", kind: KeyKind::Text, default: "none", help: "orbitals not correlated beyond the file's F: none, a number (the lowest occupied by energy) or atomic (the atomic cores by overlap)" },
        Key { name: "core", kind: KeyKind::Text, default: "semi-core correlated", help: "with frozen = atomic, the core per element in electrons (e.g. Ni:18, O:0)" },
        Key { name: "deleted", kind: KeyKind::Integer, default: "0", help: "the highest secondary orbitals by energy left out, beyond the file's D" },
        Key { name: "deleted-above", kind: KeyKind::Number, default: "none", help: "secondary orbitals above this energy (Eh) left out, beyond the file's D" },
        Key { name: "imaginary-shift", kind: KeyKind::Number, default: "0", help: "MP2's imaginary level shift, Eh, E2 corrected for it (as CASPT2's; one value)" },
        Key { name: "x-batch", kind: KeyKind::Integer, default: "as the memory allows", help: "at most this many basis functions of sigma per batch of the half-transformed ERIs (whole shells, at least one; fewer than all: batches of sigma instead of one symmetric walk)" },
        Key { name: "aibj-on-disk", kind: KeyKind::Switch, default: "when the memory budget does not hold them", help: "the (ia|jb) = (ai|bj) integrals in a file of each rank's in the temporary directory, whatever the memory budget" },
    ];

    /// Sets one key from its text value. Unknown keys and bad values are errors, never ignored.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "from" => self.from = Some(value.to_string()),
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
            "imaginary-shift" => match value.trim().parse::<f64>() {
                Ok(x) if x.is_finite() && x >= 0.0 => self.imaginary_shift = x,
                _ => return Err(format!("imaginary-shift: '{value}' is not a number >= 0")),
            },
            "x-batch" => match value.trim().parse::<usize>() {
                Ok(k) if k >= 1 => self.x_batch = Some(k),
                _ => return Err(format!("x-batch: '{value}' is not a number of basis functions (from 1)")),
            },
            "aibj-on-disk" => self.aibj_on_disk = runtime::keys::switch(key, value)?,
            _ => {
                let known: Vec<&str> = Mp2Parameters::KEYS.iter().map(|k| k.name).collect();
                return Err(format!("no key '{key}' (known: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

/// The orbitals MP2 starts from, as an SCF's orbital file holds them.
pub struct Mp2Reference<'a> {
    /// AO x MO, with `type_indices`.
    pub orbitals: &'a Matrix<f64>,
    /// Their type indices.
    pub type_indices: &'a [char],
    /// One per orbital: the file's orbital energies.
    pub orbital_energies: &'a [f64],
    /// The SCF energy, if known.
    pub energy: Option<f64>,
    /// Natural orbitals of an unrestricted SCF: UMP2 on `spins`.
    pub natural: bool,
    /// An unrestricted SCF's alpha and beta orbitals.
    pub spins: Option<[SpinReference<'a>; 2]>,
}

/// One spin's orbitals of an unrestricted SCF: AO x MO, an occupation (1 or 0) per orbital.
#[derive(Clone, Copy)]
pub struct SpinReference<'a> {
    /// AO x MO.
    pub orbitals: &'a Matrix<f64>,
    /// One occupation per orbital.
    pub occupations: &'a [f64],
}

/// What the stage gives.
#[derive(Debug, Clone)]
pub struct Mp2Output {
    /// The SCF energy, if known.
    pub reference_energy: Option<f64>,
    /// MP2's result.
    pub result: Mp2Result,
}

/// MP2's result, restricted or unrestricted.
#[derive(Debug, Clone)]
pub enum Mp2Result {
    /// `density` over all the orbitals of the reference, in their order: 2 on the frozen ones, 0 on the deleted, the
    /// correlated blocks from `rmp2`; `type_indices` the reference's with the stage's frozen and deleted marked;
    /// `natural` its natural orbitals (within the occupied and the secondary orbitals: the density has no block
    /// between).
    Restricted { rmp2: Rmp2, density: Matrix<f64>, type_indices: Vec<char>, natural: NaturalOrbitals },
    /// The same per spin, over that spin's orbitals (1 on the frozen ones), with each spin's natural orbitals
    /// (`spin_natural`) and those of the total density (`natural`).
    Unrestricted { ump2: Ump2, densities: [Matrix<f64>; 2], type_indices: [Vec<char>; 2], natural: NaturalOrbitals, spin_natural: [NaturalOrbitals; 2] },
}

impl Mp2Result {
    /// E2.
    pub fn e2(&self) -> f64 {
        match self {
            Mp2Result::Restricted { rmp2, .. } => rmp2.e2,
            Mp2Result::Unrestricted { ump2, .. } => ump2.e2,
        }
    }

    /// The natural orbitals of the (total) density.
    pub fn natural(&self) -> &NaturalOrbitals {
        match self {
            Mp2Result::Restricted { natural, .. } | Mp2Result::Unrestricted { natural, .. } => natural,
        }
    }
}

/// The type indices MP2 takes, or why not: a closed-shell set, or natural orbitals with their spin orbitals.
fn check_reference(reference: &Mp2Reference<'_>) -> Result<(), String> {
    if reference.natural {
        if reference.spins.is_none() {
            return Err("the orbitals are an unrestricted SCF's natural orbitals without its alpha and beta orbitals (projected from another basis?): UMP2 takes the spin orbitals".to_string());
        }
        return Ok(());
    }
    let active = reference.type_indices.iter().filter(|&&t| matches!(t, '1' | '2' | '3')).count();
    if active > 0 {
        return Err(format!(
            "the orbitals have {active} active or singly occupied orbital(s) (type 1, 2 or 3): MP2 takes a closed-shell reference; for an active space run caspt2 or nevpt2"
        ));
    }
    if let Some(t) = reference.type_indices.iter().find(|t| !matches!(t, 'F' | 'I' | 'S' | 'D')) {
        return Err(format!("MP2 takes type indices F, I, S, D; the orbitals have type {t}"));
    }
    Ok(())
}

/// The largest |f_pq| over p in `rows`, q in `cols` (p != q).
fn largest_off_diagonal(f: &Matrix<f64>, rows: &[usize], cols: &[usize]) -> f64 {
    let mut largest = 0.0f64;
    for &q in cols {
        for &p in rows {
            if p != q {
                largest = largest.max(f[(p, q)].abs());
            }
        }
    }
    largest
}

/// The orbital energies of `orbitals` (all of them) as the diagonal of `fock` (AO) in them, with that Fock matrix in
/// them, after checking that the set is canonical: within the `occupied` orbitals and within the others no element
/// above `CANONICAL`; between them above `BRILLOUIN` a warning. `what` names the set in the messages.
fn canonical_energies(fock: &Matrix<f64>, orbitals: &Matrix<f64>, occupied: &[bool], what: &str) -> Result<(Vec<f64>, Matrix<f64>), String> {
    let f = fock.congruence_transform(orbitals);
    let (occ, unocc): (Vec<usize>, Vec<usize>) = (0..occupied.len()).partition(|&j| occupied[j]);
    let (off_occupied, off_unoccupied) = (largest_off_diagonal(&f, &occ, &occ), largest_off_diagonal(&f, &unocc, &unocc));
    if off_occupied.max(off_unoccupied) > CANONICAL {
        return Err(format!(
            "the {what} are not canonical: Fock elements between occupied orbitals up to {}, between unoccupied ones up to {} (at most {} for canonical orbitals); MP2 takes the canonical orbitals of an SCF",
            report::short_e(off_occupied),
            report::short_e(off_unoccupied),
            report::short_e(CANONICAL)
        ));
    }
    let brillouin = largest_off_diagonal(&f, &occ, &unocc);
    if brillouin > BRILLOUIN {
        report::warn(format!("MP2: occupied-unoccupied Fock elements of the {what} up to {}: the SCF is not converged", report::short_e(brillouin)));
    }
    Ok(((0..occupied.len()).map(|j| f[(j, j)]).collect(), f))
}

/// The stage's frozen and deleted orbitals marked in `types` (by `energies`), and reported.
fn mark(params: &Mp2Parameters, ctx: &aedelsten::AedelstenContext, orbitals: &Matrix<f64>, energies: &[f64], types: &mut [char]) -> Result<(), String> {
    let atomic = match params.frozen {
        Frozen::Atomic => Some(atomic_frozen_core(ctx, orbitals, energies, types, &params.core)?),
        _ => None,
    };
    let frozen_by_mark = if atomic.is_some() { Frozen::None } else { params.frozen };
    let marked = orbitals::core::mark(types, energies, &frozen_by_mark, params.deleted)?;
    report_marked(types, &marked, atomic.as_ref().map(|(core, by_element)| (core, by_element.as_str())));
    Ok(())
}

/// The gap between the `occupied` and `secondary` energies, reported (`what` the set); an error if it is not positive.
fn report_gap(e_occupied: &[f64], e_secondary: &[f64], what: &str) -> Result<(), String> {
    if let (Some(homo), Some(lumo)) = (e_occupied.iter().copied().reduce(f64::max), e_secondary.iter().copied().reduce(f64::min)) {
        report::kv(what, format!("{:.6} Eh (highest occupied {homo:.6}, lowest secondary {lumo:.6})", lumo - homo));
        if lumo <= homo {
            return Err(format!("the lowest secondary orbital ({lumo:.6} Eh) is not above the highest occupied one ({homo:.6} Eh): not an aufbau SCF"));
        }
    }
    Ok(())
}

/// The density over all `n_mo` orbitals from the correlated blocks: `frozen_occupation` on the `frozen` orbitals, the
/// `occupied` and `secondary` blocks at those orbitals.
fn full_density(n_mo: usize, frozen: &[usize], frozen_occupation: f64, blocks: [(&Matrix<f64>, &[usize]); 2]) -> Matrix<f64> {
    let mut full = Matrix::<f64>::new(n_mo, n_mo);
    for &f in frozen {
        full[(f, f)] = frozen_occupation;
    }
    for (block, indices) in blocks {
        for (column, &q) in block.iter().zip(indices) {
            for (&value, &p) in column.iter().zip(indices) {
                full[(p, q)] = value;
            }
        }
    }
    full
}

/// MP2 on `reference`, reported as it goes: closed-shell, or unrestricted on an unrestricted SCF's spin orbitals. The
/// AO overlap of `integrals` for the natural orbitals' symmetry adaptation and UMP2's total density.
pub fn run(params: &Mp2Parameters, reference: &Mp2Reference<'_>, integrals: &mut SystemIntegrals<'_, '_>, comm: &Communicator, budget: &Budget) -> Result<Mp2Output, String> {
    let overlap = integrals.overlap;
    check_reference(reference)?;
    if params.frozen != Frozen::Atomic && params.core != CoreOverrides::default() {
        return Err("core sets the atomic cores: it needs frozen = \"atomic\"".to_string());
    }
    // On one node (several ranks, the context's walks over the same ranks) every batch by all of them, one X for the
    // node in its shared memory; else each rank its own batches.
    let node_ranks = crate::stage::node_sharing(comm, integrals.ctx)?;
    let result = match &reference.spins {
        Some(spins) if reference.natural => unrestricted(params, reference.energy, spins, integrals, overlap, comm, node_ranks, budget)?,
        _ => restricted(params, reference, integrals, overlap, comm, node_ranks, budget)?,
    };
    Ok(Mp2Output { reference_energy: reference.energy, result })
}

#[allow(clippy::too_many_arguments)]
fn restricted(params: &Mp2Parameters, reference: &Mp2Reference<'_>, integrals: &mut SystemIntegrals<'_, '_>, overlap: &Matrix<f64>, comm: &Communicator, node_ranks: usize, budget: &Budget) -> Result<Mp2Result, String> {
    let orbitals = reference.orbitals;
    let mut types = reference.type_indices.to_vec();
    let n = orbitals.rows();
    // The Fock matrix of the doubly occupied density 2 C C^T: canonical in the orbitals, its diagonal their energies.
    let doubly: Vec<bool> = types.iter().map(|t| matches!(t, 'F' | 'I')).collect();
    let columns = |which: &[usize]| mcscf::spaces::OrbitalSpaces::columns(orbitals, which);
    let c_doubly = columns(&(0..types.len()).filter(|&j| doubly[j]).collect::<Vec<_>>());
    let mut density = c_doubly.matmul(&c_doubly.view_transposed());
    density.scale_in_place(2.0);
    let (mut fock, mut k, mut scratch) = (Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n), Matrix::<f64>::new(n, n));
    integrals.backend.build_j_and_k(&density, &mut fock, &mut k, &mut scratch, -0.5, -0.5);
    fock.add_in_place(&k);
    fock.add_in_place(integrals.h1);
    let (energies, fock_mo) = canonical_energies(&fock, orbitals, &doubly, "orbitals")?;
    mark(params, integrals.ctx, orbitals, &energies, &mut types)?;
    report_method("MP2 (closed shell)", params.imaginary_shift);
    let of_type = |kinds: &[char]| -> Vec<usize> { (0..types.len()).filter(|&j| kinds.contains(&types[j])).collect() };
    let (occupied, secondary) = (of_type(&['I']), of_type(&['S']));
    let (m, ns) = (occupied.len(), secondary.len());
    report::kv("Correlated", format!("{m} occupied, {ns} secondary orbital(s)"));
    if m == 0 || ns == 0 {
        return Err(format!("MP2 needs occupied and secondary orbitals to correlate ({m} and {ns})"));
    }
    let pick = |which: &[usize]| -> Vec<f64> { which.iter().map(|&j| energies[j]).collect() };
    let (e_occupied, e_secondary) = (pick(&occupied), pick(&secondary));
    report_gap(&e_occupied, &e_secondary, "Gap")?;

    let needs = Needs {
        n,
        m,
        what: "occupied orbitals",
        persistent: vec![("Density sums", 8 * (m * m + ns * ns), "occupied and secondary blocks"), ("Density", 8 * types.len() * types.len(), "over all the orbitals")],
        store: &|disk| crate::mp2::store_bytes(m, ns, comm.size(), disk),
        store_here: crate::pair_store::PairIntegrals::bytes(m, m, crate::pair_store::PairShape::Triangular(ns).rank_pairs(comm.rank(), comm.size()).len()),
        integrals: &|b, disk| crate::mp2::integrals_bytes(n, b, m, ns, comm.size(), disk, node_ranks),
        amplitudes: &|q| crate::mp2::amplitudes_bytes(m, ns, q, comm.size()),
        top: m.div_ceil(comm.size()).max(1),
        rounds: &|q| m.div_ceil(q * comm.size()),
        node_ranks,
        x_batch: params.x_batch,
    };
    let layout = plan_layout(&needs, params.aibj_on_disk, integrals.ctx, comm, budget)?;
    let walk = Walk { ctx: integrals.ctx, pairwise_threshold: integrals.pairwise_threshold };
    let (rmp2, traffic) = runtime::threads::threaded(|| crate::mp2::rmp2(&walk, &columns(&occupied), &columns(&secondary), &e_occupied, &e_secondary, params.imaginary_shift, &layout, comm, node_ranks))?;
    report_traffic(traffic, comm)?;
    let density = full_density(types.len(), &of_type(&['F']), 2.0, [(&rmp2.occupied_density, &occupied), (&rmp2.secondary_density, &secondary)]);
    print(&rmp2, reference.energy, params.imaginary_shift > 0.0, m);
    // The natural orbitals, aufbau: the frozen and the occupied ones I, the secondary and the deleted S.
    let spaces = [
        Space { columns: of_type(&['F']), density: None, occupation: 2.0, type_index: 'I', name: "frozen" },
        Space { columns: occupied.clone(), density: Some(&rmp2.occupied_density), occupation: 2.0, type_index: 'I', name: "Occupied" },
        Space { columns: secondary.clone(), density: Some(&rmp2.secondary_density), occupation: 0.0, type_index: 'S', name: "Secondary" },
        Space { columns: of_type(&['D']), density: None, occupation: 0.0, type_index: 'S', name: "deleted" },
    ];
    let mut natural = natural::within_spaces(orbitals, &fock_mo, &spaces);
    natural::label(&mut natural, integrals.ctx, overlap, "MP2 natural orbitals");
    natural::report(&natural, integrals.ctx, "MP2 natural orbitals", 2.0);
    crate::citations::mp2(params.imaginary_shift > 0.0);
    Ok(Mp2Result::Restricted { rmp2, density, type_indices: types, natural })
}

#[allow(clippy::too_many_arguments)]
fn unrestricted(params: &Mp2Parameters, reference_energy: Option<f64>, spins: &[SpinReference<'_>; 2], integrals: &mut SystemIntegrals<'_, '_>, overlap: &Matrix<f64>, comm: &Communicator, node_ranks: usize, budget: &Budget) -> Result<Mp2Result, String> {
    let n = spins[ALPHA].orbitals.rows();
    // The UHF Fock matrices h + J[D] - K[D_s] of the spin densities: canonical in each spin's orbitals.
    let occupied_mask = spins.map(|spin| spin.occupations.iter().map(|&o| o > 0.5).collect::<Vec<bool>>());
    let spin_density = |s: usize| {
        let which: Vec<usize> = (0..occupied_mask[s].len()).filter(|&j| occupied_mask[s][j]).collect();
        let c = mcscf::spaces::OrbitalSpaces::columns(spins[s].orbitals, &which);
        c.matmul(&c.view_transposed())
    };
    let (d_alpha, d_beta) = (spin_density(ALPHA), spin_density(BETA));
    let mut d_total = d_alpha.clone();
    d_total.add_in_place(&d_beta);
    let new = || Matrix::<f64>::new(n, n);
    let (mut j, mut k_alpha, mut k_beta, mut scratch_alpha, mut scratch_beta) = (new(), new(), new(), new(), new());
    integrals.backend.build_j_and_k_unrestricted(&d_alpha, &d_beta, &d_total, &mut j, &mut k_alpha, &mut k_beta, &mut scratch_alpha, &mut scratch_beta, -1.0, -1.0);
    j.add_in_place(integrals.h1);
    k_alpha.add_in_place(&j);
    k_beta.add_in_place(&j);
    let fock = [k_alpha, k_beta];
    let names = ["alpha orbitals", "beta orbitals"];
    let mut types: [Vec<char>; 2] = occupied_mask.clone().map(|mask| mask.iter().map(|&o| if o { 'I' } else { 'S' }).collect());
    let mut energies: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    let mut fock_mo: [Matrix<f64>; 2] = [Matrix::new(0, 0), Matrix::new(0, 0)];
    // Each spin's frozen orbitals, reported once when the spins agree.
    let mut marked = Vec::with_capacity(2);
    for s in [ALPHA, BETA] {
        (energies[s], fock_mo[s]) = canonical_energies(&fock[s], spins[s].orbitals, &occupied_mask[s], names[s])?;
        let capture = report::capture();
        let outcome = mark(params, integrals.ctx, spins[s].orbitals, &energies[s], &mut types[s]);
        marked.push(capture.finish());
        outcome?;
    }
    if marked[ALPHA].text == marked[BETA].text && marked[ALPHA].warnings == marked[BETA].warnings {
        report::replay(&marked[ALPHA]);
    } else {
        for (name, captured) in names.iter().zip(&marked) {
            report::kv("Spin", name);
            report::replay(captured);
        }
    }
    report_method("MP2 (unrestricted)", params.imaginary_shift);
    let of_type = |s: usize, kind: char| -> Vec<usize> { (0..types[s].len()).filter(|&j| types[s][j] == kind).collect() };
    let (occupied, secondary) = ([of_type(ALPHA, 'I'), of_type(BETA, 'I')], [of_type(ALPHA, 'S'), of_type(BETA, 'S')]);
    let (o, v) = (occupied.each_ref().map(Vec::len), secondary.each_ref().map(Vec::len));
    report::kv("Correlated", format!("alpha {} occupied, {} secondary; beta {} occupied, {} secondary", o[0], v[0], o[1], v[1]));
    if o[0] + o[1] == 0 || v[0] + v[1] == 0 {
        return Err(format!("MP2 needs occupied and secondary orbitals to correlate (alpha {} and {}, beta {} and {})", o[0], v[0], o[1], v[1]));
    }
    let pick = |s: usize, which: &[usize]| -> Vec<f64> { which.iter().map(|&j| energies[s][j]).collect() };
    let (e_occupied, e_secondary) = ([pick(ALPHA, &occupied[0]), pick(BETA, &occupied[1])], [pick(ALPHA, &secondary[0]), pick(BETA, &secondary[1])]);
    report_gap(&e_occupied[0], &e_secondary[0], "Gap, alpha")?;
    report_gap(&e_occupied[1], &e_secondary[1], "Gap, beta")?;

    let n_mo = types.each_ref().map(Vec::len);
    let m = o[0] + o[1];
    let held: usize = [(crate::pair_store::PairShape::Triangular(v[0]), o[0], o[0]), (crate::pair_store::PairShape::Triangular(v[1]), o[1], o[1]), (crate::pair_store::PairShape::Rectangular(v[0], v[1]), o[0], o[1])]
        .iter()
        .map(|&(shape, ni, nj)| crate::pair_store::PairIntegrals::bytes(ni, nj, shape.rank_pairs(comm.rank(), comm.size()).len()))
        .sum();
    let needs = Needs {
        n,
        m,
        what: "occupied orbitals of both spins",
        persistent: vec![
            ("Density sums", 8 * (o[0] * o[0] + o[1] * o[1] + v[0] * v[0] + v[1] * v[1]), "occupied and secondary blocks of both spins"),
            ("Densities", 8 * (n_mo[0] * n_mo[0] + n_mo[1] * n_mo[1]), "over each spin's orbitals"),
        ],
        store: &|disk| crate::ump2::store_bytes(o, v, comm.size(), disk),
        store_here: held,
        integrals: &|b, disk| crate::ump2::integrals_bytes(n, b, o, v, comm.size(), disk, node_ranks),
        amplitudes: &|q| crate::ump2::amplitudes_bytes(o, v, q, comm.size()),
        top: o[0].max(o[1]).div_ceil(comm.size()).max(1),
        rounds: &|q| o[0].div_ceil(q * comm.size()) + o[1].div_ceil(q * comm.size()),
        node_ranks,
        x_batch: params.x_batch,
    };
    let layout = plan_layout(&needs, params.aibj_on_disk, integrals.ctx, comm, budget)?;
    let columns = |s: usize, which: &[usize]| mcscf::spaces::OrbitalSpaces::columns(spins[s].orbitals, which);
    let (c_occupied, c_secondary) = ([columns(ALPHA, &occupied[0]), columns(BETA, &occupied[1])], [columns(ALPHA, &secondary[0]), columns(BETA, &secondary[1])]);
    let walk = Walk { ctx: integrals.ctx, pairwise_threshold: integrals.pairwise_threshold };
    let (ump2, traffic) = runtime::threads::threaded(|| {
        crate::ump2::ump2(&walk, [&c_occupied[0], &c_occupied[1]], [&c_secondary[0], &c_secondary[1]], [&e_occupied[0], &e_occupied[1]], [&e_secondary[0], &e_secondary[1]], params.imaginary_shift, &layout, comm, node_ranks)
    })?;
    report_traffic(traffic, comm)?;
    let densities = [ALPHA, BETA].map(|s| full_density(n_mo[s], &of_type(s, 'F'), 1.0, [(&ump2.occupied_density[s], &occupied[s]), (&ump2.secondary_density[s], &secondary[s])]));
    print_unrestricted(&ump2, reference_energy, params.imaginary_shift > 0.0, o);
    // Each spin's natural orbitals within its spaces, and those of the total density (in the AO basis: the spins'
    // orbitals differ), with the spin-averaged Fock matrix for their energies; aufbau type indices.
    let spin_natural = [ALPHA, BETA].map(|s| {
        let spaces = [
            Space { columns: of_type(s, 'F'), density: None, occupation: 1.0, type_index: 'I', name: "frozen" },
            Space { columns: occupied[s].clone(), density: Some(&ump2.occupied_density[s]), occupation: 1.0, type_index: 'I', name: "Occupied" },
            Space { columns: secondary[s].clone(), density: Some(&ump2.secondary_density[s]), occupation: 0.0, type_index: 'S', name: "Secondary" },
            Space { columns: of_type(s, 'D'), density: None, occupation: 0.0, type_index: 'S', name: "deleted" },
        ];
        let mut natural = natural::within_spaces(spins[s].orbitals, &fock_mo[s], &spaces);
        natural::label(&mut natural, integrals.ctx, overlap, &format!("UMP2 natural {}", names[s]));
        natural
    });
    let mut total = Matrix::<f64>::new(n, n);
    for s in [ALPHA, BETA] {
        let c = spins[s].orbitals;
        total.add_in_place(&c.matmul(&densities[s].matmul(&c.view_transposed())));
    }
    let mut average = fock[ALPHA].clone();
    average.add_in_place(&fock[BETA]);
    average.scale_in_place(0.5);
    let mut natural = natural::of_ao_density(&total, overlap, &average, 2.0)?;
    natural::label(&mut natural, integrals.ctx, overlap, "UMP2 natural orbitals");
    natural::report(&natural, integrals.ctx, "UMP2 natural orbitals (total density)", 2.0);
    natural::report(&spin_natural[ALPHA], integrals.ctx, "UMP2 natural alpha orbitals", 1.0);
    natural::report(&spin_natural[BETA], integrals.ctx, "UMP2 natural beta orbitals", 1.0);
    crate::citations::ump2(params.imaginary_shift > 0.0);
    Ok(Mp2Result::Unrestricted { ump2, densities, type_indices: types, natural, spin_natural })
}

/// The method's lines, after the frozen orbitals' as in the CASPT2/NEVPT2 stage: the method and a nonzero imaginary
/// shift.
fn report_method(method: &str, imaginary_shift: f64) {
    report::kv("Method", method);
    if imaginary_shift > 0.0 {
        report::kv("Imaginary shift", imaginary_shift);
    }
}

/// What the stage's plan needs of the method (RMP2 or UMP2), in bytes a rank: over `n` basis functions and `m`
/// occupied orbitals on X's sides (`what` names them), the persistent items besides the store, the store (`store`: in
/// memory or on disk, the most of any rank; `store_here` this rank's in memory, for the report), the integrals phase
/// for a batch of sigma (`integrals`), the amplitudes phase for some occupied orbitals a rank a round (`amplitudes`, at
/// most `top`; `rounds` how many that takes), `node_ranks` of the ranks holding one X in their node's memory; the
/// batch's cap (`x-batch`).
struct Needs<'a> {
    n: usize,
    m: usize,
    what: &'static str,
    persistent: Vec<(&'static str, usize, &'static str)>,
    store: &'a dyn Fn(bool) -> usize,
    store_here: usize,
    integrals: &'a dyn Fn(usize, bool) -> usize,
    amplitudes: &'a dyn Fn(usize) -> usize,
    top: usize,
    rounds: &'a dyn Fn(usize) -> usize,
    node_ranks: usize,
    x_batch: Option<usize>,
}

/// What a plan chooses: (ia|jb) on disk or not, the functions of sigma per batch, the occupied orbitals a rank takes a
/// round.
#[derive(Clone, Copy)]
struct Choice {
    disk: bool,
    n_sigma: usize,
    per_rank: usize,
}

/// The stage's memory plan against `budget` (what is already held measured), (ia|jb) in memory or on disk (`disk`),
/// batches of sigma at least `s_max` functions (the largest shell's). Persistent: the method's items and the store.
/// Two phases, each with what the persistent items leave: the integrals, its knob the batch of sigma (all n, one
/// symmetric walk, if it fits; else as many as fit; `x-batch` caps it), and the amplitudes, its knob the occupied
/// orbitals a rank a round (all of a rank's share if they fit).
fn memory_plan(needs: &Needs<'_>, disk: bool, s_max: usize, budget: &Budget) -> (Plan, Choice) {
    let n = needs.n;
    let mut plan = Plan::new("MP2 stage");
    for &(name, bytes, note) in &needs.persistent {
        plan.persistent(name, bytes, note);
    }
    let note = if disk { "(ia|jb) on disk: its window and buffer" } else { "(ia|jb), the secondary pairs split over the ranks" };
    plan.persistent("(ia|jb)", (needs.store)(disk), note);
    let available = budget.available().saturating_sub(plan.persistent_bytes());
    let integrals = |b: usize| (needs.integrals)(b, disk);
    let least = s_max.clamp(1, n.max(1));
    let n_sigma = if integrals(n) <= available { n } else { (least..n).rev().find(|&b| integrals(b) <= available).unwrap_or(least) };
    let n_sigma = match needs.x_batch {
        Some(cap) if cap < n_sigma => cap.max(1),
        _ => n_sigma,
    };
    let note = if n_sigma >= n { "X whole, one walk (symmetric)".to_string() } else { format!("X in batches of up to {n_sigma} of the {n} functions of sigma; whole would need {}", report::bytes(integrals(n))) };
    let what = if needs.node_ranks > 1 { format!("X batch (a share of the node's one, {} ranks) and its quarters", needs.node_ranks) } else { "X batch and its quarters".to_string() };
    plan.phase_knob("integrals", &what, [integrals(least), integrals(n_sigma), integrals(n)], note);
    let per_rank = (1..=needs.top).rev().find(|&q| (needs.amplitudes)(q) <= available).unwrap_or(1);
    let note = format!("{} round(s) of up to {per_rank} a rank", (needs.rounds)(per_rank));
    plan.phase_knob("amplitudes", "K of the occupied orbitals of a round, buffers", [(needs.amplitudes)(1), (needs.amplitudes)(per_rank), (needs.amplitudes)(needs.top)], note);
    (plan, Choice { disk, n_sigma, per_rank })
}

/// The plan made, printed and checked, and the layout it gives: (ia|jb) in memory if it fits so, else on disk (or
/// always, `disk`); on disk if any rank needs it, and the batch and the round the least any rank takes (the walk and
/// the rounds are collective). Reported: the plan, the memory that keeps (ia|jb) off disk when it goes there unasked,
/// the batches, the file and the rounds. Collective.
fn plan_layout(needs: &Needs<'_>, disk: bool, ctx: &AedelstenContext, comm: &Communicator, budget: &Budget) -> Result<crate::mp2::Layout, String> {
    let budget = budget.held_now();
    let shells = crate::stage::shell_bounds(ctx)?;
    let s_max = shells.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(1);
    let (mut plan, mut choice) = memory_plan(needs, disk, s_max, &budget);
    let in_memory = (!disk).then(|| report::least_memory(&plan, &budget));
    if !disk && !plan.fits(&budget) {
        (plan, choice) = memory_plan(needs, true, s_max, &budget);
    }
    let mut all = vec![0.0; 3 * comm.size()];
    comm.all_gather(&[f64::from(u8::from(choice.disk)), choice.n_sigma as f64, choice.per_rank as f64], &mut all).map_err(|e| e.to_string())?;
    if all.chunks_exact(3).any(|r| r[0] > 0.0) && !choice.disk {
        (plan, choice) = memory_plan(needs, true, s_max, &budget);
        comm.all_gather(&[1.0, choice.n_sigma as f64, choice.per_rank as f64], &mut all).map_err(|e| e.to_string())?;
    }
    let least = |k: usize| all.chunks_exact(3).map(|r| r[k] as usize).min().unwrap_or(1).max(1);
    let (n_sigma, per_rank) = (least(1), least(2));
    report::memory_plan(&plan, &budget);
    if let (true, Some(least)) = (choice.disk, in_memory) {
        report::memory_note("(ia|jb) in memory", format!("with --memory {least} or more (no disk)"));
    }
    if !plan.fits(&budget) {
        return Err(report::memory_overrun(&plan, &budget));
    }
    let (n, m) = (needs.n, needs.m);
    let bounds = crate::stage::sigma_batches(&shells, n_sigma);
    let held = if needs.node_ranks > 1 { format!("one for the node's {} ranks in its shared memory", needs.node_ranks) } else { "each rank its own".to_string() };
    let widest = bounds.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(n);
    crate::stage::report_sigma_batches(bounds.len() - 1, widest, m, needs.what, 8 * m * n * m * widest, &held, "", n);
    let disk = choice.disk.then(|| {
        report::kv("(ia|jb) on disk", format!("{} a rank (this rank's), in {}", report::bytes(needs.store_here), runtime::temporary::base_dir().display()));
        runtime::temporary::base_dir().join(format!("facett_{}_rank{}_iajb.bin", std::process::id(), comm.rank()))
    });
    report::kv("Amplitudes", format!("in {} round(s) of up to {per_rank} occupied orbital(s) a rank", (needs.rounds)(per_rank)));
    Ok(crate::mp2::Layout { bounds, disk, per_rank })
}

/// The disk traffic of the stores (`traffic`, this rank's written and read), with the ranks' totals. Collective.
fn report_traffic(traffic: Option<[usize; 2]>, comm: &Communicator) -> Result<(), String> {
    let [written, read] = traffic.unwrap_or([0, 0]);
    let mut total = [written as f64, read as f64];
    comm.sum(&mut total).map_err(|e| e.to_string())?;
    if total[0] > 0.0 {
        report::kv("Disk, (ia|jb)", format!("written {} and read {} this rank; {} and {} over the ranks", report::bytes(written), report::bytes(read), report::bytes(total[0] as usize), report::bytes(total[1] as usize)));
    }
    Ok(())
}

/// The orbitals the stage's walk half-transforms (the integral scratch's `HalfTransform`): the doubly occupied ones,
/// or of a UHF's natural orbitals those of either spin occupied above one half.
pub fn half_transform_orbitals(reference: &Mp2Reference<'_>) -> usize {
    match &reference.spins {
        Some(spins) if reference.natural => spins.iter().map(|spin| spin.occupations.iter().filter(|&&x| x > 0.5).count()).sum(),
        _ => reference.type_indices.iter().filter(|t| matches!(t, 'F' | 'I')).count(),
    }
}

/// The least an MP2 stage takes, estimated before any integral for the job's check, over `n` basis functions, `m`
/// occupied (frozen ones included) and `ns` secondary orbitals: (ia|jb) on disk, the smallest batch of sigma, one
/// occupied orbital a round, and the densities.
pub fn minimum_bytes(n: usize, m: usize, ns: usize) -> usize {
    let phases = crate::mp2::integrals_bytes(n, 1, m, ns, 1, true, 1).max(crate::mp2::amplitudes_bytes(m, ns, 1, 1));
    crate::mp2::store_bytes(m, ns, 1, true) + phases + 8 * (m * m + ns * ns + (m + ns) * (m + ns))
}

fn print(r: &Rmp2, reference_energy: Option<f64>, imaginary_shift: bool, m: usize) {
    if let Some(e) = reference_energy {
        report::kv("Reference energy", format!("{e:.10}"));
    }
    if imaginary_shift {
        report::kv("E2 (non-variational)", format!("{:.10}", r.e2_shifted));
        report::kv("Shift correction", format!("{:.10}", r.e2 - r.e2_shifted));
    }
    report::kv("Opposite spin", format!("{:.10}", r.opposite_spin));
    report::kv("Same spin", format!("{:.10}", r.same_spin));
    report::kv("E2 (MP2)", format!("{:.10}", r.e2));
    if let Some(e) = reference_energy {
        report::kv("MP2 energy", format!("{:.10}", e + r.e2));
    }
    let trace = |d: &Matrix<f64>| (0..d.rows()).map(|k| d[(k, k)]).sum::<f64>();
    let (occupied, secondary) = (trace(&r.occupied_density), trace(&r.secondary_density));
    report::kv("Density", format!("{occupied:.6} electrons in the {m} correlated occupied orbitals, {secondary:.6} in the secondary (unrelaxed)"));
}

fn print_unrestricted(r: &Ump2, reference_energy: Option<f64>, imaginary_shift: bool, o: [usize; 2]) {
    if let Some(e) = reference_energy {
        report::kv("Reference energy", format!("{e:.10}"));
    }
    if imaginary_shift {
        report::kv("E2 (non-variational)", format!("{:.10}", r.e2_shifted));
        report::kv("Shift correction", format!("{:.10}", r.e2 - r.e2_shifted));
    }
    report::kv("Alpha-alpha", format!("{:.10}", r.same_spin[ALPHA]));
    report::kv("Beta-beta", format!("{:.10}", r.same_spin[BETA]));
    report::kv("Alpha-beta", format!("{:.10}", r.opposite_spin));
    report::kv("E2 (UMP2)", format!("{:.10}", r.e2));
    if let Some(e) = reference_energy {
        report::kv("UMP2 energy", format!("{:.10}", e + r.e2));
    }
    let trace = |d: &Matrix<f64>| (0..d.rows()).map(|k| d[(k, k)]).sum::<f64>();
    for (s, name) in [(ALPHA, "Density, alpha"), (BETA, "Density, beta")] {
        let (occupied, secondary) = (trace(&r.occupied_density[s]), trace(&r.secondary_density[s]));
        report::kv(name, format!("{occupied:.6} electrons in the {} correlated occupied orbitals, {secondary:.6} in the secondary (unrelaxed)", o[s]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every key sets its field; bad values and unknown keys are refused.
    #[test]
    fn the_keys_set_the_parameters() {
        let mut p = Mp2Parameters::default();
        for (key, value) in [("from", "w.scf.h5"), ("frozen", "2"), ("deleted", "3"), ("imaginary-shift", "0.1"), ("x-batch", "4")] {
            p.set(key, value).unwrap();
        }
        assert_eq!(p, Mp2Parameters { from: Some("w.scf.h5".into()), frozen: Frozen::Count(2), deleted: Deleted::Count(3), imaginary_shift: 0.1, x_batch: Some(4), ..Mp2Parameters::default() });
        assert!(p.set("deleted-above", "2.0").is_err(), "deleted and deleted-above together");
        assert!(Mp2Parameters::default().set("imaginary-shift", "-1").is_err());
        assert!(Mp2Parameters::default().set("x-batch", "0").is_err());
        assert!(Mp2Parameters::default().set("ipea", "0.25").unwrap_err().starts_with("no key 'ipea'"));
    }

    /// Active or singly occupied orbitals, natural orbitals without their spin orbitals and unknown types are refused,
    /// each saying why; natural orbitals with them are UMP2's.
    #[test]
    fn only_a_closed_shell_set_is_taken() {
        let c = Matrix::<f64>::new(1, 4);
        let energies = [0.0; 4];
        let reference = |types: &'static [char], natural: bool| Mp2Reference { orbitals: &c, type_indices: types, orbital_energies: &energies, energy: None, natural, spins: None };
        assert!(check_reference(&reference(&['F', 'I', 'S', 'D'], false)).is_ok());
        let e = check_reference(&reference(&['I', '2', 'S', 'S'], false)).unwrap_err();
        assert!(e.contains("run caspt2 or nevpt2"), "{e}");
        let e = check_reference(&reference(&['I', 'I', 'S', 'S'], true)).unwrap_err();
        assert!(e.contains("without its alpha and beta orbitals"), "{e}");
        let occupations = [1.0, 0.0, 0.0, 0.0];
        let spin = SpinReference { orbitals: &c, occupations: &occupations };
        let unrestricted = Mp2Reference { spins: Some([spin, spin]), ..reference(&['I', '2', 'S', 'S'], true) };
        assert!(check_reference(&unrestricted).is_ok());
        assert!(check_reference(&reference(&['I', 'X', 'S', 'S'], false)).is_err());
    }

    /// The needs of RMP2 over `n` functions, `m` occupied and `ns` secondary orbitals on `ranks` ranks.
    fn rmp2_needs<'a>(store: &'a dyn Fn(bool) -> usize, integrals: &'a dyn Fn(usize, bool) -> usize, amplitudes: &'a dyn Fn(usize) -> usize, rounds: &'a dyn Fn(usize) -> usize, (n, m, ranks): (usize, usize, usize), x_batch: Option<usize>) -> Needs<'a> {
        Needs { n, m, what: "occupied orbitals", persistent: Vec::new(), store, store_here: 0, integrals, amplitudes, top: m.div_ceil(ranks), rounds, node_ranks: 1, x_batch }
    }

    /// RMP2's plan: with room, (ia|jb) in memory, X whole and every occupied orbital of a rank's share in one round;
    /// `x-batch` caps the batch of sigma; a budget between two batches' needs gives the smaller; a budget the store in
    /// memory does not fit, on disk, fits.
    #[test]
    fn the_plan_chooses_the_store_the_batch_and_the_rounds() {
        let plan = |(n, m, ns, ranks): (usize, usize, usize, usize), x_batch: Option<usize>, disk: bool, budget: &Budget| {
            let store = move |disk: bool| crate::mp2::store_bytes(m, ns, ranks, disk);
            let integrals = move |b: usize, disk: bool| crate::mp2::integrals_bytes(n, b, m, ns, ranks, disk, 1);
            let amplitudes = move |q: usize| crate::mp2::amplitudes_bytes(m, ns, q, ranks);
            let rounds = move |q: usize| m.div_ceil(q * ranks);
            memory_plan(&rmp2_needs(&store, &integrals, &amplitudes, &rounds, (n, m, ranks), x_batch), disk, 3, budget)
        };
        let small = |ranks: usize| (50, 10, 40, ranks);
        let plenty = Budget::given_gib(4.0).unwrap();
        let (fits, choice) = plan(small(1), None, false, &plenty);
        assert!(fits.fits(&plenty) && (choice.n_sigma, choice.per_rank) == (50, 10));
        assert_eq!(plan(small(4), None, false, &plenty).1.per_rank, 3);
        assert_eq!(plan(small(1), Some(7), false, &plenty).1.n_sigma, 7);
        let gib = |bytes: usize| Budget::given_gib(bytes as f64 / f64::from(1u32 << 30)).unwrap();
        let persistent = plan(small(1), None, false, &plenty).0.persistent_bytes();
        let integrals = |b: usize| crate::mp2::integrals_bytes(50, b, 10, 40, 1, false, 1);
        let between = gib(persistent + (integrals(3) + integrals(4)) / 2);
        assert_eq!(plan(small(1), None, false, &between).1.n_sigma, 3);
        // A store (6.4 GB) far above the disk path's window: in 1 GiB it does not fit in memory; on disk it does.
        let large = (500, 100, 400, 1);
        let short = Budget::given_gib(1.0).unwrap();
        assert!(!plan(large, None, false, &short).0.fits(&short));
        let (on_disk, choice) = plan(large, None, true, &short);
        assert!(on_disk.fits(&short) && choice.disk, "{on_disk:?}");
    }
}
