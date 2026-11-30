// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Frozen and deleted orbitals: the policies a correlated stage takes, and their effect on an orbital set's type indices
// (`F` frozen, `D` deleted; Molcas's letters, which every method reads its spaces from). Policies only turn inactive
// orbitals (`I`) frozen and secondary ones (`S`) deleted; active orbitals and what the file already marks are never
// touched.
//
// Also the core shells per element: the closed cores (shells per l of a core of n electrons), the default frozen core
// of each element (the semi-core shells correlated), element symbols.

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixView};
use aedelsten::ModelFunction;

use crate::math::DEGENERATE_EIGENVALUES;

/// The element symbols, Z = 1 to 103.
const SYMBOLS: [&str; 103] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc",
    "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb",
    "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md",
    "No", "Lr",
];

/// The symbol of element `z`, `None` outside 1 to 103.
pub fn element_symbol(z: u8) -> Option<&'static str> {
    SYMBOLS.get(usize::from(z).checked_sub(1)?).copied()
}

/// The atomic number of an element symbol, in any case.
pub fn atomic_number(symbol: &str) -> Option<u8> {
    SYMBOLS.iter().position(|s| s.eq_ignore_ascii_case(symbol.trim())).map(|k| k as u8 + 1)
}

/// The shells per l (s, p, d, f) a closed core of `n_core` electrons fills; `None` for a count that is not one.
pub fn closed_core_shells(n_core: u32) -> Option<[usize; 4]> {
    Some(match n_core {
        0 => [0, 0, 0, 0],
        2 => [1, 0, 0, 0],                    // [He]
        10 => [2, 1, 0, 0],                   // [Ne]
        18 => [3, 2, 0, 0],                   // [Ar]
        28 => [3, 2, 1, 0],                   // [Ar]3d10
        36 => [4, 3, 1, 0],                   // [Kr]
        46 => [4, 3, 2, 0],                   // [Kr]4d10
        54 => [5, 4, 2, 0],                   // [Xe]
        60 => [4, 3, 2, 1],                   // [Kr]4d10 4f14
        68 => [5, 4, 2, 1],                   // [Xe]4f14
        78 => [5, 4, 3, 1],                   // [Xe]4f14 5d10
        _ => return None,
    })
}

/// The frozen core of element `z` by default: the noble-gas core minus its semi-core shells, which are correlated.
/// Groups 1-2 and the d and f blocks correlate the outermost (n-1)s(n-1)p (and the 5d metals the 4f, which lies above
/// their 5s5p); the p block correlates a filled (n-1)d. Which shells are core is a property of the basis set's design,
/// so a stage lets the user override it per element.
pub fn default_core_electrons(z: u8) -> Option<u32> {
    Some(match z {
        1..=4 => 0,     // H-Be
        5..=12 => 2,    // B-Mg
        13..=30 => 10,  // Al-Zn: 3s3p of K-Zn correlated
        31..=36 => 18,  // Ga-Kr: 3d correlated
        37..=48 => 28,  // Rb-Cd: 4s4p correlated
        49..=54 => 36,  // In-Xe: 4d correlated
        55..=80 => 46,  // Cs-Hg: 5s5p correlated, and the 4f of Hf-Hg
        81..=86 => 68,  // Tl-Rn: 5d correlated
        87..=103 => 78, // Fr-Lr: 6s6p correlated
        _ => return None,
    })
}

/// Which doubly occupied orbitals a stage freezes, on top of those the orbital file marks `F`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Frozen {
    /// Only what the file marks.
    #[default]
    None,
    /// The lowest `n` doubly occupied orbitals by energy (the file's `F` among them).
    Count(usize),
    /// The atomic core orbitals, identified by their overlap with the free-atom core orbitals (not by energy); the
    /// core per element from `CoreOverrides`.
    Atomic,
}

/// Per-element cores in electrons, each a closed core (`closed_core_shells`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CoreOverrides(pub Vec<(u8, u32)>);

impl CoreOverrides {
    /// `Ni:18, O:0`: element symbols and core electrons, comma separated.
    pub fn parse(text: &str) -> Result<CoreOverrides, String> {
        let mut out: Vec<(u8, u32)> = Vec::new();
        for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (symbol, count) = item.split_once(':').ok_or_else(|| format!("core: '{item}' is not element:electrons (e.g. Ni:18)"))?;
            let z = atomic_number(symbol).ok_or_else(|| format!("core: '{}' is not an element symbol", symbol.trim()))?;
            let n: u32 = count.trim().parse().map_err(|_| format!("core: '{}' is not a number of electrons", count.trim()))?;
            if closed_core_shells(n).is_none() {
                return Err(format!("core: {n} electrons on {} is not a closed core (0, 2, 10, 18, 28, 36, 46, 54, 60, 68, 78)", symbol.trim()));
            }
            if n > u32::from(z) {
                return Err(format!("core: {n} electrons is more than {} has", symbol.trim()));
            }
            if out.iter().any(|&(other, _)| other == z) {
                return Err(format!("core: {} given twice", symbol.trim()));
            }
            out.push((z, n));
        }
        Ok(CoreOverrides(out))
    }

    /// The core of element `z`: the override, or the default.
    pub fn electrons(&self, z: u8) -> Option<u32> {
        self.0.iter().find(|&&(other, _)| other == z).map(|&(_, n)| n).or_else(|| default_core_electrons(z))
    }
}

/// Which secondary orbitals a stage deletes, on top of those the orbital file marks `D`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Deleted {
    #[default]
    None,
    /// The highest `n` secondary orbitals by energy.
    Count(usize),
    /// The secondary orbitals with an energy above this (Eh).
    Above(f64),
}

/// What `mark` changed: the orbitals (indices into the set) newly frozen and newly deleted.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Marked {
    /// The orbitals newly frozen.
    pub frozen: Vec<usize>,
    /// The orbitals newly deleted.
    pub deleted: Vec<usize>,
}

/// Applies `frozen` and `deleted` to the type indices of a set with these orbital `energies`. A count cut that falls
/// within a degenerate set (energies within `DEGENERATE_EIGENVALUES`) is refused, as is a count larger than the space.
/// `Frozen::Atomic` rotates orbitals and is `atomic_core`'s (`Err` here).
pub fn mark(types: &mut [char], energies: &[f64], frozen: &Frozen, deleted: Deleted) -> Result<Marked, String> {
    assert_eq!(types.len(), energies.len(), "a type index and an energy per orbital");
    let by_energy = |wanted: &[char]| -> Vec<usize> {
        let mut which: Vec<usize> = (0..types.len()).filter(|&j| wanted.contains(&types[j])).collect();
        which.sort_by(|&a, &b| energies[a].total_cmp(&energies[b]));
        which
    };
    let mut marked = Marked::default();
    match frozen {
        Frozen::None => {}
        Frozen::Count(n) => {
            let doubly = by_energy(&['F', 'I']);
            if *n > doubly.len() {
                return Err(format!("frozen = {n}: there are {} doubly occupied orbitals", doubly.len()));
            }
            cut_outside_degenerate_set(&doubly, *n, energies, "frozen")?;
            if let Some(&j) = doubly[*n..].iter().find(|&&j| types[j] == 'F') {
                return Err(format!("frozen = {n}: orbital {} is frozen in the file but not among the lowest {n}", j + 1));
            }
            marked.frozen = doubly[..*n].iter().copied().filter(|&j| types[j] == 'I').collect();
        }
        Frozen::Atomic => return Err("frozen = atomic rotates the orbitals: it is applied by atomic_core, not by mark".to_string()),
    }
    let secondary = by_energy(&['S']);
    let n_deleted = match deleted {
        Deleted::None => 0,
        Deleted::Count(n) => n,
        Deleted::Above(e) => secondary.iter().filter(|&&j| energies[j] > e).count(),
    };
    if n_deleted > secondary.len() {
        return Err(format!("deleted = {n_deleted}: there are {} secondary orbitals", secondary.len()));
    }
    let keep = secondary.len() - n_deleted;
    cut_outside_degenerate_set(&secondary, keep, energies, "deleted")?;
    marked.deleted = secondary[keep..].to_vec();
    for &j in &marked.frozen {
        types[j] = 'F';
    }
    for &j in &marked.deleted {
        types[j] = 'D';
    }
    Ok(marked)
}

/// `atomic`: every chosen orbital projects at least this much on the free-atom core orbitals...
pub const ATOMIC_CHOSEN_MINIMUM: f64 = 0.75;
/// ... and every other doubly occupied orbital at most this much; otherwise the orbitals mix core and valence
/// character and `atomic_core` refuses rather than guess (the user changes the cores, or freezes by number).
pub const ATOMIC_OTHER_MAXIMUM: f64 = 0.25;

/// What `atomic_core` needs of a centre: its element, the electrons a core AIMP on it replaces (Z minus its charge;
/// 0 without one), and whether it is a real atom (ghosts and orthogonality centres have no core).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CentreCore {
    /// The element.
    pub atomic_number: u8,
    /// The electrons a core AIMP on the centre replaces; 0 without one.
    pub aimp_electrons: u32,
    /// Whether the centre is a real atom.
    pub real: bool,
}

/// What `atomic_core` reads of a model function (`aedelsten::ModelFunction`): its centre (0-based), l, and ordinal
/// within its l shell in the reference library, counting the columns a core AIMP replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelOrbital {
    /// The centre, 0-based.
    pub centre: usize,
    /// The angular momentum.
    pub l: usize,
    /// The ordinal within its l shell in the reference library, the columns a core AIMP replaced counted.
    pub shell_ordinal: usize,
}

impl From<&ModelFunction> for ModelOrbital {
    fn from(f: &ModelFunction) -> ModelOrbital {
        ModelOrbital { centre: f.get_centre(), l: f.get_l(), shell_ordinal: f.get_shell_ordinal() }
    }
}

/// Which of a set of doubly occupied orbitals are the atomic core (`atomic_core`).
#[derive(Debug, Clone)]
pub struct AtomicCore {
    /// Indices into the orbitals given, ascending: those to freeze.
    pub chosen: Vec<usize>,
    /// Per orbital given, its projection onto the free-atom core space, in [0, 1].
    pub projections: Vec<f64>,
    /// Per centre (index into the centres), the core orbitals it contributes; centres with none left out.
    pub per_centre: Vec<(usize, usize)>,
    /// The smallest projection among the chosen.
    pub smallest_chosen: f64,
    /// The largest projection among the rest (`None` if all are chosen).
    pub largest_other: Option<f64>,
}

/// The atomic frozen core: which of the doubly occupied orbitals to freeze, chosen by their overlap with the free-atom
/// core orbitals rather than by energy. A selection only: the orbitals are not changed, so it is a count
/// (`Frozen::Count`) whose orbitals are sorted by character. `doubly` holds the doubly occupied orbitals (AO x m) with
/// their `energies`, `s_mw` and `s_mm` the overlaps of aedelsten's model basis (free-atom ANO-RCC reference orbitals)
/// with the working basis and with itself, `functions` its functions, `centres` the context's centres in its order. The
/// core of a centre is `overrides.electrons(Z)` (by default the semi-core shells correlated); a model function is a
/// core orbital when its ordinal within its l shell, which counts the columns a core AIMP replaced, is below the core's
/// shells at that l. With A those functions, `O = C^T S_mw^T A` and `M = A^T S_mm A`, orbital k's projection onto their
/// span is `Q_kk`, `Q = O M^-1 O^T`; the n_core orbitals of largest projection are chosen. Symmetry-equivalent centres'
/// cores are delocalized combinations in canonical orbitals, which a projection onto all centres' cores together counts
/// whole. Refused without a clear separation (`ATOMIC_CHOSEN_MINIMUM`, `ATOMIC_OTHER_MAXIMUM`), or when the choice
/// splits a degenerate set. One-shot; it allocates.
pub fn atomic_core(
    doubly: &MatrixView<'_, f64>,
    energies: &[f64],
    s_mw: &Matrix<f64>,
    s_mm: &Matrix<f64>,
    functions: &[ModelOrbital],
    centres: &[CentreCore],
    overrides: &CoreOverrides,
) -> Result<AtomicCore, String> {
    let m = doubly.cols();
    assert_eq!(energies.len(), m, "an energy per doubly occupied orbital");
    assert_eq!((s_mw.rows(), s_mw.cols(), s_mm.rows()), (functions.len(), doubly.rows(), functions.len()), "model overlaps of other sizes than the model functions and the working basis");
    // The core shells per centre and l, beyond what its AIMP replaces.
    let mut shells = Vec::with_capacity(centres.len());
    for (k, centre) in centres.iter().enumerate() {
        if !centre.real {
            shells.push(([0usize; 4], [0usize; 4]));
            continue;
        }
        let symbol = element_symbol(centre.atomic_number).unwrap_or("?");
        let electrons = overrides.electrons(centre.atomic_number).ok_or_else(|| format!("frozen = atomic: no default core for element Z = {} (centre {})", centre.atomic_number, k + 1))?;
        let core = closed_core_shells(electrons).expect("overrides and defaults are closed cores");
        let aimp = closed_core_shells(centre.aimp_electrons).ok_or_else(|| format!("frozen = atomic: the core AIMP on centre {} ({symbol}) replaces {} electrons, not a closed core", k + 1, centre.aimp_electrons))?;
        shells.push((core, aimp));
    }
    let selected: Vec<usize> = (0..functions.len())
        .filter(|&f| {
            let (function, (core, _)) = (&functions[f], &shells[functions[f].centre]);
            function.l < 4 && function.shell_ordinal < core[function.l]
        })
        .collect();
    // Every core shell not replaced by an AIMP must be in the model basis, each with all its components.
    let mut per_centre = Vec::new();
    for (k, (core, aimp)) in shells.iter().enumerate() {
        let expected: usize = (0..4).map(|l| core[l].saturating_sub(aimp[l]) * (2 * l + 1)).sum();
        let found = selected.iter().filter(|&&f| functions[f].centre == k).count();
        if found != expected {
            let symbol = element_symbol(centres[k].atomic_number).unwrap_or("?");
            return Err(format!("frozen = atomic: centre {} ({symbol}) needs {expected} core orbitals, the free-atom reference has {found}", k + 1));
        }
        if found > 0 {
            per_centre.push((k, found));
        }
    }
    let n_core = selected.len();
    if n_core > m {
        return Err(format!("frozen = atomic: {n_core} core orbitals, but only {m} doubly occupied ones"));
    }
    // A's overlaps, gathered: S_cw (core x working) and M (core x core).
    let mut s_cw = Matrix::<f64>::new(n_core, s_mw.cols());
    for (to, from) in s_cw.iter_mut().zip(s_mw.iter()) {
        for (t, &f) in to.iter_mut().zip(&selected) {
            *t = from[f];
        }
    }
    let mut metric = Matrix::<f64>::new(n_core, n_core);
    for (to, &g) in metric.iter_mut().zip(&selected) {
        let from = s_mm.get_col(g);
        for (t, &f) in to.iter_mut().zip(&selected) {
            *t = from[f];
        }
    }
    // B = O V lambda^-1/2, so Q = B B^T = O M^-1 O^T.
    let (values, mut vectors) = metric.eigenvectors();
    if let Some(&smallest) = values.first().filter(|&&v| v < 1e-8) {
        return Err(format!("frozen = atomic: the free-atom core orbitals are linearly dependent (metric eigenvalue {smallest:.2e})"));
    }
    for (column, &value) in vectors.iter_mut().zip(values.iter()) {
        aedelsten::arrays::vector_math::scale_in_place(column, 1.0 / value.sqrt());
    }
    let b = doubly.view_transposed().matmul(&s_cw.view_transposed()).matmul(&vectors);
    // Q_kk = sum_c B_kc^2, column by column.
    let mut projections = vec![0.0; m];
    for column in b.iter() {
        for (q, x) in projections.iter_mut().zip(column) {
            *q += x * x;
        }
    }
    let mut by_projection: Vec<usize> = (0..m).collect();
    by_projection.sort_by(|&x, &y| projections[y].total_cmp(&projections[x]));
    let mut chosen = by_projection[..n_core].to_vec();
    chosen.sort_unstable();
    let smallest_chosen = by_projection[..n_core].last().map_or(1.0, |&k| projections[k]);
    let largest_other = by_projection.get(n_core).map(|&k| projections[k]);
    if smallest_chosen < ATOMIC_CHOSEN_MINIMUM || largest_other.is_some_and(|p| p > ATOMIC_OTHER_MAXIMUM) {
        return Err(format!(
            "frozen = atomic: no clear core: the chosen orbitals project down to {smallest_chosen:.4} on the free-atom cores (needs >= {ATOMIC_CHOSEN_MINIMUM}), the others up to {:.4} (needs <= {ATOMIC_OTHER_MAXIMUM}); change the cores (core = ...) or freeze by number",
            largest_other.unwrap_or(0.0)
        ));
    }
    for &c in &chosen {
        if let Some(u) = (0..m).find(|&u| !chosen.contains(&u) && (energies[u] - energies[c]).abs() < DEGENERATE_EIGENVALUES) {
            return Err(format!("frozen = atomic: the choice splits a degenerate set (orbitals {} and {} of the doubly occupied ones, energy {:.8})", c + 1, u + 1, energies[c]));
        }
    }
    Ok(AtomicCore { chosen, projections, per_centre, smallest_chosen, largest_other })
}

/// Refuses a cut of `sorted` (ascending energies) after its first `n` that splits a degenerate set.
fn cut_outside_degenerate_set(sorted: &[usize], n: usize, energies: &[f64], what: &str) -> Result<(), String> {
    if n == 0 || n == sorted.len() {
        return Ok(());
    }
    let (below, above) = (energies[sorted[n - 1]], energies[sorted[n]]);
    if (above - below).abs() < DEGENERATE_EIGENVALUES {
        return Err(format!("{what}: the cut falls within a degenerate set (orbitals {} and {}, energy {below:.8}); move it to either side", sorted[n - 1] + 1, sorted[n] + 1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_closed_core_holds_its_electrons_and_every_default_is_one() {
        for n in [0, 2, 10, 18, 28, 36, 46, 54, 60, 68, 78] {
            let shells = closed_core_shells(n).unwrap();
            let electrons: usize = shells.iter().enumerate().map(|(l, k)| k * 2 * (2 * l + 1)).sum();
            assert_eq!(electrons, n as usize, "{n}: {shells:?}");
        }
        for z in 1..=103u8 {
            let n = default_core_electrons(z).unwrap();
            assert!(closed_core_shells(n).is_some() && n < u32::from(z).max(1), "Z = {z}: {n}");
        }
        assert_eq!(default_core_electrons(28), Some(10), "Ni: 3s3p correlated");
        assert_eq!(default_core_electrons(72), Some(46), "Hf: the 4f above 5s5p correlated");
    }

    #[test]
    fn symbols_and_overrides_parse() {
        assert_eq!((atomic_number("ni"), element_symbol(28)), (Some(28), Some("Ni")));
        let overrides = CoreOverrides::parse("Ni:18, O:0").unwrap();
        assert_eq!((overrides.electrons(28), overrides.electrons(8), overrides.electrons(12)), (Some(18), Some(0), Some(2)));
        for bad in ["Ni:17", "Xx:2", "Ni", "O:10", "Ni:18,Ni:10"] {
            assert!(CoreOverrides::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn counts_mark_the_lowest_doubly_occupied_and_highest_secondary_orbitals() {
        let mut types = ['I', 'S', 'I', '2', 'F', 'S', 'S', 'I'];
        let energies = [-1.0, 0.5, -20.0, -0.2, -30.0, 2.0, 0.9, -0.8];
        let marked = mark(&mut types, &energies, &Frozen::Count(2), Deleted::Count(1)).unwrap();
        assert_eq!(marked, Marked { frozen: vec![2], deleted: vec![5] });
        assert_eq!(types, ['I', 'S', 'F', '2', 'F', 'D', 'S', 'I']);
        let mut types = ['I', 'S', 'S', 'S'];
        let marked = mark(&mut types, &[-1.0, 0.5, 1.5, 3.0], &Frozen::None, Deleted::Above(1.0)).unwrap();
        assert_eq!(marked.deleted, vec![2, 3]);
    }

    #[test]
    fn cuts_through_degenerate_sets_and_oversized_counts_are_refused() {
        let energies = [-5.0, -5.0, -5.0, -1.0, 1.0];
        let types = ['I', 'I', 'I', 'I', 'S'];
        assert!(mark(&mut types.clone(), &energies, &Frozen::Count(2), Deleted::None).unwrap_err().contains("degenerate"));
        assert_eq!(mark(&mut types.clone(), &energies, &Frozen::Count(3), Deleted::None).unwrap().frozen, vec![0, 1, 2]);
        assert!(mark(&mut types.clone(), &energies, &Frozen::Count(5), Deleted::None).is_err());
        assert!(mark(&mut types.clone(), &energies, &Frozen::None, Deleted::Count(2)).is_err());
        let mut file_frozen = ['I', 'F', 'S'];
        assert!(mark(&mut file_frozen, &[-9.0, -1.0, 1.0], &Frozen::Count(1), Deleted::None).unwrap_err().contains("not among"));
        assert!(mark(&mut ['I', 'S'], &[-1.0, 1.0], &Frozen::Atomic, Deleted::None).is_err());
    }

    /// Two N centres, each with model orbitals 1s, 2s, 2p (x, y, z), the working basis the model basis itself (both
    /// overlaps the identity). Doubly occupied: 2s+2s, 1s+1s, 1s-1s (slightly mixed with 2s), 2pz.
    fn two_nitrogens() -> (Vec<ModelOrbital>, Matrix<f64>, Vec<CentreCore>) {
        let mut functions = Vec::new();
        for centre in 0..2 {
            functions.extend([(0, 0), (0, 1), (1, 0), (1, 0), (1, 0)].map(|(l, shell_ordinal)| ModelOrbital { centre, l, shell_ordinal }));
        }
        let n = functions.len();
        let (s1a, s2a, pza, s1b, s2b) = (0, 1, 4, 5, 6);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let (c, e) = (0.995f64, (1.0 - 0.995f64 * 0.995).sqrt());
        let mut doubly = Matrix::<f64>::new(n, 4);
        for (column, entries) in doubly.iter_mut().zip([
            vec![(s2a, h), (s2b, h)],
            vec![(s1a, h), (s1b, h)],
            vec![(s1a, c * h), (s1b, -c * h), (s2a, e * h), (s2b, -e * h)],
            vec![(pza, 1.0)],
        ]) {
            for (i, x) in entries {
                column[i] = x;
            }
        }
        let centres = vec![CentreCore { atomic_number: 7, aimp_electrons: 0, real: true }; 2];
        (functions, doubly, centres)
    }

    fn identity(n: usize) -> Matrix<f64> {
        let mut m = Matrix::<f64>::new(n, n);
        for (k, column) in m.iter_mut().enumerate() {
            column[k] = 1.0;
        }
        m
    }

    #[test]
    fn the_atomic_core_is_the_orbitals_most_on_the_free_atom_cores() {
        let (functions, doubly, centres) = two_nitrogens();
        let s = identity(functions.len());
        let energies = [-1.0, -15.6, -15.5, -0.5];
        let core = atomic_core(&doubly.view(), &energies, &s, &s, &functions, &centres, &CoreOverrides::default()).unwrap();
        // The 1s pair, whole (the 1s-1s one carries a little 2s): the second and third orbitals, unchanged.
        assert_eq!((core.chosen.clone(), core.per_centre.clone()), (vec![1, 2], vec![(0, 1), (1, 1)]));
        assert!(core.smallest_chosen > 0.99 && core.largest_other.unwrap() < 0.01, "{} {:?}", core.smallest_chosen, core.largest_other);
        // A choice that splits a degenerate set (a valence orbital at a core orbital's energy) is refused.
        let degenerate = [-15.6, -15.6, -15.5, -0.5];
        assert!(atomic_core(&doubly.view(), &degenerate, &s, &s, &functions, &centres, &CoreOverrides::default()).unwrap_err().contains("degenerate"));
    }

    /// Orbitals over the given model orbitals (the working basis is the model basis, overlaps the identity), each a
    /// list of (function, coefficient).
    fn orbitals(n: usize, columns: &[&[(usize, f64)]]) -> Matrix<f64> {
        let mut c = Matrix::<f64>::new(n, columns.len());
        for (column, entries) in c.iter_mut().zip(columns) {
            for &(i, x) in entries.iter() {
                column[i] = x;
            }
        }
        c
    }

    #[test]
    fn an_aimp_core_is_left_out_and_unclear_or_missing_cores_are_refused() {
        let (functions, _, mut centres) = two_nitrogens();
        // An AIMP replacing the 1s of the second centre: the model basis has no 1s there (its s ordinals start at 1).
        centres[1].aimp_electrons = 2;
        let without: Vec<ModelOrbital> = functions.iter().copied().filter(|f| !(f.centre == 1 && f.l == 0 && f.shell_ordinal == 0)).collect();
        let n = without.len();
        let s = identity(n);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        // Over `without`: 0 1s A, 1 2s A, 4 2pz A, 5 2s B.
        let doubly = orbitals(n, &[&[(1, h), (5, h)], &[(0, 1.0)], &[(4, 1.0)]]);
        let core = atomic_core(&doubly.view(), &[-1.0, -15.6, -0.5], &s, &s, &without, &centres, &CoreOverrides::default()).unwrap();
        assert_eq!((core.chosen.clone(), core.per_centre.clone()), (vec![1], vec![(0, 1)]));
        // The 1s of A spread half and half over two orbitals (each mixed with the 2s): no clear core, refused.
        let mixed = orbitals(n, &[&[(0, h), (1, h)], &[(0, h), (1, -h)], &[(4, 1.0)]]);
        assert!(atomic_core(&mixed.view(), &[-9.0, -8.0, -0.5], &s, &s, &without, &centres, &CoreOverrides::default()).unwrap_err().contains("no clear core"));
        // The model basis lacking a core orbital the centre should have (no AIMP, but no 1s on B): refused.
        centres[1].aimp_electrons = 0;
        assert!(atomic_core(&doubly.view(), &[-1.0, -15.6, -0.5], &s, &s, &without, &centres, &CoreOverrides::default()).unwrap_err().contains("needs 1 core orbitals"));
        // A core of more orbitals than are doubly occupied: refused.
        let (functions, _, centres) = two_nitrogens();
        let s = identity(functions.len());
        let one = orbitals(functions.len(), &[&[(0, 1.0)]]);
        assert!(atomic_core(&one.view(), &[-15.6], &s, &s, &functions, &centres, &CoreOverrides::default()).unwrap_err().contains("only 1 doubly occupied"));
    }
}
