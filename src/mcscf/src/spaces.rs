// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Orbital spaces: which of a starting set's orbitals are frozen (doubly occupied and never rotated), inactive (doubly
// occupied in every configuration), active, secondary (empty), or deleted (left out entirely, kept as they are), and
// the orbitals re-sorted into that order, frozen | inactive | active | secondary. Frozen and inactive are the same
// thing without orbital optimization (a CASCI); a CASSCF rotates the inactive orbitals and not the frozen ones.
//
// Two ways to choose them:
// - from the orbital file's type indices (Molcas's letters, which a user may edit, so the file's
//   order need not follow them): `F` frozen, `I` inactive, `2` active, `S` secondary, `D` deleted. RAS spaces (`1`,
//   `3`) are refused: CAS only;
// - around the Fermi level, from an explicit CAS(n_el, n_orb): the orbitals ordered by occupation, most occupied
//   first, equal occupations (within `DEGENERATE_EIGENVALUES`: canonical orbitals' 2 and 0, a degenerate set of natural
//   orbitals) by energy, lowest first; the first (N - n_el)/2 doubly occupied (those the type indices freeze are
//   frozen, the rest inactive), the next n_orb active. A boundary between orbitals degenerate in occupation and energy
//   (the partners of a degenerate irrep) is refused: the space would break the molecule's symmetry. Frozen and deleted
//   orbitals keep their type indices either way.
//
// Within each space the file's order is kept.

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};
use orbitals::DEGENERATE_EIGENVALUES;

/// `which` (indices into a set) ordered by occupation, most occupied first; within a run of equal occupations
/// (`DEGENERATE_EIGENVALUES`) by energy, lowest first.
fn by_occupation(mut which: Vec<usize>, occupations: &[f64], energies: &[f64]) -> Vec<usize> {
    which.sort_by(|&a, &b| occupations[b].total_cmp(&occupations[a]));
    let mut start = 0;
    while start < which.len() {
        let mut end = start + 1;
        while end < which.len() && (occupations[which[start]] - occupations[which[end]]).abs() < DEGENERATE_EIGENVALUES {
            end += 1;
        }
        which[start..end].sort_by(|&a, &b| energies[a].total_cmp(&energies[b]));
        start = end;
    }
    which
}

/// Indices into the starting set, per space, each in the file's order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrbitalSpaces {
    /// Frozen.
    pub frozen: Vec<usize>,
    /// Inactive.
    pub inactive: Vec<usize>,
    /// Active.
    pub active: Vec<usize>,
    /// Secondary.
    pub secondary: Vec<usize>,
    /// Deleted.
    pub deleted: Vec<usize>,
}

impl OrbitalSpaces {
    /// The spaces the type indices give.
    pub fn from_type_indices(types: &[char]) -> Result<OrbitalSpaces, String> {
        let mut spaces = OrbitalSpaces { frozen: Vec::new(), inactive: Vec::new(), active: Vec::new(), secondary: Vec::new(), deleted: Vec::new() };
        for (j, &t) in types.iter().enumerate() {
            match t {
                'F' => spaces.frozen.push(j),
                'I' => spaces.inactive.push(j),
                '2' => spaces.active.push(j),
                '1' | '3' => return Err(format!("orbital {} is in RAS{t}: only CAS is supported; mark active orbitals 2", j + 1)),
                'S' => spaces.secondary.push(j),
                'D' => spaces.deleted.push(j),
                other => return Err(format!("orbital {}: unknown type index '{other}'", j + 1)),
            }
        }
        if spaces.active.is_empty() {
            return Err("the orbital file marks no orbital active (type index 2): give --cas n_el,n_orb, or set the type indices".to_string());
        }
        Ok(spaces)
    }

    /// CAS(`n_active_electrons`, `n_active`) around the Fermi level of a set with these occupations and energies,
    /// for `n_electrons` in all; orbitals the type indices freeze (`F`) stay frozen and count among the doubly occupied
    /// ones, those they delete (`D`) are left out.
    pub fn around_fermi_level(occupations: &[f64], energies: &[f64], types: &[char], n_electrons: usize, n_active_electrons: usize, n_active: usize) -> Result<OrbitalSpaces, String> {
        assert_eq!((occupations.len(), energies.len()), (types.len(), types.len()), "an occupation and an energy per orbital");
        if n_active_electrons > n_electrons || (n_electrons - n_active_electrons) % 2 != 0 {
            return Err(format!("CAS({n_active_electrons},{n_active}) leaves an odd or negative number of inactive electrons out of {n_electrons}"));
        }
        if n_active_electrons > 2 * n_active {
            return Err(format!("{n_active_electrons} electrons do not fit in {n_active} active orbitals"));
        }
        let frozen: Vec<usize> = (0..types.len()).filter(|&j| types[j] == 'F').collect();
        let deleted: Vec<usize> = (0..types.len()).filter(|&j| types[j] == 'D').collect();
        let n_doubly = (n_electrons - n_active_electrons) / 2;
        if frozen.len() > n_doubly {
            return Err(format!("CAS({n_active_electrons},{n_active}) leaves {n_doubly} doubly occupied orbitals, but {} are frozen", frozen.len()));
        }
        let n_inactive = n_doubly - frozen.len();
        let kept: Vec<usize> = (0..occupations.len()).filter(|&j| types[j] != 'D' && types[j] != 'F').collect();
        if n_inactive + n_active > kept.len() {
            return Err(format!("CAS({n_active_electrons},{n_active}) with {n_inactive} inactive orbitals needs {} orbitals, the set has {}", n_inactive + n_active, kept.len()));
        }
        let kept = by_occupation(kept, occupations, energies);
        let degenerate = |a: usize, b: usize| (occupations[a] - occupations[b]).abs() < DEGENERATE_EIGENVALUES && (energies[a] - energies[b]).abs() < DEGENERATE_EIGENVALUES;
        for (cut, what) in [(n_inactive, "inactive and active"), (n_inactive + n_active, "active and secondary")] {
            if cut == 0 || cut >= kept.len() || !degenerate(kept[cut - 1], kept[cut]) {
                continue;
            }
            // The degenerate set the boundary falls in, and the sizes that keep it whole.
            let (mut first, mut last) = (cut - 1, cut);
            while first > 0 && degenerate(kept[first - 1], kept[cut]) {
                first -= 1;
            }
            while last + 1 < kept.len() && degenerate(kept[last + 1], kept[cut]) {
                last += 1;
            }
            let set = kept[first..=last].iter().map(|j| (j + 1).to_string()).collect::<Vec<_>>().join(", ");
            // The nearest spaces with the boundary below or above the set.
            let (below, above) = (cut - first, last + 1 - cut);
            let (n_el, n_orb) = (n_active_electrons as i64, n_active as i64);
            let alternatives: Vec<(i64, i64)> = if cut == n_inactive {
                vec![(n_el + 2 * below as i64, n_orb + below as i64), (n_el - 2 * above as i64, n_orb - above as i64)]
            } else {
                vec![(n_el, n_orb - below as i64), (n_el, n_orb + above as i64)]
            };
            let valid: Vec<String> = alternatives.into_iter().filter(|&(e, o)| e >= 0 && o > 0 && e <= 2 * o).map(|(e, o)| format!("CAS({e},{o})")).collect();
            return Err(format!(
                "CAS({n_active_electrons},{n_active}) puts the boundary between {what} orbitals inside a degenerate set (orbitals {set}: occupation {:.6}, energy {:.6}), which would break the symmetry: {}set the type indices",
                occupations[kept[cut]],
                energies[kept[cut]],
                if valid.is_empty() { String::new() } else { format!("{} keep it whole, or ", valid.join(" or ")) }
            ));
        }
        let mut inactive = kept[..n_inactive].to_vec();
        let mut active = kept[n_inactive..n_inactive + n_active].to_vec();
        let mut secondary = kept[n_inactive + n_active..].to_vec();
        for space in [&mut inactive, &mut active, &mut secondary] {
            space.sort_unstable();
        }
        Ok(OrbitalSpaces { frozen, inactive, active, secondary, deleted })
    }

    /// The orbitals just outside the active space in the order `around_fermi_level` takes them (the last inactive, the
    /// first secondary), for the report of a `cas` choice.
    pub fn nearest_left_out(&self, occupations: &[f64], energies: &[f64]) -> (Option<usize>, Option<usize>) {
        let last_inactive = by_occupation(self.inactive.clone(), occupations, energies).last().copied();
        let first_secondary = by_occupation(self.secondary.clone(), occupations, energies).first().copied();
        (last_inactive, first_secondary)
    }

    /// The doubly occupied orbitals, frozen then inactive: what the active-space integrals take as their inactive
    /// space.
    pub fn doubly_occupied(&self) -> impl Iterator<Item = &usize> {
        self.frozen.iter().chain(&self.inactive)
    }

    /// The active electrons when `n_electrons` are distributed over these spaces.
    pub fn active_electrons(&self, n_electrons: usize) -> Result<usize, String> {
        let n_doubly = self.frozen.len() + self.inactive.len();
        let inactive = 2 * n_doubly;
        if inactive > n_electrons {
            return Err(format!("{n_doubly} frozen and inactive orbitals hold {inactive} electrons, more than the {n_electrons} there are"));
        }
        let active = n_electrons - inactive;
        if active > 2 * self.active.len() {
            return Err(format!("{active} electrons do not fit in {} active orbitals", self.active.len()));
        }
        Ok(active)
    }

    /// The columns of `orbitals` in the given order.
    pub fn columns(orbitals: &Matrix<f64>, which: &[usize]) -> Matrix<f64> {
        let mut out = Matrix::<f64>::new(orbitals.rows(), which.len());
        for (k, &j) in which.iter().enumerate() {
            out.get_col_mut(k).copy_from_slice(orbitals.get_col(j));
        }
        out
    }

    /// The sorted order frozen | inactive | active | secondary (deleted ones dropped), as indices into the starting
    /// set: what `sorted` applies to the orbitals, and to anything that travels with them (symmetry labels).
    pub fn order(&self) -> Vec<usize> {
        self.doubly_occupied().chain(&self.active).chain(&self.secondary).copied().collect()
    }

    /// The orbitals re-sorted frozen | inactive | active | secondary (deleted ones dropped).
    pub fn sorted(&self, orbitals: &Matrix<f64>) -> Matrix<f64> {
        OrbitalSpaces::columns(orbitals, &self.order())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_indices_choose_the_spaces_in_any_order() {
        let types = ['S', '2', 'I', 'D', '2', 'I', 'S'];
        let spaces = OrbitalSpaces::from_type_indices(&types).unwrap();
        assert_eq!((spaces.inactive, spaces.active, spaces.secondary, spaces.deleted), (vec![2, 5], vec![1, 4], vec![0, 6], vec![3]));
    }

    #[test]
    fn frozen_is_a_space_of_its_own_and_ras_is_refused() {
        let types = ['I', 'F', '2', 'S'];
        let spaces = OrbitalSpaces::from_type_indices(&types).unwrap();
        assert_eq!((spaces.frozen.clone(), spaces.inactive.clone()), (vec![1], vec![0]));
        assert_eq!(spaces.doubly_occupied().copied().collect::<Vec<_>>(), vec![1, 0], "frozen first");
        assert_eq!(spaces.active_electrons(6).unwrap(), 2);
        assert!(OrbitalSpaces::from_type_indices(&['I', '1', '2', 'S']).is_err());
        assert!(OrbitalSpaces::from_type_indices(&['I', 'I', 'S']).unwrap_err().contains("--cas"));
    }

    #[test]
    fn a_cas_around_the_fermi_level_keeps_frozen_orbitals_frozen() {
        let occupations = [2.0, 2.0, 2.0, 2.0, 0.0, 0.0];
        let energies = [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0];
        let types = ['F', 'I', 'I', 'I', 'S', 'D'];
        // 8 electrons, CAS(2,2): 3 doubly occupied, the frozen one among them.
        let spaces = OrbitalSpaces::around_fermi_level(&occupations, &energies, &types, 8, 2, 2).unwrap();
        assert_eq!((spaces.frozen, spaces.inactive, spaces.active, spaces.secondary, spaces.deleted), (vec![0], vec![1, 2], vec![3, 4], vec![], vec![5]));
        assert!(OrbitalSpaces::around_fermi_level(&occupations, &energies, &['F', 'F', 'I', 'I', 'S', 'S'], 4, 2, 2).is_err(), "more frozen than doubly occupied");
    }

    #[test]
    fn a_cas_is_taken_around_the_fermi_level_by_occupation() {
        // A natural-orbital-like set: occupations not in file order, one orbital deleted.
        let occupations = [2.0, 0.02, 1.98, 1.6, 0.4, 0.0, 2.0];
        let energies = [-1.0, 0.6, -0.8, -0.2, 0.1, 2.0, -1.2];
        let types = ['I', 'S', 'I', '2', '2', 'D', 'I'];
        let spaces = OrbitalSpaces::around_fermi_level(&occupations, &energies, &types, 10, 4, 3).unwrap();
        // 3 inactive (the three 2.0/1.98 ones), active: 1.6, 0.4, 0.02; deleted 5 left out.
        assert_eq!((spaces.inactive, spaces.active, spaces.secondary, spaces.deleted), (vec![0, 2, 6], vec![1, 3, 4], vec![], vec![5]));
        assert!(OrbitalSpaces::around_fermi_level(&occupations, &energies, &types, 10, 3, 3).is_err(), "odd inactive electrons");
        assert!(OrbitalSpaces::around_fermi_level(&occupations, &energies, &types, 10, 8, 3).is_err(), "too many active electrons");
    }

    /// Equal occupations are taken by energy, lowest first, whatever their order in the set; a boundary inside a set
    /// degenerate in occupation and energy (a degenerate irrep's partners) is refused, naming the spaces that keep it
    /// whole; one between orbitals of equal occupation but different energies is not.
    #[test]
    fn equal_occupations_go_by_energy_and_a_degenerate_set_is_not_cut() {
        // Canonical-like: occupations 2 and 0, the set's order not the energies'.
        let occupations = [2.0, 2.0, 2.0, 0.0, 0.0, 0.0];
        let energies = [-0.5, -2.0, -1.0, 0.9, 0.2, 0.5];
        let types = ['I', 'I', 'I', 'S', 'S', 'S'];
        let spaces = OrbitalSpaces::around_fermi_level(&occupations, &energies, &types, 6, 2, 2).unwrap();
        assert_eq!((spaces.inactive, spaces.active, spaces.secondary), (vec![1, 2], vec![0, 4], vec![3, 5]), "the highest occupied and lowest empty by energy");
        // Natural-orbital-like, as O2's triplet UHF gives them: a degenerate pair (orbitals 3 and 4, 1-based 4 and 5)
        // the CAS(4,3) boundary would split.
        let occupations = [1.999, 1.0, 1.0, 0.0063, 0.0063, 0.0032];
        let energies = [-1.1, -0.2, -0.2, 1.21, 1.21, 0.65];
        let types = ['I', 'I', 'I', 'S', 'S', 'S'];
        let e = OrbitalSpaces::around_fermi_level(&occupations, &energies, &types, 4, 4, 4).unwrap_err();
        assert!(e.contains("orbitals 4, 5") && e.contains("CAS(4,3) or CAS(4,5) keep it whole"), "{e}");
        assert!(OrbitalSpaces::around_fermi_level(&occupations, &energies, &types, 4, 4, 5).is_ok());
        // The singly occupied pair split at the inactive boundary (two inactive orbitals): only taking both in keeps
        // it.
        let e = OrbitalSpaces::around_fermi_level(&occupations, &energies, &types, 4, 0, 1).unwrap_err();
        assert!(e.contains("between inactive and active") && e.contains("CAS(2,2) keep it whole"), "{e}");
    }

    #[test]
    fn active_electrons_follow_from_the_inactive_count() {
        let spaces = OrbitalSpaces::from_type_indices(&['I', 'I', '2', '2', 'S']).unwrap();
        assert_eq!(spaces.active_electrons(6), Ok(2));
        assert!(spaces.active_electrons(3).is_err());
        assert!(spaces.active_electrons(9).is_err());
    }
}
