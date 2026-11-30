// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The orbital spaces of an MRPT2 calculation: frozen (doubly occupied, not correlated), inactive (doubly occupied,
// correlated), active, secondary (empty), in that order in the orbital list. MP2 is the case of an empty active space.

use std::ops::Range;

/// The sizes of the orbital spaces, in order frozen | inactive | active | secondary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrbitalSpaces {
    /// Frozen.
    pub frozen: usize,
    /// Inactive.
    pub inactive: usize,
    /// Active.
    pub active: usize,
    /// Secondary.
    pub secondary: usize,
}

impl OrbitalSpaces {
    /// All of them.
    pub fn n_orbitals(&self) -> usize {
        self.frozen + self.inactive + self.active + self.secondary
    }

    /// The frozen orbitals' range.
    pub fn frozen_range(&self) -> Range<usize> {
        0..self.frozen
    }

    /// The inactive orbitals' range.
    pub fn inactive_range(&self) -> Range<usize> {
        self.frozen..self.frozen + self.inactive
    }

    /// The active orbitals' range.
    pub fn active_range(&self) -> Range<usize> {
        let start = self.frozen + self.inactive;
        start..start + self.active
    }

    /// The secondary orbitals' range.
    pub fn secondary_range(&self) -> Range<usize> {
        let start = self.frozen + self.inactive + self.active;
        start..start + self.secondary
    }
}
