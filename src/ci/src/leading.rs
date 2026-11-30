// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The largest coefficients of a CI vector across ranks, for the report of a state's composition
// (`CiHamiltonian::leading`). As for the explicit-subspace guess (guess.rs): each rank keeps its `size`
// largest in a bounded heap while it walks its part of the vector, one gather of fixed-size lists
// gives every rank all of them, and each sorts them the same way, so every rank has the same list.
// A basis function is identified by three integers (a determinant's alpha and beta strings; a CSF's
// doubly occupied and open masks and its coupling path), each below 2^53 so they travel exactly as
// f64, and labelled from them once selected.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::{CiHamiltonian, Contribution};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Entry {
    pub(crate) coefficient: f64,
    pub(crate) id: [u64; 3],
}

impl Entry {
    /// Larger |coefficient| first, then by the identifiers (a total order, the same on every rank).
    fn order(&self, other: &Entry) -> Ordering {
        other.coefficient.abs().total_cmp(&self.coefficient.abs()).then(self.id.cmp(&other.id))
    }
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.order(other) == Ordering::Equal
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.order(other))
    }
}
impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.order(other)
    }
}

/// The `size` largest entries offered (a max-heap whose top is the smallest kept).
pub(crate) struct Largest {
    size: usize,
    heap: BinaryHeap<Entry>,
}

impl Largest {
    pub(crate) fn new(size: usize) -> Largest {
        Largest { size, heap: BinaryHeap::with_capacity(size + 1) }
    }

    pub(crate) fn offer(&mut self, entry: Entry) {
        if self.size == 0 {
            return;
        }
        if self.heap.len() < self.size {
            self.heap.push(entry);
        } else if let Some(worst) = self.heap.peek() {
            if entry < *worst {
                self.heap.pop();
                self.heap.push(entry);
            }
        }
    }

    /// The `size` largest over all ranks, the same list on every rank, largest first, each labelled by
    /// `label` from its identifiers. Collective.
    pub(crate) fn over_ranks<H: CiHamiltonian + ?Sized>(self, ham: &H, label: impl Fn([u64; 3]) -> String) -> Result<Vec<Contribution>, String> {
        const EXACT: u64 = 1 << 53;
        const WIDTH: usize = 5;
        let size = self.size;
        // Unused slots carry a NaN coefficient.
        let mut packed = vec![f64::NAN; WIDTH * size];
        for (slot, e) in packed.chunks_exact_mut(WIDTH).zip(self.heap.iter()) {
            if e.id.iter().any(|&x| x >= EXACT) {
                return Err("a basis function's identifier does not fit exactly in a double".to_string());
            }
            slot.copy_from_slice(&[1.0, e.coefficient, e.id[0] as f64, e.id[1] as f64, e.id[2] as f64]);
        }
        let mut all = vec![0.0; WIDTH * size * ham.ranks()];
        ham.gather_from_ranks(&packed, &mut all)?;
        let mut entries: Vec<Entry> = all
            .chunks_exact(WIDTH)
            .filter(|slot| slot[0] == 1.0)
            .map(|slot| Entry { coefficient: slot[1], id: [slot[2] as u64, slot[3] as u64, slot[4] as u64] })
            .collect();
        entries.sort();
        entries.truncate(size);
        Ok(entries.into_iter().map(|e| Contribution { coefficient: e.coefficient, label: label(e.id) }).collect())
    }
}

/// A determinant's label: per orbital 2 (both), a (alpha), b (beta) or 0.
pub(crate) fn determinant_label(n: usize, alpha: u64, beta: u64) -> String {
    (0..n)
        .map(|p| match (alpha >> p & 1, beta >> p & 1) {
            (1, 1) => '2',
            (1, 0) => 'a',
            (0, 1) => 'b',
            _ => '0',
        })
        .collect()
}

/// A CSF's label: per orbital 2 (doubly occupied), 0 (empty), or for the k-th open shell u when the
/// k-th step of the coupling path raises the intermediate spin and d when it lowers it (the
/// genealogical coupling, in orbital order; tables.rs).
pub(crate) fn csf_label(n: usize, doubly: u64, open: u64, path: u64) -> String {
    let mut k = 0;
    (0..n)
        .map(|p| {
            if doubly >> p & 1 == 1 {
                '2'
            } else if open >> p & 1 == 1 {
                let step = if path >> k & 1 == 1 { 'u' } else { 'd' };
                k += 1;
                step
            } else {
                '0'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_follow_the_orbitals() {
        assert_eq!(determinant_label(5, 0b00111, 0b00011), "22a00");
        assert_eq!(determinant_label(4, 0b0001, 0b0110), "abb0");
        // Orbitals 0 and 1 doubly occupied, 2 and 3 open: up then down, a singlet pair.
        assert_eq!(csf_label(5, 0b00011, 0b01100, 0b01), "22ud0");
        assert_eq!(csf_label(3, 0, 0b111, 0b011), "uud");
    }

    #[test]
    fn the_largest_are_kept_largest_first_ties_by_identifier() {
        let mut largest = Largest::new(3);
        for (k, c) in [0.1, -0.9, 0.3, 0.9, -0.05, 0.3].into_iter().enumerate() {
            largest.offer(Entry { coefficient: c, id: [k as u64, 0, 0] });
        }
        let mut kept: Vec<Entry> = largest.heap.into_vec();
        kept.sort();
        assert_eq!(kept.iter().map(|e| (e.coefficient, e.id[0])).collect::<Vec<_>>(), vec![(-0.9, 1), (0.9, 3), (0.3, 2)]);
    }
}
