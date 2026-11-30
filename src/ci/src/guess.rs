// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Selecting the basis functions of lowest diagonal across ranks, for the explicit-subspace guess
// (`CiHamiltonian::explicit_subspace`). Each rank keeps its `size` best candidates in a bounded
// heap while it walks its diagonal (memory `size`, not the vector's length), then one gather gives
// every rank all ranks' candidates, which each sorts the same way (value, then the identifying
// numbers), so every rank selects the same functions in the same order.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::CiHamiltonian;

/// A candidate: diagonal value and two identifying numbers (string indices, or a configuration's
/// masks), each below 2^53 so they travel exactly as f64.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub(crate) value: f64,
    pub(crate) id: [u64; 2],
}

impl Candidate {
    fn order(&self, other: &Candidate) -> Ordering {
        self.value.total_cmp(&other.value).then(self.id.cmp(&other.id))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.order(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.order(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.order(other)
    }
}

/// The `size` lowest candidates offered (a max-heap of the best so far).
pub(crate) struct Lowest {
    size: usize,
    heap: BinaryHeap<Candidate>,
}

impl Lowest {
    pub(crate) fn new(size: usize) -> Lowest {
        Lowest { size, heap: BinaryHeap::with_capacity(size + 1) }
    }

    pub(crate) fn offer(&mut self, candidate: Candidate) {
        if self.heap.len() < self.size {
            self.heap.push(candidate);
        } else if let Some(worst) = self.heap.peek() {
            if candidate < *worst {
                self.heap.pop();
                self.heap.push(candidate);
            }
        }
    }

    /// The `size` lowest over all ranks, the same list on every rank, ascending. Collective.
    pub(crate) fn over_ranks<H: CiHamiltonian + ?Sized>(self, ham: &H) -> Result<Vec<Candidate>, String> {
        const EXACT: u64 = 1 << 53;
        let size = self.size;
        let mut packed = vec![f64::INFINITY; 3 * size];
        for (slot, c) in packed.chunks_exact_mut(3).zip(self.heap.iter()) {
            if c.id.iter().any(|&x| x >= EXACT) {
                return Err("a basis function's identifier does not fit exactly in a double".to_string());
            }
            slot.copy_from_slice(&[c.value, c.id[0] as f64, c.id[1] as f64]);
        }
        let mut all = vec![0.0; 3 * size * ham.ranks()];
        ham.gather_from_ranks(&packed, &mut all)?;
        let mut candidates: Vec<Candidate> = all
            .chunks_exact(3)
            .filter(|slot| slot[0].is_finite())
            .map(|slot| Candidate { value: slot[0], id: [slot[1] as u64, slot[2] as u64] })
            .collect();
        candidates.sort();
        candidates.truncate(size);
        Ok(candidates)
    }
}

/// How many of `candidates` (ascending, from a `Lowest` of `room`: fewer means every function is among them) a
/// selection of about `size` functions takes, `weight` each (a determinant 1, a configuration its CSFs): enough for
/// `size`, then on to the end of a set of equal diagonal (each value within TIE of the one before). Symmetry partners
/// have equal diagonals, and a block holding only some of them breaks the degeneracy of its eigenvalues. A set that
/// runs past the candidates may go on beyond them, so it is left out whole, unless it is all there is.
pub(crate) fn whole_sets(candidates: &[Candidate], room: usize, size: usize, weight: impl Fn(&Candidate) -> usize) -> usize {
    const TIE: f64 = 1e-7;
    let (mut total, mut set_start) = (0, 0);
    for (k, pair) in candidates.windows(2).enumerate() {
        total += weight(&pair[0]);
        if pair[1].value - pair[0].value > TIE {
            if total >= size {
                return k + 1;
            }
            set_start = k + 1;
        }
    }
    if candidates.len() < room || set_start == 0 { candidates.len() } else { set_start }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_heap_keeps_the_lowest_in_a_deterministic_order() {
        let mut lowest = Lowest::new(3);
        for (k, v) in [5.0, 1.0, 4.0, 1.0, 3.0, 9.0].iter().enumerate() {
            lowest.offer(Candidate { value: *v, id: [k as u64, 0] });
        }
        let mut kept: Vec<Candidate> = lowest.heap.into_vec();
        kept.sort();
        let ids: Vec<u64> = kept.iter().map(|c| c.id[0]).collect();
        assert_eq!(ids, vec![1, 3, 4], "values 1.0 (ids 1 and 3, by id), then 3.0");
    }

    #[test]
    fn a_selection_takes_sets_of_equal_diagonal_whole() {
        let candidates: Vec<Candidate> = [1.0, 2.0, 2.0 + 5e-8, 2.0 + 1e-7, 3.0, 4.0, 4.0]
            .iter()
            .enumerate()
            .map(|(k, &value)| Candidate { value, id: [k as u64, 0] })
            .collect();
        let one = |_: &Candidate| 1;
        let room = 10; // more than offered: every function is among them
        assert_eq!(whole_sets(&candidates, room, 1, one), 1);
        assert_eq!(whole_sets(&candidates, room, 2, one), 4, "the set at 2.0, chained within the tie, whole");
        assert_eq!(whole_sets(&candidates, room, 4, one), 4);
        assert_eq!(whole_sets(&candidates, room, 5, one), 5);
        assert_eq!(whole_sets(&candidates, room, 6, one), 7, "the last set, to the end of the space");
        assert_eq!(whole_sets(&candidates, room, 9, one), 7, "the whole space");
        // As many offered as asked for: the set at 4.0 may go on beyond them, so it is left out.
        assert_eq!(whole_sets(&candidates, 7, 6, one), 5);
        assert_eq!(whole_sets(&candidates[..3], 3, 2, one), 1);
        assert_eq!(whole_sets(&candidates[1..3], 2, 1, one), 2, "one set, all there is");
        // Weighted: the first candidate alone is enough.
        assert_eq!(whole_sets(&candidates, room, 3, |c: &Candidate| if c.id[0] == 0 { 3 } else { 1 }), 1);
    }
}
