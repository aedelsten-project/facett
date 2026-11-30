// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Alpha or beta strings: the occupations of one spin, as bit masks over the active orbitals
// (orbital p is bit p; fewer than 64 active orbitals). Strings are grouped by how many electrons they
// put in each GAS space ("occupation groups"); a determinant is an (alpha string, beta string)
// pair whose groups together satisfy the GAS limits, and the CI vector is stored in blocks per
// allowed pair of groups (layout.rs).
//
// Signs follow the usual convention: orbitals in ascending order, a+_p and a_p acting on a string
// pick up (-1)^(number of occupied orbitals below p). Operators are applied directly to the bit
// masks, so double replacements never pass through an intermediate string; in a GAS space that
// matters, since an intermediate can lie outside the allowed strings (see `for_each_double`).
//
// Addressing is arithmetic (no hash map): a string's group comes from a small table over its
// electron counts per space, and its place in the group from the colexicographic rank of its
// orbitals in each space (the combinatorial number system), with the first space slowest. Every
// list here is built at its exact size (counted first), once per CI space.

/// Electron counts per GAS space (not cumulative) for one spin.
pub type Occupation = Vec<usize>;

/// Orbitals in each GAS space, from the cumulative counts of `CiSpace`.
pub fn orbitals_per_space(cumulative: &[usize]) -> Vec<usize> {
    let mut previous = 0;
    cumulative
        .iter()
        .map(|&c| {
            let n = c - previous;
            previous = c;
            n
        })
        .collect()
}

/// Every way to put `n` electrons into spaces of the given sizes.
pub fn occupations(orbitals: &[usize], n: usize) -> Vec<Occupation> {
    fn recurse(orbitals: &[usize], left: usize, current: &mut Occupation, out: &mut Vec<Occupation>) {
        let k = current.len();
        if k == orbitals.len() {
            if left == 0 {
                out.push(current.clone());
            }
            return;
        }
        let rest: usize = orbitals[k + 1..].iter().sum();
        for e in 0..=orbitals[k].min(left) {
            if left - e <= rest {
                current.push(e);
                recurse(orbitals, left - e, current, out);
                current.pop();
            }
        }
    }
    let mut out = Vec::new();
    recurse(orbitals, n, &mut Vec::new(), &mut out);
    out
}

/// The sign of applying a+_p (create) or a_p (annihilate) to `string`, and the new string; `None`
/// if it vanishes.
#[inline]
pub fn apply(string: u64, p: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1u64 << p;
    if (string & bit != 0) == create {
        return None;
    }
    let sign = if (string & (bit - 1)).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
    Some((string ^ bit, sign))
}

/// `a+_p a_q` on `string` (p may equal q): the new string and its sign.
#[inline]
pub fn excite(string: u64, p: usize, q: usize) -> Option<(u64, f64)> {
    let (s1, sign1) = apply(string, q, false)?;
    let (s2, sign2) = apply(s1, p, true)?;
    Some((s2, sign1 * sign2))
}

/// The set bits of `mask`, ascending.
#[inline]
fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let p = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(p)
    })
}

/// Calls `f(target, p, q, r, s, sign)` for every `a+_p a+_r a_s a_q` with `q > s` occupied and
/// `p > r` from the orbitals free after removing them (which includes q and s again), applied to
/// `string`. Together with the antisymmetry of the operator, these unordered pairs cover every
/// same-spin two-electron replacement exactly once, including the diagonal ones ({p, r} = {q, s}).
pub fn for_each_double(string: u64, n_orbitals: usize, mut f: impl FnMut(u64, usize, usize, usize, usize, f64)) {
    let all = (1u64 << n_orbitals) - 1;
    for q in bits(string) {
        for s in bits(string & ((1u64 << q) - 1)) {
            let Some((removed_q, sign_q)) = apply(string, q, false) else { continue };
            let Some((removed, sign_s)) = apply(removed_q, s, false) else { continue };
            let free = all & !removed;
            for p in bits(free) {
                for r in bits(free & ((1u64 << p) - 1)) {
                    let Some((with_r, sign_r)) = apply(removed, r, true) else { continue };
                    let Some((target, sign_p)) = apply(with_r, p, true) else { continue };
                    f(target, p, q, r, s, sign_q * sign_s * sign_r * sign_p);
                }
            }
        }
    }
}

/// One single replacement `<target| a+_p a_q |source>`, diagonal ones (p == q) included.
#[derive(Debug, Clone, Copy, Default)]
pub struct Single {
    /// The target string's index.
    pub target: u32,
    /// `p + q * n_orbitals`: the pair index of the arrays library's column-major order, so that
    /// `(pq|rs)` is element (pq, rs) of the ERIs recast as an n^2 x n^2 matrix, and a 1-RDM
    /// accumulated by pair is a `Matrix`'s data as it is.
    pub pq: u32,
    /// The sign of the replacement.
    pub sign: f64,
}

/// Rows of variable length (by source string, pair, group...), in one allocation each for the row
/// starts and the entries.
#[derive(Debug, Clone, Default)]
pub struct Csr<E> {
    start: Vec<usize>,
    entries: Vec<E>,
}

impl<E: Copy + Default> Csr<E> {
    /// Rows of the given lengths, filled with defaults (to be written through `row_mut`).
    pub fn with_counts(counts: &[usize]) -> Csr<E> {
        let mut start = Vec::with_capacity(counts.len() + 1);
        start.push(0);
        let mut total = 0;
        for &c in counts {
            total += c;
            start.push(total);
        }
        Csr { start, entries: vec![E::default(); total] }
    }

    /// Two passes over `rows` (a function filling row i through a callback): count, then fill. No
    /// growth, no temporary rows.
    pub fn build(n_rows: usize, mut rows: impl FnMut(usize, &mut dyn FnMut(E))) -> Csr<E> {
        let mut counts = vec![0usize; n_rows];
        for (i, c) in counts.iter_mut().enumerate() {
            rows(i, &mut |_| *c += 1);
        }
        let mut csr = Csr::with_counts(&counts);
        for i in 0..n_rows {
            let row = csr.row_mut(i);
            let mut k = 0;
            rows(i, &mut |e| {
                row[k] = e;
                k += 1;
            });
        }
        csr
    }

    /// Entries given as (row, entry) pairs in any order, by a function called twice (count, then
    /// fill); within a row they keep the order they were given in.
    pub fn scatter(n_rows: usize, mut items: impl FnMut(&mut dyn FnMut(usize, E))) -> Csr<E> {
        let mut counts = vec![0usize; n_rows];
        items(&mut |row, _| counts[row] += 1);
        let mut csr = Csr::with_counts(&counts);
        let mut cursor: Vec<usize> = csr.start[..n_rows].to_vec();
        items(&mut |row, e| {
            csr.entries[cursor[row]] = e;
            cursor[row] += 1;
        });
        csr
    }

    /// Row i.
    #[inline]
    pub fn row(&self, i: usize) -> &[E] {
        &self.entries[self.start[i]..self.start[i + 1]]
    }

    /// Row i, to write.
    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [E] {
        &mut self.entries[self.start[i]..self.start[i + 1]]
    }

    /// Where row i starts in `entries` (for arrays parallel to the entries).
    #[inline]
    pub fn row_start(&self, i: usize) -> usize {
        self.start[i]
    }

    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.start.len() - 1
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The longest row.
    pub fn longest_row(&self) -> usize {
        self.start.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0)
    }
}

/// The strings of one spin and electron count that occur in some allowed determinant, grouped by
/// occupation, with their single replacements.
#[derive(Debug, Clone)]
pub struct StringSpace {
    /// The active orbitals.
    pub n_orbitals: usize,
    /// The electrons of this spin.
    pub n_electrons: usize,
    /// The occupation groups: electrons per GAS space.
    pub groups: Vec<Occupation>,
    /// First string of each group, plus the total at the end.
    pub group_start: Vec<usize>,
    /// The strings (bit p for orbital p), in group order.
    pub strings: Vec<u64>,
    /// The group of each string.
    pub group_of: Vec<u32>,
    /// By source string; every target is in this space.
    pub singles: Csr<Single>,
    /// Addressing: orbitals and first orbital of each space; binomial coefficients; the group of
    /// each occupation (mixed radix over the per-space counts, `NO_GROUP` where not a group); and,
    /// per group, the strings in each space's combinations (strides of the within-group index).
    space_orbitals: Vec<usize>,
    space_first: Vec<usize>,
    binomial: Vec<Vec<usize>>,
    group_table: Vec<u32>,
    group_strides: Vec<Vec<usize>>,
}

const NO_GROUP: u32 = u32::MAX;

impl StringSpace {
    /// The strings of `groups` (occupations over spaces of `orbitals` orbitals), in group order and,
    /// within a group, in the order of the nested combinations per space (first space slowest,
    /// each space's combinations in increasing numeric order).
    pub fn new(orbitals: &[usize], n_electrons: usize, groups: Vec<Occupation>) -> StringSpace {
        let n_orbitals: usize = orbitals.iter().sum();
        assert!(n_orbitals < 64, "fewer than 64 active orbitals");
        let mut binomial = vec![vec![0usize; n_orbitals + 2]; n_orbitals + 2];
        for n in 0..=n_orbitals + 1 {
            binomial[n][0] = 1;
            for k in 1..=n {
                binomial[n][k] = binomial[n - 1][k - 1] + if k < n { binomial[n - 1][k] } else { 0 };
            }
        }
        let mut space_first = Vec::with_capacity(orbitals.len());
        let mut first = 0;
        for &o in orbitals {
            space_first.push(first);
            first += o;
        }

        // Group table over the per-space counts, and the strides of each group.
        let radix: Vec<usize> = orbitals.iter().map(|&o| o + 1).collect();
        let mut group_table = vec![NO_GROUP; radix.iter().product()];
        let mut group_strides = Vec::with_capacity(groups.len());
        let mut group_start = Vec::with_capacity(groups.len() + 1);
        group_start.push(0);
        for (g, occ) in groups.iter().enumerate() {
            group_table[mixed_radix(occ, &radix)] = g as u32;
            let sizes: Vec<usize> = orbitals.iter().zip(occ).map(|(&o, &e)| binomial[o][e]).collect();
            let mut strides = vec![1usize; sizes.len()];
            for k in (0..sizes.len().saturating_sub(1)).rev() {
                strides[k] = strides[k + 1] * sizes[k + 1];
            }
            group_strides.push(strides);
            group_start.push(group_start[g] + sizes.iter().product::<usize>());
        }
        let total = group_start[groups.len()];

        let mut strings = Vec::with_capacity(total);
        let mut group_of = Vec::with_capacity(total);
        for (g, occ) in groups.iter().enumerate() {
            push_strings(orbitals, &space_first, occ, 0, 0, &mut strings);
            group_of.resize(strings.len(), g as u32);
        }
        debug_assert_eq!(strings.len(), total);

        let mut space = StringSpace {
            n_orbitals,
            n_electrons,
            groups,
            group_start,
            strings,
            group_of,
            singles: Csr::default(),
            space_orbitals: orbitals.to_vec(),
            space_first,
            binomial,
            group_table,
            group_strides,
        };
        let singles = Csr::build(space.len(), |j, emit| {
            let source = space.strings[j];
            for q in bits(source) {
                for p in 0..n_orbitals {
                    if let Some((i, sign)) = excite(source, p, q) {
                        if let Some(target) = space.index(i) {
                            emit(Single { target: target as u32, pq: (p + q * n_orbitals) as u32, sign });
                        }
                    }
                }
            }
        });
        space.singles = singles;
        space
    }

    /// The number of strings.
    pub fn len(&self) -> usize {
        self.strings.len()
    }

    /// The index of `string`, if it is one of this space's strings.
    pub fn index(&self, string: u64) -> Option<usize> {
        if string >> self.n_orbitals != 0 {
            return None;
        }
        let mut key = 0;
        for (&first, &o) in self.space_first.iter().zip(&self.space_orbitals) {
            key = key * (o + 1) + ((string >> first) & ((1u64 << o) - 1)).count_ones() as usize;
        }
        let g = *self.group_table.get(key)?;
        if g == NO_GROUP {
            return None;
        }
        let g = g as usize;
        let mut within = 0;
        for (k, (&first, &o)) in self.space_first.iter().zip(&self.space_orbitals).enumerate() {
            let part = (string >> first) & ((1u64 << o) - 1);
            // Colexicographic rank: sum over the occupied orbitals (ascending, i-th from 1) of C(c, i).
            let rank: usize = bits(part).enumerate().map(|(i, c)| self.binomial[c][i + 1]).sum();
            within += rank * self.group_strides[g][k];
        }
        Some(self.group_start[g] + within)
    }

    /// The number of strings in group `g`.
    pub fn group_len(&self, g: usize) -> usize {
        self.group_start[g + 1] - self.group_start[g]
    }
}

fn mixed_radix(digits: &[usize], radix: &[usize]) -> usize {
    digits.iter().zip(radix).fold(0, |key, (&d, &r)| key * r + d)
}

/// Appends the strings with `occ[k]` electrons in each space k from space `k` on, OR-ed onto
/// `prefix`, first space slowest, each space's combinations in increasing numeric order.
fn push_strings(orbitals: &[usize], first: &[usize], occ: &[usize], k: usize, prefix: u64, out: &mut Vec<u64>) {
    if k == orbitals.len() {
        out.push(prefix);
        return;
    }
    let (o, e) = (orbitals[k], occ[k]);
    // Combinations of e bits among o, increasing numerically (Gosper's hack).
    if e == 0 {
        push_strings(orbitals, first, occ, k + 1, prefix, out);
        return;
    }
    let limit = 1u64 << o;
    let mut c = (1u64 << e) - 1;
    while c < limit {
        push_strings(orbitals, first, occ, k + 1, prefix | (c << first[k]), out);
        let lowest = c & c.wrapping_neg();
        let ripple = c + lowest;
        c = (((ripple ^ c) >> 2) / lowest) | ripple;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occupations_fill_the_spaces_in_every_way() {
        assert_eq!(occupations(&[2, 2], 2), vec![vec![0, 2], vec![1, 1], vec![2, 0]]);
        assert_eq!(occupations(&[1, 1], 3), Vec::<Occupation>::new());
    }

    #[test]
    fn addressing_finds_every_string_and_nothing_else() {
        let orbitals = [2, 3, 2];
        let groups = occupations(&orbitals, 3);
        let space = StringSpace::new(&orbitals, 3, groups.clone());
        for (i, &s) in space.strings.iter().enumerate() {
            assert_eq!(space.index(s), Some(i), "string {s:b}");
        }
        // A subset of the groups: strings of the others are not found.
        let some = StringSpace::new(&orbitals, 3, groups[1..3].to_vec());
        let missing = space.strings.iter().filter(|&&s| some.index(s).is_none()).count();
        assert_eq!(missing, space.len() - some.len());
        assert_eq!(some.index(0b1), None, "wrong electron count");
    }

    #[test]
    fn singles_include_the_diagonal_and_respect_signs() {
        // Two electrons in three orbitals: 3 strings.
        let space = StringSpace::new(&[3], 2, vec![vec![2]]);
        assert_eq!(space.len(), 3);
        // Each string: 2 diagonal entries plus 2 * 1 off-diagonal ones (each electron to the free orbital).
        for j in 0..3 {
            assert_eq!(space.singles.row(j).len(), 4);
        }
        // a+_2 a_0 |011>: a_0 gives +|010>, a+_2 passes one occupied orbital below it: -|110>.
        let j = space.index(0b011).unwrap();
        let hit = space.singles.row(j).iter().find(|s| s.pq == 2 + 0 * 3).unwrap();
        assert_eq!(space.strings[hit.target as usize], 0b110);
        assert_eq!(hit.sign, -1.0);
    }

    #[test]
    fn doubles_cover_each_unordered_replacement_once() {
        // Two electrons in four orbitals: from |0011>, remove {0, 1} (the only pair) and add any
        // pair of the four orbitals: C(4,2) = 6 targets, every 2-electron string once.
        let mut targets = Vec::new();
        for_each_double(0b0011, 4, |t, p, q, r, s, _| {
            assert!(p > r && q > s);
            targets.push(t);
        });
        targets.sort_unstable();
        assert_eq!(targets, vec![0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100]);
        // The diagonal term a+_1 a+_0 a_0 a_1 |0011> = |0011> with sign +1.
        for_each_double(0b0011, 4, |t, p, q, r, s, sign| {
            if t == 0b0011 {
                assert_eq!((p, q, r, s, sign), (1, 1, 0, 0, 1.0));
            }
        });
    }
}
