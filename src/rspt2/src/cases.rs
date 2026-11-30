// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The excitation cases of the internally contracted first-order space, labelled by their external structure (inactive
// holes, secondary particles) and named as OpenMolcas does (A to H; B, E, F, G, H split into the combinations
// symmetric (+) and antisymmetric (-) in their two external indices, the singlet and triplet couplings of the pair).
// i, j inactive; a, b secondary; t, u, v active. The functions, normalized so that each case's metric does not depend
// on its external indices:
//
//   A    E_ti E_uv |0>                                                     (1, 0)
//   B+-  (E_ti E_uj +- E_tj E_ui) / sqrt(1 + d_ij) |0>,  i <= j (+), i < j (-)    (2, 0)
//   C    E_at E_uv |0>                                                     (0, 1)
//   D    D1 = E_ai E_tu |0>, D2 = E_ti E_au |0>                            (1, 1)
//   E+-  (E_ti E_aj +- E_tj E_ai) / sqrt(1 + d_ij) |0>                     (2, 1)
//   F+-  (E_at E_bu +- E_bt E_au) / sqrt(1 + d_ab) |0>,  a <= b (+), a < b (-)    (0, 2)
//   G+-  (E_ai E_bt +- E_bi E_at) / sqrt(1 + d_ab) |0>                     (1, 2)
//   H+-  (E_ai E_bj +- E_bi E_aj) / sqrt((1 + d_ab)(1 + d_ij)) |0>         (2, 2)
//
// B and F are symmetric (+) or antisymmetric (-) in their active pair too, so their active indices are t <= u or
// t < u. A case's active basis is the list `labels` gives, in the order of its metric's rows and columns.

/// An excitation case (module comment).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Case {
    A,
    BPlus,
    BMinus,
    C,
    D,
    EPlus,
    EMinus,
    FPlus,
    FMinus,
    GPlus,
    GMinus,
    HPlus,
    HMinus,
}

impl Case {
    /// Every case, in case order.
    pub const ALL: [Case; 13] = [
        Case::A,
        Case::BPlus,
        Case::BMinus,
        Case::C,
        Case::D,
        Case::EPlus,
        Case::EMinus,
        Case::FPlus,
        Case::FMinus,
        Case::GPlus,
        Case::GMinus,
        Case::HPlus,
        Case::HMinus,
    ];

    /// The label of the case's span in the timing report.
    pub fn span_label(self) -> &'static str {
        match self {
            Case::A => "case A",
            Case::BPlus => "case B+",
            Case::BMinus => "case B-",
            Case::C => "case C",
            Case::D => "case D",
            Case::EPlus => "case E+",
            Case::EMinus => "case E-",
            Case::FPlus => "case F+",
            Case::FMinus => "case F-",
            Case::GPlus => "case G+",
            Case::GMinus => "case G-",
            Case::HPlus => "case H+",
            Case::HMinus => "case H-",
        }
    }

    /// OpenMolcas's name, for output.
    pub fn name(self) -> &'static str {
        match self {
            Case::A => "A",
            Case::BPlus => "B+",
            Case::BMinus => "B-",
            Case::C => "C",
            Case::D => "D",
            Case::EPlus => "E+",
            Case::EMinus => "E-",
            Case::FPlus => "F+",
            Case::FMinus => "F-",
            Case::GPlus => "G+",
            Case::GMinus => "G-",
            Case::HPlus => "H+",
            Case::HMinus => "H-",
        }
    }

    /// (inactive holes, secondary particles).
    pub fn external(self) -> (usize, usize) {
        match self {
            Case::A => (1, 0),
            Case::BPlus | Case::BMinus => (2, 0),
            Case::C => (0, 1),
            Case::D => (1, 1),
            Case::EPlus | Case::EMinus => (2, 1),
            Case::FPlus | Case::FMinus => (0, 2),
            Case::GPlus | Case::GMinus => (1, 2),
            Case::HPlus | Case::HMinus => (2, 2),
        }
    }

    /// Whether the case is the antisymmetric (-, triplet) combination of its two external indices.
    pub fn is_minus(self) -> bool {
        matches!(self, Case::BMinus | Case::EMinus | Case::FMinus | Case::GMinus | Case::HMinus)
    }

    /// The active basis over `n` active orbitals, in metric order: A, C `[t, u, v]` with t fastest; D `[d, t, u]`, all
    /// of D1 (d = 0) then D2 (d = 1), t fastest; B, F `[t, u, 0]` with t <= u (+) or t < u (-), u slowest; E, G
    /// `[t, 0, 0]`; H the one function `[0, 0, 0]`.
    pub fn labels(self, n: usize) -> Vec<[usize; 3]> {
        match self {
            Case::A | Case::C => (0..n).flat_map(|v| (0..n).flat_map(move |u| (0..n).map(move |t| [t, u, v]))).collect(),
            Case::D => (0..2).flat_map(|d| (0..n).flat_map(move |u| (0..n).map(move |t| [d, t, u]))).collect(),
            Case::BPlus | Case::FPlus => (0..n).flat_map(|u| (0..=u).map(move |t| [t, u, 0])).collect(),
            Case::BMinus | Case::FMinus => (0..n).flat_map(|u| (0..u).map(move |t| [t, u, 0])).collect(),
            Case::EPlus | Case::EMinus | Case::GPlus | Case::GMinus => (0..n).map(|t| [t, 0, 0]).collect(),
            Case::HPlus | Case::HMinus => vec![[0, 0, 0]],
        }
    }

    /// The external indices `[i, j, a, b]` (numbered within the inactive and the secondary space; unused ones 0) over
    /// `ni` inactive and `ns` secondary orbitals, in the order of the columns of the case's V: A `i`; C `a`; D `(i,
    /// a)`, i fastest; B the pairs i <= j (+) or i < j (-), j slowest; F the pairs of a and b alike; E the pairs ij
    /// fastest, then a; G i fastest, then the pairs ab; H the pairs ij fastest, then the pairs ab. Counted as they are
    /// taken: nothing is allocated.
    pub fn external_sets(self, ni: usize, ns: usize) -> ExternalSets {
        self.external_sets_in(0..self.external_count(ni, ns), ni, ns)
    }

    /// The external sets of the columns `columns` of the case's V, in order (`external_sets` from `columns.start`).
    pub fn external_sets_in(self, columns: std::ops::Range<usize>, ni: usize, ns: usize) -> ExternalSets {
        let next = if columns.is_empty() { [0; 4] } else { self.external_set(columns.start, ni) };
        ExternalSets { case: self, ni, ns, next, remaining: columns.len() }
    }

    /// The external set of column `column` of the case's V over `ni` inactive orbitals: `external_index` inverted.
    pub fn external_set(self, column: usize, ni: usize) -> [usize; 4] {
        let strict = self.is_minus();
        let nij = pair_count(ni, strict);
        match self {
            Case::A => [column, 0, 0, 0],
            Case::C => [0, 0, column, 0],
            Case::D => [column % ni, 0, column / ni, 0],
            Case::BPlus | Case::BMinus => {
                let (i, j) = unpair(column, strict);
                [i, j, 0, 0]
            }
            Case::FPlus | Case::FMinus => {
                let (a, b) = unpair(column, strict);
                [0, 0, a, b]
            }
            Case::EPlus | Case::EMinus => {
                let (i, j) = unpair(column % nij, strict);
                [i, j, column / nij, 0]
            }
            Case::GPlus | Case::GMinus => {
                let (a, b) = unpair(column / ni, strict);
                [column % ni, 0, a, b]
            }
            Case::HPlus | Case::HMinus => {
                let ((i, j), (a, b)) = (unpair(column % nij, strict), unpair(column / nij, strict));
                [i, j, a, b]
            }
        }
    }

    /// The secondary pairs of F, G and H (a <= b, or a < b for -) over `ns` secondary orbitals; their V's columns come
    /// in runs of `columns_per_secondary_pair`, one run per pair, the pairs slowest.
    pub fn secondary_pair_count(self, ns: usize) -> usize {
        debug_assert!(self.external().1 == 2, "{self:?} has no secondary pair");
        pair_count(ns, self.is_minus())
    }

    /// The columns of F's, G's or H's V per secondary pair, over `ni` inactive orbitals: 1, ni, the inactive pairs.
    pub fn columns_per_secondary_pair(self, ni: usize) -> usize {
        match self.external().0 {
            0 => 1,
            1 => ni,
            _ => pair_count(ni, self.is_minus()),
        }
    }

    /// `external_sets(ni, ns)` as a list (tests and one-shot setup).
    pub fn externals(self, ni: usize, ns: usize) -> Vec<[usize; 4]> {
        self.external_sets(ni, ns).collect()
    }

    /// The column of the external set `[i, j, a, b]` in the case's V (`external_sets` order) over `ni` inactive
    /// orbitals (the secondary indices are the slowest, so their count does not enter); a pair given in its order (i <=
    /// j, or i < j for -; a and b alike).
    pub fn external_index(self, [i, j, a, b]: [usize; 4], ni: usize) -> usize {
        let strict = self.is_minus();
        let pair = |p: usize, q: usize| {
            debug_assert!(if strict { p < q } else { p <= q }, "{self:?}: pair ({p}, {q}) out of order");
            if strict { q * (q - 1) / 2 + p } else { q * (q + 1) / 2 + p }
        };
        match self {
            Case::A => i,
            Case::C => a,
            Case::D => i + ni * a,
            Case::BPlus | Case::BMinus => pair(i, j),
            Case::FPlus | Case::FMinus => pair(a, b),
            Case::EPlus | Case::EMinus => pair(i, j) + pair_count(ni, strict) * a,
            Case::GPlus | Case::GMinus => i + ni * pair(a, b),
            Case::HPlus | Case::HMinus => pair(i, j) + pair_count(ni, strict) * pair(a, b),
        }
    }
}

/// A case's external sets in the order of its V's columns (`Case::external_sets`).
#[derive(Debug, Clone)]
pub struct ExternalSets {
    case: Case,
    ni: usize,
    ns: usize,
    next: [usize; 4],
    remaining: usize,
}

impl Iterator for ExternalSets {
    type Item = [usize; 4];

    fn next(&mut self) -> Option<[usize; 4]> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let current = self.next;
        let strict = self.case.is_minus();
        let [i, j, a, b] = &mut self.next;
        // The pair (p, q) one on, p fastest; whether it ran past the last pair of n indices (then back to the first).
        let step_pair = |p: &mut usize, q: &mut usize, n: usize| -> bool {
            *p += 1;
            if *p < if strict { *q } else { *q + 1 } {
                return false;
            }
            *p = 0;
            *q += 1;
            if *q < n {
                return false;
            }
            *q = if strict { 1 } else { 0 };
            true
        };
        let step = |p: &mut usize, n: usize| -> bool {
            *p += 1;
            if *p < n {
                return false;
            }
            *p = 0;
            true
        };
        match self.case {
            Case::A => _ = step(i, self.ni),
            Case::C => _ = step(a, self.ns),
            Case::D => _ = step(i, self.ni) && step(a, self.ns),
            Case::BPlus | Case::BMinus => _ = step_pair(i, j, self.ni),
            Case::FPlus | Case::FMinus => _ = step_pair(a, b, self.ns),
            Case::EPlus | Case::EMinus => _ = step_pair(i, j, self.ni) && step(a, self.ns),
            Case::GPlus | Case::GMinus => _ = step(i, self.ni) && step_pair(a, b, self.ns),
            Case::HPlus | Case::HMinus => _ = step_pair(i, j, self.ni) && step_pair(a, b, self.ns),
        }
        Some(current)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for ExternalSets {}

impl Case {
    /// `labels(n).len()` without the list: for memory plans.
    pub fn label_count(self, n: usize) -> usize {
        match self {
            Case::A | Case::C => n * n * n,
            Case::D => 2 * n * n,
            Case::BPlus | Case::FPlus => pair_count(n, false),
            Case::BMinus | Case::FMinus => pair_count(n, true),
            Case::EPlus | Case::EMinus | Case::GPlus | Case::GMinus => n,
            Case::HPlus | Case::HMinus => 1,
        }
    }

    /// `externals(ni, ns).len()` without the list: for memory plans.
    pub fn external_count(self, ni: usize, ns: usize) -> usize {
        let strict = self.is_minus();
        let (ij, ab) = (pair_count(ni, strict), pair_count(ns, strict));
        match self {
            Case::A => ni,
            Case::C => ns,
            Case::D => ni * ns,
            Case::BPlus | Case::BMinus => ij,
            Case::FPlus | Case::FMinus => ab,
            Case::EPlus | Case::EMinus => ns * ij,
            Case::GPlus | Case::GMinus => ni * ab,
            Case::HPlus | Case::HMinus => ij * ab,
        }
    }
}

impl Case {
    /// The + case of a pair case (B, E, F, G, H), the case itself otherwise: the class's case whose external sets
    /// include the other's.
    pub fn plus(self) -> Case {
        match self {
            Case::BMinus => Case::BPlus,
            Case::EMinus => Case::EPlus,
            Case::FMinus => Case::FPlus,
            Case::GMinus => Case::GPlus,
            Case::HMinus => Case::HPlus,
            other => other,
        }
    }

    /// The groups of the case's external sets: those sharing its slowest external indices (A: i; C, D, E: a; B: j; F,
    /// G, H: the secondary pair), numbered as the + case's, so that a group of a pair case holds a set of the - case
    /// exactly when it holds the + case's set of the same indices (a group of the - case may be empty: j = 0, a = b).
    /// How many over `ni` inactive and `ns` secondary orbitals.
    pub fn group_count(self, ni: usize, ns: usize) -> usize {
        match self.external() {
            (1, 0) | (2, 0) => ni,
            (_, 2) => pair_count(ns, false),
            _ => ns,
        }
    }

    /// The columns of the case's V in group `g` (`group_count`) over `ni` inactive orbitals: contiguous, and in column
    /// order from group to group.
    pub fn group_columns(self, g: usize, ni: usize) -> std::ops::Range<usize> {
        let strict = self.is_minus();
        let run = |length: usize| g * length..(g + 1) * length;
        match self {
            Case::A | Case::C => g..g + 1,
            Case::D => run(ni),
            Case::BPlus | Case::BMinus => {
                let start = pair_count(g, strict);
                start..start + if strict { g } else { g + 1 }
            }
            Case::EPlus | Case::EMinus => run(pair_count(ni, strict)),
            Case::FPlus | Case::FMinus | Case::GPlus | Case::GMinus | Case::HPlus | Case::HMinus => {
                let per = self.columns_per_secondary_pair(ni);
                if !strict {
                    return run(per);
                }
                // The - pairs before (a, b), and none of its own on the diagonal.
                let (a, b) = unpair(g, false);
                let pair = pair_count(b, true) + a;
                pair * per..(pair + usize::from(a < b)) * per
            }
        }
    }

    /// The columns of the case's V in the run of groups `groups` (`group_columns`).
    pub fn columns_of_groups(self, groups: &std::ops::Range<usize>, ni: usize) -> std::ops::Range<usize> {
        if groups.is_empty() {
            return 0..0;
        }
        self.group_columns(groups.start, ni).start..self.group_columns(groups.end - 1, ni).end
    }

    /// The run of the class's groups that `rank` of `ranks` takes over `ni` inactive and `ns` secondary orbitals, the
    /// same for the class's + and - cases and for every class with two secondary indices (F, G, H: the same secondary
    /// pairs to a rank): contiguous, in order, an even share of the groups, or for B (whose groups differ in size) of
    /// the + case's columns as near as the groups allow.
    pub fn rank_groups(self, ni: usize, ns: usize, rank: usize, ranks: usize) -> std::ops::Range<usize> {
        let plus = self.plus();
        let groups = plus.group_count(ni, ns);
        let bound = |r: usize| -> usize {
            if plus != Case::BPlus {
                return groups * r / ranks;
            }
            let target = plus.external_count(ni, ns) * r / ranks;
            let (mut low, mut high) = (0, groups);
            while low < high {
                let middle = (low + high) / 2;
                if plus.group_columns(middle, ni).start < target { low = middle + 1 } else { high = middle }
            }
            low
        };
        bound(rank)..bound(rank + 1)
    }
}

/// The pairs (p, q) of `n` indices with p <= q (or p < q when `strict`), q slowest: how many.
fn pair_count(n: usize, strict: bool) -> usize {
    if strict { n * n.saturating_sub(1) / 2 } else { n * (n + 1) / 2 }
}

/// The pair (p, q) at position `index` among the pairs with p <= q (or p < q when `strict`), q slowest.
fn unpair(index: usize, strict: bool) -> (usize, usize) {
    let before = |q: usize| if strict { q * q.saturating_sub(1) / 2 } else { q * (q + 1) / 2 };
    // q from the square root, then corrected for its rounding.
    let mut q = ((2 * index) as f64).sqrt() as usize;
    while before(q + 1) <= index {
        q += 1;
    }
    while before(q) > index {
        q -= 1;
    }
    (index - before(q), q)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_counts_are_the_lengths_of_the_lists() {
        for case in Case::ALL {
            for n in 0..5 {
                assert_eq!(case.label_count(n), case.labels(n).len(), "{case:?}, {n} active");
            }
            for (ni, ns) in [(0, 0), (1, 0), (0, 3), (1, 1), (3, 4), (5, 2)] {
                assert_eq!(case.external_count(ni, ns), case.externals(ni, ns).len(), "{case:?}, {ni} inactive, {ns} secondary");
            }
        }
    }

    /// The groups: each case's columns run through its groups in order, contiguous and complete; and a - case's group
    /// holds exactly the sets of the + case's group of the same number that the - case has.
    #[test]
    fn the_groups_cover_the_columns_and_match_between_the_signs() {
        for case in Case::ALL {
            for (ni, ns) in [(0, 0), (1, 0), (0, 3), (1, 1), (2, 2), (3, 4), (5, 2), (4, 7)] {
                let groups = case.plus().group_count(ni, ns);
                assert_eq!(case.group_count(ni, ns), groups, "{case:?}");
                let mut next = 0;
                for g in 0..groups {
                    let columns = case.group_columns(g, ni);
                    assert_eq!(columns.start, next, "{case:?}, {ni} inactive, {ns} secondary, group {g}");
                    next = columns.end;
                    let plus: Vec<[usize; 4]> = case.plus().external_sets_in(case.plus().group_columns(g, ni), ni, ns).collect();
                    let ours: Vec<[usize; 4]> = case.external_sets_in(columns, ni, ns).collect();
                    let expected: Vec<[usize; 4]> = plus.into_iter().filter(|set| case.externals(ni, ns).contains(set)).collect();
                    assert_eq!(ours, expected, "{case:?}, {ni} inactive, {ns} secondary, group {g}");
                }
                assert_eq!(next, case.external_count(ni, ns), "{case:?}, {ni} inactive, {ns} secondary: every column");
            }
        }
    }

    /// The ranks' runs of groups partition every class's groups in order, the same runs for F, G and H, and B's shares
    /// of its + columns are within one group's size of even.
    #[test]
    fn the_ranks_share_the_groups() {
        for (ni, ns) in [(0, 0), (1, 1), (3, 4), (5, 2), (4, 7), (9, 3)] {
            for ranks in 1..=6 {
                for case in Case::ALL {
                    let runs: Vec<_> = (0..ranks).map(|r| case.rank_groups(ni, ns, r, ranks)).collect();
                    let mut next = 0;
                    for run in &runs {
                        assert_eq!(run.start, next, "{case:?}, {ni} inactive, {ns} secondary, {ranks} ranks");
                        next = run.end;
                    }
                    assert_eq!(next, case.group_count(ni, ns), "{case:?}: every group");
                    if case.external().1 == 2 {
                        assert_eq!(runs, (0..ranks).map(|r| Case::HPlus.rank_groups(ni, ns, r, ranks)).collect::<Vec<_>>(), "{case:?}: H's runs");
                    }
                    if case == Case::BPlus && ni > 0 {
                        let even = case.external_count(ni, ns) as f64 / ranks as f64;
                        for run in &runs {
                            let columns = case.columns_of_groups(run, ni).len() as f64;
                            assert!((columns - even).abs() <= ni as f64, "B+: {columns} columns against {even}");
                        }
                    }
                }
            }
        }
    }

    /// The external sets against the nested loops of their definition (each pair p <= q, or p < q for -, q slowest),
    /// `external_index` and `external_set` against their position, the sets from every column on, and the runs per
    /// secondary pair.
    #[test]
    fn the_external_sets_are_in_column_order_and_indexed_by_arithmetic() {
        let pairs = |n: usize, strict: bool| -> Vec<(usize, usize)> { (0..n).flat_map(|q| (0..if strict { q } else { q + 1 }).map(move |p| (p, q))).collect() };
        for case in Case::ALL {
            for (ni, ns) in [(0, 0), (1, 0), (0, 3), (1, 1), (2, 2), (3, 4), (5, 2), (4, 7)] {
                let (ij, ab) = (pairs(ni, case.is_minus()), pairs(ns, case.is_minus()));
                let expected: Vec<[usize; 4]> = match case {
                    Case::A => (0..ni).map(|i| [i, 0, 0, 0]).collect(),
                    Case::C => (0..ns).map(|a| [0, 0, a, 0]).collect(),
                    Case::D => (0..ns).flat_map(|a| (0..ni).map(move |i| [i, 0, a, 0])).collect(),
                    Case::BPlus | Case::BMinus => ij.iter().map(|&(i, j)| [i, j, 0, 0]).collect(),
                    Case::FPlus | Case::FMinus => ab.iter().map(|&(a, b)| [0, 0, a, b]).collect(),
                    Case::EPlus | Case::EMinus => (0..ns).flat_map(|a| ij.iter().map(move |&(i, j)| [i, j, a, 0])).collect(),
                    Case::GPlus | Case::GMinus => ab.iter().flat_map(|&(a, b)| (0..ni).map(move |i| [i, 0, a, b])).collect(),
                    Case::HPlus | Case::HMinus => ab.iter().flat_map(|&(a, b)| ij.iter().map(move |&(i, j)| [i, j, a, b])).collect(),
                };
                assert_eq!(case.externals(ni, ns), expected, "{case:?}, {ni} inactive, {ns} secondary");
                for (k, &set) in expected.iter().enumerate() {
                    assert_eq!(case.external_index(set, ni), k, "{case:?}, {ni} inactive, {ns} secondary, {set:?}");
                    assert_eq!(case.external_set(k, ni), set, "{case:?}, {ni} inactive, {ns} secondary, column {k}");
                }
                // From any column on: the rest of the list.
                for start in 0..=expected.len() {
                    let rest: Vec<[usize; 4]> = case.external_sets_in(start..expected.len(), ni, ns).collect();
                    assert_eq!(rest, expected[start..], "{case:?}, {ni} inactive, {ns} secondary, from column {start}");
                }
                if case.external().1 == 2 {
                    assert_eq!(case.secondary_pair_count(ns) * case.columns_per_secondary_pair(ni), expected.len(), "{case:?}");
                }
            }
        }
    }
}
