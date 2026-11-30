// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Determinant-to-CSF tables: the spin couplings of a configuration's open shells. A configuration
// with `open` singly occupied orbitals has, at a given M_s, one determinant per way of choosing
// which open shells hold alpha electrons (a "pattern"), and f(open, S) CSFs of spin S. The matrix
// between them depends only on (open, S, M_s), not on the orbitals or on which orbitals are doubly
// occupied, so one table serves every configuration with that many open shells.
//
// The CSFs are genealogical (Yamanouchi-Kotani): the open shells are coupled one at a time, in
// orbital order, each step raising or lowering the intermediate spin by 1/2 (a "branching path"
// from 0 to S that never goes below 0). A CSF's coefficient on a pattern is the product of the
// Clebsch-Gordan coefficients <S' M'; 1/2 m | S'' M''> along its path, with the Condon-Shortley
// phase; R. Pauncz, *Spin Eigenfunctions* (Plenum, 1979), ch. 3; T. Helgaker, P. Jørgensen and
// J. Olsen, *Molecular Electronic-Structure Theory* (Wiley, 2000), section 2.6. That phase fixes
// every CSF's sign and makes the CSFs of one path at different M_s the components of one spin
// multiplet: S_- takes the M_s component to sqrt(S(S+1) - M_s(M_s - 1)) times the M_s - 1 one.
// The closed-shell configuration (no open shells) has the single CSF 1.
//
// These are spin functions only. The fermion sign of a determinant (from the order of the creation
// operators) belongs to the conversion, which knows the orbitals; it is not in the tables.
//
// Each table also keeps, per CSF, the expectation values <P_ij> of the spin permutations of every
// pair of open shells i < j. With the Dirac identity they give the exact CSF diagonal of H from a
// determinant's: within a configuration only the open-shell exchange depends on the spins, as
// -sum_{i<j} K_ij P_ij, and P_ij is 1 between equal spins of a determinant.
//
// Orders, both fixed here:
// - patterns: bit k set when open shell k (counted in orbital order) holds alpha, in ascending
//   value of the bit mask (colexicographic order of the alpha open shells; `pattern_index`);
// - CSFs: paths as bit masks (bit k set when step k raises the spin), in ascending value.
//
// A table is dense, f(open, S) x C(open, open/2 + M_s) values: for a singlet with 16 open shells
// about 147 MB, with 18 about 1.9 GB, so its size is reported.

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};

/// The most open shells a table is built for: patterns and paths are bit masks.
pub const MAX_OPEN: usize = 63;

/// The binomial coefficient C(n, k) (0 when k > n).
fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (0..k).fold(1, |c, i| c * (n - i) / (i + 1))
}

/// How many alpha electrons `open` open shells hold at `2 M_s = two_ms`, if any.
fn alpha_count(open: usize, two_ms: i64) -> Option<usize> {
    let twice = open as i64 + two_ms;
    (twice >= 0 && twice % 2 == 0 && twice / 2 <= open as i64).then_some((twice / 2) as usize)
}

/// The number of CSFs of spin `2S = two_s` from `open` open shells:
/// f(open, S) = C(open, open/2 - S) - C(open, open/2 - S - 1).
pub fn csf_count(open: usize, two_s: usize) -> usize {
    if two_s > open || (open - two_s) % 2 != 0 {
        return 0;
    }
    let down = (open - two_s) / 2; // steps that lower the spin
    binomial(open, down) - if down > 0 { binomial(open, down - 1) } else { 0 }
}

/// The number of patterns (determinants) of `open` open shells at `2 M_s = two_ms`.
pub fn pattern_count(open: usize, two_ms: i64) -> usize {
    alpha_count(open, two_ms).map_or(0, |n_alpha| binomial(open, n_alpha))
}

/// Every pattern of `open` open shells with `n_alpha` of them alpha, in ascending order (equally:
/// every `n_alpha`-subset of `open` bits).
pub fn masks(open: usize, n_alpha: usize) -> impl Iterator<Item = u64> {
    let first: u64 = if n_alpha == 0 { 0 } else { u64::MAX >> (64 - n_alpha) };
    let count = binomial(open, n_alpha);
    // Gosper's hack: the next larger integer with the same number of set bits.
    std::iter::successors(Some(first), |&x| {
        if x == 0 {
            return None;
        }
        let low = x & x.wrapping_neg();
        let ripple = x + low;
        Some((((ripple ^ x) >> 2) / low) | ripple)
    })
    .take(count)
}

/// The position of `pattern` among the patterns with as many alpha open shells, in the order of
/// the tables' rows: the colexicographic rank, sum over the set bits c_0 < c_1 < ... of C(c_i, i+1).
pub fn pattern_index(pattern: u64) -> usize {
    let mut rest = pattern;
    let mut rank = 0;
    let mut i = 0;
    while rest != 0 {
        let c = rest.trailing_zeros() as usize;
        rank += binomial(c, i + 1);
        rest &= rest - 1;
        i += 1;
    }
    rank
}

/// Whether `path` (bit k set when step k raises the spin) stays at spin >= 0 throughout.
fn is_branching_path(path: u64, open: usize) -> bool {
    let mut two_s = 0i64;
    for k in 0..open {
        two_s += if path >> k & 1 == 1 { 1 } else { -1 };
        if two_s < 0 {
            return false;
        }
    }
    true
}

/// The coefficient of the CSF of `path` on the determinant `pattern`: the product of the
/// Clebsch-Gordan coefficients along the path, zero as soon as an intermediate |M| exceeds its spin.
fn coefficient(path: u64, pattern: u64, open: usize) -> f64 {
    let (mut two_s, mut two_m) = (0i64, 0i64); // the intermediate spin and its projection, doubled
    let mut value = 1.0;
    for k in 0..open {
        let up = path >> k & 1 == 1;
        let alpha = pattern >> k & 1 == 1;
        let (two_s_new, two_m_new) = (two_s + if up { 1 } else { -1 }, two_m + if alpha { 1 } else { -1 });
        if two_m_new.abs() > two_s_new {
            return 0.0;
        }
        // <S M - m; 1/2 m | S +- 1/2, M> with S = two_s/2 and M = two_m_new/2, Condon-Shortley.
        let denominator = (2 * (two_s + 1)) as f64;
        let plus = ((two_s + two_m_new + 1) as f64 / denominator).sqrt();
        let minus = ((two_s - two_m_new + 1) as f64 / denominator).sqrt();
        value *= match (up, alpha) {
            (true, true) => plus,
            (true, false) => minus,
            (false, true) => -minus,
            (false, false) => plus,
        };
        if value == 0.0 {
            return 0.0;
        }
        (two_s, two_m) = (two_s_new, two_m_new);
    }
    value
}

/// The index of the open-shell pair i < j among all pairs, in the order of `CsfTable::exchange`.
#[inline]
pub fn pair_index(i: usize, j: usize) -> usize {
    debug_assert!(i < j);
    j * (j - 1) / 2 + i
}

/// The determinant-to-CSF table of one (open shells, S, M_s): a `patterns x CSFs` matrix, column j
/// the CSF of the j-th branching path expanded in the patterns. Its columns are orthonormal; with the
/// tables of every S >= |M_s| beside it, it is a square orthogonal matrix.
pub struct CsfTable {
    open: usize,
    two_s: usize,
    two_ms: i64,
    coefficients: Matrix<f64>,
    /// The patterns of the rows, in order.
    patterns: Vec<u64>,
    /// Per CSF (slowest), `<P_ij>` for every open-shell pair i < j at `pair_index(i, j)`.
    exchange: Vec<f64>,
}

impl CsfTable {
    /// The table for `open` open shells coupled to spin `2S = two_s`, in the `2 M_s = two_ms`
    /// determinants.
    pub fn new(open: usize, two_s: usize, two_ms: i64) -> Result<CsfTable, String> {
        if open > MAX_OPEN {
            return Err(format!("{open} open shells; at most {MAX_OPEN} are supported"));
        }
        if two_s > open || (open - two_s) % 2 != 0 {
            return Err(format!("{open} open shells cannot couple to 2S = {two_s}"));
        }
        if two_ms.abs() > two_s as i64 || (two_s as i64 - two_ms) % 2 != 0 {
            return Err(format!("2M_s = {two_ms} is not a component of 2S = {two_s}"));
        }
        let n_alpha = alpha_count(open, two_ms).expect("M_s checked against S above");
        let n_up = (open + two_s) / 2;
        let n_patterns = binomial(open, n_alpha);
        let n_csfs = csf_count(open, two_s);
        let mut coefficients = Matrix::<f64>::new(n_patterns, n_csfs);
        let data = coefficients.get_data_mut();
        let paths = masks(open, n_up).filter(|&p| is_branching_path(p, open));
        for (column, path) in data.chunks_exact_mut(n_patterns.max(1)).zip(paths) {
            for (value, pattern) in column.iter_mut().zip(masks(open, n_alpha)) {
                *value = coefficient(path, pattern, open);
            }
        }
        let patterns: Vec<u64> = masks(open, n_alpha).collect();
        let n_pairs = open * open.saturating_sub(1) / 2;
        let mut exchange = vec![0.0; n_csfs * n_pairs];
        for (k, values) in exchange.chunks_exact_mut(n_pairs.max(1)).take(n_csfs).enumerate() {
            let c = &coefficients.get_data()[k * n_patterns..(k + 1) * n_patterns];
            for (row, &pattern) in patterns.iter().enumerate() {
                for j in 1..open {
                    for i in 0..j {
                        // P_ij keeps equal spins and swaps opposite ones.
                        let swapped = if (pattern >> i & 1) == (pattern >> j & 1) { row } else { pattern_index(pattern ^ (1 << i) ^ (1 << j)) };
                        values[pair_index(i, j)] += c[row] * c[swapped];
                    }
                }
            }
        }
        Ok(CsfTable { open, two_s, two_ms, coefficients, patterns, exchange })
    }

    /// The coupling path of each CSF (column), in order: bit k set when the k-th open shell raises the intermediate
    /// spin. Recomputed (for labels; not stored).
    pub fn paths(&self) -> Vec<u64> {
        masks(self.open, (self.open + self.two_s) / 2).filter(|&p| is_branching_path(p, self.open)).collect()
    }

    /// The number of open shells.
    pub fn open(&self) -> usize {
        self.open
    }

    /// The spin, `2S`.
    pub fn two_s(&self) -> usize {
        self.two_s
    }

    /// The sector, `2 M_s`.
    pub fn two_ms(&self) -> i64 {
        self.two_ms
    }

    /// The number of patterns (rows).
    pub fn n_patterns(&self) -> usize {
        self.coefficients.rows()
    }

    /// The number of CSFs (columns).
    pub fn n_csfs(&self) -> usize {
        self.coefficients.cols()
    }

    /// `patterns x CSFs`, column-major: CSF j is the contiguous column j.
    pub fn coefficients(&self) -> &Matrix<f64> {
        &self.coefficients
    }

    /// The pattern of each row.
    pub fn patterns(&self) -> &[u64] {
        &self.patterns
    }

    /// `<P_ij>` of CSF `k` for every open-shell pair, at `pair_index(i, j)`.
    pub fn exchange(&self, k: usize) -> &[f64] {
        let n_pairs = self.open * self.open.saturating_sub(1) / 2;
        &self.exchange[k * n_pairs..(k + 1) * n_pairs]
    }

    /// Bytes held, for the engine's memory report.
    pub fn memory_bytes(&self) -> usize {
        (self.n_patterns() * self.n_csfs() + self.exchange.len()) * std::mem::size_of::<f64>() + self.patterns.len() * std::mem::size_of::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Element (i, j) of a column-major `rows x cols` matrix's data.
    fn at(table: &CsfTable, i: usize, j: usize) -> f64 {
        table.coefficients().get_data()[i + j * table.n_patterns()]
    }

    fn column(table: &CsfTable, j: usize) -> Vec<f64> {
        (0..table.n_patterns()).map(|i| at(table, i, j)).collect()
    }

    /// Every (open, 2S, 2M_s) with open <= `max_open`.
    fn cases(max_open: usize) -> Vec<(usize, usize, i64)> {
        let mut out = Vec::new();
        for open in 0..=max_open {
            for two_s in (open % 2..=open).step_by(2) {
                for two_ms in (-(two_s as i64)..=two_s as i64).step_by(2) {
                    out.push((open, two_s, two_ms));
                }
            }
        }
        out
    }

    /// S² on the patterns of `open` open shells with `n_alpha` alpha, built independently of the
    /// coupling: S² = 3/4 open + 2 sum_{i<j} s_i.s_j, where s_i.s_j is m_i m_j on the diagonal and
    /// swaps antiparallel spins i and j with coefficient 1/2.
    fn s2_matrix(open: usize, n_alpha: usize) -> Vec<Vec<f64>> {
        let patterns: Vec<u64> = masks(open, n_alpha).collect();
        let d = patterns.len();
        let mut s2 = vec![vec![0.0; d]; d];
        for (col, &p) in patterns.iter().enumerate() {
            let m = |k: usize| if p >> k & 1 == 1 { 0.5 } else { -0.5 };
            s2[col][col] += 0.75 * open as f64;
            for i in 0..open {
                for j in i + 1..open {
                    s2[col][col] += 2.0 * m(i) * m(j);
                    if (p >> i & 1) != (p >> j & 1) {
                        let swapped = p ^ (1 << i) ^ (1 << j);
                        s2[pattern_index(swapped)][col] += 1.0;
                    }
                }
            }
        }
        s2
    }

    #[test]
    fn patterns_are_indexed_in_ascending_order() {
        for open in 0..=10 {
            for n_alpha in 0..=open {
                let all: Vec<u64> = masks(open, n_alpha).collect();
                assert_eq!(all.len(), binomial(open, n_alpha));
                for (k, &p) in all.iter().enumerate() {
                    assert_eq!(p.count_ones() as usize, n_alpha);
                    assert!(p < 1 << open);
                    assert_eq!(pattern_index(p), k, "pattern {p:b} of {open} open shells");
                }
                assert!(all.windows(2).all(|w| w[0] < w[1]));
            }
        }
    }

    #[test]
    fn csf_counts_follow_the_branching_diagram() {
        for (open, two_s, two_ms) in cases(12) {
            let n_up = (open + two_s) / 2;
            let paths = masks(open, n_up).filter(|&p| is_branching_path(p, open)).count();
            assert_eq!(csf_count(open, two_s), paths, "open {open}, 2S {two_s}");
            let table = CsfTable::new(open, two_s, two_ms).unwrap();
            assert_eq!((table.n_patterns(), table.n_csfs()), (pattern_count(open, two_ms), paths));
        }
        // Every determinant of a sector is accounted for by the spins it contains.
        for open in 0..=12 {
            for two_ms in (-(open as i64)..=open as i64).step_by(2) {
                let total: usize = (two_ms.unsigned_abs() as usize..=open).step_by(2).map(|two_s| csf_count(open, two_s)).sum();
                assert_eq!(total, pattern_count(open, two_ms));
            }
        }
        assert_eq!(csf_count(16, 0), 1430);
        assert_eq!(pattern_count(16, 0), 12870);
    }

    #[test]
    fn the_tables_of_one_sector_form_an_orthogonal_matrix() {
        for open in 0..=8 {
            for two_ms in (-(open as i64)..=open as i64).step_by(2) {
                let tables: Vec<CsfTable> = (two_ms.unsigned_abs() as usize..=open).step_by(2).map(|two_s| CsfTable::new(open, two_s, two_ms).unwrap()).collect();
                let columns: Vec<Vec<f64>> = tables.iter().flat_map(|t| (0..t.n_csfs()).map(move |j| column(t, j))).collect();
                assert_eq!(columns.len(), pattern_count(open, two_ms));
                for (a, u) in columns.iter().enumerate() {
                    for (b, v) in columns.iter().enumerate() {
                        let dot: f64 = u.iter().zip(v).map(|(x, y)| x * y).sum();
                        let expected = if a == b { 1.0 } else { 0.0 };
                        assert!((dot - expected).abs() < 1e-12, "open {open}, 2M_s {two_ms}: <{a}|{b}> = {dot}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_csf_is_an_eigenfunction_of_s2() {
        for (open, two_s, two_ms) in cases(9) {
            let table = CsfTable::new(open, two_s, two_ms).unwrap();
            let s2 = s2_matrix(open, alpha_count(open, two_ms).unwrap());
            let s = two_s as f64 / 2.0;
            for j in 0..table.n_csfs() {
                let c = column(&table, j);
                for (i, row) in s2.iter().enumerate() {
                    let applied: f64 = row.iter().zip(&c).map(|(a, b)| a * b).sum();
                    assert!((applied - s * (s + 1.0) * c[i]).abs() < 1e-12, "open {open}, 2S {two_s}, 2M_s {two_ms}, CSF {j}");
                }
            }
        }
    }

    #[test]
    fn lowering_the_spin_steps_through_one_multiplet() {
        // S_- (each alpha open shell turned beta, coefficient 1) on the M_s component of a path's
        // CSF gives sqrt(S(S+1) - M_s(M_s - 1)) times its M_s - 1 component: the phase convention
        // is the same at every M_s.
        for (open, two_s, two_ms) in cases(9) {
            if two_ms == -(two_s as i64) {
                continue;
            }
            let upper = CsfTable::new(open, two_s, two_ms).unwrap();
            let lower = CsfTable::new(open, two_s, two_ms - 2).unwrap();
            let (s, m) = (two_s as f64 / 2.0, two_ms as f64 / 2.0);
            let factor = (s * (s + 1.0) - m * (m - 1.0)).sqrt();
            let n_alpha = alpha_count(open, two_ms).unwrap();
            for j in 0..upper.n_csfs() {
                let mut lowered = vec![0.0; lower.n_patterns()];
                for (i, p) in masks(open, n_alpha).enumerate() {
                    for k in (0..open).filter(|k| p >> k & 1 == 1) {
                        lowered[pattern_index(p ^ (1 << k))] += at(&upper, i, j);
                    }
                }
                for (i, value) in lowered.iter().enumerate() {
                    assert!((value - factor * at(&lower, i, j)).abs() < 1e-12, "open {open}, 2S {two_s}, 2M_s {two_ms}, CSF {j}");
                }
            }
        }
    }

    #[test]
    fn the_phase_convention_on_small_cases() {
        // Closed shell: one CSF, the determinant itself.
        let closed = CsfTable::new(0, 0, 0).unwrap();
        assert_eq!((closed.n_patterns(), closed.n_csfs(), at(&closed, 0, 0)), (1, 1, 1.0));
        // One open shell: the doublet is the determinant, at either M_s.
        for two_ms in [1, -1] {
            let doublet = CsfTable::new(1, 1, two_ms).unwrap();
            assert_eq!((doublet.n_patterns(), doublet.n_csfs(), at(&doublet, 0, 0)), (1, 1, 1.0));
        }
        // Two open shells at M_s = 0: patterns 0b01 (shell 0 alpha, shell 1 beta) then 0b10. The
        // singlet is (ab - ba)/sqrt 2 and the triplet (ab + ba)/sqrt 2.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let singlet = CsfTable::new(2, 0, 0).unwrap();
        assert!((at(&singlet, 0, 0) - h).abs() < 1e-15 && (at(&singlet, 1, 0) + h).abs() < 1e-15);
        let triplet = CsfTable::new(2, 2, 0).unwrap();
        assert!((at(&triplet, 0, 0) - h).abs() < 1e-15 && (at(&triplet, 1, 0) - h).abs() < 1e-15);
        // High spin at M_s = S: every open shell alpha, coefficient 1.
        let quintet = CsfTable::new(4, 4, 4).unwrap();
        assert_eq!((quintet.n_patterns(), quintet.n_csfs(), at(&quintet, 0, 0)), (1, 1, 1.0));
    }

    #[test]
    fn spin_permutations_add_up_to_s2() {
        // Dirac: sum_{i<j} P_ij = S^2 + open (open - 4) / 4, for every CSF.
        for (open, two_s, two_ms) in cases(10) {
            let table = CsfTable::new(open, two_s, two_ms).unwrap();
            let s = two_s as f64 / 2.0;
            let expected = s * (s + 1.0) + (open as f64) * (open as f64 - 4.0) / 4.0;
            for k in 0..table.n_csfs() {
                let sum: f64 = table.exchange(k).iter().sum();
                assert!((sum - expected).abs() < 1e-12, "open {open}, 2S {two_s}, 2M_s {two_ms}, CSF {k}: {sum} vs {expected}");
            }
        }
        // Two open shells: the singlet is antisymmetric in its spins, the triplet symmetric.
        assert!((CsfTable::new(2, 0, 0).unwrap().exchange(0)[0] + 1.0).abs() < 1e-15);
        assert!((CsfTable::new(2, 2, 0).unwrap().exchange(0)[0] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn impossible_tables_are_refused() {
        assert!(CsfTable::new(3, 0, 0).is_err(), "odd open shells cannot make a singlet");
        assert!(CsfTable::new(2, 4, 0).is_err(), "spin above open/2");
        assert!(CsfTable::new(4, 2, 4).is_err(), "M_s above S");
        assert!(CsfTable::new(4, 2, -4).is_err(), "M_s below -S");
        assert!(CsfTable::new(4, 2, 1).is_err(), "M_s of the wrong parity");
        assert!(CsfTable::new(64, 0, 0).is_err(), "too many open shells");
    }

    #[test]
    fn the_size_is_reported() {
        let table = CsfTable::new(6, 0, 0).unwrap();
        assert_eq!((table.open(), table.two_s(), table.two_ms()), (6, 0, 0));
        assert_eq!(table.patterns().len(), 20);
        assert_eq!(table.memory_bytes(), (5 * 20 + 5 * 15) * 8 + 20 * 8);
    }
}
