// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Configurations: spatial occupations, as a mask of doubly occupied orbitals and a mask of singly
// occupied ("open") ones. A configuration's determinants at a given M_s are its open shells' spin
// patterns (tables.rs); the GAS limits count electrons per space, so they keep or drop a whole
// configuration, and every determinant of a kept one is in the determinant engine's space.
//
// A CSF is written in orbital order: for each occupied orbital in ascending order, a+_pα a+_pβ if
// doubly occupied, a+_p with the pattern's spin if open, with the spin function of the open shells
// from the table. In that order the spin operators act on the open shells alone, with no fermion
// signs (S_+ = sum_p a+_pα a_pβ only replaces a creator in place), which is why the tables are pure
// spin functions. The determinant engine writes a determinant as all alpha creators, then all beta
// creators, each ascending. Taking the orbital-ordered product to that order moves every alpha
// creator past the beta creators before it, which gives the sign
// (-1)^(number of pairs: beta electron in orbital p, alpha electron in orbital q > p).

use crate::CiSpace;

use super::tables::masks;

/// A configuration: its doubly occupied and its open orbitals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Configuration {
    /// The doubly occupied orbitals, bit p for orbital p.
    pub doubly: u64,
    /// The singly occupied (open) orbitals, bit p for orbital p.
    pub open: u64,
}

/// `bits` (its low `mask.count_ones()` bits) spread onto the set bits of `mask`, lowest first.
#[inline]
pub fn deposit(bits: u64, mask: u64) -> u64 {
    let (mut out, mut rest, mut k) = (0u64, mask, 0);
    while rest != 0 {
        let low = rest & rest.wrapping_neg();
        if bits >> k & 1 == 1 {
            out |= low;
        }
        rest ^= low;
        k += 1;
    }
    out
}

impl Configuration {
    /// The determinant of `pattern` (bit k set when the k-th open shell, ascending, is alpha): its
    /// alpha and beta strings, and the sign that takes the orbital-ordered CSF product to the
    /// engine's alpha-then-beta order.
    #[inline]
    pub fn determinant(&self, pattern: u64) -> (u64, u64, f64) {
        let alpha_open = deposit(pattern, self.open);
        let alpha = self.doubly | alpha_open;
        let beta = self.doubly | (self.open & !alpha_open);
        let mut crossings = 0;
        let mut rest = alpha;
        while rest != 0 {
            let q = rest.trailing_zeros();
            crossings += (beta & ((1u64 << q) - 1)).count_ones();
            rest &= rest - 1;
        }
        (alpha, beta, if crossings % 2 == 0 { 1.0 } else { -1.0 })
    }
}

/// Whether a configuration keeps every cumulative electron count within the GAS limits.
fn allowed(space: &CiSpace, configuration: &Configuration) -> bool {
    space.spaces.iter().all(|gas| {
        let mask = if gas.cumulative_orbitals >= 64 { u64::MAX } else { (1u64 << gas.cumulative_orbitals) - 1 };
        let electrons = 2 * (configuration.doubly & mask).count_ones() + (configuration.open & mask).count_ones();
        (gas.min_electrons..=gas.max_electrons).contains(&(electrons as usize))
    })
}

/// Every configuration of `space` with `open` open shells that the GAS limits allow, in ascending
/// order of the doubly occupied mask, then of the open mask. Counted first, built at exact size.
pub fn configurations(space: &CiSpace, open: usize) -> Vec<Configuration> {
    let (n, n_electrons) = (space.n_orbitals(), space.n_electrons());
    if open > n_electrons || (n_electrons - open) % 2 != 0 {
        return Vec::new();
    }
    let n_doubly = (n_electrons - open) / 2;
    if n_doubly + open > n {
        return Vec::new();
    }
    let all = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    let each = |f: &mut dyn FnMut(Configuration)| {
        for doubly in masks(n, n_doubly) {
            for compact in masks(n - n_doubly, open) {
                let configuration = Configuration { doubly, open: deposit(compact, all & !doubly) };
                if allowed(space, &configuration) {
                    f(configuration);
                }
            }
        }
    };
    let mut count = 0;
    each(&mut |_| count += 1);
    let mut out = Vec::with_capacity(count);
    each(&mut |c| out.push(c));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::ras_6_orbitals;

    #[test]
    fn deposit_spreads_bits_onto_a_mask() {
        assert_eq!(deposit(0b101, 0b1011_0000), 0b1001_0000);
        assert_eq!(deposit(0b11, 0b0110), 0b0110);
        assert_eq!(deposit(0, 0b111), 0);
    }

    #[test]
    fn the_sign_counts_beta_electrons_below_each_alpha_one() {
        let c = Configuration { doubly: 0b001, open: 0b110 };
        // Pattern 0b01: open shell 1 alpha, open shell 2 beta. Alpha 0b011, beta 0b101; the alpha
        // electron in orbital 1 passes the beta one in orbital 0: one crossing.
        assert_eq!(c.determinant(0b01), (0b011, 0b101, -1.0));
        // Pattern 0b10: alpha 0b101, beta 0b011; the alpha electron in orbital 2 passes beta 0 and 1.
        assert_eq!(c.determinant(0b10), (0b101, 0b011, 1.0));
        // Closed shells alone: a+_0α a+_0β a+_1α a+_1β -> one crossing (beta 0 before alpha 1).
        assert_eq!(Configuration { doubly: 0b11, open: 0 }.determinant(0), (0b11, 0b11, -1.0));
    }

    #[test]
    fn configurations_cover_every_determinant_once() {
        // Every determinant of a sector belongs to exactly one configuration, with s >= |2M_s|.
        for (space, two_ms) in [(CiSpace::cas(4, 4, 1).unwrap(), 0i64), (CiSpace::cas(5, 5, 2).unwrap(), -1), (ras_6_orbitals(1), 0)] {
            let space = space.with_ms(two_ms).unwrap();
            let reference = crate::reference::Fci::new(space.n_orbitals(), space.n_alpha, space.n_beta, &space.spaces);
            let mut seen = std::collections::HashSet::new();
            for open in 0..=space.n_orbitals() {
                let twice = open as i64 + two_ms; // twice the alpha open shells
                if twice < 0 || twice % 2 != 0 || twice / 2 > open as i64 {
                    continue;
                }
                for c in configurations(&space, open) {
                    assert_eq!((c.doubly & c.open, (2 * c.doubly.count_ones() + c.open.count_ones()) as usize), (0, space.n_electrons()));
                    for pattern in masks(open, (twice / 2) as usize) {
                        let (alpha, beta, _) = c.determinant(pattern);
                        assert!(seen.insert((alpha, beta)), "determinant ({alpha:b}, {beta:b}) twice");
                    }
                }
            }
            assert_eq!(seen.len(), reference.len());
        }
    }
}
