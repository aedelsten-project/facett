// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Where every coefficient of a CI vector lives.
//
// A sector is one (n_alpha, n_beta) pair: its alpha and beta string spaces and the blocks, one per
// pair of occupation groups that together satisfy the GAS limits. A block is a dense matrix, one
// row per alpha string of its group and one column per beta string of its group, stored
// column-major like every matrix of the arrays library: a column (one beta string, all alpha
// strings) is contiguous, and a block is a `MatrixView` as it stands. Spin-free CI has
// one sector; the sector is a type of its own.
//
// Distribution: each rank owns a contiguous range of alpha strings (by global index), balanced by
// the number of determinants, and holds those rows of every block. A rank's local vector is its
// blocks' local rows, block after block, each a column-major (local rows x columns) matrix. A
// plain CAS (one block) is split like any other space.

use super::strings::{occupations, orbitals_per_space, Csr, Occupation, StringSpace};
use crate::CiSpace;

/// A block of the CI vector: an alpha occupation group and a beta one that together keep the GAS limits.
#[derive(Debug, Clone, Copy)]
pub struct Block {
    /// The alpha strings' group.
    pub alpha_group: usize,
    /// The beta strings' group.
    pub beta_group: usize,
}

/// One determinant sector: its alpha and beta strings, its blocks, and the single replacements the kernels walk.
#[derive(Debug, Clone)]
pub struct Sector {
    /// The alpha strings.
    pub alpha: StringSpace,
    /// The beta strings.
    pub beta: StringSpace,
    /// The allowed blocks, in storage order.
    pub blocks: Vec<Block>,
    /// The alpha single replacements by orbital pair pq: (source, target, sign), sorted by source.
    pub alpha_by_pair: Csr<(u32, u32, f64)>,
    /// The beta single replacements by source group: (source column within the group, target
    /// string, pair rs, sign).
    pub beta_by_group: Csr<(u32, u32, u32, f64)>,
    /// For each alpha group: the beta groups it forms a block with, as (beta group, block, offset
    /// of that group's strings in a buffer over all of them), and that buffer's length.
    pub beta_partners: Csr<(u32, u32, u32)>,
    /// Per alpha group, the length of the buffer over its partners' strings (`beta_partners`).
    pub partner_strings: Vec<usize>,
    /// The same offsets as a table over (alpha group, beta group), column-major like `block_of`,
    /// `NONE` where no block.
    partner_offset: Vec<usize>,
    /// Block of (alpha group, beta group), column-major over the groups (at `ga + gb * n_alpha`);
    /// `NONE` where not allowed.
    block_of: Vec<usize>,
}

const NONE: usize = usize::MAX;

/// Whether alpha and beta occupations together keep every cumulative electron count within the
/// GAS limits.
fn allowed(space: &CiSpace, alpha: &Occupation, beta: &Occupation) -> bool {
    let mut cumulative = 0;
    space.spaces.iter().enumerate().all(|(k, gas)| {
        cumulative += alpha[k] + beta[k];
        (gas.min_electrons..=gas.max_electrons).contains(&cumulative)
    })
}

impl Sector {
    /// The sector of `space`'s alpha and beta electrons.
    pub fn new(space: &CiSpace) -> Result<Sector, String> {
        let cumulative: Vec<usize> = space.spaces.iter().map(|s| s.cumulative_orbitals).collect();
        let orbitals = orbitals_per_space(&cumulative);
        let all_alpha = occupations(&orbitals, space.n_alpha);
        let all_beta = occupations(&orbitals, space.n_beta);
        // Keep the groups that take part in some allowed determinant.
        let alpha_groups: Vec<Occupation> = all_alpha.iter().filter(|a| all_beta.iter().any(|b| allowed(space, a, b))).cloned().collect();
        let beta_groups: Vec<Occupation> = all_beta.iter().filter(|b| all_alpha.iter().any(|a| allowed(space, a, b))).cloned().collect();
        if alpha_groups.is_empty() {
            return Err("the GAS limits allow no determinants".into());
        }
        let mut blocks = Vec::new();
        let mut block_of = vec![NONE; alpha_groups.len() * beta_groups.len()];
        for (ga, a) in alpha_groups.iter().enumerate() {
            for (gb, b) in beta_groups.iter().enumerate() {
                if allowed(space, a, b) {
                    block_of[ga + gb * alpha_groups.len()] = blocks.len();
                    blocks.push(Block { alpha_group: ga, beta_group: gb });
                }
            }
        }
        let alpha = StringSpace::new(&orbitals, space.n_alpha, alpha_groups);
        let beta = StringSpace::new(&orbitals, space.n_beta, beta_groups);
        let n = alpha.n_orbitals;
        // By pair: sources visited in increasing order, so each row comes out sorted by source.
        let alpha_by_pair = Csr::scatter(n * n, |emit| {
            for j in 0..alpha.len() {
                for s in alpha.singles.row(j) {
                    emit(s.pq as usize, (j as u32, s.target, s.sign));
                }
            }
        });
        let beta_by_group = Csr::build(beta.groups.len(), |g, emit| {
            for j in beta.group_start[g]..beta.group_start[g + 1] {
                let col = (j - beta.group_start[g]) as u32;
                for s in beta.singles.row(j) {
                    emit((col, s.target, s.pq, s.sign));
                }
            }
        });
        let n_beta_groups = beta_groups_len(&beta);
        let beta_partners = Csr::build(alpha.groups.len(), |ga, emit| {
            let mut offset = 0;
            for gb in 0..n_beta_groups {
                let b = block_of[ga + gb * alpha.groups.len()];
                if b != NONE {
                    emit((gb as u32, b as u32, offset as u32));
                    offset += beta.group_len(gb);
                }
            }
        });
        let partner_strings = (0..alpha.groups.len()).map(|ga| beta_partners.row(ga).iter().map(|&(gb, _, _)| beta.group_len(gb as usize)).sum()).collect();
        let mut partner_offset = vec![NONE; alpha.groups.len() * n_beta_groups];
        for ga in 0..alpha.groups.len() {
            for &(gb, _, offset) in beta_partners.row(ga) {
                partner_offset[ga + gb as usize * alpha.groups.len()] = offset as usize;
            }
        }
        Ok(Sector { alpha, beta, blocks, alpha_by_pair, beta_by_group, beta_partners, partner_strings, partner_offset, block_of })
    }

    /// The block of (alpha group, beta group), if they form one.
    #[inline]
    pub fn block(&self, alpha_group: usize, beta_group: usize) -> Option<usize> {
        let b = self.block_of[alpha_group + beta_group * self.alpha.groups.len()];
        (b != NONE).then_some(b)
    }

    /// Where beta group `gb`'s strings start in a buffer over all partners of alpha group `ga`
    /// (`beta_partners`), if they form a block.
    #[inline]
    pub fn partner_offset(&self, ga: usize, gb: usize) -> Option<usize> {
        let o = self.partner_offset[ga + gb * self.alpha.groups.len()];
        (o != NONE).then_some(o)
    }

    /// The columns (beta strings) of `block`.
    pub fn columns(&self, block: usize) -> usize {
        self.beta.group_len(self.blocks[block].beta_group)
    }

    /// The number of determinants in the sector.
    pub fn n_determinants(&self) -> usize {
        (0..self.blocks.len()).map(|b| self.alpha.group_len(self.blocks[b].alpha_group) * self.columns(b)).sum()
    }
}

fn beta_groups_len(beta: &StringSpace) -> usize {
    beta.groups.len()
}

/// One rank's rows of one block.
#[derive(Debug, Clone, Copy)]
pub struct LocalBlock {
    /// Where the block starts in the rank's local vector.
    pub offset: usize,
    /// Global index of the first local alpha string (row).
    pub first_alpha: usize,
    /// How many local alpha strings (rows).
    pub rows: usize,
    /// The block's columns (beta strings).
    pub columns: usize,
}

/// One rank's part of a CI vector.
#[derive(Debug, Clone)]
pub struct RankLayout {
    /// The alpha strings this rank owns: `alpha_begin..alpha_end` (global indices).
    pub alpha_begin: usize,
    /// One past the last alpha string this rank owns.
    pub alpha_end: usize,
    /// This rank's rows of every block, in block order.
    pub blocks: Vec<LocalBlock>,
    /// The local vector's length.
    pub len: usize,
}

impl RankLayout {
    /// Whether this rank owns the alpha string `alpha` (global index).
    #[inline]
    pub fn owns(&self, alpha: usize) -> bool {
        (self.alpha_begin..self.alpha_end).contains(&alpha)
    }

    /// Position of (alpha string `alpha`, owned by this rank; column `col`) of `block` in the
    /// local vector.
    #[inline]
    pub fn at(&self, block: usize, alpha: usize, col: usize) -> usize {
        let b = &self.blocks[block];
        b.offset + (alpha - b.first_alpha) + col * b.rows
    }

    /// The local part of `block` in a local vector: `rows x columns`, column-major.
    #[inline]
    pub fn range(&self, block: usize) -> std::ops::Range<usize> {
        let b = &self.blocks[block];
        b.offset..b.offset + b.rows * b.columns
    }
}

/// The layouts of all `n_ranks` ranks (every rank computes all of them, to read the vectors other
/// ranks send).
pub fn distribute(sector: &Sector, n_ranks: usize) -> Vec<RankLayout> {
    let alpha = &sector.alpha;
    // Determinants per alpha string: the columns of every block of its group.
    let mut per_group = vec![0usize; alpha.groups.len()];
    for (b, block) in sector.blocks.iter().enumerate() {
        per_group[block.alpha_group] += sector.columns(b);
    }
    let weight: Vec<usize> = (0..alpha.len()).map(|i| per_group[alpha.group_of[i] as usize]).collect();
    let total: usize = weight.iter().sum();

    // Contiguous ranges, split where the running total passes each rank's share.
    let mut bounds = vec![0usize];
    let mut running = 0usize;
    for (i, w) in weight.iter().enumerate() {
        while bounds.len() < n_ranks && running * n_ranks >= total * bounds.len() && running > 0 {
            bounds.push(i);
        }
        running += w;
    }
    while bounds.len() <= n_ranks {
        bounds.push(alpha.len());
    }

    (0..n_ranks)
        .map(|r| {
            let (begin, end) = (bounds[r], bounds[r + 1]);
            let mut len = 0;
            let blocks = sector
                .blocks
                .iter()
                .enumerate()
                .map(|(b, block)| {
                    let g = block.alpha_group;
                    let (g_begin, g_end) = (alpha.group_start[g], alpha.group_start[g + 1]);
                    let first = g_begin.max(begin).min(g_end);
                    let last = g_end.min(end).max(first);
                    let local = LocalBlock { offset: len, first_alpha: first, rows: last - first, columns: sector.columns(b) };
                    len += local.rows * local.columns;
                    local
                })
                .collect();
            RankLayout { alpha_begin: begin, alpha_end: end, blocks, len }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GasSpace;

    #[test]
    fn a_cas_is_one_block_and_still_splits_over_ranks() {
        let space = CiSpace::cas(6, 6, 1).unwrap();
        let sector = Sector::new(&space).unwrap();
        assert_eq!(sector.blocks.len(), 1);
        assert_eq!(sector.n_determinants(), 400);
        let layouts = distribute(&sector, 4);
        let sizes: Vec<usize> = layouts.iter().map(|l| l.len).collect();
        assert_eq!(sizes.iter().sum::<usize>(), 400);
        assert!(sizes.iter().all(|&s| s > 0), "{sizes:?}");
        // Contiguous, covering every alpha string once.
        for w in layouts.windows(2) {
            assert_eq!(w[0].alpha_end, w[1].alpha_begin);
        }
        assert_eq!(layouts[3].alpha_end, sector.alpha.len());
    }

    #[test]
    fn ras_blocks_count_the_brute_force_determinants() {
        let spaces = vec![
            GasSpace { cumulative_orbitals: 2, min_electrons: 3, max_electrons: 4 },
            GasSpace { cumulative_orbitals: 4, min_electrons: 3, max_electrons: 4 },
            GasSpace { cumulative_orbitals: 6, min_electrons: 4, max_electrons: 4 },
        ];
        let space = CiSpace::gas(spaces.clone(), 1).unwrap();
        let sector = Sector::new(&space).unwrap();
        assert!(sector.blocks.len() > 1);
        let reference = crate::reference::Fci::new(6, 2, 2, &spaces);
        assert_eq!(sector.n_determinants(), reference.len());
        for ranks in 1..=5 {
            assert_eq!(distribute(&sector, ranks).iter().map(|l| l.len).sum::<usize>(), reference.len());
        }
    }

    #[test]
    fn more_ranks_than_strings_leave_some_ranks_empty() {
        let space = CiSpace::cas(2, 2, 1).unwrap(); // 2 alpha strings
        let sector = Sector::new(&space).unwrap();
        let layouts = distribute(&sector, 4);
        assert_eq!(layouts.iter().map(|l| l.len).sum::<usize>(), 4);
        assert!(layouts.iter().any(|l| l.len == 0));
    }
}
