// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The DFT integration grid in blocks, and the atomic orbitals on each block. The molecular grid (molecular_grid.rs) is
// split into compact blocks of at most MAX_BLOCK_POINTS points, halving at the median of the longest side. A shell
// takes part in a block only if it reaches the block: its extent, beyond which a bound on its AOs' values and gradients
// is below AO_THRESHOLD. The blocks are dealt out to the ranks by their estimated cost; a rank keeps only its own, and
// evaluates the partitioned weights of its own points only. The AO values (and gradients) of a rank's blocks, of the
// block's shells only, are kept when they fit in the memory the caller allows, and evaluated again on every Fock build
// otherwise. A grid for the nuclear gradient evaluates the AOs' second derivatives too, and keeps the molecular grid
// for the weights' derivatives.

use std::ops::Range;

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut, MatrixView};
use aedelsten::arrays::vector_math::distance;
use aedelsten::{AedelstenContext, AtomKind, CentreGeometry, ShellInfo};

use crate::atomic_grid::Pruning;
use crate::molecular_grid::MolecularGrid;

/// The grid of every atom: Treutler-Ahlrichs radial shells, each of a Lebedev-Laikov angular grid, pruned or not.
/// The default: the sizes by the element's row (`GridSizes::ByRow`), unpruned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridSpec {
    /// The radial shells and angular points.
    pub sizes: GridSizes,
    /// The angular pruning.
    pub pruning: Pruning,
}

/// The radial shells and angular points of an atom's grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridSizes {
    /// By the element's row: H-He 50 x 302, Li-Ne 75 x 302, Na-Ar 80 x 434, K-Kr 90 x 434, Rb-Xe 95 x 434, Cs-Rn
    /// 100 x 434, beyond 105 x 434.
    ByRow,
    /// The same for every element.
    Fixed { n_radial: usize, n_angular: usize },
}

/// The last atomic number of each row and its grid's radial shells and angular points.
const ROWS: [(u8, usize, usize); 7] = [(2, 50, 302), (10, 75, 302), (18, 80, 434), (36, 90, 434), (54, 95, 434), (86, 100, 434), (u8::MAX, 105, 434)];

impl GridSizes {
    /// The radial shells and angular points of element `atomic_number`'s grid.
    pub fn of(&self, atomic_number: u8) -> (usize, usize) {
        match *self {
            GridSizes::Fixed { n_radial, n_angular } => (n_radial, n_angular),
            GridSizes::ByRow => {
                let &(_, n_radial, n_angular) = ROWS.iter().find(|(last, _, _)| atomic_number <= *last).expect("the last row takes every element");
                (n_radial, n_angular)
            }
        }
    }
}

impl Default for GridSpec {
    fn default() -> Self {
        GridSpec { sizes: GridSizes::ByRow, pruning: Pruning::None }
    }
}

impl GridSpec {
    /// One size for every element from `"<radial>,<angular>"`, checked (at least one shell, a Lebedev-Laikov size),
    /// pruning kept.
    pub fn with_sizes(self, text: &str) -> Result<Self, String> {
        let sizes: Vec<&str> = text.split(',').map(str::trim).collect();
        let [radial, angular] = sizes[..] else {
            return Err(format!("expected <radial shells>,<angular points> (e.g. 75,302), not '{text}'"));
        };
        let parse = |s: &str, what: &str| s.parse::<usize>().map_err(|_| format!("the number of {what} in '{text}' is not a whole number"));
        let (n_radial, n_angular) = (parse(radial, "radial shells")?, parse(angular, "angular points")?);
        crate::atomic_grid::atomic_grid(n_radial, 1.0, n_angular, Pruning::None)?;
        Ok(GridSpec { sizes: GridSizes::Fixed { n_radial, n_angular }, ..self })
    }

    /// For the run header.
    pub fn describe(&self) -> String {
        let pruning = match self.pruning {
            Pruning::None => "unpruned",
            Pruning::TreutlerAhlrichs => "Treutler-Ahlrichs pruning",
        };
        let sizes = match self.sizes {
            GridSizes::Fixed { n_radial, n_angular } => format!("{n_radial} radial x {n_angular} angular"),
            GridSizes::ByRow => "by row (H-He 50 x 302, Li-Ne 75 x 302, Na-Ar 80 x 434, K-Kr 90 x 434, Rb-Xe 95 x 434, Cs-Rn 100 x 434)".to_string(),
        };
        format!("{sizes} (Treutler-Ahlrichs, Lebedev-Laikov), {pruning}")
    }
}

/// The most points in one block.
pub const MAX_BLOCK_POINTS: usize = 256;
/// A shell is left out of a block where a bound on its AOs' values and gradients is below this.
const AO_THRESHOLD: f64 = 1e-12;

/// One block: its points (columns of the rank's grid), its shells (a range of `XcGrid::shells`) and their AOs (a range
/// of `XcGrid::aos`).
struct GridBlock {
    points: Range<usize>,
    shells: Range<usize>,
    aos: Range<usize>,
    /// Where its AO values start in the cache.
    cached: usize,
}

/// The rank's blocks of the grid and their AOs. Persistent: 32 bytes per point, one index per shell and per AO of each
/// block, the cache (when kept: 8 bytes per AO and point of each block, four times that with gradients), and the
/// scratch of one block (8 bytes per AO and point of the largest block, times four with gradients).
pub struct XcGrid<'a> {
    ctx: &'a AedelstenContext,
    /// The AOs' derivatives evaluated: 0, 1 (gradients) or 2 (and second derivatives).
    derivatives: usize,
    /// For a nuclear gradient: the molecular grid, and every rank point's index in it.
    molecular: Option<(MolecularGrid, Box<[usize]>)>,
    /// x, y, z of every point (4 x n_points; the fourth row, which the AO evaluation does not read, is zero).
    points: Matrix<f64>,
    weights: Box<[f64]>,
    blocks: Vec<GridBlock>,
    /// The shells of every block, ascending within each block.
    shells: Box<[usize]>,
    /// The AOs of every block, ascending within each block: those of its shells.
    aos: Box<[usize]>,
    max_points: usize,
    max_aos: usize,
    /// Every block's AO values (n_aos x n_points), then its three gradient components if needed, block after block.
    cache: Option<Box<[f64]>>,
    /// One block's AO values, then the three gradient components and the six second derivatives if needed.
    block_aos: Box<[f64]>,
}

/// The number of AO blocks per point for `derivatives`: values; gradients; second derivatives.
fn components(derivatives: usize) -> usize {
    [1, 4, 10][derivatives]
}

/// The AOs on one block: their indices, the points' weights, the values (n_aos x n_points) and gradient components.
pub struct BlockBasis<'b> {
    /// The AOs' indices.
    pub aos: &'b [usize],
    /// The points' weights.
    pub weights: &'b [f64],
    /// The AO values, n_aos x n_points.
    pub phi: MatrixView<'b, f64>,
    /// The gradient components x, y, z, when evaluated.
    pub grad: Option<[MatrixView<'b, f64>; 3]>,
    /// The second derivatives xx, xy, xz, yy, yz, zz (a nuclear gradient's grid only).
    pub hessian: Option<[MatrixView<'b, f64>; 6]>,
    /// The points' indices in the molecular grid (a nuclear gradient's grid only).
    pub points: &'b [usize],
}

impl<'a> XcGrid<'a> {
    /// The grid `spec` of the context's centres, the rank's share of its blocks (of `communicator`), and its AO values
    /// kept if they take at most `cache_limit` bytes.
    pub fn new(
        ctx: &'a AedelstenContext,
        spec: GridSpec,
        needs_gradient: bool,
        cache_limit: usize,
        communicator: &runtime::communicator::Communicator,
    ) -> Result<Self, String> {
        Self::build(ctx, spec, needs_gradient as usize, false, cache_limit, communicator)
    }

    /// The grid `spec` for a nuclear gradient: the AOs' second derivatives evaluated block by block (never kept),
    /// and the molecular grid kept for the weights' derivatives (32 bytes per point of the whole grid).
    pub fn for_nuclear_gradient(
        ctx: &'a AedelstenContext,
        spec: GridSpec,
        communicator: &runtime::communicator::Communicator,
    ) -> Result<Self, String> {
        Self::build(ctx, spec, 2, true, 0, communicator)
    }

    fn build(
        ctx: &'a AedelstenContext,
        spec: GridSpec,
        derivatives: usize,
        keep_molecular: bool,
        cache_limit: usize,
        communicator: &runtime::communicator::Communicator,
    ) -> Result<Self, String> {
        let _span = instrumentation::span("DFT grid");
        let grid = MolecularGrid::from_context(ctx, spec)?;
        let points = &grid.points;
        let (shell_infos, centres, extents) = shell_extents(ctx)?;

        // The points in blocks; a block's shells those whose extent reaches its bounding sphere.
        let mut order: Vec<usize> = (0..grid.n_points()).collect();
        let mut members_of_blocks = Vec::new();
        split(points, &mut order, &mut members_of_blocks);
        let mut candidates = Vec::new();
        for members in members_of_blocks {
            let members = &order[members];
            let (centre, radius) = bounding_sphere(points, members);
            let shells: Vec<usize> = centres
                .iter()
                .zip(extents.iter())
                .enumerate()
                .filter(|(_, (c, r))| distance(&c[..], &centre) < radius + *r)
                .map(|(s, _)| s)
                .collect();
            // No shell reaches it: no density, no contribution.
            if !shells.is_empty() {
                let n_aos = shells.iter().map(|&s| shell_infos[s].n_ao).sum();
                candidates.push((members, shells, n_aos));
            }
        }

        // The blocks over the ranks: the most expensive first, each to the rank with the least so far (the same
        // decision on every rank). The cost: the AO evaluation and the products.
        let cost = |(members, _, n_aos): &(&[usize], Vec<usize>, usize)| members.len() * n_aos * (1 + n_aos);
        let mut by_cost: Vec<usize> = (0..candidates.len()).collect();
        by_cost.sort_by_key(|&b| std::cmp::Reverse(cost(&candidates[b])));
        let mut load = vec![0usize; communicator.size()];
        let mut mine = vec![false; candidates.len()];
        for b in by_cost {
            let rank = (0..load.len()).min_by_key(|&r| load[r]).expect("at least one rank");
            load[rank] += cost(&candidates[b]);
            mine[b] = rank == communicator.rank();
        }

        let components = components(derivatives);
        let own: Vec<usize> = candidates.iter().zip(&mine).filter(|(_, m)| **m).flat_map(|((members, _, _), _)| members.iter().copied()).collect();
        let mut rank_points = Matrix::<f64>::new(4, own.len());
        for (p, &g) in rank_points.iter_col_mut().zip(&own) {
            p[..3].copy_from_slice(points.get_col(g));
        }
        let mut rank_weights = vec![0.0; own.len()].into_boxed_slice();
        grid.weights(&own, &mut rank_weights);
        let mut blocks = Vec::new();
        let mut block_shells = Vec::new();
        let mut aos = Vec::new();
        let mut cached = 0;
        let mut first = 0;
        for ((members, shells, n_aos), _) in candidates.iter().zip(&mine).filter(|(_, m)| **m) {
            blocks.push(GridBlock {
                points: first..first + members.len(),
                shells: block_shells.len()..block_shells.len() + shells.len(),
                aos: aos.len()..aos.len() + n_aos,
                cached,
            });
            first += members.len();
            cached += components * n_aos * members.len();
            block_shells.extend_from_slice(shells);
            aos.extend(shells.iter().flat_map(|&s| shell_infos[s].first_ao..shell_infos[s].first_ao + shell_infos[s].n_ao));
        }
        let max_points = blocks.iter().map(|b| b.points.len()).max().unwrap_or(0);
        let max_aos = blocks.iter().map(|b| b.aos.len()).max().unwrap_or(0);

        let molecular = keep_molecular.then(|| (grid, own.into_boxed_slice()));
        let mut grid = XcGrid {
            ctx,
            derivatives,
            molecular,
            points: rank_points,
            weights: rank_weights,
            blocks,
            shells: block_shells.into_boxed_slice(),
            aos: aos.into_boxed_slice(),
            max_points,
            max_aos,
            cache: None,
            block_aos: vec![0.0; components * max_aos * max_points].into_boxed_slice(),
        };
        if cached * size_of::<f64>() <= cache_limit && derivatives < 2 {
            let mut cache = vec![0.0; cached].into_boxed_slice();
            for b in 0..grid.blocks.len() {
                let size = components * grid.blocks[b].aos.len() * grid.blocks[b].points.len();
                let start = grid.blocks[b].cached;
                grid.evaluate(b);
                cache[start..start + size].copy_from_slice(&grid.block_aos[..size]);
            }
            grid.cache = Some(cache);
        }
        Ok(grid)
    }

    /// The number of the rank's blocks.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The most points of one of the rank's blocks, for the callers' scratch.
    pub fn max_points(&self) -> usize {
        self.max_points
    }

    /// The most AOs of one of the rank's blocks.
    pub fn max_aos(&self) -> usize {
        self.max_aos
    }

    /// Whether the AO values are kept rather than evaluated on every call of `basis`.
    #[cfg(test)]
    pub fn is_cached(&self) -> bool {
        self.cache.is_some()
    }

    /// The AOs on block `b`.
    pub fn basis(&mut self, b: usize) -> BlockBasis<'_> {
        if self.cache.is_none() {
            self.evaluate(b);
        }
        let block = &self.blocks[b];
        let (n_aos, n_points) = (block.aos.len(), block.points.len());
        let size = n_aos * n_points;
        let values = match &self.cache {
            Some(cache) => &cache[block.cached..],
            None => &self.block_aos[..],
        };
        let view = |k: usize| MatrixView::new(n_aos, n_points, &values[k * size..(k + 1) * size]);
        BlockBasis {
            aos: &self.aos[block.aos.clone()],
            weights: &self.weights[block.points.clone()],
            phi: view(0),
            grad: (self.derivatives >= 1).then(|| [view(1), view(2), view(3)]),
            hessian: (self.derivatives >= 2).then(|| [view(4), view(5), view(6), view(7), view(8), view(9)]),
            points: self.molecular.as_ref().map_or(&[][..], |(_, global)| &global[block.points.clone()]),
        }
    }

    /// The molecular grid of a nuclear gradient's grid.
    pub fn molecular(&self) -> Option<&MolecularGrid> {
        self.molecular.as_ref().map(|(grid, _)| grid)
    }

    /// Block `b`'s AO values (and gradients) into `block_aos`.
    fn evaluate(&mut self, b: usize) {
        let _span = instrumentation::fine_span("xc: AO values");
        let block = &self.blocks[b];
        let size = block.aos.len() * block.points.len();
        let points = &self.points.get_data()[4 * block.points.start..4 * block.points.end];
        let (values, rest) = self.block_aos.split_at_mut(size);
        let shells = &self.shells[block.shells.clone()];
        let done = if self.derivatives == 2 {
            let (gradients, hessians) = rest.split_at_mut(3 * size);
            self.ctx.compute_ao_hessians(shells, points, 4, values, gradients, &mut hessians[..6 * size])
        } else {
            let gradients = (self.derivatives == 1).then(|| &mut rest[..3 * size]);
            self.ctx.compute_ao_values(shells, points, 4, values, gradients)
        };
        done.expect("the block's points and storage are sized for its shells");
    }
}

/// The points `indices` (columns of `points`) split into blocks of at most MAX_BLOCK_POINTS, as ranges of `indices`
/// after it is reordered (appended to `blocks`): halved at the median of the bounding box's longest side until small
/// enough, ties broken by the index so the split is the same on every rank.
fn split(points: &Matrix<f64>, indices: &mut [usize], blocks: &mut Vec<Range<usize>>) {
    fn recurse(points: &Matrix<f64>, indices: &mut [usize], offset: usize, blocks: &mut Vec<Range<usize>>) {
        if indices.len() <= MAX_BLOCK_POINTS {
            blocks.push(offset..offset + indices.len());
            return;
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &g in indices.iter() {
            for (d, &x) in points.get_col(g).iter().take(3).enumerate() {
                lo[d] = lo[d].min(x);
                hi[d] = hi[d].max(x);
            }
        }
        let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).expect("three axes");
        let half = indices.len() / 2;
        indices.select_nth_unstable_by(half, |&a, &b| points.get_col(a)[axis].total_cmp(&points.get_col(b)[axis]).then(a.cmp(&b)));
        let (left, right) = indices.split_at_mut(half);
        recurse(points, left, offset, blocks);
        recurse(points, right, offset + half, blocks);
    }
    recurse(points, indices, 0, blocks);
}

/// The centre and radius of the sphere around the points `members` (columns of `points`) from the middle of their
/// bounding box.
fn bounding_sphere(points: &Matrix<f64>, members: &[usize]) -> ([f64; 3], f64) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &g in members {
        for (d, &x) in points.get_col(g).iter().take(3).enumerate() {
            lo[d] = lo[d].min(x);
            hi[d] = hi[d].max(x);
        }
    }
    let centre = [0, 1, 2].map(|d| 0.5 * (lo[d] + hi[d]));
    let radius = members.iter().map(|&g| distance(&points.get_col(g)[..3], &centre)).fold(0.0, f64::max);
    (centre, radius)
}

/// Every shell, its centre's position and its extent (see `AO_THRESHOLD`).
fn shell_extents(ctx: &AedelstenContext) -> Result<(Vec<ShellInfo>, Vec<[f64; 3]>, Vec<f64>), String> {
    let describe = |e: aedelsten::AedelstenError| format!("the basis for the DFT grid: {e}");
    let mut shells = vec![ShellInfo { centre: 0, l: 0, first_ao: 0, n_ao: 0 }; ctx.get_n_shells()];
    ctx.get_shells(&mut shells).map_err(describe)?;
    let mut extents = vec![0.0; shells.len()];
    ctx.compute_shell_extents(AO_THRESHOLD, &mut extents).map_err(describe)?;
    let mut geometry = vec![CentreGeometry { atomic_number: 0, position: [0.0; 3], kind: AtomKind::Real }; ctx.get_n_centres()];
    ctx.get_centre_geometry(&mut geometry).map_err(describe)?;
    let centres = shells.iter().map(|s| geometry[s.centre].position).collect();
    Ok((shells, centres, extents))
}

#[cfg(test)]
mod size_tests {
    use super::*;

    /// The default grid's sizes by row, at each row's first and last element; a fixed size for every element.
    #[test]
    fn the_default_sizes_go_by_row() {
        let by_row = GridSpec::default().sizes;
        for (z, sizes) in [(1, (50, 302)), (2, (50, 302)), (3, (75, 302)), (10, (75, 302)), (11, (80, 434)), (18, (80, 434)), (19, (90, 434)), (30, (90, 434)), (36, (90, 434)), (37, (95, 434)), (54, (95, 434)), (55, (100, 434)), (73, (100, 434)), (86, (100, 434)), (87, (105, 434)), (118, (105, 434))] {
            assert_eq!(by_row.of(z), sizes, "Z = {z}");
        }
        let fixed = GridSpec::default().with_sizes("30,110").unwrap();
        assert_eq!((fixed.sizes.of(1), fixed.sizes.of(73)), ((30, 110), (30, 110)));
        assert!(GridSpec::default().describe().starts_with("by row"));
    }
}
