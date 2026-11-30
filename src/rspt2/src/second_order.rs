// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The within-space blocks of a root's unrelaxed second-order one-particle density, from its first-order wave function
// Psi1 = sum over the cases of their functions (`cases.rs`) times amplitudes T in each case's orthonormal basis (Y,
// Y^T S Y = 1): gamma^(2) = <Psi1| E_pq |Psi1> - <Psi1|Psi1> gamma^(0) over the inactive orbitals (the hole block) and
// over the secondary ones (the particle block). The blocks between spaces and the active block are left out (they pair
// functions of different cases); with them these would be the PT2 natural orbitals, without them they are natural
// orbitals within each space.
//
// E_ab moves a function's particle b to a, within its case and its + or - combination (E_cd (f(a, b) +- f(b, a)) =
// d_da (f(c, b) +- f(b, c)) + d_db (f(a, c) +- f(c, a))), and E_ij its hole i to j with a minus sign, besides
// 2 d_ij for the closed shell. Functions of different particles (holes) are orthogonal, each case's with its one
// metric, so per case, per set x of its other external indices and per function k of its basis:
//
//   one particle:  D_ab += sum_xk T_k(x, a) T_k(x, b),
//   two particles: D += sum_xk W W^T, W_ab = T_k(x, ab) for a < b, +- T_k(x, ab) for a > b (the case's sign: W
//                  symmetric or antisymmetric), W_aa = sqrt(2) T_k(x, aa),
//
// and the hole block H the same over the inactive indices, gamma^(2)_ij = -H_ij. The traces are the particles (holes)
// of the case times <Psi1|Psi1>.
//
// Over the ranks (`over_ranks`) each rank handles some columns of every case and makes their amplitudes when asked.
// The columns of E, G and H are x + n_x u, u their group (E: a; G, H: the secondary pair) and x the inactive index or
// pair, a rank's in runs of whole groups (`Case::rank_groups`): their hole blocks need the x of one u, all on the rank;
// their particle blocks need the u of one x, on every rank, so they go in rounds over blocks of x, each rank sending
// each x's owner its groups' amplitudes (one all_to_all a round) and the owner adding and dropping them. The small
// cases (A to D, F) are summed whole and added on one rank.

use std::ops::Range;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use runtime::communicator::Communicator;

use crate::cases::Case;

/// What makes the amplitudes of a run of a case's columns for `WithinSpace::over_ranks`: (case, columns, out), k x
/// columns column-major into `out`.
pub type Amplitudes<'a> = dyn FnMut(Case, Range<usize>, &mut [f64]) -> Result<(), String> + 'a;

/// The doubles a buffer of `over_ranks` holds at most (a round's amplitudes received, a batch of W): 128 MB.
pub const BUFFER: usize = 1 << 24;

/// The within-space blocks of a second-order density: `holes` H over the inactive orbitals (gamma^(2)_ij = -H_ij) and
/// `particles` D over the secondary ones (gamma^(2)_ab = D_ab).
#[derive(Debug, Clone)]
pub struct WithinSpace {
    /// H over the inactive orbitals.
    pub holes: Matrix<f64>,
    /// D over the secondary orbitals.
    pub particles: Matrix<f64>,
}

impl WithinSpace {
    /// Zero, over `ni` inactive and `ns` secondary orbitals.
    pub fn new(ni: usize, ns: usize) -> WithinSpace {
        WithinSpace { holes: Matrix::new(ni, ni), particles: Matrix::new(ns, ns) }
    }

    /// Adds `case`'s part: `t` its amplitudes over all its external sets (k x columns, `Case::external_sets` order),
    /// in its orthonormal basis. One-shot; allocates the case's amplitudes laid out by the index of each side.
    pub fn add(&mut self, case: Case, t: &MatrixView<'_, f64>) {
        let (ni, ns) = (self.holes.rows(), self.particles.rows());
        assert_eq!(t.cols(), case.external_count(ni, ns), "{}: amplitudes over all its external sets", case.name());
        add_side(&mut self.holes.view_mut(), case, t, [ni, ns], true);
        add_side(&mut self.particles.view_mut(), case, t, [ni, ns], false);
    }

    /// The blocks of a first-order wave function spread over the ranks of `comm`, over `ni` inactive and `ns` secondary
    /// orbitals, the same on every rank: each case's functions `k(case)` (in its orthonormal basis), its columns
    /// handled here `held(case)` (each column on one rank; E, G, H in runs of whole groups, `Case::rank_groups`), and
    /// their amplitudes made by `amplitudes(case, columns, out)` (k x columns, column-major) for any run of them.
    /// Buffers of at most `buffer` doubles (rounds of the particle blocks, batches of W). Collective.
    pub fn over_ranks(
        [ni, ns]: [usize; 2],
        k: &dyn Fn(Case) -> usize,
        held: &dyn Fn(Case) -> Range<usize>,
        amplitudes: &mut Amplitudes<'_>,
        buffer: usize,
        comm: &Communicator,
    ) -> Result<WithinSpace, String> {
        let mut sum = WithinSpace::new(ni, ns);
        // The small cases summed whole, added on rank 0.
        for case in [Case::A, Case::BPlus, Case::BMinus, Case::C, Case::D, Case::FPlus, Case::FMinus] {
            let (k, columns) = (k(case), held(case));
            if k == 0 || case.external_count(ni, ns) == 0 {
                continue;
            }
            let mut whole = Matrix::<f64>::new(k, case.external_count(ni, ns));
            if !columns.is_empty() {
                amplitudes(case, columns.clone(), whole.view_columns_mut(columns).get_data_mut())?;
            }
            comm.sum(whole.get_data_mut()).map_err(|e| e.to_string())?;
            if comm.rank() == 0 {
                sum.add(case, &whole.view());
            }
        }
        for case in [Case::EPlus, Case::EMinus, Case::GPlus, Case::GMinus, Case::HPlus, Case::HMinus] {
            let k = k(case);
            if k == 0 || case.external_count(ni, ns) == 0 {
                continue;
            }
            let shape = Shape::of(case, ni, ns);
            sum.holes_local(case, &shape, k, held(case), amplitudes, buffer)?;
            sum.particles_in_rounds(case, &shape, k, rank_units(case, ni, ns, comm), amplitudes, buffer, comm)?;
        }
        comm.sum(sum.holes.get_data_mut()).map_err(|e| e.to_string())?;
        comm.sum(sum.particles.get_data_mut()).map_err(|e| e.to_string())?;
        Ok(sum)
    }

    /// The hole block of E, G or H from this rank's whole groups `held`, a run of them at a time: per group u and
    /// function, the vector over x.
    fn holes_local(&mut self, case: Case, shape: &Shape, k: usize, held: Range<usize>, amplitudes: &mut Amplitudes<'_>, buffer: usize) -> Result<(), String> {
        let (x, units) = (shape.x, held.start / shape.x.max(1)..held.end / shape.x.max(1));
        let per = (buffer / (x * k).max(1)).max(1);
        let (mut t, mut vectors) = (vec![0.0; per.min(units.len()) * x * k], Matrix::<f64>::new(x, per.min(units.len()) * k));
        for start in units.clone().step_by(per) {
            let run = start..(start + per).min(units.end);
            let t = &mut t[..run.len() * x * k];
            amplitudes(case, x * run.start..x * run.end, t)?;
            // Column (u, function) of the vectors: function `f` of every column of group u.
            let mut v = MatrixViewMut::new(x, run.len() * k, &mut vectors.get_data_mut()[..x * run.len() * k]);
            for (u, group) in t.chunks_exact(x * k).enumerate() {
                for (f, target) in v.view_columns_mut(u * k..u * k + k).iter_col_mut().enumerate() {
                    for (value, column) in target.iter_mut().zip(group.chunks_exact(k)) {
                        *value = column[f];
                    }
                }
            }
            add_vectors(&mut self.holes.view_mut(), shape.holes.as_ref().map(|(pairs, sign)| (pairs.as_slice(), *sign)), &v.view(), buffer);
        }
        Ok(())
    }

    /// The particle block of E, G or H over the ranks, in rounds over blocks of x: rank r takes x in
    /// `round.start + r q` on (q per rank, from `buffer`), receives every rank's groups' amplitudes for them, and adds
    /// the vector over u (E) or W (G, H) of each (x, function). `units[r]` the groups (u) of rank r.
    #[allow(clippy::too_many_arguments)]
    fn particles_in_rounds(&mut self, case: Case, shape: &Shape, k: usize, units: Vec<Range<usize>>, amplitudes: &mut Amplitudes<'_>, buffer: usize, comm: &Communicator) -> Result<(), String> {
        let (x, u_count, ranks, me) = (shape.x, shape.u, comm.size(), comm.rank());
        let q = (buffer / (k * u_count).max(1)).max(1).min(x.div_ceil(ranks).max(1));
        let mine = units[me].clone();
        let (mut t, mut send, mut received) = (vec![0.0; ranks * q * k], vec![0.0; ranks * q * k * mine.len()], vec![0.0; q * k * u_count]);
        let mut data = Matrix::<f64>::new(u_count, q * k);
        let (mut send_counts, mut send_displs, mut recv_counts, mut recv_displs) = (vec![0i32; ranks], vec![0i32; ranks], vec![0i32; ranks], vec![0i32; ranks]);
        for round in (0..x).step_by(ranks * q) {
            let block = |r: usize| (round + r * q).min(x)..(round + (r + 1) * q).min(x);
            let all = round..(round + ranks * q).min(x);
            // Every rank's x of this round, per group of mine: (x, function) in order, so a rank's part is contiguous.
            let mut at = 0;
            for r in 0..ranks {
                let count = block(r).len() * k * mine.len();
                (send_counts[r], send_displs[r]) = (count as i32, at as i32);
                at += count;
                let theirs = block(me).len() * k * units[r].len();
                recv_counts[r] = theirs as i32;
            }
            let mut offset = 0;
            for (r, displ) in recv_displs.iter_mut().enumerate() {
                *displ = offset as i32;
                offset += recv_counts[r] as usize;
            }
            for (local, u) in mine.clone().enumerate() {
                let t = &mut t[..all.len() * k];
                if !all.is_empty() {
                    amplitudes(case, x * u + all.start..x * u + all.end, t)?;
                }
                for (r, &base) in send_displs.iter().enumerate() {
                    let (block, base) = (block(r), base as usize);
                    for (b, xx) in block.clone().enumerate() {
                        for f in 0..k {
                            send[base + (b * k + f) * mine.len() + local] = t[(xx - all.start) * k + f];
                        }
                    }
                }
            }
            comm.all_to_all(&send[..at], &send_counts, &send_displs, &mut received[..offset], &recv_counts, &recv_displs).map_err(|e| e.to_string())?;
            // Into the columns (x, function) over every u.
            let columns = block(me).len() * k;
            let mut v = MatrixViewMut::new(u_count, columns, &mut data.get_data_mut()[..u_count * columns]);
            for (r, theirs) in units.iter().enumerate() {
                let part = &received[recv_displs[r] as usize..][..recv_counts[r] as usize];
                for (column, segment) in v.iter_col_mut().zip(part.chunks_exact(theirs.len().max(1))) {
                    column[theirs.clone()].copy_from_slice(segment);
                }
            }
            if columns > 0 {
                add_vectors(&mut self.particles.view_mut(), shape.particles.as_ref().map(|(pairs, sign)| (pairs.as_slice(), *sign)), &v.view(), buffer);
            }
        }
        Ok(())
    }
}

/// What the density over `ranks` ranks holds on a rank at most, in bytes (memory plans), over `ni` inactive, `na`
/// active and `ns` secondary orbitals: `over_ranks`'s buffers (a round's amplitudes sent and received, its vectors, a
/// batch of W, about four `BUFFER`s), the small cases whole (A to D, F) and both blocks twice; and NEVPT2's amplitudes
/// of every case but H over this rank's columns.
pub fn over_ranks_bytes([ni, na, ns]: [usize; 3], ranks: usize) -> usize {
    let small: usize = [Case::A, Case::BPlus, Case::BMinus, Case::C, Case::D, Case::FPlus, Case::FMinus].iter().map(|case| case.label_count(na) * case.external_count(ni, ns)).max().unwrap_or(0);
    let kept: usize = Case::ALL
        .iter()
        .filter(|case| case.plus() != Case::HPlus)
        .map(|&case| case.label_count(na) * (0..ranks.max(1)).map(|r| case.columns_of_groups(&case.rank_groups(ni, ns, r, ranks.max(1)), ni).len()).max().unwrap_or(0))
        .sum();
    8 * (4 * BUFFER + small + 2 * (ni * ni + ns * ns) + kept)
}

/// The groups of E, G or H every rank of `comm` handles (u, `Case::rank_groups`, in the case's own numbering).
fn rank_units(case: Case, ni: usize, ns: usize, comm: &Communicator) -> Vec<Range<usize>> {
    let x = Shape::of(case, ni, ns).x.max(1);
    (0..comm.size()).map(|r| {
        let columns = case.columns_of_groups(&case.rank_groups(ni, ns, r, comm.size()), ni);
        columns.start / x..columns.end / x
    }).collect()
}

/// The structure of E's, G's or H's columns, x + n_x u: x the inactive index (G) or pair (E, H), u the secondary index
/// (E) or pair (G, H), in the case's numbering; the pairs of each, with the case's sign, when they are pairs.
struct Shape {
    x: usize,
    u: usize,
    holes: Option<(Vec<(usize, usize)>, f64)>,
    particles: Option<(Vec<(usize, usize)>, f64)>,
}

impl Shape {
    fn of(case: Case, ni: usize, ns: usize) -> Shape {
        let sign = if case.is_minus() { -1.0 } else { 1.0 };
        let (holes, particles) = case.external();
        let inactive_pairs = |minus: bool| -> Vec<(usize, usize)> { (if minus { Case::BMinus } else { Case::BPlus }).external_sets(ni, 0).map(|[i, j, _, _]| (i, j)).collect() };
        let secondary_pairs = |minus: bool| -> Vec<(usize, usize)> { (if minus { Case::FMinus } else { Case::FPlus }).external_sets(0, ns).map(|[_, _, a, b]| (a, b)).collect() };
        let holes = (holes == 2).then(|| (inactive_pairs(case.is_minus()), sign));
        let particles = (particles == 2).then(|| (secondary_pairs(case.is_minus()), sign));
        let x = holes.as_ref().map_or(ni, |(pairs, _)| pairs.len());
        let u = particles.as_ref().map_or(ns, |(pairs, _)| pairs.len());
        Shape { x, u, holes, particles }
    }
}

/// `target += V V^T` for the columns of `vectors` over one index, or with `pairs` (the pairs (p, q) the rows stand for,
/// and the sign) `target += sum W W^T`, W each column made a matrix (`add_side`'s), a batch of them at a time within
/// `buffer` doubles.
fn add_vectors(target: &mut MatrixViewMut<'_, f64>, pairs: Option<(&[(usize, usize)], f64)>, vectors: &MatrixView<'_, f64>, buffer: usize) {
    let n = target.rows();
    let Some((pairs, sign)) = pairs else {
        vectors.matmul_scaled_prealloc(&vectors.view_transposed(), target, 1.0, 1.0);
        return;
    };
    let batch = (buffer / (n * n).max(1)).clamp(1, vectors.cols().max(1));
    let mut w = Matrix::<f64>::new(n, n * batch);
    for start in (0..vectors.cols()).step_by(batch) {
        let columns = start..(start + batch).min(vectors.cols());
        let mut w = MatrixViewMut::new(n, n * columns.len(), &mut w.get_data_mut()[..n * n * columns.len()]);
        w.get_data_mut().fill(0.0);
        for (c, column) in columns.clone().enumerate() {
            for (&(p, q), &value) in pairs.iter().zip(vectors.get_col(column)) {
                if p == q {
                    w[(p, n * c + p)] = std::f64::consts::SQRT_2 * value;
                } else {
                    w[(p, n * c + q)] = value;
                    w[(q, n * c + p)] = sign * value;
                }
            }
        }
        w.view().matmul_scaled_prealloc(&w.view().view_transposed(), target, 1.0, 1.0);
    }
}

/// One side's part of `case` into `target` (`holes`: over the inactive orbitals, else the secondary ones): the
/// amplitudes laid out with the side's index (or pair) as rows and every (other index, function) as columns, A, or as
/// W blocks side by side for a pair; then A A^T (W W^T) added, one product.
fn add_side(target: &mut MatrixViewMut<'_, f64>, case: Case, t: &MatrixView<'_, f64>, [ni, ns]: [usize; 2], holes: bool) {
    let (counts, k) = (case.external(), t.rows());
    let (count, n, other) = if holes { (counts.0, ni, (counts.1, ns)) } else { (counts.1, ns, (counts.0, ni)) };
    if count == 0 || k == 0 || t.cols() == 0 {
        return;
    }
    // The other side's index: none, one orbital, or a pair p + n q.
    let positions = match other.0 {
        0 => 1,
        1 => other.1,
        _ => other.1 * other.1,
    };
    let split = |[i, j, a, b]: [usize; 4]| -> ([usize; 2], usize) {
        let (own, theirs) = if holes { ([i, j], [a, b]) } else { ([a, b], [i, j]) };
        let position = match other.0 {
            0 => 0,
            1 => theirs[0],
            _ => theirs[0] + other.1 * theirs[1],
        };
        (own, position)
    };
    let sign = if case.is_minus() { -1.0 } else { 1.0 };
    let width = if count == 1 { positions * k } else { n * positions * k };
    let mut a = Matrix::<f64>::new(n, width);
    for (column, external) in t.iter_col().zip(case.external_sets(ni, ns)) {
        let ([p, q], position) = split(external);
        for (function, &value) in column.iter().enumerate() {
            let at = position * k + function;
            if count == 1 {
                a[(p, at)] = value;
            } else if p == q {
                a[(p, n * at + p)] = std::f64::consts::SQRT_2 * value;
            } else {
                a[(p, n * at + q)] = value;
                a[(q, n * at + p)] = sign * value;
            }
        }
    }
    a.view().matmul_scaled_prealloc(&a.view_transposed(), target, 1.0, 1.0);
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::vector_math;

    use super::*;
    use crate::orthonormal::{orthonormal_basis, LinearDependence};
    use crate::overlap::overlap;
    use std::ops::Range;

    use crate::test_support::{function, reference, Lcg};

    /// The blocks against the explicit first-order vector: random amplitudes in each case's orthonormal basis (X of its
    /// metric), Psi1 summed from the explicit functions, its 1-RDM's inactive block less 2 <Psi1|Psi1> on the
    /// diagonal and its secondary block, for every case alone and all together; a singlet, a doublet, a triplet.
    #[test]
    fn the_blocks_are_those_of_the_explicit_first_order_vector() {
        let (ni, na, ns) = (2, 3, 3);
        for (n_alpha, n_beta, seed) in [(2, 1, 131), (2, 2, 132), (2, 0, 133)] {
            let (d, full, c0) = reference(ni, na, ns, n_alpha, n_beta, seed);
            let mut rng = Lcg(seed + 7);
            let mut psi1_all = vec![0.0; c0.len()];
            let mut ours_all = WithinSpace::new(ni, ns);
            for case in Case::ALL {
                let (labels, externals) = (case.labels(na), case.externals(ni, ns));
                if labels.is_empty() || externals.is_empty() {
                    continue;
                }
                let mut s = Matrix::<f64>::new(labels.len(), labels.len());
                overlap(case, &d, &mut s.view_mut());
                let (y, _) = orthonormal_basis(&s, &LinearDependence::default());
                let t = Matrix::<f64>::new_from_vec(y.cols(), externals.len(), (0..y.cols() * externals.len()).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice());
                let coefficients = y.matmul(&t);
                let mut psi1 = vec![0.0; c0.len()];
                for (column, &[i, j, a, b]) in coefficients.iter().zip(&externals) {
                    let global = [i, j, a + ni + na, b + ni + na];
                    for (&c, &label) in column.iter().zip(&labels) {
                        vector_math::add_scaled_in_place(&mut psi1, &function(&full, &c0, case, label, global, ni), c);
                    }
                }
                vector_math::add_in_place(&mut psi1_all, &psi1);
                let mut ours = WithinSpace::new(ni, ns);
                ours.add(case, &t.view());
                ours_all.add(case, &t.view());
                let norm = vector_math::dot(&psi1, &psi1);
                assert!((norm - vector_math::dot(t.get_data(), t.get_data())).abs() < 1e-10, "{}: <Psi1|Psi1> is T . T", case.name());
                compare(&ours, &full.rdm1(&psi1, &psi1), norm, [ni, na, ns], &format!("{} ({n_alpha} alpha, {n_beta} beta)", case.name()));
            }
            let norm = vector_math::dot(&psi1_all, &psi1_all);
            compare(&ours_all, &full.rdm1(&psi1_all, &psi1_all), norm, [ni, na, ns], &format!("all cases ({n_alpha} alpha, {n_beta} beta)"));
        }
    }

    /// Over the ranks (each case's columns split by its groups, `Case::rank_groups`), with buffers small enough for
    /// several rounds and batches, the blocks equal one rank's of all the amplitudes; random amplitudes, 1 to 3
    /// functions a case. One rank under `cargo test`; every rank under `mpirun -n k <test binary> on_all_ranks`.
    #[test]
    fn the_blocks_over_the_ranks_equal_one_ranks_on_all_ranks() {
        let world = runtime::communicator::world_for_tests();
        for (ni, ns, seed) in [(3, 4, 141), (4, 3, 142), (2, 5, 143)] {
            let mut rng = Lcg(seed);
            let amplitudes: Vec<Matrix<f64>> = Case::ALL
                .iter()
                .enumerate()
                .map(|(c, case)| {
                    let (k, count) = (1 + c % 3, case.external_count(ni, ns));
                    Matrix::<f64>::new_from_vec(k, count, (0..k * count).map(|_| rng.next()).collect::<Vec<_>>().into_boxed_slice())
                })
                .collect();
            let position = |case: Case| Case::ALL.iter().position(|&c| c == case).unwrap();
            let mut one = WithinSpace::new(ni, ns);
            for (case, t) in Case::ALL.iter().zip(&amplitudes) {
                one.add(*case, &t.view());
            }
            let held = |case: Case| case.columns_of_groups(&case.rank_groups(ni, ns, world.rank(), world.size()), ni);
            let mut make = |case: Case, columns: Range<usize>, out: &mut [f64]| -> Result<(), String> {
                out.copy_from_slice(amplitudes[position(case)].view_columns(columns).get_data());
                Ok(())
            };
            for buffer in [7, 40, BUFFER] {
                let many = WithinSpace::over_ranks([ni, ns], &|case| amplitudes[position(case)].rows(), &held, &mut make, buffer, &world).unwrap();
                for (name, a, b) in [("holes", &one.holes, &many.holes), ("particles", &one.particles, &many.particles)] {
                    let worst = a.get_data().iter().zip(b.get_data()).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
                    assert!(worst < 1e-12, "{ni} inactive, {ns} secondary, buffer {buffer}, {} rank(s): {name} off by {worst:e}", world.size());
                }
            }
        }
    }

    /// `ours` against the explicit 1-RDM `gamma` of a first-order vector of norm `norm` (squared).
    fn compare(ours: &WithinSpace, gamma: &Matrix<f64>, norm: f64, [ni, na, _]: [usize; 3], label: &str) {
        let mut largest = 0.0f64;
        for (j, column) in ours.holes.iter_col().enumerate() {
            for (i, &h) in column.iter().enumerate() {
                let expected = gamma[(i, j)] - if i == j { 2.0 * norm } else { 0.0 };
                largest = largest.max((-h - expected).abs());
            }
        }
        let offset = ni + na;
        for (b, column) in ours.particles.iter_col().enumerate() {
            for (a, &value) in column.iter().enumerate() {
                largest = largest.max((value - gamma[(offset + a, offset + b)]).abs());
            }
        }
        assert!(largest < 1e-10, "{label}: off by {largest:e}");
    }
}
