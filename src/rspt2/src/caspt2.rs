// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// SS-CASPT2: the first-order equation (H0 - E0) c = -V over all cases, with the
// couplings between them, solved by preconditioned conjugate gradients (H eliminated, below); E2 by the Hylleraas
// functional 2 V . c + c . (H0 - E0) c (equal to V . c at convergence, but off only quadratically in the residual), the
// reference weight 1 / (1 + c . c).
//
// Each case is worked in the basis that is orthonormal (X, `orthonormal`) and diagonalizes its Fock block (W): Y = X W,
// m x k. There H0 - E0 is diagonal within a case (`e_k + Delta_ext - f1`, as in `diagonal`), the preconditioner, and
// the couplings (`couplings`) become, per connection, `coefficient * M_o` with `M_o = Y_X^T (sum_w f(w, o) T_w) Y_Y`,
// one kX x kY matrix per coupling and inactive or secondary orbital o, built once before the iterations; the
// connections themselves are made from the external indices on every application, never stored. The vector is the
// cases' (k x n_ext) blocks one after the other.
//
// Case H is eliminated exactly: its block of H0 - E0 is diagonal (D_H, one function per external set, the shift
// included) and it couples only to D, E and G, so the equation for the other cases X is the Schur complement's,
// (A_XX - A_XH D_H^-1 A_HX) c_X = -V_X + A_XH D_H^-1 V_H, and c_H = -D_H^-1 (V_H + A_HX c_X). Both H terms are
// applied by streaming H's columns a chunk at a time (gathering A_HX x over a chunk's connections, then scattering
// back), so H's amplitudes are never held; after the solve one more stream gives c_H's share of V . c, of c . (H0 - E0)
// c and of c . c. Nor is V_H: it is remade from the integrals (`rhs`) for each chunk it is used in.
//
// Every off-diagonal element of the pseudocanonical f couples: f_kw, f_wc, and f_kc (inactive-secondary: not zero for
// a state-specific Fock matrix after SA-CASSCF). A coupling through f_kc has no sum over active w: one matrix, its Fock
// element folded into each connection's coefficient.
//
// The shifts (IPEA and imaginary; there is no real level shift): IPEA in the cases' Fock blocks (`fock_block`), so in
// the diagonal bases and the couplings alike. The imaginary shift (N. Forsberg, P.-Å. Malmqvist, Chem. Phys. Lett. 274,
// 196 (1997)) adds eps^2 / d to each diagonal element d of H0 - E0 in the diagonal bases (the denominators become
// d + eps^2 / d, never smaller than 2 eps in size); the equation is solved with it, and E2 is the Hylleraas functional
// of the unshifted H0 at that solution, which removes the shift's error to first order (OpenMolcas's "E2
// (variational)"; V . c is its non-variational E2).
//
// Memory: five vectors of the amplitudes a rank holds of the cases solved for (V and the PCG's c, r, p, Ap);
// the diagonal of H0 - E0 is made where it is used, from each case's e_k and each column's Delta_ext. Allocation: setup
// per state (bases, V a chunk of columns at a time, coupling matrices) allocates; the iterations do not.

use std::ops::Range;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;
use runtime::communicator::Communicator;

use crate::cases::Case;
use crate::couplings::{active_element, external_element, for_each_connection, Connection, Via, COUPLINGS};
use crate::densities::Densities;
use crate::fock_block::{external_energy, fock_block, FockContractions};
use crate::integrals::IntegralClasses;
use crate::orthonormal::{orthonormal_basis, LinearDependence};
use crate::overlap::overlap;
use crate::rhs::rhs;
use crate::second_order::{self, WithinSpace};

/// Convergence and linear dependence.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// The linear-dependence cut (`orthonormal`).
    pub linear_dependence: LinearDependence,
    /// The residual norm at which the solve stops.
    pub residual: f64,
    /// The cap on the PCG iterations.
    pub max_iterations: usize,
    /// The IPEA shift (Eh; 0 for none).
    pub ipea: f64,
    /// The imaginary level shift eps (Eh; 0 for none).
    pub imaginary_shift: f64,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings { linear_dependence: LinearDependence::default(), residual: 1e-6, max_iterations: 200, ipea: 0.0, imaginary_shift: 0.0 }
    }
}

/// One state's SS-CASPT2.
#[derive(Debug, Clone)]
pub struct Caspt2Result {
    /// The Hylleraas (variational) E2, the imaginary shift corrected for.
    pub e2: f64,
    /// V . c: with the imaginary shift, the shifted equation's E2 (OpenMolcas's non-variational E2).
    pub e2_nonvariational: f64,
    /// The reference weight `1 / (1 + <Psi1|Psi1>)`.
    pub reference_weight: f64,
    /// E2 split by case, V . c - eps^2 sum c^2 / d over each case's block (the converged form of the Hylleraas E2).
    pub per_case: Vec<(Case, f64)>,
    /// E2 with the couplings dropped, per case (`E2[DIAGONAL]`; with the shifts, the imaginary one corrected for
    /// alike).
    pub diagonal: Vec<(Case, f64)>,
    /// PCG iterations taken.
    pub iterations: usize,
    /// The final residual norm.
    pub residual: f64,
    /// Whether the residual reached `Settings::residual` within `Settings::max_iterations`; if not, the result is the
    /// last iterate's (the Hylleraas E2 is off quadratically in the residual).
    pub converged: bool,
}

/// The first-order wave function of one state J: Psi1_J = sum over the cases of their functions times Y (the diagonal
/// basis) times the case's amplitudes, those of the cases solved for in `c` as this rank holds them (`Block`), over the
/// ranks of `comm`; of H (eliminated, never held) its V . c and c . c over all ranks, `h`, and the state's gamma0.
/// Memory: the cases' Y (labels x k) and one amplitude per function held but H's.
#[derive(Debug, Clone)]
pub struct Solution {
    pub(crate) blocks: Vec<Block>,
    pub(crate) c: Vec<f64>,
    pub(crate) h: [f64; 2],
    pub(crate) gamma0: f64,
    pub(crate) comm: Communicator,
}

impl Solution {
    /// The blocks with amplitudes in `c`: of the cases solved for, with columns this rank handles.
    fn solved(&self) -> impl Iterator<Item = &Block> {
        self.blocks.iter().filter(|b| !eliminated(b.case) && b.k > 0 && !b.share.is_empty())
    }

    /// The reference weight `1 / (1 + <Psi1|Psi1>)`, `<Psi1|Psi1> = c . c` (each case's basis Y orthonormal).
    /// Collective.
    pub fn reference_weight(&self) -> Result<f64, String> {
        let mut norm = [self.solved().map(|b| vector_math::dot(&self.c[b.shared()], &self.c[b.shared()])).sum::<f64>()];
        self.comm.sum(&mut norm).map_err(|e| e.to_string())?;
        Ok(1.0 / (1.0 + norm[0] + self.h[1]))
    }

    /// `<I|H|Psi1_J>`, this wave function's state being J (MS-CASPT2 and QD-NEVPT2):
    /// with the densities `d` of the pair (bra J, ket I) and the integral classes `g`, both in J's pseudocanonical
    /// orbitals as its solve, `sum over the cases of c . (Y^T V^JI)` (`rhs` of the pair), each rank its share of the
    /// columns. H's V is its metric (4 gamma0, 12 gamma0) times integrals alone, so its V^JI is gamma0^JI / gamma0^JJ
    /// times its own V, and its part that times its V . c. With I = J it is V . c, the non-variational E2. Once per
    /// pair; allocates per case. Collective.
    pub fn coupling(&self, d: &Densities, g: &IntegralClasses) -> Result<f64, String> {
        let Solution { c, h, gamma0, comm, .. } = self;
        let mut sum = [self
            .solved()
            .map(|b| {
                let m = b.y.rows();
                let mut s = Matrix::<f64>::new(m, m);
                overlap(b.case, d, &mut s.view_mut());
                let mut raw = Matrix::<f64>::new(m, b.share.len());
                rhs(b.case, d, g, &s.view(), b.share.clone(), &mut raw.view_mut());
                let projected = b.y.view_transposed().matmul(&raw);
                vector_math::dot(projected.get_data(), &c[b.shared()])
            })
            .sum::<f64>()];
        comm.sum(&mut sum).map_err(|e| e.to_string())?;
        Ok(sum[0] + d.gamma0 / gamma0 * h[0])
    }
}

/// One case in its diagonal basis, as a rank holds it: the columns (external sets) `first..first + externals` of the
/// case's V, at `offset` in the vector, k amplitudes each; of them it handles `share` once in sums over the ranks (G
/// and H: all it holds; the other cases, held whole on every rank: an even part).
#[derive(Debug, Clone)]
pub(crate) struct Block {
    pub(crate) case: Case,
    /// Y = X W (labels x k).
    pub(crate) y: Matrix<f64>,
    pub(crate) k: usize,
    pub(crate) first: usize,
    pub(crate) externals: usize,
    pub(crate) offset: usize,
    pub(crate) share: Range<usize>,
}

impl Block {
    /// Where the amplitudes of the global columns `columns` (held here) are in the vector.
    fn elements(&self, columns: Range<usize>) -> Range<usize> {
        self.offset + (columns.start - self.first) * self.k..self.offset + (columns.end - self.first) * self.k
    }

    /// Where the amplitudes of `share` are in the vector.
    pub(crate) fn shared(&self) -> Range<usize> {
        self.elements(self.share.clone())
    }

    /// The columns held.
    fn held(&self) -> Range<usize> {
        self.first..self.first + self.externals
    }
}

/// Whether the case's amplitudes are split over the ranks (`Case::rank_groups`): those with two secondary indices (F,
/// G, H; G and H the largest by far), by their secondary pairs, the same to a rank for every one of them and both
/// signs, so that their couplings with each other (F-G, G-H) stay on the rank, as do their integrals; and E, by its
/// secondary index (its couplings with A, B and D land in its own columns or in those cases, held whole; with H it is
/// gathered, `Spread`). The others are held whole on every rank.
fn split_over_ranks(case: Case) -> bool {
    case.external().1 == 2 || case.plus() == Case::EPlus
}

/// E over the ranks as H's stream needs it whole (`caspt2`, several ranks): every rank's E+ and E- amplitudes (those of
/// its run of E's groups, the secondary index a) at `rank * part` of a gathered buffer, E+ first, padded to the
/// longest part. Where an E column is there: its group's rank, then its place in that rank's part.
struct Spread {
    part: usize,
    /// Per rank: its first E+ and E- columns, and where its E- amplitudes start in its part.
    ranks: Vec<[usize; 3]>,
    /// The rank of each of E's groups.
    owner: Vec<usize>,
    /// The functions per column (k) and the columns per group (the inactive pairs) of E+ and E-.
    k: [usize; 2],
    run: [usize; 2],
}

impl Spread {
    fn new(ni: usize, ns: usize, ranks: usize, k: [usize; 2]) -> Spread {
        let (mut parts, mut owner, mut part) = (Vec::with_capacity(ranks), vec![0; Case::EPlus.group_count(ni, ns)], 0);
        for r in 0..ranks {
            let groups = Case::EPlus.rank_groups(ni, ns, r, ranks);
            owner[groups.clone()].fill(r);
            let (plus, minus) = (Case::EPlus.columns_of_groups(&groups, ni), Case::EMinus.columns_of_groups(&groups, ni));
            parts.push([plus.start, minus.start, k[0] * plus.len()]);
            part = part.max(k[0] * plus.len() + k[1] * minus.len());
        }
        let run = [Case::EPlus, Case::EMinus].map(|case| if ns > 0 { case.group_columns(0, ni).len().max(1) } else { 1 });
        Spread { part, ranks: parts, owner, k, run }
    }

    /// Where E's (`case`'s) column `column` is in the gathered buffer.
    fn at(&self, case: Case, column: usize) -> Range<usize> {
        let sign = usize::from(case.is_minus());
        let rank = self.owner[column / self.run[sign]];
        let [plus, minus, minus_start] = self.ranks[rank];
        let start = rank * self.part + if sign == 0 { (column - plus) * self.k[0] } else { minus_start + (column - minus) * self.k[1] };
        start..start + self.k[sign]
    }
}

/// The scratch of `caspt2`'s H stream: a chunk of H's columns (t) and of its V (v), and with E spread over the ranks,
/// this rank's part of E to send and E gathered (in) and H's contributions to it (out), whole; for the stream by
/// secondary pairs (`PairStream`) the G products of one pair (`p`, n_i x n_i), the E products (`r`, two runs of the
/// inactive pairs) and per H block D's products `s` and contributions `u` (n_i n_s each).
struct Scratch {
    t: Vec<f64>,
    v: Vec<f64>,
    send: Vec<f64>,
    e_in: Vec<f64>,
    e_out: Vec<f64>,
    p: Vec<f64>,
    r: Vec<f64>,
    s: Vec<Vec<f64>>,
    u: Vec<Vec<f64>>,
    w: Vec<Vec<f64>>,
    z: Vec<Vec<f64>>,
    ew: Vec<Vec<f64>>,
    ez: Vec<Vec<f64>>,
    et: Vec<f64>,
    ey: Vec<f64>,
}

/// G's couplings of one G block (G's columns, like H's, grouped by secondary pair: all of one pair's inactive orbitals
/// at once): per coupling the block it reaches and its M (C through f_kc: k_C x k_G; D through f_wc: k_D x k_G per
/// secondary orbital; F through f_kw: k_F x k_G per inactive orbital).
struct GPairs<'m> {
    y: usize,
    c: Option<(usize, &'m [f64])>,
    d: Option<(usize, &'m [f64])>,
    f: Option<(usize, &'m [f64])>,
}

/// The normalization of a pair (p, q) in a + case's connections, 1 / sqrt(1 + delta_pq); 1 in a - case's.
fn pair_norm(minus: bool, p: usize, q: usize) -> f64 {
    if minus || p != q { 1.0 } else { std::f64::consts::FRAC_1_SQRT_2 }
}

/// H's couplings of one H block for the stream by secondary pairs: per coupling the block it reaches and its M (G
/// through f_kw: k_G x n_i, a column per inactive orbital; E through f_wc: k_E x n_s; D through f_kc: k_D).
struct PairStream<'m> {
    y: usize,
    g: Option<(usize, &'m [f64])>,
    e: Option<(usize, &'m [f64])>,
    d: Option<(usize, &'m [f64])>,
}

/// Whether the case is eliminated from the equation (H: its H0 block is diagonal, its amplitudes made from the
/// others').
fn eliminated(case: Case) -> bool {
    case.plus() == Case::HPlus
}

/// H's columns streamed at once (its block of the vector has one amplitude per column).
const H_CHUNK: usize = 1 << 16;

/// The part `rank` of `0..n` split evenly over `ranks` (contiguous, in order).
fn part(n: usize, rank: usize, ranks: usize) -> Range<usize> {
    n * rank / ranks..n * (rank + 1) / ranks
}

/// The columns of `case`'s V that `rank` of `ranks` holds, and the ones it handles once (`Block`).
fn columns(case: Case, ni: usize, ns: usize, rank: usize, ranks: usize) -> (Range<usize>, Range<usize>) {
    let count = case.external_count(ni, ns);
    if split_over_ranks(case) {
        let held = case.columns_of_groups(&case.rank_groups(ni, ns, rank, ranks), ni);
        (held.clone(), held)
    } else {
        (0..count, part(count, rank, ranks))
    }
}

/// The most columns of `case`'s V any of `ranks` ranks holds, and the most it handles once.
fn most_columns(case: Case, ni: usize, ns: usize, ranks: usize) -> (usize, usize) {
    (0..ranks.max(1)).map(|rank| columns(case, ni, ns, rank, ranks.max(1))).fold((0, 0), |(h, s), (held, share)| (h.max(held.len()), s.max(share.len())))
}

/// One coupling in the diagonal bases: the cases (X, Y) and their blocks, through which Fock elements, and M_o (kX x
/// kY) for every orbital o.
struct Coupling {
    cases: (Case, Case),
    via: Via,
    x: usize,
    y: usize,
    /// M_o (kX x kY) as column o: (kX kY) x (inactive or secondary orbitals), one column through f_kc.
    m: Matrix<f64>,
}

/// The amplitudes of the first-order wave function over `ni` inactive, `na` active and `ns` secondary orbitals before
/// the linear-dependence cut (an upper bound of the solved count): for memory plans.
pub fn amplitude_count([ni, na, ns]: [usize; 3]) -> usize {
    Case::ALL.iter().map(|case| case.label_count(na) * case.external_count(ni, ns)).sum()
}

/// The amplitudes a rank holds of `caspt2`'s vector over `ranks` ranks (`split_over_ranks`), at most, of the cases
/// solved for and of H (eliminated: its V's columns): for memory plans.
pub fn held_amplitude_count([ni, na, ns]: [usize; 3], ranks: usize) -> (usize, usize) {
    let held = |out: bool| -> usize { Case::ALL.into_iter().filter(|&case| eliminated(case) == out).map(|case| case.label_count(na) * most_columns(case, ni, ns, ranks).0).sum() };
    (held(false), held(true))
}

/// What a `Solution` holds on a rank (the amplitudes of the cases solved for and each case's Y), in bytes, at most, the
/// amplitudes split over `ranks` as `caspt2` splits them: for memory plans.
pub fn solution_bytes(dims: [usize; 3], ranks: usize) -> usize {
    let bases: usize = Case::ALL.iter().map(|case| case.label_count(dims[1]).pow(2)).sum();
    8 * (held_amplitude_count(dims, ranks).0 + bases)
}

/// What `Solution::coupling` holds at once on a rank, in bytes, at most (memory plans): the largest case's S, its V
/// and V in the diagonal basis over the rank's share of the columns.
pub fn coupling_bytes([ni, na, ns]: [usize; 3], ranks: usize) -> usize {
    let largest = Case::ALL.iter().map(|&case| {
        let m = case.label_count(na);
        m * m + 2 * m * most_columns(case, ni, ns, ranks).1
    });
    8 * largest.max().unwrap_or(0)
}

/// The columns of V made at once in the solve's setup: at most this many doubles of V before projection (`rhs`'s
/// coefficients as many), or one column.
const RHS_CHUNK: usize = 1 << 20;

/// What `caspt2` holds on a rank while it runs over `ranks` ranks, in bytes, at most (memory plans): five vectors of
/// the amplitudes held of the cases solved for (V and the PCG's c, r, p, Ap; the diagonal of H0 - E0 is made where it
/// is used), two chunks of H's scratch (`H_CHUNK`: H's amplitudes and V are never held); on several ranks E
/// gathered twice and this rank's part of it (`Spread`, the parts padded to the longest); every case's
/// metric, and the largest case's metric work (F, X, W, Y, m x m, and a chunk of V before projection with `rhs`'s
/// coefficients, `RHS_CHUNK`); every coupling's M (k_X k_Y x the orbitals it goes through).
pub fn solve_bytes(dims @ [ni, na, ns]: [usize; 3], ranks: usize) -> usize {
    let metric = Case::ALL
        .iter()
        .map(|&case| {
            let m = case.label_count(na);
            4 * m * m + 2 * (m * most_columns(case, ni, ns, ranks).0).min(RHS_CHUNK.max(m))
        })
        .max()
        .unwrap_or(0);
    let metrics: usize = Case::ALL.iter().map(|case| case.label_count(na).pow(2)).sum();
    let couplings: usize = COUPLINGS
        .iter()
        .map(|&(x, y, via)| {
            let through = match via {
                Via::Inactive => ni,
                Via::Secondary => ns,
                Via::InactiveSecondary => 1,
            };
            // M, and T_w (k_X k_Y x n_a) while M is made.
            8 * x.label_count(na) * y.label_count(na) * (through + na)
        })
        .sum();
    let (solved, _) = held_amplitude_count(dims, ranks);
    let spread = if ranks > 1 { (2 * ranks + 1) * Spread::new(ni, ns, ranks, [Case::EPlus.label_count(na), Case::EMinus.label_count(na)]).part } else { 0 };
    8 * (5 * solved + 2 * H_CHUNK + spread + metric + metrics) + couplings
}

/// SS-CASPT2 for the densities `d` (fock4 with the diagonal active f), the integral classes `g` and the Fock matrix `f`
/// over the correlated orbitals (inactive, active, secondary), pseudocanonical (diagonal within each space), the same
/// on every rank of `comm`, the amplitudes split over them (`split_over_ranks`); with the first-order wave function
/// (for MS-CASPT2's couplings, `Solution::coupling`); with `density`, the within-space blocks of the state's
/// second-order density added to it (`second_order::WithinSpace::over_ranks`, H's amplitudes remade from its stream).
/// Collective.
pub fn caspt2(d: &Densities, g: &IntegralClasses, f: &Matrix<f64>, settings: &Settings, comm: &Communicator, density: Option<&mut WithinSpace>) -> Result<(Caspt2Result, Solution), String> {
    let (ni, na, ns) = (g.inactive, g.active, g.secondary);
    let energies: Vec<f64> = (0..ni + na + ns).map(|p| f[(p, p)]).collect();
    let (inactive, rest) = energies.split_at(ni);
    let (active, secondary) = rest.split_at(na);
    let contractions = FockContractions::new(d, active);

    // The cases in their diagonal bases (the same on every rank): each case's metric, Y and the diagonal e_k of its
    // Fock block; then V in those bases over the columns held, a chunk of columns at a time, into the vector sized
    // once.
    let (rank, ranks) = (comm.rank(), comm.size());
    let (mut blocks, mut metrics, mut diagonals) = (Vec::new(), Vec::new(), Vec::new());
    for case in Case::ALL {
        let (m, externals) = (case.label_count(na), case.external_count(ni, ns));
        let (held, share) = columns(case, ni, ns, rank, ranks);
        let (s, y, e) = if m == 0 || externals == 0 {
            (Matrix::<f64>::new(m, m), Matrix::<f64>::new(m, 0), Vec::new())
        } else {
            let mut s = Matrix::<f64>::new(m, m);
            overlap(case, d, &mut s.view_mut());
            let (x, _) = orthonormal_basis(&s, &settings.linear_dependence);
            let mut fc = Matrix::<f64>::new(m, m);
            fock_block(case, d, &contractions, settings.ipea, &mut fc.view_mut());
            let (e, w) = x.view_transposed().matmul(&fc.matmul(&x)).eigenvectors();
            (s, x.matmul(&w), e.to_vec())
        };
        let k = y.cols();
        let (held, share) = if k == 0 { (0..0, 0..0) } else { (held, share) };
        blocks.push(Block { case, y, k, first: held.start, externals: held.len(), offset: 0, share });
        metrics.push(s);
        diagonals.push(e);
    }
    // The cases solved for in the vector, H (eliminated) never held: its V remade from the integrals where it is used
    // (`v_of_h`), its blocks' offsets those of a vector of its columns.
    let (mut offset, mut offset_h) = (0, 0);
    for b in &mut blocks {
        let next = if eliminated(b.case) { &mut offset_h } else { &mut offset };
        b.offset = *next;
        *next += b.k * b.externals;
    }
    let mut v = vec![0.0; offset];
    for (b, s) in blocks.iter().zip(&metrics).filter(|(b, _)| !eliminated(b.case)) {
        let target = &mut v;
        let width = (RHS_CHUNK / b.y.rows().max(1)).max(1);
        for start in b.held().step_by(width) {
            let chunk = start..(start + width).min(b.held().end);
            let mut raw = Matrix::<f64>::new(b.y.rows(), chunk.len());
            rhs(b.case, d, g, &s.view(), chunk.clone(), &mut raw.view_mut());
            b.y.view_transposed().matmul_prealloc(&raw, &mut MatrixViewMut::new(b.k, chunk.len(), &mut target[b.elements(chunk)]));
        }
    }
    // H's V over its columns `chunk` of block `y` into `out`: `rhs` times its one-function Y.
    let v_of_h = |y: usize, chunk: Range<usize>, out: &mut [f64]| {
        let b = &blocks[y];
        rhs(b.case, d, g, &metrics[y].view(), chunk, &mut MatrixViewMut::new(1, out.len(), out));
        vector_math::scale_in_place(out, b.y[(0, 0)]);
    };
    // The cases held whole come first (`Case::ALL` order): their part of a vector is summed over the ranks.
    let whole = blocks.iter().find(|b| !eliminated(b.case) && split_over_ranks(b.case)).map_or(offset, |b| b.offset);
    // The diagonal of H0 - E0 in those bases, made where it is used: d = e_k + Delta_ext - f1 for amplitude k of a
    // column, e_k its case's and Delta_ext its external set's; the equation is solved with d + eps^2 / d, the imaginary
    // shift's.
    let eps2 = settings.imaginary_shift * settings.imaginary_shift;
    let shifted = |d: f64| d + eps2 / d;
    let (blocks_ref, diagonals_ref, f1) = (&blocks, &diagonals, contractions.f1);
    // Per column held by each block solved for (or only those it handles, `shared`): where its amplitudes are in the
    // vector, its case's e_k, and Delta_ext - f1.
    let each = move |shared: bool| {
        blocks_ref.iter().zip(diagonals_ref).filter(|(b, _)| !eliminated(b.case)).flat_map(move |(b, e)| {
            let columns = if shared { b.share.clone() } else { b.held() };
            b.case.external_sets_in(columns.clone(), ni, ns).zip(columns).map(move |(external, column)| (b.elements(column..column + 1), e.as_slice(), external_energy(b.case, external, inactive, secondary) - f1))
        })
    };
    // H's diagonal over its columns `columns` (one function per column, k = 1).
    let diagonal_h = move |y: usize, columns: Range<usize>| {
        let (b, e) = (&blocks_ref[y], diagonals_ref[y][0]);
        b.case.external_sets_in(columns, ni, ns).map(move |external| e + external_energy(b.case, external, inactive, secondary) - f1)
    };

    // The couplings in those bases.
    let position = |case: Case| blocks.iter().position(|b| b.case == case).unwrap();
    let mut couplings = Vec::new();
    for &(cx, cy, via) in &COUPLINGS {
        let (x, y) = (position(cx), position(cy));
        let (bx, by) = (&blocks[x], &blocks[y]);
        // Not by the columns this rank holds: H's on a rank reach E's on the others (`Spread`).
        if bx.k == 0 || by.k == 0 || cx.external_count(ni, ns) == 0 || cy.external_count(ni, ns) == 0 {
            continue;
        }
        let (lx, ly) = (cx.labels(na), cy.labels(na));
        if via == Via::InactiveSecondary {
            let mut u = Matrix::<f64>::new(lx.len(), ly.len());
            for (column, &col) in u.iter_mut().zip(&ly) {
                for (value, &row) in column.iter_mut().zip(&lx) {
                    *value = external_element(cx, d, row, col);
                }
            }
            let mut m = Matrix::<f64>::new(bx.k * by.k, 1);
            bx.y.view_transposed().matmul_prealloc(&u.matmul(&by.y), &mut MatrixViewMut::new(bx.k, by.k, m.get_data_mut()));
            couplings.push(Coupling { cases: (cx, cy), via, x, y, m });
            continue;
        }
        // T_w in the diagonal bases, stacked as columns (kX kY) x n_active; then every M_o = sum_w f_ow T_w at once,
        // with the active rows of f over the inactive (f_kw) or secondary (f_wc) columns (f symmetric).
        let mut t = Matrix::<f64>::new(bx.k * by.k, na);
        let mut raw = Matrix::<f64>::new(lx.len(), ly.len());
        for (projected, w) in t.iter_mut().zip(0..na) {
            for (column, &col) in raw.iter_mut().zip(&ly) {
                for (value, &row) in column.iter_mut().zip(&lx) {
                    *value = active_element(cx, cy, d, w, row, col);
                }
            }
            bx.y.view_transposed().matmul_prealloc(&raw.matmul(&by.y), &mut MatrixViewMut::new(bx.k, by.k, projected));
        }
        let columns = if via == Via::Inactive { 0..ni } else { ni + na..ni + na + ns };
        let mut f_block = Matrix::<f64>::new(na, columns.len());
        for (target, source) in f_block.iter_mut().zip(f.view_columns(columns).iter()) {
            target.copy_from_slice(&source[ni..ni + na]);
        }
        let m = t.matmul(&f_block);
        couplings.push(Coupling { cases: (cx, cy), via, x, y, m });
    }
    // The couplings into H (H second in every one) apart from those among the cases solved for; the H blocks this rank
    // has columns of.
    let (into_h, among): (Vec<&Coupling>, Vec<&Coupling>) = couplings.iter().partition(|coupling| eliminated(coupling.cases.1));
    let h_blocks: Vec<usize> = (0..blocks.len()).filter(|&y| eliminated(blocks[y].case) && blocks[y].k > 0 && !blocks[y].share.is_empty()).collect();
    // H streamed a secondary pair (a, b) at a time, every inactive pair of it at once: there each coupling is a few
    // dense products (G's of the pair, E's of a and of b) and D's, through f_kc, scalars of D's products made once.
    let streams: Vec<PairStream<'_>> = h_blocks
        .iter()
        .map(|&y| {
            let mut stream = PairStream { y, g: None, e: None, d: None };
            for coupling in into_h.iter().filter(|coupling| coupling.y == y) {
                let link = Some((coupling.x, coupling.m.get_data()));
                match coupling.via {
                    Via::Inactive => stream.g = link,
                    Via::Secondary => stream.e = link,
                    Via::InactiveSecondary => stream.d = link,
                }
            }
            stream
        })
        .collect();
    // The couplings into G likewise, a secondary pair at a time: G's columns of a pair are one block (k_G x n_i).
    let is_g = |case: Case| case.plus() == Case::GPlus;
    let g_pairs: Vec<GPairs<'_>> = (0..blocks.len())
        .filter(|&y| is_g(blocks[y].case) && blocks[y].k > 0 && !blocks[y].share.is_empty())
        .map(|y| {
            let mut pairs = GPairs { y, c: None, d: None, f: None };
            for coupling in among.iter().filter(|coupling| coupling.y == y) {
                let link = Some((coupling.x, coupling.m.get_data()));
                match coupling.cases.0 {
                    Case::C => pairs.c = link,
                    Case::D => pairs.d = link,
                    _ => pairs.f = link,
                }
            }
            pairs
        })
        .collect();
    // E's (from A through f_kc, D, B), D's (from A, C) and F's (from C) couplings by runs of their columns: E's
    // inactive pairs at one secondary orbital, D's inactive orbitals at one, F's pairs (a, b) at one b.
    let by_runs = |(cx, cy): (Case, Case)| matches!((cx, cy.plus()), (Case::A | Case::D | Case::BPlus | Case::BMinus, Case::EPlus) | (Case::A | Case::C, Case::D) | (Case::C, Case::FPlus));
    let link = |cx: Case, cy: Case| among.iter().find(|coupling| coupling.cases == (cx, cy)).map(|coupling| (coupling.x, coupling.m.get_data()));
    let e_links: Vec<(usize, [Option<(usize, &[f64])>; 3])> = [Case::EPlus, Case::EMinus]
        .into_iter()
        .map(|case| (position(case), [link(Case::A, case), link(Case::D, case), link(if case.is_minus() { Case::BMinus } else { Case::BPlus }, case)]))
        .filter(|(y, _)| blocks[*y].k > 0 && !blocks[*y].share.is_empty())
        .collect();
    let d_links = (position(Case::D), [link(Case::A, Case::D), link(Case::C, Case::D)]);
    let f_links: Vec<(usize, Option<(usize, &[f64])>)> = [Case::FPlus, Case::FMinus].into_iter().map(|case| (position(case), link(Case::C, case))).filter(|(y, _)| blocks[*y].k > 0 && !blocks[*y].share.is_empty()).collect();
    let among: Vec<&Coupling> = among
        .into_iter()
        .filter(|coupling| !(is_g(coupling.cases.1) && g_pairs.iter().any(|pairs| pairs.y == coupling.y)) && !by_runs(coupling.cases))
        .collect();
    // f_kc of inactive k and secondary c, at k + n_i c (D's connections read it per inactive and secondary pair).
    let mut f_kc = vec![0.0; ni * ns];
    for (column, source) in f_kc.chunks_exact_mut(ni.max(1)).zip(f.view_columns(ni + na..ni + na + ns).iter()) {
        column.copy_from_slice(&source[..ni]);
    }
    let pairs_plus = ni * (ni + 1) / 2;
    // A connection's M_o (its column of `m`) and coefficient: through f_kc the one M, the Fock element (orbital
    // k + n_inactive c) folded into the coefficient.
    let through = |coupling: &Coupling, conn: &Connection| -> (usize, f64) {
        match coupling.via {
            Via::InactiveSecondary => (0, conn.coefficient * f[(conn.orbital % ni, ni + na + conn.orbital / ni)]),
            Via::Inactive | Via::Secondary => (conn.orbital, conn.coefficient),
        }
    };
    // E over the ranks (none on one rank: E read where it is held): its gathered buffers, and its amplitudes this rank
    // holds (E+ then E-, contiguous in a vector).
    let (e_plus, e_minus) = (position(Case::EPlus), position(Case::EMinus));
    let spread = (comm.size() > 1).then(|| Spread::new(ni, ns, comm.size(), [blocks[e_plus].k, blocks[e_minus].k]));
    let local_e = blocks[e_plus].offset..blocks[e_minus].offset + blocks[e_minus].k * blocks[e_minus].externals;
    let gathered_e = |case: Case| spread.as_ref().filter(|_| case.plus() == Case::EPlus);
    // t = A_HX x over H's columns `chunk` of block `y`, connection by connection (x a vector of the cases solved for; E
    // from `e`, gathered, when spread): for any run of H's columns (the density's rounds); the streams go by secondary
    // pairs (`gather_pairs`).
    let gather = |y: usize, chunk: &Range<usize>, x: &[f64], e: &[f64], t: &mut [f64]| {
        t.fill(0.0);
        for coupling in into_h.iter().filter(|coupling| coupling.y == y) {
            let (bx, spread) = (&blocks[coupling.x], gathered_e(coupling.cases.0));
            for_each_connection(coupling.cases.0, coupling.cases.1, ni, ns, chunk.clone(), |conn| {
                let (column, coefficient) = through(coupling, &conn);
                let source = match spread {
                    Some(spread) => &e[spread.at(coupling.cases.0, conn.ex)],
                    None => &x[bx.elements(conn.ex..conn.ex + 1)],
                };
                t[conn.ey - chunk.start] += coefficient * vector_math::dot(coupling.m.get_col(column), source);
            });
        }
    };
    // E gathered from x into `scratch.e_in` (when spread).
    let share_e = |x: &[f64], scratch: &mut Scratch| -> Result<(), String> {
        if spread.is_some() {
            scratch.send[..local_e.len()].copy_from_slice(&x[local_e.clone()]);
            comm.all_gather(&scratch.send, &mut scratch.e_in).map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    // The contributions to E in `scratch.e_out` summed over the ranks and this rank's added into `out` (when spread).
    let collect_e = |scratch: &mut Scratch, out: &mut [f64]| -> Result<(), String> {
        if let Some(spread) = &spread {
            comm.sum(&mut scratch.e_out).map_err(|e| e.to_string())?;
            let own = comm.rank() * spread.part;
            vector_math::add_in_place(&mut out[local_e.clone()], &scratch.e_out[own..own + local_e.len()]);
        }
        Ok(())
    };
    // The secondary pairs (H's groups) this rank handles, whole groups of at most `H_CHUNK` columns at a time (one at
    // least), and their columns in block `y`.
    let rank_pairs = Case::HPlus.rank_groups(ni, ns, rank, ranks);
    let per_chunk = (H_CHUNK / pairs_plus.max(1)).max(1);
    let chunked = rank_pairs.clone();
    let group_chunks = move || chunked.clone().step_by(per_chunk).map(move |g| g..(g + per_chunk).min(chunked.end));
    let h_chunks = |y: usize| {
        let case = blocks[y].case;
        group_chunks().map(move |groups| case.columns_of_groups(&groups, ni))
    };
    let gathered = spread.as_ref().map_or(0, |spread| spread.part * comm.size());
    let h_chunk = h_blocks.iter().map(|&y| blocks[y].share.len()).max().unwrap_or(0).min(H_CHUNK.max(pairs_plus));
    let mut scratch = Scratch {
        t: vec![0.0; h_chunk],
        v: vec![0.0; h_chunk],
        send: vec![0.0; spread.as_ref().map_or(0, |spread| spread.part)],
        e_in: vec![0.0; gathered],
        e_out: vec![0.0; gathered],
        p: vec![0.0; ni * ni],
        r: vec![0.0; 2 * pairs_plus],
        s: streams.iter().map(|stream| if stream.d.is_some() { vec![0.0; ni * ns] } else { Vec::new() }).collect(),
        u: streams.iter().map(|stream| if stream.d.is_some() { vec![0.0; ni * ns] } else { Vec::new() }).collect(),
        w: g_pairs.iter().map(|pairs| if pairs.c.is_some() { vec![0.0; blocks[pairs.y].k * ns] } else { Vec::new() }).collect(),
        z: g_pairs.iter().map(|pairs| if pairs.c.is_some() { vec![0.0; blocks[pairs.y].k * ns] } else { Vec::new() }).collect(),
        ew: e_links.iter().map(|(y, links)| if links[0].is_some() { vec![0.0; blocks[*y].k * ni] } else { Vec::new() }).collect(),
        ez: e_links.iter().map(|(y, links)| if links[0].is_some() { vec![0.0; blocks[*y].k * ni] } else { Vec::new() }).collect(),
        et: vec![0.0; e_links.iter().map(|(y, _)| blocks[*y].k * ni * ni).max().unwrap_or(0)],
        ey: vec![0.0; e_links.iter().map(|(y, _)| blocks[*y].k * ni * ni).max().unwrap_or(0)],
    };
    // The couplings into G, both ways: out += A x over the C, D and F columns and G's columns of the rank's secondary
    // pairs, a pair at a time. Through f_kc: w(c) = M^T x_C(c) (k_G) made once, G's columns of (a, b) then gain rank-1
    // updates w(b) f(., a)^T and w(a) f(., b)^T, and C's sums z(c) are taken back through M once at the end.
    let couple_g = |x: &[f64], out: &mut [f64], scratch: &mut Scratch| {
        for (pairs, (w, z)) in g_pairs.iter().zip(scratch.w.iter_mut().zip(scratch.z.iter_mut())) {
            let bg = &blocks[pairs.y];
            let (case, kg) = (bg.case, bg.k);
            let minus = case.is_minus();
            let (sign, spin) = if minus { (-1.0, 3.0) } else { (1.0, 1.0) };
            if let Some((xc, m)) = pairs.c {
                let bc = &blocks[xc];
                let x_c = MatrixView::new(bc.k, ns, &x[bc.elements(0..ns)]);
                MatrixView::new(bc.k, kg, m).view_transposed().matmul_prealloc(&x_c, &mut MatrixViewMut::new(kg, ns, w));
                z.fill(0.0);
            }
            for g in rank_pairs.clone() {
                let columns = case.group_columns(g, ni);
                if columns.is_empty() {
                    continue;
                }
                let [_, _, a, b] = Case::GPlus.external_set(ni * g, ni);
                let k_ab = spin * pair_norm(minus, a, b);
                let slab = bg.elements(columns);
                if let Some((xd, m)) = pairs.d {
                    // D's columns (i, b) through M_a, (i, a) through M_b: k_D x n_i blocks, both ways.
                    let bd = &blocks[xd];
                    for (orbital, run, k) in [(a, b, k_ab), (b, a, sign * k_ab)] {
                        let m = MatrixView::new(bd.k, kg, &m[bd.k * kg * orbital..bd.k * kg * (orbital + 1)]);
                        let d_run = bd.elements(ni * run..ni * (run + 1));
                        m.matmul_scaled_prealloc(&MatrixView::new(kg, ni, &x[slab.clone()]), &mut MatrixViewMut::new(bd.k, ni, &mut out[d_run.clone()]), k, 1.0);
                        m.view_transposed().matmul_scaled_prealloc(&MatrixView::new(bd.k, ni, &x[d_run]), &mut MatrixViewMut::new(kg, ni, &mut out[slab.clone()]), k, 1.0);
                    }
                }
                if let Some((xf, m)) = pairs.f {
                    // F's column (a, b) through M_i for every i: M as k_F x (k_G n_i), G's block as one vector.
                    let bf = &blocks[xf];
                    let f_column = bf.elements(bf.case.group_columns(g, ni));
                    let m = MatrixView::new(bf.k, kg * ni, m);
                    m.matmul_scaled_prealloc(&MatrixView::new(kg * ni, 1, &x[slab.clone()]), &mut MatrixViewMut::new(bf.k, 1, &mut out[f_column.clone()]), 1.0, 1.0);
                    m.view_transposed().matmul_scaled_prealloc(&MatrixView::new(bf.k, 1, &x[f_column]), &mut MatrixViewMut::new(kg * ni, 1, &mut out[slab.clone()]), 1.0, 1.0);
                }
                if pairs.c.is_some() {
                    // G(., i) += k (f(i, a) w(b) +- f(i, b) w(a)); z(b) += k G f(., a), z(a) +- k G f(., b).
                    for (run, secondary, k) in [(b, a, k_ab), (a, b, sign * k_ab)] {
                        let f_col = MatrixView::new(1, ni, &f_kc[ni * secondary..ni * (secondary + 1)]);
                        MatrixView::new(kg, 1, &w[kg * run..kg * (run + 1)]).matmul_scaled_prealloc(&f_col, &mut MatrixViewMut::new(kg, ni, &mut out[slab.clone()]), k, 1.0);
                        MatrixView::new(kg, ni, &x[slab.clone()]).matmul_scaled_prealloc(&f_col.view_transposed(), &mut MatrixViewMut::new(kg, 1, &mut z[kg * run..kg * (run + 1)]), k, 1.0);
                    }
                }
            }
            if let Some((xc, m)) = pairs.c {
                let bc = &blocks[xc];
                let target = bc.elements(0..ns);
                MatrixView::new(bc.k, kg, m).matmul_scaled_prealloc(&MatrixView::new(kg, ns, z), &mut MatrixViewMut::new(bc.k, ns, &mut out[target]), 1.0, 1.0);
            }
        }
    };
    // The couplings into E, D and F, both ways, by runs (`by_runs`): out += A x over those columns this rank handles.
    // E at secondary orbital a, its inactive pairs (i, j): from A through f_kc, w = M^T x_A (k_E x n_i) made once,
    // E(ij) gains f(j, a) w(i) +- f(i, a) w(j) and A's sums z are taken back through M once; from D(., a) through M_i,
    // T = M^T D(., a) over every i at once (k_E n_i x n_i) and back through Y the same shape; from B through M_a, two
    // products over the pairs. D at a, its inactive orbitals: from A through M_a and from C through every M_i at once.
    // F at b, its pairs (a, b): from C(b) through M_a over the run of a, from C(a) through M_b; the diagonal pair
    // apart.
    let couple_runs = |x: &[f64], out: &mut [f64], scratch: &mut Scratch| {
        let Scratch { ew, ez, et, ey, .. } = scratch;
        for ((y, [from_a, from_d, from_b]), (w, z)) in e_links.iter().zip(ew.iter_mut().zip(ez.iter_mut())) {
            let be = &blocks[*y];
            let (case, ke) = (be.case, be.k);
            let minus = case.is_minus();
            let (sign, spin) = if minus { (-1.0, 3.0) } else { (1.0, 1.0) };
            if let Some((xa, m)) = from_a {
                let ba = &blocks[*xa];
                MatrixView::new(ba.k, ke, m).view_transposed().matmul_prealloc(&MatrixView::new(ba.k, ni, &x[ba.elements(0..ni)]), &mut MatrixViewMut::new(ke, ni, w));
                z.fill(0.0);
            }
            for a in case.rank_groups(ni, ns, rank, ranks) {
                let run = be.elements(case.group_columns(a, ni));
                if run.is_empty() {
                    continue;
                }
                let pairs = run.len() / ke;
                if let Some((xd, m)) = from_d {
                    let bd = &blocks[*xd];
                    let (t, y_back) = (&mut et[..ke * ni * ni], &mut ey[..ke * ni * ni]);
                    let stack = MatrixView::new(bd.k, ke * ni, m);
                    let d_run = bd.elements(ni * a..ni * (a + 1));
                    stack.view_transposed().matmul_prealloc(&MatrixView::new(bd.k, ni, &x[d_run.clone()]), &mut MatrixViewMut::new(ke * ni, ni, t));
                    y_back.fill(0.0);
                    let mut column = 0;
                    // T(., o, j) = M_o^T D(., j) at (i, j) and its partner (j, i), and Y likewise: indexed by pair.
                    for j in 0..ni {
                        for i in 0..if minus { j } else { j + 1 } {
                            let k = spin * pair_norm(minus, i, j);
                            let at = run.start + ke * column;
                            let (ij, ji) = (ke * i + ke * ni * j, ke * j + ke * ni * i);
                            vector_math::add_scaled_in_place(&mut out[at..at + ke], &t[ij..ij + ke], k);
                            vector_math::add_scaled_in_place(&mut out[at..at + ke], &t[ji..ji + ke], sign * k);
                            vector_math::add_scaled_in_place(&mut y_back[ij..ij + ke], &x[at..at + ke], k);
                            vector_math::add_scaled_in_place(&mut y_back[ji..ji + ke], &x[at..at + ke], sign * k);
                            column += 1;
                        }
                    }
                    stack.matmul_scaled_prealloc(&MatrixView::new(ke * ni, ni, y_back), &mut MatrixViewMut::new(bd.k, ni, &mut out[d_run]), 1.0, 1.0);
                }
                if from_a.is_some() {
                    let mut column = 0;
                    // w and z at the pair's two inactive orbitals, f_kc at (inactive, a): indexed.
                    for j in 0..ni {
                        for i in 0..if minus { j } else { j + 1 } {
                            let k = spin * pair_norm(minus, i, j);
                            let (k_i, k_j) = (k * f_kc[j + ni * a], sign * k * f_kc[i + ni * a]);
                            let at = run.start + ke * column;
                            vector_math::add_scaled_in_place(&mut out[at..at + ke], &w[ke * i..ke * (i + 1)], k_i);
                            vector_math::add_scaled_in_place(&mut out[at..at + ke], &w[ke * j..ke * (j + 1)], k_j);
                            vector_math::add_scaled_in_place(&mut z[ke * i..ke * (i + 1)], &x[at..at + ke], k_i);
                            vector_math::add_scaled_in_place(&mut z[ke * j..ke * (j + 1)], &x[at..at + ke], k_j);
                            column += 1;
                        }
                    }
                }
                if let Some((xb, m)) = from_b {
                    let bb = &blocks[*xb];
                    let (m_a, b_all) = (MatrixView::new(bb.k, ke, &m[bb.k * ke * a..bb.k * ke * (a + 1)]), bb.elements(0..pairs));
                    m_a.matmul_scaled_prealloc(&MatrixView::new(ke, pairs, &x[run.clone()]), &mut MatrixViewMut::new(bb.k, pairs, &mut out[b_all.clone()]), 1.0, 1.0);
                    m_a.view_transposed().matmul_scaled_prealloc(&MatrixView::new(bb.k, pairs, &x[b_all]), &mut MatrixViewMut::new(ke, pairs, &mut out[run]), 1.0, 1.0);
                }
            }
            if let Some((xa, m)) = from_a {
                let ba = &blocks[*xa];
                let target = ba.elements(0..ni);
                MatrixView::new(ba.k, ke, m).matmul_scaled_prealloc(&MatrixView::new(ke, ni, z), &mut MatrixViewMut::new(ba.k, ni, &mut out[target]), 1.0, 1.0);
            }
        }
        let (yd, [from_a, from_c]) = d_links;
        let bd = &blocks[yd];
        if bd.k > 0 && (from_a.is_some() || from_c.is_some()) {
            for a in 0..ns {
                let columns = (ni * a).max(bd.share.start)..(ni * (a + 1)).min(bd.share.end);
                if columns.is_empty() {
                    continue;
                }
                let (i, d_cols) = (columns.start - ni * a..columns.end - ni * a, bd.elements(columns.clone()));
                if let Some((xa, m)) = from_a {
                    let ba = &blocks[xa];
                    let m_a = MatrixView::new(ba.k, bd.k, &m[ba.k * bd.k * a..ba.k * bd.k * (a + 1)]);
                    let a_cols = ba.elements(i.clone());
                    m_a.matmul_scaled_prealloc(&MatrixView::new(bd.k, i.len(), &x[d_cols.clone()]), &mut MatrixViewMut::new(ba.k, i.len(), &mut out[a_cols.clone()]), 1.0, 1.0);
                    m_a.view_transposed().matmul_scaled_prealloc(&MatrixView::new(ba.k, i.len(), &x[a_cols]), &mut MatrixViewMut::new(bd.k, i.len(), &mut out[d_cols.clone()]), 1.0, 1.0);
                }
                if let Some((xc, m)) = from_c {
                    let bc = &blocks[xc];
                    let stack = MatrixView::new(bc.k, bd.k * i.len(), &m[bc.k * bd.k * i.start..bc.k * bd.k * i.end]);
                    let c_col = bc.elements(a..a + 1);
                    stack.matmul_scaled_prealloc(&MatrixView::new(bd.k * i.len(), 1, &x[d_cols.clone()]), &mut MatrixViewMut::new(bc.k, 1, &mut out[c_col.clone()]), 1.0, 1.0);
                    stack.view_transposed().matmul_scaled_prealloc(&MatrixView::new(bc.k, 1, &x[c_col]), &mut MatrixViewMut::new(bd.k * i.len(), 1, &mut out[d_cols]), 1.0, 1.0);
                }
            }
        }
        for (yf, from_c) in &f_links {
            let Some((xc, m)) = from_c else { continue };
            let (bf, bc) = (&blocks[*yf], &blocks[*xc]);
            let (kf, kc, minus) = (bf.k, bc.k, bf.case.is_minus());
            let sign = if minus { -1.0 } else { 1.0 };
            let block = |orbital: usize| MatrixView::new(kc, kf, &m[kc * kf * orbital..kc * kf * (orbital + 1)]);
            for b in 0..ns {
                let first = if minus { b * b.saturating_sub(1) / 2 } else { b * (b + 1) / 2 };
                let run = if minus { b } else { b + 1 };
                let columns = first.max(bf.share.start)..(first + run).min(bf.share.end);
                if columns.is_empty() {
                    continue;
                }
                let (a, c_b) = (columns.start - first..columns.end - first, bc.elements(b..b + 1));
                // The pairs a < b in one go, coefficient 1; a = b (a + case's diagonal) apart.
                let off = a.start..a.end.min(b);
                if !off.is_empty() {
                    let f_cols = bf.elements(first + off.start..first + off.end);
                    let c_a = bc.elements(off.clone());
                    // From C(b) through M_a: the a's M as one k_C x (k_F a) block.
                    let stack = MatrixView::new(kc, kf * off.len(), &m[kc * kf * off.start..kc * kf * off.end]);
                    stack.view_transposed().matmul_scaled_prealloc(&MatrixView::new(kc, 1, &x[c_b.clone()]), &mut MatrixViewMut::new(kf * off.len(), 1, &mut out[f_cols.clone()]), 1.0, 1.0);
                    stack.matmul_scaled_prealloc(&MatrixView::new(kf * off.len(), 1, &x[f_cols.clone()]), &mut MatrixViewMut::new(kc, 1, &mut out[c_b.clone()]), 1.0, 1.0);
                    // From C(a) through M_b.
                    block(b).view_transposed().matmul_scaled_prealloc(&MatrixView::new(kc, off.len(), &x[c_a.clone()]), &mut MatrixViewMut::new(kf, off.len(), &mut out[f_cols.clone()]), sign, 1.0);
                    block(b).matmul_scaled_prealloc(&MatrixView::new(kf, off.len(), &x[f_cols]), &mut MatrixViewMut::new(kc, off.len(), &mut out[c_a]), sign, 1.0);
                }
                if !minus && a.contains(&b) {
                    // Both connections through M_b and C(b), 1 / sqrt(2) each.
                    let f_col = bf.elements(first + b..first + b + 1);
                    let k = 2.0 * std::f64::consts::FRAC_1_SQRT_2;
                    block(b).view_transposed().matmul_scaled_prealloc(&MatrixView::new(kc, 1, &x[c_b.clone()]), &mut MatrixViewMut::new(kf, 1, &mut out[f_col.clone()]), k, 1.0);
                    block(b).matmul_scaled_prealloc(&MatrixView::new(kf, 1, &x[f_col]), &mut MatrixViewMut::new(kc, 1, &mut out[c_b]), k, 1.0);
                }
            }
        }
    };
    // E's run of the inactive pairs at secondary orbital `a` (E's group a) in block `x`: from `x` itself, or gathered
    // in `e` when spread.
    let e_run = |x: usize, a: usize| -> Range<usize> {
        let (b, cols) = (&blocks[x], blocks[x].case.group_columns(a, ni));
        match &spread {
            Some(spread) => {
                let start = spread.at(b.case, cols.start).start;
                start..start + b.k * cols.len()
            }
            None => b.elements(cols),
        }
    };
    // D's products s(i, a) = M_D . c_D(i, a) of `x` for every H block coupled to D (before a gather).
    let products_d = |x: &[f64], scratch: &mut Scratch| {
        for (stream, s) in streams.iter().zip(scratch.s.iter_mut()) {
            if let Some((xd, m)) = stream.d {
                let b = &blocks[xd];
                for (s, column) in s.iter_mut().zip(0..ni * ns) {
                    *s = vector_math::dot(m, &x[b.elements(column..column + 1)]);
                }
            }
        }
    };
    // out += u(i, a) M_D for every H block coupled to D (after a scatter), u cleared.
    let finish_d = |out: &mut [f64], scratch: &mut Scratch| {
        for (stream, u) in streams.iter().zip(scratch.u.iter_mut()) {
            if let Some((xd, m)) = stream.d {
                let b = &blocks[xd];
                for (u, column) in u.iter_mut().zip(0..ni * ns) {
                    vector_math::add_scaled_in_place(&mut out[b.elements(column..column + 1)], m, *u);
                    *u = 0.0;
                }
            }
        }
    };
    // t = A_HX x over H's columns of the secondary pairs `groups` of stream `h` (`products_d` of x made first; E from
    // `e`, gathered, when spread).
    let gather_pairs = |h: usize, groups: &Range<usize>, x: &[f64], e: &[f64], t: &mut [f64], scratch: &mut Scratch| {
        let stream = &streams[h];
        let case = blocks[stream.y].case;
        let (minus, first) = (case.is_minus(), case.columns_of_groups(groups, ni).start);
        let (sign, spin, spin_d) = if minus { (-1.0, 6.0, 3.0) } else { (1.0, 2.0, 1.0) };
        let source = if spread.is_some() { e } else { x };
        for g in groups.clone() {
            let columns = case.group_columns(g, ni);
            if columns.is_empty() {
                continue;
            }
            let [_, _, a, b] = Case::GPlus.external_set(ni * g, ni);
            let t = &mut t[columns.start - first..columns.end - first];
            let pairs = t.len();
            let Scratch { p, r, s, .. } = &mut *scratch;
            if let Some((xg, m)) = stream.g {
                let bg = &blocks[xg];
                let c = MatrixView::new(bg.k, ni, &x[bg.elements(bg.case.group_columns(g, ni))]);
                MatrixView::new(bg.k, ni, m).view_transposed().matmul_prealloc(&c, &mut MatrixViewMut::new(ni, ni, p));
            }
            if let Some((xe, m)) = stream.e {
                let k = blocks[xe].k;
                let (r1, r2) = r[..2 * pairs].split_at_mut(pairs);
                // r1 = M_a^T E(., b), r2 = M_b^T E(., a), over the inactive pairs.
                MatrixView::new(k, 1, &m[k * a..k * (a + 1)]).view_transposed().matmul_prealloc(&MatrixView::new(k, pairs, &source[e_run(xe, b)]), &mut MatrixViewMut::new(1, pairs, r1));
                MatrixView::new(k, 1, &m[k * b..k * (b + 1)]).view_transposed().matmul_prealloc(&MatrixView::new(k, pairs, &source[e_run(xe, a)]), &mut MatrixViewMut::new(1, pairs, r2));
            }
            let (with_g, with_e, d) = (stream.g.is_some(), stream.e.is_some(), stream.d.map(|_| &s[h]));
            let n_ab = pair_norm(minus, a, b);
            let (r1, r2) = r.split_at(pairs);
            let mut column = 0;
            // The pair's G products P(o, i) = M_o . c_G(i) read at (j, i) and its transposed partner (i, j); D's
            // products and f_kc at (inactive, secondary) pairs: indexed.
            for j in 0..ni {
                for i in 0..if minus { j } else { j + 1 } {
                    let n_ij = pair_norm(minus, i, j);
                    let mut value = 0.0;
                    if with_g {
                        value += spin * n_ij * (p[j + ni * i] + sign * p[i + ni * j]);
                    }
                    if with_e {
                        value += spin * n_ab * (r1[column] + sign * r2[column]);
                    }
                    if let Some(s) = d {
                        let terms = f_kc[j + ni * b] * s[i + ni * a] + f_kc[i + ni * a] * s[j + ni * b] + sign * (f_kc[j + ni * a] * s[i + ni * b] + f_kc[i + ni * b] * s[j + ni * a]);
                        value += spin_d * n_ij * n_ab * terms;
                    }
                    t[column] = value;
                    column += 1;
                }
            }
        }
    };
    // out += alpha A_XH t over H's columns of the secondary pairs `groups` of stream `h` (E's part into `e`, gathered,
    // when spread; D's into `scratch.u`, for `finish_d`).
    let scatter_pairs = |h: usize, groups: &Range<usize>, t: &[f64], alpha: f64, out: &mut [f64], e: &mut [f64], scratch: &mut Scratch| {
        let stream = &streams[h];
        let case = blocks[stream.y].case;
        let (minus, first) = (case.is_minus(), case.columns_of_groups(groups, ni).start);
        let (sign, spin, spin_d) = if minus { (-1.0, 6.0, 3.0) } else { (1.0, 2.0, 1.0) };
        for g in groups.clone() {
            let columns = case.group_columns(g, ni);
            if columns.is_empty() {
                continue;
            }
            let [_, _, a, b] = Case::GPlus.external_set(ni * g, ni);
            let t = &t[columns.start - first..columns.end - first];
            let pairs = t.len();
            let n_ab = pair_norm(minus, a, b);
            let Scratch { p: q, r, u, .. } = &mut *scratch;
            q.fill(0.0);
            let (q1, q2) = r[..2 * pairs].split_at_mut(pairs);
            let u = &mut u[h];
            let (with_g, with_d) = (stream.g.is_some(), stream.d.is_some());
            let mut column = 0;
            // Q(o, i), the weight of M_o in G's column i, at (j, i) and (i, j); D's contributions at (inactive,
            // secondary) pairs: indexed.
            for j in 0..ni {
                for i in 0..if minus { j } else { j + 1 } {
                    let (n_ij, w) = (pair_norm(minus, i, j), alpha * t[column]);
                    if with_g {
                        q[j + ni * i] += spin * n_ij * w;
                        q[i + ni * j] += sign * spin * n_ij * w;
                    }
                    q1[column] = spin * n_ab * w;
                    q2[column] = sign * spin * n_ab * w;
                    if with_d {
                        let k = spin_d * n_ij * n_ab * w;
                        u[i + ni * a] += k * f_kc[j + ni * b];
                        u[j + ni * b] += k * f_kc[i + ni * a];
                        u[i + ni * b] += sign * k * f_kc[j + ni * a];
                        u[j + ni * a] += sign * k * f_kc[i + ni * b];
                    }
                    column += 1;
                }
            }
            if let Some((xg, m)) = stream.g {
                let bg = &blocks[xg];
                let target = bg.elements(bg.case.group_columns(g, ni));
                MatrixView::new(bg.k, ni, m).matmul_scaled_prealloc(&MatrixView::new(ni, ni, q), &mut MatrixViewMut::new(bg.k, ni, &mut out[target]), 1.0, 1.0);
            }
            if let Some((xe, m)) = stream.e {
                let k = blocks[xe].k;
                // E(., b) += M_a q1^T, E(., a) += M_b q2^T.
                for (orbital, run, weights) in [(a, b, &*q1), (b, a, &*q2)] {
                    let target = if spread.is_some() { &mut e[e_run(xe, run)] } else { &mut out[e_run(xe, run)] };
                    MatrixView::new(k, 1, &m[k * orbital..k * (orbital + 1)]).matmul_scaled_prealloc(&MatrixView::new(1, pairs, weights), &mut MatrixViewMut::new(k, pairs, target), 1.0, 1.0);
                }
            }
        }
    };

    // (H0 - E0) c over the cases solved for, with the imaginary shift, into `out`; with `schur`, less A_XH D_H^-1 A_HX
    // c (H eliminated: streamed a chunk of its columns at a time, `t` their scratch). Each rank handles its share of
    // every case's columns (all of F's, G's and H's it holds): their diagonal and the connections from them. What lands
    // in F and G is then complete (every connection into a column held comes from that column, or from F-G, G-H within
    // the rank's secondary pairs); what lands in the cases held whole is this rank's part, summed over the ranks.
    let apply = |c: &[f64], out: &mut [f64], scratch: &mut Scratch, schur: bool| -> Result<(), String> {
        let diagonal = instrumentation::fine_span("H0: diagonal");
        out[..whole].fill(0.0);
        for (range, e, delta) in each(true) {
            for ((o, c), e) in out[range.clone()].iter_mut().zip(&c[range]).zip(e) {
                *o = shifted(e + delta) * c;
            }
        }
        drop(diagonal);
        let connections = instrumentation::fine_span("H0: couplings");
        for coupling in &among {
            let (bx, by) = (&blocks[coupling.x], &blocks[coupling.y]);
            let (cx, cy) = coupling.cases;
            for_each_connection(cx, cy, ni, ns, by.share.clone(), |conn| {
                let (column, coefficient) = through(coupling, &conn);
                let m = MatrixView::new(bx.k, by.k, coupling.m.get_col(column));
                let (xs, ys) = (bx.elements(conn.ex..conn.ex + 1).start, by.elements(conn.ey..conn.ey + 1).start);
                m.matvec_scaled_prealloc(&c[ys..ys + by.k], &mut out[xs..xs + bx.k], coefficient, 1.0);
                m.view_transposed().matvec_scaled_prealloc(&c[xs..xs + bx.k], &mut out[ys..ys + by.k], coefficient, 1.0);
            });
        }
        couple_g(c, out, scratch);
        couple_runs(c, out, scratch);
        drop(connections);
        if schur {
            let _h = instrumentation::fine_span("H0: case H eliminated");
            share_e(c, scratch)?;
            scratch.e_out.fill(0.0);
            products_d(c, scratch);
            let (mut t, e_in, mut e_out) = (std::mem::take(&mut scratch.t), std::mem::take(&mut scratch.e_in), std::mem::take(&mut scratch.e_out));
            for (h, stream) in streams.iter().enumerate() {
                for (groups, chunk) in group_chunks().zip(h_chunks(stream.y)) {
                    let t = &mut t[..chunk.len()];
                    gather_pairs(h, &groups, c, &e_in, t, scratch);
                    for (t, d) in t.iter_mut().zip(diagonal_h(stream.y, chunk.clone())) {
                        *t /= shifted(d);
                    }
                    scatter_pairs(h, &groups, t, -1.0, out, &mut e_out, scratch);
                }
            }
            (scratch.t, scratch.e_in, scratch.e_out) = (t, e_in, e_out);
            finish_d(out, scratch);
            collect_e(scratch, out)?;
        }
        let _sum = instrumentation::fine_span("H0: the whole cases' sum");
        comm.sum(&mut out[..whole]).map_err(|e| e.to_string())
    };
    // Sums over the vector: each rank its share, then over the ranks (one call for several).
    let solved = || blocks.iter().filter(|b| !eliminated(b.case));
    let shared_sum = |term: &dyn Fn(Range<usize>) -> f64| -> f64 { solved().map(|b| term(b.shared())).sum() };
    let summed = |values: &mut [f64]| -> Result<(), String> { comm.sum(values).map_err(|e| e.to_string()) };

    // r . r / (d + eps^2 / d) over the amplitudes this rank handles: r . z, z the preconditioned residual.
    let weighted = |r: &[f64]| -> f64 { each(true).map(|(range, e, delta)| r[range].iter().zip(e).map(|(r, e)| r * r / shifted(e + delta)).sum::<f64>()).sum() };

    // The right-hand side with H eliminated, b' = -V_X + A_XH D_H^-1 V_H, into r.
    let n = v.len();
    let (mut c, mut r, mut p, mut ap) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    {
        let (mut t, mut e_out) = (std::mem::take(&mut scratch.t), std::mem::take(&mut scratch.e_out));
        for (h, stream) in streams.iter().enumerate() {
            for (groups, chunk) in group_chunks().zip(h_chunks(stream.y)) {
                let t = &mut t[..chunk.len()];
                v_of_h(stream.y, chunk.clone(), t);
                for (t, d) in t.iter_mut().zip(diagonal_h(stream.y, chunk.clone())) {
                    *t /= shifted(d);
                }
                scatter_pairs(h, &groups, t, 1.0, &mut r, &mut e_out, &mut scratch);
            }
        }
        (scratch.t, scratch.e_out) = (t, e_out);
    }
    finish_d(&mut r, &mut scratch);
    collect_e(&mut scratch, &mut r)?;
    summed(&mut r[..whole])?;
    for (r, v) in r.iter_mut().zip(&v) {
        *r -= v;
    }
    // Preconditioned conjugate gradients from the diagonal solution of that, z not held: r . z as `weighted`,
    // p = z + beta p made from r.
    for (range, e, delta) in each(false) {
        for ((c, b), e) in c[range.clone()].iter_mut().zip(&r[range]).zip(e) {
            *c = b / shifted(e + delta);
        }
    }
    apply(&c, &mut ap, &mut scratch, true)?;
    vector_math::add_scaled_in_place(&mut r, &ap, -1.0);
    for (range, e, delta) in each(false) {
        for ((p, r), e) in p[range.clone()].iter_mut().zip(&r[range]).zip(e) {
            *p = r / shifted(e + delta);
        }
    }
    let mut sums = [weighted(&r), shared_sum(&|e| vector_math::dot(&r[e.clone()], &r[e]))];
    summed(&mut sums)?;
    let (mut rz, mut residual) = (sums[0], sums[1].sqrt());
    let mut iterations = 0;
    let pcg = instrumentation::span(crate::stage::phases::PCG);
    while residual > settings.residual && iterations < settings.max_iterations {
        apply(&p, &mut ap, &mut scratch, true)?;
        let mut pap = [shared_sum(&|e| vector_math::dot(&p[e.clone()], &ap[e]))];
        summed(&mut pap)?;
        let alpha = rz / pap[0];
        vector_math::add_scaled_in_place(&mut c, &p, alpha);
        vector_math::add_scaled_in_place(&mut r, &ap, -alpha);
        let mut sums = [weighted(&r), shared_sum(&|e| vector_math::dot(&r[e.clone()], &r[e]))];
        summed(&mut sums)?;
        let beta = sums[0] / rz;
        for (range, e, delta) in each(false) {
            for ((p, r), e) in p[range.clone()].iter_mut().zip(&r[range]).zip(e) {
                *p = r / shifted(e + delta) + beta * *p;
            }
        }
        rz = sums[0];
        residual = sums[1].sqrt();
        iterations += 1;
    }
    drop(pcg);

    // c . (H0 - E0) c without the shift, over all cases: c_X . A_XX c_X (the shifted matvec without H) plus H's part,
    // streamed with c_H = -(V_H + A_HX c_X) / (d + eps^2 / d): 2 c_H . A_HX c_X + c_H . D_H c_H; less c . (eps^2 / d)
    // c.
    apply(&c, &mut ap, &mut scratch, false)?;
    share_e(&c, &mut scratch)?;
    // Per block over the amplitudes it handles: V . c, c . (eps^2 / d) c, and E2 without the couplings (per element
    // c = -v / (d + eps^2 / d), its Hylleraas form); and for H c . c.
    let cases = blocks.len();
    let (mut vc_case, mut shift_case, mut uncoupled_case) = (vec![0.0; cases], vec![0.0; cases], vec![0.0; cases]);
    for (k, (b, e)) in blocks.iter().zip(&diagonals).enumerate().filter(|(_, (b, _))| !eliminated(b.case)) {
        vc_case[k] = vector_math::dot(&v[b.shared()], &c[b.shared()]);
        let columns = b.share.clone();
        for (external, column) in b.case.external_sets_in(columns.clone(), ni, ns).zip(columns) {
            let (range, delta) = (b.elements(column..column + 1), external_energy(b.case, external, inactive, secondary) - f1);
            for ((&c, &v), e) in c[range.clone()].iter().zip(&v[range]).zip(e) {
                let d = e + delta;
                shift_case[k] += eps2 / d * c * c;
                uncoupled_case[k] += -v * v / shifted(d) - eps2 / d * (v / shifted(d)).powi(2);
            }
        }
    }
    let (mut cross, mut diagonal_part, mut cc_h) = (0.0, 0.0, 0.0);
    products_d(&c, &mut scratch);
    let (mut t_all, mut v_all, e_in) = (std::mem::take(&mut scratch.t), std::mem::take(&mut scratch.v), std::mem::take(&mut scratch.e_in));
    for (h, stream) in streams.iter().enumerate() {
        let (_h, y) = (instrumentation::fine_span("H0: case H eliminated"), stream.y);
        for (groups, chunk) in group_chunks().zip(h_chunks(y)) {
            let (t, v_h) = (&mut t_all[..chunk.len()], &mut v_all[..chunk.len()]);
            gather_pairs(h, &groups, &c, &e_in, t, &mut scratch);
            v_of_h(y, chunk.clone(), v_h);
            for ((&s, &v), d) in t.iter().zip(v_h.iter()).zip(diagonal_h(y, chunk.clone())) {
                let c = -(v + s) / shifted(d);
                vc_case[y] += v * c;
                cross += c * s;
                diagonal_part += shifted(d) * c * c;
                shift_case[y] += eps2 / d * c * c;
                cc_h += c * c;
                uncoupled_case[y] += -v * v / shifted(d) - eps2 / d * (v / shifted(d)).powi(2);
            }
        }
    }
    (scratch.t, scratch.v, scratch.e_in) = (t_all, v_all, e_in);
    // V . c, c . Ap, c . (eps^2 / d) c, c . c, H's V . c and c . c; then per case its E2 and its E2 without the
    // couplings: one sum.
    let vc_h: f64 = h_blocks.iter().map(|&y| vc_case[y]).sum();
    let mut local = vec![
        vc_case.iter().sum(),
        shared_sum(&|e| vector_math::dot(&c[e.clone()], &ap[e])) + 2.0 * cross + diagonal_part,
        shift_case.iter().sum(),
        shared_sum(&|e| vector_math::dot(&c[e.clone()], &c[e])) + cc_h,
        vc_h,
        cc_h,
    ];
    local.extend(vc_case.iter().zip(&shift_case).map(|(vc, shift)| vc - shift));
    local.extend(uncoupled_case);
    summed(&mut local)?;
    let sums = local;
    let (vc, cap, shift_total, cc, vc_h, cc_h) = (sums[0], sums[1], sums[2], sums[3], sums[4], sums[5]);
    if let Some(density) = density {
        // Each case's columns handled here (each on one rank); H's amplitudes remade from its stream, c_H =
        // -(V_H + A_HX c_X) / (d + eps^2 / d), a chunk at a time (E gathered in `scratch.e_in` from c).
        let held = |case: Case| {
            let b = &blocks[position(case)];
            if b.k == 0 { 0..0 } else { b.share.clone() }
        };
        let Scratch { t, v: v_h, e_in, .. } = &mut scratch;
        let mut make = |case: Case, columns: Range<usize>, out: &mut [f64]| -> Result<(), String> {
            let y = position(case);
            let b = &blocks[y];
            if !eliminated(case) {
                out.copy_from_slice(&c[b.elements(columns)]);
                return Ok(());
            }
            let step = t.len().max(1);
            for (start, out) in columns.clone().step_by(step).zip(out.chunks_mut(step)) {
                let chunk = start..(start + step).min(columns.end);
                let (t, v_h) = (&mut t[..chunk.len()], &mut v_h[..chunk.len()]);
                gather(y, &chunk, &c, e_in, t);
                v_of_h(y, chunk.clone(), v_h);
                for ((o, (&s, &v)), d) in out.iter_mut().zip(t.iter().zip(v_h.iter())).zip(diagonal_h(y, chunk.clone())) {
                    *o = -(v + s) / shifted(d);
                }
            }
            Ok(())
        };
        let blocks_of = WithinSpace::over_ranks([ni, ns], &|case| blocks[position(case)].k, &held, &mut make, second_order::BUFFER, comm)?;
        vector_math::add_in_place(density.holes.get_data_mut(), blocks_of.holes.get_data());
        vector_math::add_in_place(density.particles.get_data_mut(), blocks_of.particles.get_data());
    }
    let (per_case, diagonal) = sums[6..].split_at(cases);
    let result = Caspt2Result {
        e2: 2.0 * vc + cap - shift_total,
        e2_nonvariational: vc,
        reference_weight: 1.0 / (1.0 + cc),
        per_case: blocks.iter().zip(per_case).map(|(b, &e)| (b.case, e)).collect(),
        diagonal: blocks.iter().zip(diagonal).map(|(b, &e)| (b.case, e)).collect(),
        iterations,
        residual,
        converged: residual <= settings.residual,
    };
    Ok((result, Solution { blocks, c, h: [vc_h, cc_h], gamma0: d.gamma0, comm: comm.clone() }))
}

#[cfg(test)]
mod tests {
    use ci::ic_reference::{ic_energies, IcEnergies, Orbitals, Problem};
    use ci::CiSpace;

    use super::*;
    use crate::pseudocanonical::pseudocanonical;
    use crate::test_support::{chain, inactive_fock, rotate, separated_hamiltonian, Chain};

    /// The whole chain against the brute-force oracle's CASPT2 with every coupling: E2, the reference weight and
    /// `E2[DIAGONAL]`. A singlet, a doublet and a triplet with f_ia = 0, a singlet and a doublet with f_ia = 0.05.
    #[test]
    fn caspt2_matches_the_brute_force_reference() {
        for (ni, na, ns, n_alpha, n_beta, seed, f_ia) in [(2, 2, 2, 1, 1, 71, 0.0), (1, 3, 2, 2, 1, 72, 0.0), (2, 3, 2, 2, 0, 73, 0.0), (2, 2, 2, 1, 1, 74, 0.05), (1, 3, 2, 2, 1, 75, 0.05)] {
            let label = format!("{ni} inactive, CAS({}, {na}) 2S = {}, {ns} secondary, f_ia {f_ia}", n_alpha + n_beta, n_alpha - n_beta);
            let Chain { d, classes: g, f, h, eri, .. } = chain([ni, na, ns], n_alpha, n_beta, seed, f_ia);
            // Solved tightly: the test is of the equations, not of the default convergence.
            let (ours, _) = caspt2(&d, &g, &f, &Settings { residual: 1e-10, ..Settings::default() }, &Communicator::single(), None).unwrap();
            assert!(ours.iterations > 0, "{label}: the couplings should need iterations");

            let space = CiSpace::cas(n_alpha + n_beta, na, n_alpha - n_beta + 1).unwrap();
            let orbitals = Orbitals { inactive: ni, active: na, secondary: ns };
            let oracle = ic_energies(&Problem { core: 0.0, h: &h, eri: &eri, orbitals, space: &space, root: 0 });
            assert!((ours.e2 - oracle.caspt2).abs() < 1e-9, "{label}: E2 {} vs brute force {} ({ours:?})", ours.e2, oracle.caspt2);
            assert!((ours.reference_weight - oracle.reference_weight).abs() < 1e-9, "{label}: weight {} vs {}", ours.reference_weight, oracle.reference_weight);
            let diagonal: f64 = ours.diagonal.iter().map(|(_, e)| e).sum();
            assert!((diagonal - IcEnergies::total(&oracle.caspt2_diagonal)).abs() < 1e-9, "{label}: E2[DIAGONAL]");
            assert!((ours.e2 - diagonal).abs() > 1e-6, "{label}: the couplings should matter");
        }
    }

    /// The imaginary shift's correction: at shift eps the Hylleraas E2 is off the unshifted one by O(eps^4), the
    /// shifted equation's V . c by O(eps^2), so doubling eps multiplies the first error by about 16, the second by
    /// about 4. With the couplings (f_ia = 0.05). The per-case split adds up to E2.
    #[test]
    fn the_imaginary_shift_is_corrected_to_fourth_order() {
        let Chain { d, classes: g, f, .. } = chain([1, 3, 2], 2, 1, 75, 0.05);
        let settings = |imaginary_shift: f64| Settings { residual: 1e-13, imaginary_shift, ..Settings::default() };
        let exact = caspt2(&d, &g, &f, &settings(0.0), &Communicator::single(), None).unwrap().0.e2;
        let errors = [0.01, 0.02].map(|eps| {
            let (r, _) = caspt2(&d, &g, &f, &settings(eps), &Communicator::single(), None).unwrap();
            let per_case: f64 = r.per_case.iter().map(|(_, e)| e).sum();
            assert!((per_case - r.e2).abs() < 1e-12, "eps {eps}: per case {per_case}, E2 {}", r.e2);
            ((r.e2 - exact).abs(), (r.e2_nonvariational - exact).abs())
        });
        let (corrected, plain) = (errors[1].0 / errors[0].0, errors[1].1 / errors[0].1);
        assert!(errors[0].0 < 0.1 * errors[0].1, "corrected error {:e}, plain {:e}", errors[0].0, errors[0].1);
        assert!((12.0..20.0).contains(&corrected), "corrected error grows by {corrected} ({errors:?})");
        assert!((3.5..4.5).contains(&plain), "plain error grows by {plain} ({errors:?})");
    }

    /// The iterations allocate nothing (the connections are made as they are used): the solve's allocations are the
    /// same for one iteration and for ten. With the couplings through f_kc too (f_ia = 0.05).
    #[test]
    fn the_iterations_allocate_nothing() {
        let Chain { d, classes: g, f, .. } = chain([1, 3, 2], 2, 1, 75, 0.05);
        let allocations = |max_iterations: usize| {
            let before = instrumentation::memory::thread_allocations();
            let (result, _) = caspt2(&d, &g, &f, &Settings { residual: 0.0, max_iterations, ..Settings::default() }, &Communicator::single(), None).unwrap();
            assert_eq!(result.iterations, max_iterations);
            instrumentation::memory::thread_allocations() - before
        };
        // The first solve on a thread makes its spans' nodes in the thread's timing tree.
        allocations(1);
        assert_eq!(allocations(1), allocations(10));
    }

    /// The solve with G and H split over the ranks of the world equals the solve on one rank (E2, the shifted E2, the
    /// reference weight, per case with and without the couplings, the iterations), and so does the coupling of the
    /// split solution with the state's own densities (V . c). Secondary spaces of 5 and 6 orbitals: more pairs than
    /// ranks, and some ranks without a pair of one sign at 4 ranks with 3 (2 secondary: one + pair of 3, one - pair);
    /// the shifts and the couplings through f_kc on. One rank under `cargo test`; every rank under
    /// `mpirun -n k <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn the_solve_over_the_ranks_equals_one_rank_on_all_ranks() {
        let world = runtime::communicator::world_for_tests();
        for (ni, na, ns, seed) in [(2, 3, 5, 91), (3, 2, 6, 92), (2, 2, 2, 93)] {
            let label = format!("{ni} inactive, {na} active, {ns} secondary, {} rank(s)", world.size());
            let Chain { d, classes: g, f, .. } = chain([ni, na, ns], 2, 1.min(na - 1), seed, 0.05);
            let settings = Settings { residual: 1e-12, ipea: 0.25, imaginary_shift: 0.1, ..Settings::default() };
            let (one, one_solution) = caspt2(&d, &g, &f, &settings, &Communicator::single(), None).unwrap();
            let (many, many_solution) = caspt2(&d, &g, &f, &settings, &world, None).unwrap();
            let close = |a: f64, b: f64, what: &str| assert!((a - b).abs() < 1e-10, "{label}: {what} {a} on one rank, {b} over the ranks");
            close(one.e2, many.e2, "E2");
            close(one.e2_nonvariational, many.e2_nonvariational, "V . c");
            close(one.reference_weight, many.reference_weight, "reference weight");
            for (((case, a), (_, b)), ((_, a0), (_, b0))) in one.per_case.iter().zip(&many.per_case).zip(one.diagonal.iter().zip(&many.diagonal)) {
                close(*a, *b, &format!("E2 of {}", case.name()));
                close(*a0, *b0, &format!("E2 without couplings of {}", case.name()));
            }
            assert_eq!(one.iterations, many.iterations, "{label}: iterations");
            close(one_solution.coupling(&d, &g).unwrap(), many_solution.coupling(&d, &g).unwrap(), "<0|H|Psi1>");
            close(one_solution.reference_weight().unwrap(), many_solution.reference_weight().unwrap(), "the solution's reference weight");
        }
    }

    /// MS-CASPT2's couplings against the oracle: per state J its own Fock matrix and pseudocanonical orbitals (the
    /// integrals rotated, J's densities and every pair (J, I) rotated by the active block, as the stage does), J's
    /// CASPT2, then <I|H|Psi1_J> for every I. The CI vectors are computed once (one sign each), as the oracle's; their
    /// signs differ from the oracle's, so the couplings are compared in size, H_eff by its eigenvalues. A singlet with
    /// two roots, a doublet with three.
    #[test]
    fn ms_couplings_match_the_brute_force_reference() {
        use aedelsten::arrays::scratch::{Scratch, ByteUnit};
        use ci::ic_reference::ms_caspt2;

        use crate::test_support::{cas_states, pair_densities, state_fock};

        for (ni, na, ns, n_alpha, n_beta, roots, seed) in [(2, 2, 2, 1, 1, vec![0, 1], 81), (1, 3, 2, 2, 1, vec![0, 1, 2], 82)] {
            let spaces = [ni, na, ns];
            let label = format!("{ni} inactive, CAS({}, {na}) 2S = {}, {ns} secondary, roots {roots:?}", n_alpha + n_beta, n_alpha - n_beta);
            let (h, eri) = separated_hamiltonian(spaces, seed);
            let (active, states) = cas_states(&h, &eri, spaces, n_alpha, n_beta, &roots);
            let k = roots.len();
            let mut coupling = Matrix::<f64>::new(k, k);
            let mut scratch = Scratch::new(16, ByteUnit::MiB).unwrap();
            let block = |m: &Matrix<f64>| {
                let mut out = Matrix::<f64>::new(na, na);
                for (t, column) in out.iter_mut().enumerate() {
                    column.copy_from_slice(&m.get_col(ni + t)[ni..ni + na]);
                }
                out
            };
            for (j, (_, cj)) in states.iter().enumerate() {
                let f = state_fock(&h, &eri, ni, &active.rdm1(cj, cj));
                let rotation = pseudocanonical(&f, spaces).rotation;
                let f_pseudo = rotation.view_transposed().matmul(&f.matmul(&rotation));
                let (f_active, u_active) = (block(&f), block(&rotation));
                let (h_j, eri_j) = rotate(&h, &eri, &rotation);
                let g = IntegralClasses::from_dense(ni, na, ns, inactive_fock(&h_j, &eri_j, ni), &eri_j);
                let mut d = pair_densities(&active, cj, cj, Some(&f_active));
                d.rotate(&u_active.view(), &scratch.get_arena()).unwrap();
                let (result, solution) = caspt2(&d, &g, &f_pseudo, &Settings { residual: 1e-12, ..Settings::default() }, &Communicator::single(), None).unwrap();
                for (i, (_, ci)) in states.iter().enumerate() {
                    let mut pair = pair_densities(&active, cj, ci, None);
                    pair.rotate(&u_active.view(), &scratch.get_arena()).unwrap();
                    coupling[(i, j)] = solution.coupling(&pair, &g).unwrap();
                }
                assert!((coupling[(j, j)] - result.e2_nonvariational).abs() < 1e-12, "{label}: <J|H|Psi1_J> is V . c");
            }

            let space = CiSpace::cas(n_alpha + n_beta, na, n_alpha - n_beta + 1).unwrap();
            let orbitals = Orbitals { inactive: ni, active: na, secondary: ns };
            let oracle = ms_caspt2(&Problem { core: 0.0, h: &h, eri: &eri, orbitals, space: &space, root: 0 }, &roots);
            for j in 0..k {
                for i in 0..k {
                    let (ours, theirs) = (coupling[(i, j)], oracle.coupling[(i, j)]);
                    assert!((ours.abs() - theirs.abs()).abs() < 1e-9, "{label}: <{i}|H|Psi1_{j}> {ours} vs brute force {theirs}");
                }
            }
            let mut heff = Matrix::<f64>::new(k, k);
            for j in 0..k {
                for i in 0..k {
                    heff[(i, j)] = 0.5 * (coupling[(i, j)] + coupling[(j, i)]) + if i == j { oracle.reference_energies[i] } else { 0.0 };
                }
            }
            let ((ours, _), (theirs, _)) = (heff.eigenvectors(), oracle.heff.eigenvectors());
            for (n, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
                assert!((a - b).abs() < 1e-9, "{label}: MS-CASPT2 energy {n}: {a} vs brute force {b}");
            }
        }
    }
}

