// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The determinant CI engine: determinants over alpha and beta strings, GAS spaces, MPI-distributed by
// alpha strings. Written from the method (string-driven determinant CI: P. J. Knowles and N. C.
// Handy, Chem. Phys. Lett. 111, 315 (1984); J. Olsen, B. O. Roos, P. Jørgensen and H. J. Aa.
// Jensen, J. Chem. Phys. 89, 2185 (1988)).
//
// strings.rs      strings, occupation groups, arithmetic addressing, single and double replacements
// layout.rs       sectors, blocks, and which rank owns which rows
// hamiltonian.rs  the same-spin operator per spin: pattern fixed, values refilled per Hamiltonian
// kernels.rs      sigma, diagonal, densities, S² on distributed vectors, allocation-free
// rdm3.rs         the 3-RDM and the Fock-contracted 4-RDM (CAS), as products of E_pq|Psi> vectors
// ladder.rs       S+ and S- between sectors, to carry states to another M_s
// scalar.rs       the coefficient type (f64; the kernels are generic over it)
//
// Persistent data and scratch are separate: everything that depends on the space (strings, lists,
// layouts, the same-spin patterns with room for their values, and a scratch buffer sized for the
// kernels) is built when the engine is; `bind` refills the same-spin values in place and borrows
// the integrals; the kernels take their scratch from the arena and write into the caller's
// storage. After construction nothing on these paths allocates (tested below).
//
// The sector is a type of its own, strings are per electron count, and the kernels are generic over
// the coefficient type; the spin-free, real, one-sector case is the one used.

pub(crate) mod explicit;
mod hamiltonian;
mod kernels;
mod ladder;
mod layout;
mod rdm3;
mod scalar;
pub(crate) mod strings;

use std::cell::RefCell;
use std::ops::Range;

use aedelsten::arrays::array4d::{Array4DTrait, Array4DTraitMut, Array4DView, Array4DViewMut};
use aedelsten::arrays::array6d::Array6DViewMut;
use aedelsten::arrays::matrix::{MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};
use aedelsten::arrays::scratch::{Arena, ArenaError, Scratch, ByteUnit};

use super::guess::{whole_sets, Candidate, Lowest};
use super::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors, ExplicitSubspace};
use aedelsten_mpi::SharedWindow;
use runtime::communicator::Communicator;
use hamiltonian::{DensePolicy, SameSpin};
use kernels::{Context, KernelError, Operators, Window};
use layout::{distribute, RankLayout, Sector};

/// Vectors per pass through the kernels unless set (`CiEngine::set_vectors_per_pass`): sigma on more columns runs in
/// passes of this many, so the scratch does not depend on the caller.
const VECTORS_PER_PASS: usize = 8;

/// The determinant engine: the strings, layouts and same-spin operators of a space, its vectors spread over the ranks
/// by alpha strings.
pub struct DeterminantEngine {
    space: CiSpace,
    comm: Communicator,
    sector: Sector,
    layouts: Vec<RankLayout>,
    alpha: SameSpin,
    beta: SameSpin,
    /// Scratch for the kernels, sized at construction (`kernels::scratch_bytes`); behind a RefCell
    /// because the operations take `&self`.
    scratch: RefCell<Scratch>,
    /// Vectors per sigma pass, which the scratch is sized for.
    per_pass: usize,
    /// How the ranks' parts reach the other ranks.
    exchange: Exchange,
    /// With every rank on one node: the shared-memory window the parts go through, `window_vectors(per_pass)` local
    /// vectors per rank (in place of the kernels' receive buffer).
    window: Option<SharedWindow>,
}

/// How the ranks' parts reach the other ranks: a shared-memory window where every rank is on one node, else the
/// ring of pairwise exchanges (tests of the ring choose it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exchange {
    Auto,
    Ring,
}

/// Local vectors a window holds for `per_pass` vectors per pass: room for one complex vector at least.
fn window_vectors(per_pass: usize) -> usize {
    per_pass.max(2)
}

impl DeterminantEngine {
    /// The engine for `space` in `basis`, its vectors spread over `comm`.
    pub fn new(space: &CiSpace, basis: CiBasis, comm: &Communicator) -> Result<DeterminantEngine, String> {
        DeterminantEngine::with_policy(space, basis, comm, DensePolicy::Auto, Exchange::Auto, VECTORS_PER_PASS)
    }

    /// As `new`, with `per_pass` vectors per sigma pass (at least 1): a memory plan builds the engine with the least
    /// and sets what it chose (`CiEngine::set_vectors_per_pass`).
    pub fn with_vectors_per_pass(space: &CiSpace, basis: CiBasis, comm: &Communicator, per_pass: usize) -> Result<DeterminantEngine, String> {
        DeterminantEngine::with_policy(space, basis, comm, DensePolicy::Auto, Exchange::Auto, per_pass.max(1))
    }

    /// As `new`, with the same-spin blocks dense or sparse as `policy` says and the parts exchanged as `exchange`
    /// says (tests of every path).
    fn with_policy(space: &CiSpace, basis: CiBasis, comm: &Communicator, policy: DensePolicy, exchange: Exchange, per_pass: usize) -> Result<DeterminantEngine, String> {
        if basis != CiBasis::Determinants {
            return Err(format!("the determinant engine works in determinants, not in the {basis:?} basis"));
        }
        if space.n_orbitals() >= 64 {
            return Err(format!("{} active orbitals; fewer than 64 are supported", space.n_orbitals()));
        }
        let sector = Sector::new(space)?;
        let layouts = distribute(&sector, comm.size());
        let alpha = SameSpin::new(&sector.alpha, false, policy);
        let beta = SameSpin::new(&sector.beta, true, policy);
        let window = make_window(comm, exchange, &layouts, per_pass)?;
        let context = Context { sector: &sector, layouts: &layouts, comm, window: window.as_ref().map(|shared| Window { shared, vectors: window_vectors(per_pass) }) };
        let bytes = kernels::scratch_bytes(&context, per_pass);
        let scratch = Scratch::new(bytes.div_ceil(1024).max(1), ByteUnit::KiB).map_err(|e| format!("CI scratch of {bytes} bytes: {e}"))?;
        crate::citations::determinant_engine();
        Ok(DeterminantEngine { space: space.clone(), comm: comm.clone(), sector, layouts, alpha, beta, scratch: RefCell::new(scratch), per_pass, exchange, window })
    }

    /// Bytes this engine keeps for its space: the same-spin operators, the scratch and the shared window's
    /// segment (the strings and lists are small next to them).
    pub fn memory_bytes(&self) -> usize {
        self.alpha.memory_bytes() + self.beta.memory_bytes() + self.scratch.borrow().byte_len() + self.window.as_ref().map_or(0, |w| w.bytes())
    }

    /// Which rank owns determinant (alpha string, beta string), and where it lives in that rank's
    /// local vector; `None` if it is not in the space. Every rank can answer for every rank.
    pub fn owner_and_position(&self, alpha: u64, beta: u64) -> Option<(usize, usize)> {
        let sector = &self.sector;
        let (ia, ib) = (sector.alpha.index(alpha)?, sector.beta.index(beta)?);
        let gb = sector.beta.group_of[ib] as usize;
        let block = sector.block(sector.alpha.group_of[ia] as usize, gb)?;
        // The alpha ranges are contiguous and in rank order: the owner is the first rank ending
        // after ia (ranks with no strings end where the next one starts).
        let rank = self.layouts.partition_point(|l| l.alpha_end <= ia);
        Some((rank, self.layouts[rank].at(block, ia, ib - sector.beta.group_start[gb])))
    }

    /// The length of this rank's part of a determinant vector.
    pub fn local_len(&self) -> usize {
        self.layouts[self.comm.rank()].len
    }

    /// The length of this rank's part of a determinant vector of `space` over `comm`, from the strings and the
    /// distribution alone (no engine built): for memory plans.
    pub fn local_len_of(space: &CiSpace, comm: &Communicator) -> Result<usize, String> {
        let sector = Sector::new(space)?;
        Ok(distribute(&sector, comm.size())[comm.rank()].len)
    }

    fn context(&self) -> Context<'_> {
        let window = self.window.as_ref().map(|shared| Window { shared, vectors: window_vectors(self.per_pass) });
        Context { sector: &self.sector, layouts: &self.layouts, comm: &self.comm, window }
    }

    /// The kernels' scratch for `k` vectors per pass, as the scratch holds it: whole KiB.
    fn scratch_bytes(&self, k: usize) -> usize {
        kernels::scratch_bytes(&self.context(), k.max(1)).div_ceil(1024).max(1) * 1024
    }

    /// `out = S+ x` when `target`'s sector has one alpha electron more than this one's, `S- x` when one fewer
    /// (`S+ = sum_p a+_p,alpha a_p,beta`, `S- = sum_p a+_p,beta a_p,alpha`; ladder.rs): `x` this rank's part of a
    /// vector of this sector, `out` this rank's part of one of `target`'s. Both engines over the same active space and
    /// communicator. Allocates nothing. Collective.
    pub fn spin_ladder(&self, x: &[f64], target: &DeterminantEngine, out: &mut [f64]) -> Result<(), String> {
        let (from, to) = (&self.space, &target.space);
        if from.spaces != to.spaces || from.n_electrons() != to.n_electrons() || self.comm.size() != target.comm.size() {
            return Err("spin ladder: the two engines are not over one active space and communicator".to_string());
        }
        let raise = match to.n_alpha as i64 - from.n_alpha as i64 {
            1 => true,
            -1 => false,
            _ => return Err(format!("spin ladder: from 2M_s = {} to {} is not one step", from.two_ms(), to.two_ms())),
        };
        if x.len() != self.local_len() || out.len() != target.local_len() {
            return Err(format!("spin ladder: vectors of {} and {} on this rank, {} and {} given", self.local_len(), target.local_len(), x.len(), out.len()));
        }
        let (source, destination) = (self.context(), target.context());
        self.run(|arena| {
            let buf = arena.alloc::<f64>(ladder::scratch_len(&source))?;
            ladder::spin_ladder(&source, x, &destination, raise, buf, out).map_err(KernelError::Failed)
        })
    }

    /// The states `vectors` (this rank's parts in this engine's sector, of the space's spin S) carried to the sector
    /// `2 M_s = two_ms`, step by step with S+ or S- and the Condon-Shortley factors,
    /// `S+- |S M> = sqrt((S -+ M)(S +- M + 1)) |S M+-1>`, so each state keeps its norm and its phase follows the same
    /// convention at every M_s. Exact for states of pure spin S, which the caller makes sure of (`s2`); a state of
    /// another spin comes out wrong. Returns the engine of the target sector (this one if it is there already) and the
    /// vectors in it. One-shot: an engine and a set of vectors per step. Collective.
    pub fn into_ms(self, vectors: CiVectors, two_ms: i64) -> Result<(DeterminantEngine, CiVectors), String> {
        self.space.with_ms(two_ms)?;
        let two_s = self.space.two_s() as i64;
        let (mut engine, mut vectors) = (self, vectors);
        while engine.space.two_ms() != two_ms {
            let two_m = engine.space.two_ms();
            let step = if two_ms > two_m { 2 } else { -2 };
            let next = DeterminantEngine::new(&engine.space.with_ms(two_m + step)?, CiBasis::Determinants, &engine.comm)?;
            // In doubled units: S+ gives (2S - 2M)(2S + 2M + 2) / 4, S- (2S + 2M)(2S - 2M + 2) / 4, under the root.
            let product = if step > 0 { (two_s - two_m) * (two_s + two_m + 2) } else { (two_s + two_m) * (two_s - two_m + 2) };
            let factor = (product as f64).sqrt() / 2.0;
            let mut moved = CiVectors::zeros(next.local_len(), vectors.len());
            for k in 0..vectors.len() {
                engine.spin_ladder(vectors.col(k), &next, moved.col_mut(k))?;
                aedelsten::arrays::vector_math::scale_in_place(moved.col_mut(k), 1.0 / factor);
            }
            (engine, vectors) = (next, moved);
        }
        Ok((engine, vectors))
    }

    /// Runs a kernel with the scratch (growing it only if it was sized too small; the
    /// kernels take all their scratch before any work, so a retry repeats nothing). A
    /// scratch sized up front for every call would need no retry.
    fn run<R>(&self, mut kernel: impl FnMut(&Arena) -> Result<R, KernelError>) -> Result<R, String> {
        let mut ws = self.scratch.borrow_mut();
        loop {
            let outcome = kernel(&ws.get_arena());
            match outcome {
                Ok(r) => return Ok(r),
                Err(KernelError::Failed(message)) => return Err(message),
                Err(KernelError::Scratch(ArenaError::OutOfMemory { needed, used, .. })) => {
                    let bytes = (used + needed).max(2 * ws.byte_len());
                    ws.resize(bytes.div_ceil(1024), ByteUnit::KiB).map_err(|e| format!("CI scratch: {e}"))?;
                }
                Err(KernelError::Scratch(e)) => return Err(format!("CI scratch: {e}")),
            }
        }
    }
}

impl CiEngine for DeterminantEngine {
    type Bound<'s> = DeterminantHamiltonian<'s>;

    fn space(&self) -> &CiSpace {
        &self.space
    }

    fn basis(&self) -> CiBasis {
        CiBasis::Determinants
    }

    fn preferred_vectors_per_pass(&self) -> usize {
        VECTORS_PER_PASS
    }

    fn pass_bytes(&self, k: usize) -> usize {
        // The scratch as it holds it (whole KiB), and the window's segment for k vectors.
        let window = if self.window.is_some() { window_vectors(k.max(1)) * self.local_len() * size_of::<f64>() } else { 0 };
        self.scratch_bytes(k) + window
    }

    fn set_vectors_per_pass(&mut self, k: usize) -> Result<(), String> {
        let k = k.max(1);
        let bytes = self.scratch_bytes(k);
        self.scratch.get_mut().resize(bytes / 1024, ByteUnit::KiB).map_err(|e| format!("CI scratch of {bytes} bytes: {e}"))?;
        if window_vectors(k) != window_vectors(self.per_pass) {
            self.window = None;
            self.window = make_window(&self.comm, self.exchange, &self.layouts, k)?;
        }
        self.per_pass = k;
        Ok(())
    }

    fn bind<'s>(&'s mut self, hamiltonian: &'s ActiveHamiltonian<'s>) -> Result<DeterminantHamiltonian<'s>, String> {
        let n = self.space.n_orbitals();
        hamiltonian.check(n)?;
        let g = supermatrix(&hamiltonian.eri, n);
        self.alpha.refill(&self.sector.alpha, &hamiltonian.h, &g);
        self.beta.refill(&self.sector.beta, &hamiltonian.h, &g);
        Ok(DeterminantHamiltonian { engine: self, hamiltonian })
    }
}

/// The shared-memory window for `per_pass` vectors per pass, when `exchange` allows one and every rank of `comm` is on
/// one node. Collective.
fn make_window(comm: &Communicator, exchange: Exchange, layouts: &[RankLayout], per_pass: usize) -> Result<Option<SharedWindow>, String> {
    if exchange == Exchange::Ring {
        return Ok(None);
    }
    comm.shared_window(window_vectors(per_pass) * layouts[comm.rank()].len).map_err(|e| e.to_string())
}

/// The ERIs recast as the n^2 x n^2 supermatrix (pq|rs): the same column-major data, as
/// `Array4D::into_matrix((2, 2))` gives it, without taking ownership.
fn supermatrix<'a>(eri: &'a Array4DView<'_, f64>, n: usize) -> MatrixView<'a, f64> {
    MatrixView::new(n * n, n * n, eri.get_data())
}

/// The engine bound to a Hamiltonian: the same-spin values refilled for it, and the Hamiltonian
/// (its ERIs in particular) borrowed.
pub struct DeterminantHamiltonian<'s> {
    engine: &'s DeterminantEngine,
    hamiltonian: &'s ActiveHamiltonian<'s>,
}

impl DeterminantHamiltonian<'_> {
    fn operators(&self) -> Operators<'_> {
        let e = self.engine;
        let n = e.space.n_orbitals();
        Operators { alpha: &e.alpha, beta: &e.beta, g: supermatrix(&self.hamiltonian.eri, n), core: self.hamiltonian.core, n }
    }
}

impl CiHamiltonian for DeterminantHamiltonian<'_> {
    fn space(&self) -> &CiSpace {
        &self.engine.space
    }

    fn basis(&self) -> CiBasis {
        CiBasis::Determinants
    }

    fn dimension(&self) -> usize {
        self.engine.sector.n_determinants()
    }

    fn local_dimension(&self) -> usize {
        self.engine.layouts[self.engine.comm.rank()].len
    }

    fn diagonal(&self, out: &mut [f64]) -> Result<(), String> {
        kernels::diagonal(&self.engine.context(), &self.operators(), out);
        Ok(())
    }

    fn sigma(&self, c: &CiVectors, columns: Range<usize>, out: &mut CiVectors) -> Result<(), String> {
        let ctx = self.engine.context();
        let ops = self.operators();
        let mut start = columns.start;
        while start < columns.end {
            let end = (start + self.engine.per_pass).min(columns.end);
            let (src, dst) = (c.cols(start..end), out.cols_mut(start..end));
            self.engine.run(|arena| kernels::sigma(&ctx, &ops, arena, src, end - start, dst))?;
            start = end;
        }
        Ok(())
    }

    fn rdm12(&self, bra: &[f64], ket: &[f64], gamma: &mut MatrixViewMut<'_, f64>, big_gamma: Option<&mut Array4DViewMut<'_, f64>>) -> Result<(), String> {
        let n = self.engine.space.n_orbitals();
        let ctx = self.engine.context();
        let gamma1 = gamma.get_data_mut();
        let mut gamma2 = big_gamma.map(|g| g.get_data_mut());
        self.engine.run(|arena| kernels::densities(&ctx, arena, n, bra, ket, gamma1, gamma2.as_deref_mut(), None))
    }

    fn spin_density(&self, bra: &[f64], ket: &[f64], out: &mut MatrixViewMut<'_, f64>) -> Result<(), String> {
        let n = self.engine.space.n_orbitals();
        let ctx = self.engine.context();
        let spin = out.get_data_mut();
        self.engine.run(|arena| {
            // The spin-summed density the kernel fills alongside, not wanted here: scratch.
            let gamma1 = arena.alloc::<f64>(n * n)?;
            kernels::densities(&ctx, arena, n, bra, ket, gamma1, None, Some(&mut *spin))
        })
    }

    fn rdm1_spin(&self, bra: &[f64], ket: &[f64], gamma: &mut MatrixViewMut<'_, f64>, spin: &mut MatrixViewMut<'_, f64>) -> Result<(), String> {
        let n = self.engine.space.n_orbitals();
        let ctx = self.engine.context();
        let (gamma1, spin1) = (gamma.get_data_mut(), spin.get_data_mut());
        self.engine.run(|arena| kernels::densities(&ctx, arena, n, bra, ket, &mut *gamma1, None, Some(&mut *spin1)))
    }

    fn rdm3(
        &self,
        bra: &[f64],
        ket: &[f64],
        arena: &Arena<'_>,
        gamma3: &mut Array6DViewMut<'_, f64>,
        fock: Option<(&MatrixView<'_, f64>, &mut Array6DViewMut<'_, f64>)>,
    ) -> Result<(), String> {
        crate::check_rdm3(&self.engine.space, gamma3, fock.as_ref())?;
        let n = self.engine.space.n_orbitals();
        rdm3::rdm3(&self.engine.context(), arena, n, bra, ket, gamma3, fock).map_err(|e| match e {
            KernelError::Failed(message) => message,
            KernelError::Scratch(e) => format!("3-RDM scratch: {e}"),
        })
    }

    fn singles(&self, x: &[f64], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String> {
        let space = &self.engine.space;
        if space.spaces.len() != 1 {
            return Err("singles: CAS spaces only (E_pq can leave a GAS space)".to_string());
        }
        let (n, ctx) = (space.n_orbitals(), self.engine.context());
        let len = ctx.mine().len;
        if x.len() != len || out.len() != n * n * len {
            return Err(format!("singles: a vector of {} and room for {} on this rank, {} and {} given", len, n * n * len, x.len(), out.len()));
        }
        let buf = arena.alloc::<f64>(ctx.rank_buffer_len::<f64>(1)).map_err(|e| format!("singles scratch: {e}"))?;
        rdm3::apply_all_singles(&ctx, n, x, 1, buf, out)
    }

    fn singles_scratch_bytes(&self) -> usize {
        8 * self.engine.context().rank_buffer_len::<f64>(1) + 64
    }

    fn singles_of(&self, x: &[f64], pairs: &[usize], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String> {
        let space = &self.engine.space;
        if space.spaces.len() != 1 {
            return Err("singles: CAS spaces only (E_pq can leave a GAS space)".to_string());
        }
        let (n, ctx) = (space.n_orbitals(), self.engine.context());
        let len = ctx.mine().len;
        if x.len() != len || out.len() != pairs.len() * len {
            return Err(format!("singles: a vector of {} and room for {} on this rank, {} and {} given", len, pairs.len() * len, x.len(), out.len()));
        }
        let columns = arena.alloc_with::<u32>(n * n, |_| rdm3::NOT_WANTED).map_err(|e| format!("singles scratch: {e}"))?;
        for (k, &pq) in pairs.iter().enumerate() {
            if pq >= n * n || columns[pq] != rdm3::NOT_WANTED {
                return Err(format!("singles: pair {pq} out of range or repeated"));
            }
            columns[pq] = k as u32;
        }
        let buf = arena.alloc::<f64>(ctx.rank_buffer_len::<f64>(1)).map_err(|e| format!("singles scratch: {e}"))?;
        rdm3::apply_singles(&ctx, pairs.len(), Some(columns), x, 1, buf, out)
    }

    fn singles_of_scratch_bytes(&self, _count: usize) -> usize {
        let n = self.engine.space.n_orbitals();
        8 * self.engine.context().rank_buffer_len::<f64>(1) + 4 * n * n + 128
    }

    fn rdm3_scratch_bytes(&self, transition: bool, fock: bool, batch: usize) -> usize {
        rdm3::scratch_bytes(&self.engine.context(), self.engine.space.n_orbitals(), transition, fock, batch)
    }

    fn basis_keys(&self, out: &mut [u64]) -> Result<(), String> {
        let e = self.engine;
        let layout = &e.layouts[e.comm.rank()];
        if out.len() < 3 * layout.len {
            return Err(format!("room for {} keys, {} needed", out.len(), 3 * layout.len));
        }
        for (b, local) in layout.blocks.iter().enumerate() {
            let beta_start = e.sector.beta.group_start[e.sector.blocks[b].beta_group];
            for col in 0..local.columns {
                for row in 0..local.rows {
                    let at = 3 * (local.offset + col * local.rows + row);
                    out[at] = e.sector.alpha.strings[local.first_alpha + row];
                    out[at + 1] = e.sector.beta.strings[beta_start + col];
                    out[at + 2] = 0;
                }
            }
        }
        Ok(())
    }

    fn leading(&self, c: &[f64], count: usize) -> Result<Vec<crate::Contribution>, String> {
        let e = self.engine;
        let n = e.space.n_orbitals();
        if n > 53 {
            return Err(format!("{n} active orbitals: a determinant's strings travel as exact doubles, at most 53"));
        }
        let layout = &e.layouts[e.comm.rank()];
        let mut largest = crate::leading::Largest::new(count);
        for (b, local) in layout.blocks.iter().enumerate() {
            let beta_start = e.sector.beta.group_start[e.sector.blocks[b].beta_group];
            for (col, values) in c[local.offset..local.offset + local.rows * local.columns].chunks_exact(local.rows.max(1)).enumerate() {
                for (row, &coefficient) in values.iter().enumerate() {
                    let id = [e.sector.alpha.strings[local.first_alpha + row], e.sector.beta.strings[beta_start + col], 0];
                    largest.offer(crate::leading::Entry { coefficient, id });
                }
            }
        }
        largest.over_ranks(self, |id| crate::leading::determinant_label(n, id[0], id[1]))
    }

    fn s2(&self, c: &[f64]) -> Result<f64, String> {
        let ctx = self.engine.context();
        self.engine.run(|arena| kernels::s2(&ctx, arena, self.engine.space.n_orbitals(), c))
    }

    fn rank(&self) -> usize {
        self.engine.comm.rank()
    }

    fn ranks(&self) -> usize {
        self.engine.comm.size()
    }

    fn sum_over_ranks(&self, values: &mut [f64]) -> Result<(), String> {
        self.engine.comm.sum(values).map_err(|e| e.to_string())
    }

    fn gather_from_ranks(&self, local: &[f64], out: &mut [f64]) -> Result<(), String> {
        self.engine.comm.all_gather(local, out).map_err(|e| e.to_string())
    }

    /// The `size` determinants of lowest diagonal over all ranks, in whole sets of equal diagonal (`whole_sets`), and H
    /// among them by the Slater-Condon rules (explicit.rs).
    fn explicit_subspace(&self, size: usize) -> Result<Option<ExplicitSubspace>, String> {
        let e = self.engine;
        let layout = &e.layouts[e.comm.rank()];
        let mut diagonal = vec![0.0; layout.len];
        kernels::diagonal(&e.context(), &self.operators(), &mut diagonal);
        // Room past `size` for the set the cut falls in.
        let room = 2 * size;
        let mut lowest = Lowest::new(room);
        for (b, local) in layout.blocks.iter().enumerate() {
            let beta_start = e.sector.beta.group_start[e.sector.blocks[b].beta_group];
            for (col, values) in diagonal[local.offset..local.offset + local.rows * local.columns].chunks_exact(local.rows.max(1)).enumerate() {
                for (row, &value) in values.iter().enumerate() {
                    lowest.offer(Candidate { value, id: [(local.first_alpha + row) as u64, (beta_start + col) as u64] });
                }
            }
        }
        let candidates = lowest.over_ranks(self)?;
        let selected = &candidates[..whole_sets(&candidates, room, size, |_| 1)];
        let dets: Vec<(u64, u64)> = selected.iter().map(|c| (e.sector.alpha.strings[c.id[0] as usize], e.sector.beta.strings[c.id[1] as usize])).collect();
        let ints = explicit::Integrals { core: self.hamiltonian.core, h: self.hamiltonian.h.get_data(), eri: self.hamiltonian.eri.get_data(), n: e.space.n_orbitals() };
        let h = explicit::hamiltonian_block(&ints, &dets);
        let local = dets
            .iter()
            .enumerate()
            .filter_map(|(k, &(alpha, beta))| match e.owner_and_position(alpha, beta) {
                Some((rank, position)) if rank == e.comm.rank() => Some((k, position)),
                _ => None,
            })
            .collect();
        Ok(Some(ExplicitSubspace { h, local }))
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array4d::Array4D;
    use aedelsten::arrays::matrix::Matrix;

    use super::*;
    use crate::tests::{conformance, conformance_general, conformance_spaces, random_hamiltonian};

    #[test]
    fn the_rust_engine_passes_the_conformance_suite_on_one_process() {
        for policy in [DensePolicy::Auto, DensePolicy::Never, DensePolicy::Always] {
            for (label, space, seed) in conformance_spaces() {
                let mut engine = DeterminantEngine::with_policy(&space, CiBasis::Determinants, &Communicator::single(), policy, Exchange::Auto, VECTORS_PER_PASS).unwrap();
                conformance(&format!("{label}, {policy:?} dense"), &mut engine, &space, seed);
            }
        }
    }

    /// Sigma with integrals of no t <-> u symmetry (the response's one-index-transformed Hamiltonian), on every
    /// conformance space and both storage paths.
    #[test]
    fn the_rust_engine_takes_a_hamiltonian_without_index_symmetry() {
        for policy in [DensePolicy::Never, DensePolicy::Always] {
            for (label, space, seed) in conformance_spaces() {
                let mut engine = DeterminantEngine::with_policy(&space, CiBasis::Determinants, &Communicator::single(), policy, Exchange::Auto, VECTORS_PER_PASS).unwrap();
                conformance_general(&format!("{label}, {policy:?} dense"), &mut engine, &space, seed);
            }
        }
    }

    /// One rank under `cargo test`; every rank under `mpirun -n k <test binary> on_all_ranks`
    /// (tools/mpi-ci-tests.sh), where the results must not depend on k.
    #[cfg(feature = "mpi")]
    #[test]
    fn the_rust_engine_passes_the_conformance_suite_on_all_ranks() {
        let _mpi = crate::tests::mpi_lock();
        let paths = [(DensePolicy::Auto, Exchange::Auto), (DensePolicy::Never, Exchange::Auto), (DensePolicy::Always, Exchange::Auto), (DensePolicy::Auto, Exchange::Ring)];
        for (policy, exchange) in paths {
            for (label, space, seed) in conformance_spaces() {
                let mut engine = DeterminantEngine::with_policy(&space, CiBasis::Determinants, &runtime::communicator::world_for_tests(), policy, exchange, VECTORS_PER_PASS).unwrap();
                conformance(&format!("{label}, {policy:?} dense, {exchange:?} exchange"), &mut engine, &space, seed);
            }
        }
    }

    /// `for_each_rank` hands every vector of every rank's part, unchanged, to the closure exactly once, this rank's own
    /// first, through the window (more vectors than it holds, so in chunks) and through the ring.
    #[cfg(feature = "mpi")]
    #[test]
    fn every_rank_receives_every_part_once_on_all_ranks() {
        let _mpi = crate::tests::mpi_lock();
        let space = CiSpace::cas(6, 6, 1).unwrap();
        for exchange in [Exchange::Auto, Exchange::Ring] {
            let engine = DeterminantEngine::with_policy(&space, CiBasis::Determinants, &runtime::communicator::world_for_tests(), DensePolicy::Auto, exchange, 3).unwrap();
            let ctx = engine.context();
            let k = 2 * window_vectors(3) + 1;
            let len = ctx.mine().len;
            let value = |rank: usize, i: usize| (rank * 100_000 + i) as f64;
            let local: Vec<f64> = (0..k * len).map(|i| value(ctx.me(), i)).collect();
            let mut buf = vec![0.0; ctx.rank_buffer_len::<f64>(k)];
            let mut seen = Vec::new();
            ctx.for_each_rank(&local, k, &mut buf, |layout, part, vectors| {
                let rank = ctx.layouts.iter().position(|l| std::ptr::eq(l, layout)).expect("one of the layouts");
                assert_eq!(part.len(), vectors.len() * layout.len);
                let first = vectors.start * layout.len;
                assert!(part.iter().enumerate().all(|(i, &x)| x == value(rank, first + i)), "rank {rank}'s vectors {vectors:?} arrived changed");
                seen.extend(vectors.map(|j| (rank, j)));
            })
            .unwrap();
            assert_eq!(seen[0], (ctx.me(), 0), "{exchange:?}");
            seen.sort_unstable();
            let ranks = (0..ctx.layouts.len()).filter(|&r| r == ctx.me() || ctx.layouts[r].len > 0);
            let expected: Vec<(usize, usize)> = ranks.flat_map(|r| (0..k).map(move |j| (r, j))).collect();
            assert_eq!(seen, expected, "{exchange:?}");
        }
    }

    /// The determinant engine has no CSF basis of its own; CSFs are a layer on top (`ci::csf`).
    #[test]
    fn refuses_csfs() {
        let space = CiSpace::cas(4, 4, 1).unwrap();
        assert!(DeterminantEngine::new(&space, CiBasis::Csfs, &Communicator::single()).is_err());
    }

    /// After the engine is built and its buffers exist, binding a Hamiltonian, sigma, the
    /// diagonal, the densities and S² allocate nothing (counted on this thread by the test
    /// allocator; tests on other threads do not count).
    #[test]
    fn the_hot_paths_allocate_nothing() {
        let space = crate::tests::ras_6_orbitals(1);
        let n = space.n_orbitals();
        let (core, h, eri) = random_hamiltonian(n, 5);
        let (_, h2, eri2) = random_hamiltonian(n, 6);
        let mut engine = DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap();
        let first = ActiveHamiltonian::new(core, &h, &eri);
        let d = engine.bind(&first).unwrap().local_dimension();
        let mut c = CiVectors::zeros(d, 3);
        for (i, x) in c.cols_mut(0..3).iter_mut().enumerate() {
            *x = ((i * 7919) % 101) as f64 / 101.0 - 0.5;
        }
        let mut out = CiVectors::zeros(d, 3);
        let mut diagonal = vec![0.0; d];
        let mut gamma = Matrix::<f64>::new(n, n);
        let mut big_gamma = Array4D::<f64>::new(n, n, n, n);
        // Everything the loop below uses exists now.
        let before = instrumentation::memory::thread_allocations();
        for (hh, ee) in [(&h, &eri), (&h2, &eri2)] {
            let hamiltonian = ActiveHamiltonian::new(core, hh, ee);
            let bound = engine.bind(&hamiltonian).unwrap();
            bound.sigma(&c, 0..3, &mut out).unwrap();
            bound.diagonal(&mut diagonal).unwrap();
            let mut g1 = MatrixViewMut::new(n, n, gamma.get_data_mut());
            let mut g2 = Array4DViewMut::new(n, n, n, n, big_gamma.get_data_mut());
            bound.rdm12(c.col(0), c.col(1), &mut g1, Some(&mut g2)).unwrap();
            bound.s2(c.col(2)).unwrap();
        }
        let after = instrumentation::memory::thread_allocations();
        assert_eq!(after - before, 0, "allocations on the hot paths");
    }

    /// With the caller's scratch in place, the 3-RDM and the Fock-contracted 4-RDM allocate nothing, for one vector
    /// and for a transition, in one batch or several.
    #[test]
    fn rdm3_allocates_nothing() {
        use aedelsten::arrays::array6d::{Array6D, Array6DTraitMut};
        let space = CiSpace::cas(4, 5, 1).unwrap();
        let n = space.n_orbitals();
        let (core, h, eri) = random_hamiltonian(n, 5);
        let mut engine = DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap();
        let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
        let bound = engine.bind(&hamiltonian).unwrap();
        let d = bound.local_dimension();
        let mut c = CiVectors::zeros(d, 2);
        for (i, x) in c.cols_mut(0..2).iter_mut().enumerate() {
            *x = ((i * 7919) % 101) as f64 / 101.0 - 0.5;
        }
        let (mut gamma3, mut fock4) = (Array6D::<f64>::new(n, n, n, n, n, n), Array6D::<f64>::new(n, n, n, n, n, n));
        let mut scratch = Scratch::new(bound.rdm3_scratch_bytes(true, true, n * n).div_ceil(1024), ByteUnit::KiB).unwrap();
        let mut small = Scratch::new(bound.rdm3_scratch_bytes(true, true, 2).div_ceil(1024), ByteUnit::KiB).unwrap();
        let before = instrumentation::memory::thread_allocations();
        for ws in [&mut scratch, &mut small] {
            for (bra, ket) in [(c.col(0), c.col(0)), (c.col(0), c.col(1))] {
                bound.rdm3(bra, ket, &ws.get_arena(), &mut gamma3.view_mut(), Some((&h.view(), &mut fock4.view_mut()))).unwrap();
            }
        }
        let after = instrumentation::memory::thread_allocations();
        assert_eq!(after - before, 0, "allocations in rdm3");
    }

    /// The 3-RDM by products of E_pq|Psi> vectors needs a space that every E_pq keeps closed: a RAS space is refused.
    #[test]
    fn rdm3_refuses_gas_spaces() {
        use aedelsten::arrays::array6d::{Array6D, Array6DTraitMut};
        let space = crate::tests::ras_6_orbitals(1);
        let n = space.n_orbitals();
        let (core, h, eri) = random_hamiltonian(n, 5);
        let mut engine = DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap();
        let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
        let bound = engine.bind(&hamiltonian).unwrap();
        let c = vec![1.0; bound.local_dimension()];
        let mut gamma3 = Array6D::<f64>::new(n, n, n, n, n, n);
        let mut scratch = Scratch::new(1, ByteUnit::KiB).unwrap();
        assert!(bound.rdm3(&c, &c, &scratch.get_arena(), &mut gamma3.view_mut(), None).is_err());
    }

    /// In M_s = 0 a determinant and its spin flip have equal diagonals: the explicit subspace takes both or neither, at
    /// every size, so it holds every determinant up to its highest diagonal and none within the tie above it.
    #[test]
    fn the_explicit_subspace_keeps_spin_flipped_pairs_together() {
        let space = CiSpace::cas(6, 6, 1).unwrap();
        let (core, h, eri) = random_hamiltonian(6, 9);
        let mut engine = DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap();
        let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
        let bound = engine.bind(&hamiltonian).unwrap();
        let mut diagonal = vec![0.0; bound.local_dimension()];
        bound.diagonal(&mut diagonal).unwrap();
        for size in 1..=40 {
            let sub = bound.explicit_subspace(size).unwrap().unwrap();
            let rows = sub.h.rows();
            let highest = (0..rows).map(|i| sub.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);
            let below = diagonal.iter().filter(|&&d| d <= highest + 1e-7).count();
            assert!(rows >= size && rows <= size + 1, "size {size}: {rows} determinants");
            assert_eq!(below, rows, "size {size}: {below} determinants up to the highest diagonal taken, {rows} taken");
        }
    }

    /// Davidson allocates at the start of a solve (its buffers) and at the end (the result's
    /// energies), never per iteration: 3 and 12 iterations cost the same number of allocations.
    #[test]
    fn davidson_iterations_allocate_nothing() {
        use crate::davidson::{davidson, DavidsonSettings};
        let space = CiSpace::cas(6, 6, 1).unwrap();
        let (core, h, eri) = random_hamiltonian(6, 9);
        let mut engine = DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap();
        let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
        let bound = engine.bind(&hamiltonian).unwrap();
        // Both guesses: unit vectors, and an explicit subspace smaller than the space (one as large
        // as the space gives the exact roots at once, and nothing would iterate).
        let count = |iterations: usize, explicit_subspace: usize| {
            // Unreachable threshold, so it runs exactly `iterations` iterations, collapsing on the way.
            let settings =
                DavidsonSettings { residual_threshold: 1e-300, max_iterations: iterations, max_subspace: 8, explicit_subspace, ..DavidsonSettings::new(2) };
            let before = instrumentation::memory::thread_allocations();
            let result = davidson(&bound, &settings, None).unwrap();
            let after = instrumentation::memory::thread_allocations();
            assert_eq!(result.iterations, iterations);
            after - before
        };
        // A first solve pays the one-time allocations (the solver's first citations, GD+k's once it has collapsed).
        count(12, 0);
        assert!(crate::citations::is_cited("10.1016/0021-9991(75)90065-0") && crate::citations::is_cited("10.1016/0009-2614(84)85513-X"));
        for explicit in [0, 20] {
            let (short, long) = (count(3, explicit), count(12, explicit));
            assert_eq!(short, long, "explicit subspace {explicit}: allocations grew with the iterations: {short} for 3, {long} for 12");
        }
    }
}
