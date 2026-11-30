// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The CSF engine: the determinant engine underneath, CSF vectors on top, converted per
// configuration. Sigma, the densities and S² convert to determinants, call the determinant engine,
// and convert back; the diagonal is exact, from the determinant diagonal and the open-shell
// exchange (tables.rs).
//
// A CSF vector is ordered by open-shell class (number of open shells, ascending), then
// configuration (configurations.rs), then CSF (the table's columns), so the CSFs of a batch of
// configurations of one class form a contiguous CSFs x configurations column-major block, and both
// conversions are plain matrix products with the class's table T (patterns x CSFs):
//   CSF -> determinants: D = T C, then each column scattered (with its fermion signs) to the
//     determinants of its configuration;
//   determinants -> CSF: G gathered with configurations as rows (configurations x patterns), then
//     C^T = G T, written back transposed.
// Determinants of configurations with fewer than 2S open shells have no spin-S CSF: they are zero
// after CSF -> determinants and ignored by the reverse.
//
// Distributed like the determinants (which each rank holds for its own alpha strings): each rank
// owns a contiguous range of the configurations, in the order above, balanced by their determinant
// count, and holds their CSFs. A rank's part of a CSF vector is then a contiguous piece of the
// one-rank vector, and the parts concatenated in rank order are the whole. A configuration's
// determinants have different alpha strings, so they live on several ranks: each conversion is one
// all-to-all, from the ranks owning configurations to the ranks owning alpha strings (CSF ->
// determinants) or back.
//
// The routes are fixed by the space, so they are worked out once, when the engine is built: for
// each local (configuration, pattern), its slot in the send buffer (grouped by destination rank)
// with its fermion sign folded in; for each value received, its position in the local determinant
// vector (sent once by the rank that computed it). Conversions then do no string addressing at all:
// a table product, a signed copy into the send buffer, the exchange, and a copy into place. That
// costs 8 bytes per determinant (two u32 maps) and two determinant-sized exchange buffers.
//
// Everything a conversion needs is allocated when the engine is built; the hot paths allocate
// nothing (tested below).

use std::cell::RefCell;

use aedelsten::arrays::matrix::Factor;
use std::ops::Range;

use aedelsten::arrays::array4d::{Array4DTrait, Array4DViewMut};
use aedelsten::arrays::array6d::Array6DViewMut;
use aedelsten::arrays::scratch::Arena;
use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut, MatrixView, MatrixViewMut};

use super::configurations::{configurations, Configuration};
use super::tables::{csf_count, pair_index, CsfTable};
use crate::determinant::{DeterminantEngine, DeterminantHamiltonian};
use crate::determinant::explicit;
use crate::guess::{whole_sets, Candidate, Lowest};
use crate::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors, ExplicitSubspace};
use runtime::communicator::Communicator;

/// Vectors converted per pass through the determinant engine unless set (`CiEngine::set_vectors_per_pass`): the engine
/// holds two determinant-sized buffers of this many vectors (a knob of the memory plan).
const VECTORS_PER_PASS: usize = 4;

/// Gathered determinant values per batch of configurations (doubles): batches are as many
/// configurations of a class as fit, at least one.
const BATCH_VALUES: usize = 1 << 15;

/// The configurations with one number of open shells that this rank owns, their table, and where
/// their CSFs start in the local vector.
struct OpenClass {
    table: CsfTable,
    configurations: Vec<Configuration>,
    offset: usize,
    /// Configurations per batch.
    batch: usize,
}

impl OpenClass {
    fn n_csfs(&self) -> usize {
        self.table.n_csfs() * self.configurations.len()
    }

    /// The local configurations in batches: (first configuration, the batch).
    fn batches(&self) -> impl Iterator<Item = (usize, &[Configuration])> {
        (0..self.configurations.len()).step_by(self.batch).map(|b0| (b0, &self.configurations[b0..(b0 + self.batch).min(self.configurations.len())]))
    }
}

/// A route's sign bit: the rest is the slot in the send buffer.
const NEGATIVE: u32 = 1 << 31;

#[inline]
fn slot(route: u32) -> usize {
    (route & !NEGATIVE) as usize
}

#[inline]
fn sign(route: u32) -> f64 {
    if route & NEGATIVE != 0 { -1.0 } else { 1.0 }
}

/// How determinant values travel between the ranks owning configurations and the ranks owning
/// alpha strings.
struct Exchange {
    comm: Communicator,
    /// Per local (configuration, pattern), in that order: the slot in the send buffer and the sign.
    routes: Vec<u32>,
    /// Per received value: its position in the local determinant vector.
    positions: Vec<u32>,
    send_counts: Vec<i32>,
    send_displs: Vec<i32>,
    recv_counts: Vec<i32>,
    recv_displs: Vec<i32>,
}

impl Exchange {
    /// `send` (filled through the routes) to the owners of the determinants, into `det` (zero
    /// where no configuration has a spin-S CSF).
    fn push(&self, send: &[f64], recv: &mut [f64], det: &mut [f64]) -> Result<(), String> {
        self.exchange(|| self.comm.all_to_all(send, &self.send_counts, &self.send_displs, recv, &self.recv_counts, &self.recv_displs).map_err(|e| e.to_string()))?;
        det.fill(0.0);
        for (&p, &v) in self.positions.iter().zip(recv.iter()) {
            det[p as usize] = v;
        }
        Ok(())
    }

    /// The values of `det` back to the ranks owning their configurations, into `send` (read
    /// through the routes).
    fn pull(&self, det: &[f64], recv: &mut [f64], send: &mut [f64]) -> Result<(), String> {
        for (&p, v) in self.positions.iter().zip(recv.iter_mut()) {
            *v = det[p as usize];
        }
        self.exchange(|| self.comm.all_to_all(recv, &self.recv_counts, &self.recv_displs, send, &self.send_counts, &self.send_displs).map_err(|e| e.to_string()))
    }

    /// One all-to-all, timed (nothing to time on one rank).
    fn exchange(&self, f: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        if self.comm.size() == 1 {
            return f();
        }
        crate::timed_exchange(&self.comm, crate::phases::CSF_EXCHANGE, crate::phases::CSF_EXCHANGE_WAIT, f)
    }
}

/// Where each part starts, from the parts' lengths.
fn displacements(counts: &[i32]) -> Vec<i32> {
    counts.iter().scan(0, |start, &c| {
        let here = *start;
        *start += c;
        Some(here)
    }).collect()
}

/// Buffers for one conversion.
struct Buffers {
    /// patterns x batch (CSF -> determinants) or batch x patterns (gathered).
    determinants: Vec<f64>,
    /// batch x CSFs (determinants -> CSF, before the transposed write).
    csfs: Vec<f64>,
    /// The local configurations' determinants, by destination rank.
    send: Vec<f64>,
    /// The determinants received, in the order of `Exchange::positions`.
    recv: Vec<f64>,
}

/// Buffers for the operations, sized when the engine is built.
struct Scratch {
    det_in: CiVectors,
    det_out: CiVectors,
    buffers: Buffers,
    /// The open-shell exchange integrals of one configuration, by pair.
    exchange: Vec<f64>,
}

/// The CSF engine: CSF vectors over the determinant engine, converted per configuration.
pub struct CsfEngine {
    space: CiSpace,
    det: DeterminantEngine,
    classes: Vec<OpenClass>,
    exchange: Exchange,
    dimension: usize,
    local_dimension: usize,
    scratch: RefCell<Scratch>,
    /// Vectors per pass, which `det_in` and `det_out` hold.
    per_pass: usize,
}

impl CsfEngine {
    /// The CSF engine for `space` (spin S, expanded in its M_s sector), its vectors spread over
    /// `comm`.
    pub fn new(space: &CiSpace, comm: &Communicator) -> Result<CsfEngine, String> {
        CsfEngine::build(space, comm, DeterminantEngine::new(space, CiBasis::Determinants, comm)?, VECTORS_PER_PASS)
    }

    /// As `new`, with `per_pass` vectors per pass (at least 1), the determinant engine's passes alike: a memory plan
    /// builds the engine with the least and sets what it chose (`CiEngine::set_vectors_per_pass`).
    pub fn with_vectors_per_pass(space: &CiSpace, comm: &Communicator, per_pass: usize) -> Result<CsfEngine, String> {
        let per_pass = per_pass.max(1);
        CsfEngine::build(space, comm, DeterminantEngine::with_vectors_per_pass(space, CiBasis::Determinants, comm, per_pass)?, per_pass)
    }

    fn build(space: &CiSpace, comm: &Communicator, det: DeterminantEngine, per_pass: usize) -> Result<CsfEngine, String> {
        crate::citations::csf_basis();
        let (two_s, two_ms) = (space.two_s(), space.two_ms());
        let (rank, ranks) = (comm.rank(), comm.size());

        // Every configuration with a spin-S CSF, by class (every rank enumerates them all, then
        // keeps its own).
        let mut all = Vec::new();
        for open in (two_s..=space.n_orbitals().min(space.n_electrons())).step_by(2) {
            let configurations = configurations(space, open);
            if !configurations.is_empty() {
                all.push((CsfTable::new(open, two_s, two_ms)?, configurations));
            }
        }
        let dimension: usize = all.iter().map(|(t, c)| t.n_csfs() * c.len()).sum();
        if dimension == 0 {
            return Err(format!("the space has no CSFs of spin {two_s}/2"));
        }

        // Contiguous ranges over (class, configuration), split where the running determinant
        // count passes each rank's share.
        let total: usize = all.iter().map(|(t, c)| t.n_patterns() * c.len()).sum();
        let owner = |before: usize| ((before as u128 * ranks as u128) / total as u128) as usize;
        let (mut running, mut local_dimension) = (0, 0);
        let mut classes = Vec::new();
        for (table, configurations) in all {
            let (d, n) = (table.n_patterns(), configurations.len());
            let first = (0..n).find(|&k| owner(running + k * d) >= rank).unwrap_or(n);
            let end = (first..n).find(|&k| owner(running + k * d) > rank).unwrap_or(n);
            running += d * n;
            if first == end {
                continue;
            }
            let configurations = configurations[first..end].to_vec();
            let batch = (BATCH_VALUES / d).clamp(1, configurations.len());
            let class = OpenClass { table, configurations, offset: local_dimension, batch };
            local_dimension += class.n_csfs();
            classes.push(class);
        }

        let exchange = routes(&det, &classes, comm)?;
        let open = classes.iter().map(|c| c.table.open()).max().unwrap_or(0);
        let det_len = det.local_len();
        let buffers = Buffers {
            determinants: vec![0.0; classes.iter().map(|c| c.table.n_patterns() * c.batch).max().unwrap_or(0)],
            csfs: vec![0.0; classes.iter().map(|c| c.table.n_csfs() * c.batch).max().unwrap_or(0)],
            send: vec![0.0; exchange.routes.len()],
            recv: vec![0.0; exchange.positions.len()],
        };
        let scratch = Scratch {
            det_in: CiVectors::zeros(det_len, per_pass),
            det_out: CiVectors::zeros(det_len, per_pass),
            buffers,
            exchange: vec![0.0; open * open.saturating_sub(1) / 2],
        };
        Ok(CsfEngine { space: space.clone(), det, classes, exchange, dimension, local_dimension, scratch: RefCell::new(scratch), per_pass })
    }

    /// Bytes this engine keeps on this rank: the determinant engine's, the tables, the local
    /// configurations, the routes and the buffers.
    pub fn memory_bytes(&self) -> usize {
        let s = self.scratch.borrow();
        let b = &s.buffers;
        let f64s = s.det_in.capacity() + s.det_out.capacity() + b.determinants.len() + b.csfs.len() + b.send.len() + b.recv.len() + s.exchange.len();
        let u32s = self.exchange.routes.len() + self.exchange.positions.len();
        self.det.memory_bytes()
            + self.classes.iter().map(|c| c.table.memory_bytes() + c.configurations.len() * std::mem::size_of::<Configuration>()).sum::<usize>()
            + f64s * std::mem::size_of::<f64>()
            + u32s * std::mem::size_of::<u32>()
    }
}

/// The routes of the local configurations' determinants, and the positions of the values this
/// rank will receive (exchanged once, here).
fn routes(det: &DeterminantEngine, classes: &[OpenClass], comm: &Communicator) -> Result<Exchange, String> {
    let ranks = comm.size();
    let n_local: usize = classes.iter().map(|c| c.table.n_patterns() * c.configurations.len()).sum();
    if n_local >= NEGATIVE as usize {
        return Err(format!("{n_local} determinants of local configurations; fewer than 2^31 per rank are supported"));
    }
    let each = |f: &mut dyn FnMut(f64, usize, usize)| -> Result<(), String> {
        for class in classes {
            for configuration in &class.configurations {
                for &pattern in class.table.patterns() {
                    let (alpha, beta, sign) = configuration.determinant(pattern);
                    let (rank, position) = det.owner_and_position(alpha, beta).ok_or("a configuration's determinant is missing from the determinant space")?;
                    f(sign, rank, position);
                }
            }
        }
        Ok(())
    };
    let mut send_counts = vec![0i32; ranks];
    each(&mut |_, rank, _| send_counts[rank] += 1)?;
    let send_displs = displacements(&send_counts);
    let mut cursor = send_displs.clone();
    let mut routes = Vec::with_capacity(n_local);
    let mut targets = vec![0.0; n_local];
    each(&mut |sign, rank, position| {
        let slot = cursor[rank] as u32;
        cursor[rank] += 1;
        targets[slot as usize] = position as f64;
        routes.push(slot | if sign < 0.0 { NEGATIVE } else { 0 });
    })?;
    // How many values each rank sends to each, then the positions they go to, once.
    let ones = vec![1i32; ranks];
    let steps: Vec<i32> = (0..ranks as i32).collect();
    let counts_out: Vec<f64> = send_counts.iter().map(|&c| c as f64).collect();
    let mut counts_in = vec![0.0; ranks];
    comm.all_to_all(&counts_out, &ones, &steps, &mut counts_in, &ones, &steps).map_err(|e| e.to_string())?;
    let recv_counts: Vec<i32> = counts_in.iter().map(|&c| c as i32).collect();
    let recv_displs = displacements(&recv_counts);
    let n_recv: usize = recv_counts.iter().map(|&c| c as usize).sum();
    let mut positions = vec![0.0; n_recv];
    comm.all_to_all(&targets, &send_counts, &send_displs, &mut positions, &recv_counts, &recv_displs).map_err(|e| e.to_string())?;
    let positions = positions.iter().map(|&p| p as u32).collect();
    Ok(Exchange { comm: comm.clone(), routes, positions, send_counts, send_displs, recv_counts, recv_displs })
}

impl CiEngine for CsfEngine {
    type Bound<'s> = CsfHamiltonian<'s>;

    fn space(&self) -> &CiSpace {
        &self.space
    }

    fn basis(&self) -> CiBasis {
        CiBasis::Csfs
    }

    fn preferred_vectors_per_pass(&self) -> usize {
        VECTORS_PER_PASS
    }

    fn pass_bytes(&self, k: usize) -> usize {
        let k = k.max(1);
        self.det.pass_bytes(k) + 2 * self.det.local_len() * k * std::mem::size_of::<f64>()
    }

    fn set_vectors_per_pass(&mut self, k: usize) -> Result<(), String> {
        let k = k.max(1);
        self.det.set_vectors_per_pass(k)?;
        let det_len = self.det.local_len();
        let scratch = self.scratch.get_mut();
        scratch.det_in = CiVectors::zeros(det_len, k);
        scratch.det_out = CiVectors::zeros(det_len, k);
        self.per_pass = k;
        Ok(())
    }

    fn bind<'s>(&'s mut self, hamiltonian: &'s ActiveHamiltonian<'s>) -> Result<CsfHamiltonian<'s>, String> {
        let CsfEngine { space, det, classes, exchange, dimension, local_dimension, scratch, per_pass } = self;
        let det = det.bind(hamiltonian)?;
        Ok(CsfHamiltonian { space, det, classes, exchange, dimension: *dimension, local_dimension: *local_dimension, scratch, hamiltonian, per_pass: *per_pass })
    }
}

/// The CSF engine bound to a Hamiltonian.
pub struct CsfHamiltonian<'s> {
    space: &'s CiSpace,
    det: DeterminantHamiltonian<'s>,
    classes: &'s [OpenClass],
    exchange: &'s Exchange,
    dimension: usize,
    local_dimension: usize,
    scratch: &'s RefCell<Scratch>,
    hamiltonian: &'s ActiveHamiltonian<'s>,
    per_pass: usize,
}

impl<'s> CsfHamiltonian<'s> {
    /// This rank's part of the determinant vector of `csf` in the engine's M_s sector, in the layout of
    /// `determinants()`, into `det` (room for its `local_dimension()`). The layout depends on the sector only, so the
    /// expansions of CSF engines of different spins at one M_s (on one communicator) share it: densities between
    /// states of different spin go through the determinant engine (`spin_coupling`). Allocates nothing. Collective.
    pub fn expand(&self, csf: &[f64], det: &mut [f64]) -> Result<(), String> {
        let mut scratch = self.scratch.borrow_mut();
        to_determinants(self.classes, self.exchange, csf, det, &mut scratch.buffers)
    }

    /// The determinant engine of the sector the CSFs are expanded in.
    pub fn determinants(&self) -> &DeterminantHamiltonian<'s> {
        &self.det
    }
}

/// `det` (this rank's part of a determinant vector) from `csf` (this rank's part of a CSF vector).
/// Collective: every rank calls it together.
fn to_determinants(classes: &[OpenClass], exchange: &Exchange, csf: &[f64], det: &mut [f64], b: &mut Buffers) -> Result<(), String> {
    let mut routes = exchange.routes.iter();
    for class in classes {
        let (t, d, f) = (class.table.coefficients(), class.table.n_patterns(), class.table.n_csfs());
        for (b0, batch) in class.batches() {
            let m = batch.len();
            let start = class.offset + b0 * f;
            let c = MatrixView::new(f, m, &csf[start..start + f * m]);
            let mut product = MatrixViewMut::new(d, m, &mut b.determinants[..d * m]);
            t.matmul_prealloc(&c, &mut product);
            // Column-major: configuration by configuration, patterns within, as the routes.
            for (&value, &route) in b.determinants[..d * m].iter().zip(routes.by_ref()) {
                b.send[slot(route)] = sign(route) * value;
            }
        }
    }
    exchange.push(&b.send, &mut b.recv, det)
}

/// `csf` from `det` (projecting out what is not spin S). Collective.
fn to_csfs(classes: &[OpenClass], exchange: &Exchange, det: &[f64], csf: &mut [f64], b: &mut Buffers) -> Result<(), String> {
    exchange.pull(det, &mut b.recv, &mut b.send)?;
    let mut routes = exchange.routes.iter();
    for class in classes {
        let (t, d, f) = (class.table.coefficients(), class.table.n_patterns(), class.table.n_csfs());
        for (b0, batch) in class.batches() {
            let m = batch.len();
            // Configurations as rows: G[(b, i)] at b + i m.
            for bb in 0..m {
                for (i, &route) in routes.by_ref().take(d).enumerate() {
                    b.determinants[bb + i * m] = sign(route) * b.send[slot(route)];
                }
            }
            let g = MatrixView::new(m, d, &b.determinants[..m * d]);
            let mut ct = MatrixViewMut::new(m, f, &mut b.csfs[..m * f]);
            g.matmul_prealloc(t, &mut ct);
            let start = class.offset + b0 * f;
            for (bb, out) in csf[start..start + f * m].chunks_exact_mut(f).enumerate() {
                for (k, x) in out.iter_mut().enumerate() {
                    *x = b.csfs[bb + k * m];
                }
            }
        }
    }
    Ok(())
}

impl CiHamiltonian for CsfHamiltonian<'_> {
    fn space(&self) -> &CiSpace {
        self.space
    }

    fn basis(&self) -> CiBasis {
        CiBasis::Csfs
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn local_dimension(&self) -> usize {
        self.local_dimension
    }

    /// Exact: a configuration's CSFs share everything but the open-shell exchange, so each is the
    /// determinant diagonal of one of its determinants, with that determinant's exchange
    /// (-K_ij between equal spins) replaced by the CSF's (-K_ij <P_ij>).
    fn diagonal(&self, out: &mut [f64]) -> Result<(), String> {
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, buffers, exchange, .. } = &mut *scratch;
        let det_diagonal = det_in.col_mut(0);
        self.det.diagonal(det_diagonal)?;
        // Every local determinant's diagonal, from the ranks owning them (unsigned).
        self.exchange.pull(det_diagonal, &mut buffers.recv, &mut buffers.send)?;
        let n = self.space.n_orbitals();
        let eri = self.hamiltonian.eri.get_data();
        let mut first_route = 0;
        for class in self.classes {
            let (f, d, open, pattern) = (class.table.n_csfs(), class.table.n_patterns(), class.table.open(), class.table.patterns()[0]);
            let n_pairs = open * open.saturating_sub(1) / 2;
            for (c, configuration) in class.configurations.iter().enumerate() {
                // K_ij = (ij|ji) over the open orbitals; the first pattern's own exchange.
                let mut first = 0.0;
                let mut rest_j = configuration.open;
                for j in 0..open {
                    let oj = rest_j.trailing_zeros() as usize;
                    rest_j &= rest_j - 1;
                    let mut rest_i = configuration.open;
                    for i in 0..j {
                        let oi = rest_i.trailing_zeros() as usize;
                        rest_i &= rest_i - 1;
                        let k = eri[oi + n * (oj + n * (oj + n * oi))];
                        exchange[pair_index(i, j)] = k;
                        if (pattern >> i & 1) == (pattern >> j & 1) {
                            first += k;
                        }
                    }
                }
                let base = buffers.send[slot(self.exchange.routes[first_route])] + first;
                first_route += d;
                for k in 0..f {
                    let x: f64 = exchange[..n_pairs].iter().zip(class.table.exchange(k)).map(|(a, b)| a * b).sum();
                    out[class.offset + c * f + k] = base - x;
                }
            }
        }
        Ok(())
    }

    fn sigma(&self, c: &CiVectors, columns: Range<usize>, out: &mut CiVectors) -> Result<(), String> {
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, det_out, buffers, .. } = &mut *scratch;
        let mut start = columns.start;
        while start < columns.end {
            let end = (start + self.per_pass).min(columns.end);
            let to_dets = instrumentation::fine_span("sigma: CSFs to determinants");
            for k in start..end {
                to_determinants(self.classes, self.exchange, c.col(k), det_in.col_mut(k - start), buffers)?;
            }
            drop(to_dets);
            self.det.sigma(det_in, 0..end - start, det_out)?;
            let _to_csfs = instrumentation::fine_span("sigma: determinants to CSFs");
            for k in start..end {
                to_csfs(self.classes, self.exchange, det_out.col(k - start), out.col_mut(k), buffers)?;
            }
            start = end;
        }
        Ok(())
    }

    fn rdm12(&self, bra: &[f64], ket: &[f64], gamma: &mut MatrixViewMut<'_, f64>, big_gamma: Option<&mut Array4DViewMut<'_, f64>>) -> Result<(), String> {
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, buffers, .. } = &mut *scratch;
        to_determinants(self.classes, self.exchange, bra, det_in.col_mut(0), buffers)?;
        to_determinants(self.classes, self.exchange, ket, det_in.col_mut(1), buffers)?;
        self.det.rdm12(det_in.col(0), det_in.col(1), gamma, big_gamma)
    }

    fn spin_density(&self, bra: &[f64], ket: &[f64], out: &mut MatrixViewMut<'_, f64>) -> Result<(), String> {
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, buffers, .. } = &mut *scratch;
        to_determinants(self.classes, self.exchange, bra, det_in.col_mut(0), buffers)?;
        to_determinants(self.classes, self.exchange, ket, det_in.col_mut(1), buffers)?;
        self.det.spin_density(det_in.col(0), det_in.col(1), out)
    }

    fn rdm1_spin(&self, bra: &[f64], ket: &[f64], gamma: &mut MatrixViewMut<'_, f64>, spin: &mut MatrixViewMut<'_, f64>) -> Result<(), String> {
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, buffers, .. } = &mut *scratch;
        to_determinants(self.classes, self.exchange, bra, det_in.col_mut(0), buffers)?;
        to_determinants(self.classes, self.exchange, ket, det_in.col_mut(1), buffers)?;
        self.det.rdm1_spin(det_in.col(0), det_in.col(1), gamma, spin)
    }

    /// Through the determinant engine, on the expanded vectors; when bra and ket are the same vector (on some rank:
    /// a rank holding no CSFs cannot tell), it is expanded once and the determinant engine sees one vector.
    fn rdm3(
        &self,
        bra: &[f64],
        ket: &[f64],
        arena: &Arena<'_>,
        gamma3: &mut Array6DViewMut<'_, f64>,
        fock: Option<(&MatrixView<'_, f64>, &mut Array6DViewMut<'_, f64>)>,
    ) -> Result<(), String> {
        let mut differ = [if !bra.is_empty() && !std::ptr::eq(bra, ket) { 1.0 } else { 0.0 }];
        self.sum_over_ranks(&mut differ)?;
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, buffers, .. } = &mut *scratch;
        to_determinants(self.classes, self.exchange, bra, det_in.col_mut(0), buffers)?;
        if differ[0] == 0.0 {
            return self.det.rdm3(det_in.col(0), det_in.col(0), arena, gamma3, fock);
        }
        to_determinants(self.classes, self.exchange, ket, det_in.col_mut(1), buffers)?;
        self.det.rdm3(det_in.col(0), det_in.col(1), arena, gamma3, fock)
    }

    /// Through the determinant engine: the vector expanded, its singles there, each projected back (E_pq keeps the
    /// spin, so the projection is exact).
    fn singles(&self, x: &[f64], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String> {
        let n = self.space.n_orbitals();
        let (det_len, len) = (self.det.local_dimension(), self.local_dimension);
        if out.len() != n * n * len {
            return Err(format!("singles: room for {} on this rank, {} given", n * n * len, out.len()));
        }
        let det_out = arena.alloc::<f64>(n * n * det_len).map_err(|e| format!("singles scratch: {e}"))?;
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, buffers, .. } = &mut *scratch;
        to_determinants(self.classes, self.exchange, x, det_in.col_mut(0), buffers)?;
        self.det.singles(det_in.col(0), arena, det_out)?;
        // Every rank projects all n^2 (the projection exchanges among the ranks), with or without a share of its own.
        for pq in 0..n * n {
            to_csfs(self.classes, self.exchange, &det_out[pq * det_len..(pq + 1) * det_len], &mut out[pq * len..(pq + 1) * len], buffers)?;
        }
        Ok(())
    }

    fn singles_scratch_bytes(&self) -> usize {
        let n = self.space.n_orbitals();
        8 * n * n * self.det.local_dimension() + self.det.singles_scratch_bytes() + 64
    }

    fn singles_of(&self, x: &[f64], pairs: &[usize], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String> {
        let (det_len, len, m) = (self.det.local_dimension(), self.local_dimension, pairs.len());
        if out.len() != m * len {
            return Err(format!("singles: room for {} on this rank, {} given", m * len, out.len()));
        }
        let det_out = arena.alloc::<f64>(m * det_len).map_err(|e| format!("singles scratch: {e}"))?;
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, buffers, .. } = &mut *scratch;
        to_determinants(self.classes, self.exchange, x, det_in.col_mut(0), buffers)?;
        self.det.singles_of(det_in.col(0), pairs, arena, det_out)?;
        for k in 0..m {
            to_csfs(self.classes, self.exchange, &det_out[k * det_len..(k + 1) * det_len], &mut out[k * len..(k + 1) * len], buffers)?;
        }
        Ok(())
    }

    fn singles_of_scratch_bytes(&self, count: usize) -> usize {
        8 * count * self.det.local_dimension() + self.det.singles_of_scratch_bytes(count) + 64
    }

    fn rdm3_scratch_bytes(&self, transition: bool, fock: bool, batch: usize) -> usize {
        self.det.rdm3_scratch_bytes(transition, fock, batch)
    }

    fn basis_keys(&self, out: &mut [u64]) -> Result<(), String> {
        if out.len() < 3 * self.local_dimension {
            return Err(format!("room for {} keys, {} needed", out.len(), 3 * self.local_dimension));
        }
        for class in self.classes {
            let f = class.table.n_csfs();
            let paths = class.table.paths();
            for (k, configuration) in class.configurations.iter().enumerate() {
                for (j, &path) in paths.iter().enumerate() {
                    let at = 3 * (class.offset + k * f + j);
                    out[at..at + 3].copy_from_slice(&[configuration.doubly, configuration.open, path]);
                }
            }
        }
        Ok(())
    }

    fn leading(&self, c: &[f64], count: usize) -> Result<Vec<crate::Contribution>, String> {
        let n = self.space.n_orbitals();
        if n > 53 {
            return Err(format!("{n} active orbitals: a configuration's masks travel as exact doubles, at most 53"));
        }
        let mut largest = crate::leading::Largest::new(count);
        for class in self.classes {
            let f = class.table.n_csfs();
            let paths = class.table.paths();
            for (k, configuration) in class.configurations.iter().enumerate() {
                let start = class.offset + k * f;
                for (&coefficient, &path) in c[start..start + f].iter().zip(&paths) {
                    largest.offer(crate::leading::Entry { coefficient, id: [configuration.doubly, configuration.open, path] });
                }
            }
        }
        largest.over_ranks(self, |id| crate::leading::csf_label(n, id[0], id[1], id[2]))
    }

    fn s2(&self, c: &[f64]) -> Result<f64, String> {
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { det_in, buffers, .. } = &mut *scratch;
        to_determinants(self.classes, self.exchange, c, det_in.col_mut(0), buffers)?;
        self.det.s2(det_in.col(0))
    }

    fn rank(&self) -> usize {
        self.det.rank()
    }

    fn ranks(&self) -> usize {
        self.det.ranks()
    }

    fn sum_over_ranks(&self, values: &mut [f64]) -> Result<(), String> {
        self.det.sum_over_ranks(values)
    }

    fn gather_from_ranks(&self, local: &[f64], out: &mut [f64]) -> Result<(), String> {
        self.det.gather_from_ranks(local, out)
    }

    /// Whole configurations, lowest first by their lowest CSF diagonal, until about `size` CSFs
    /// (so every guess is spin-pure): H among their determinants by the Slater-Condon rules, then
    /// `B^T H B` with B the signed tables, configuration by configuration.
    fn explicit_subspace(&self, size: usize) -> Result<Option<ExplicitSubspace>, String> {
        let n = self.space.n_orbitals();
        if n > 53 {
            return Ok(None); // a configuration's masks travel as exact doubles
        }
        let mut diagonal = vec![0.0; self.local_dimension];
        self.diagonal(&mut diagonal)?;
        // Room past `size` for the set the cut falls in.
        let room = 2 * size;
        let mut lowest = Lowest::new(room);
        for class in self.classes {
            let f = class.table.n_csfs();
            for (c, configuration) in class.configurations.iter().enumerate() {
                let start = class.offset + c * f;
                let value = diagonal[start..start + f].iter().copied().fold(f64::INFINITY, f64::min);
                lowest.offer(Candidate { value, id: [configuration.doubly, configuration.open] });
            }
        }
        let candidates = lowest.over_ranks(self)?;

        // Whole configurations until about `size` CSFs, in whole sets of equal diagonal (`whole_sets`), within a bound
        // on their determinants.
        let (two_s, two_ms) = (self.space.two_s(), self.space.two_ms());
        let taken = whole_sets(&candidates, room, size, |c| csf_count(c.id[1].count_ones() as usize, two_s));
        let mut tables: Vec<Option<CsfTable>> = (0..=n).map(|_| None).collect();
        let mut chosen = Vec::new();
        let (mut n_csfs, mut n_dets) = (0, 0);
        for candidate in &candidates[..taken] {
            let configuration = Configuration { doubly: candidate.id[0], open: candidate.id[1] };
            let open = configuration.open.count_ones() as usize;
            if tables[open].is_none() {
                tables[open] = Some(CsfTable::new(open, two_s, two_ms)?);
            }
            let table = tables[open].as_ref().expect("just made");
            if n_dets + table.n_patterns() > 10 * size.max(1) {
                break;
            }
            chosen.push(configuration);
            n_csfs += table.n_csfs();
            n_dets += table.n_patterns();
        }

        // Their determinants, and B (determinants x CSFs, block diagonal by configuration).
        let mut dets: Vec<(u64, u64, f64)> = Vec::with_capacity(n_dets);
        let mut b = Matrix::<f64>::new(n_dets, n_csfs);
        let (mut row, mut col) = (0, 0);
        for configuration in &chosen {
            let table = tables[configuration.open.count_ones() as usize].as_ref().expect("made above");
            let (d, f) = (table.n_patterns(), table.n_csfs());
            let first_det = dets.len();
            dets.extend(table.patterns().iter().map(|&pattern| configuration.determinant(pattern)));
            // Column col + j of B: the table's column j, each row with its determinant's sign.
            for j in 0..f {
                let column = &mut b.get_col_mut(col + j)[row..row + d];
                for ((x, &t), &(_, _, sign)) in column.iter_mut().zip(table.coefficients().get_col(j)).zip(&dets[first_det..]) {
                    *x = sign * t;
                }
            }
            row += d;
            col += f;
        }
        let ham = self.hamiltonian;
        let ints = explicit::Integrals { core: ham.core, h: ham.h.get_data(), eri: ham.eri.get_data(), n };
        let strings: Vec<(u64, u64)> = dets.iter().map(|&(alpha, beta, _)| (alpha, beta)).collect();
        let h_det = explicit::hamiltonian_block(&ints, &strings);
        let h = b.transpose().matmul(&h_det.matmul(&b));

        // The chosen CSFs this rank holds: configuration -> its first CSF in the local vector.
        let mut here = std::collections::HashMap::new();
        for class in self.classes {
            let f = class.table.n_csfs();
            for (c, configuration) in class.configurations.iter().enumerate() {
                here.insert((configuration.doubly, configuration.open), class.offset + c * f);
            }
        }
        let mut local = Vec::new();
        let mut k = 0;
        for configuration in &chosen {
            let f = csf_count(configuration.open.count_ones() as usize, two_s);
            if let Some(&first) = here.get(&(configuration.doubly, configuration.open)) {
                local.extend((0..f).map(|j| (k + j, first + j)));
            }
            k += f;
        }
        Ok(Some(ExplicitSubspace { h, local }))
    }
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array4d::{Array4D, Array4DTraitMut};
    use aedelsten::arrays::matrix::Matrix;

    use super::*;
    use crate::tests::{conformance, conformance_general, conformance_spaces, random_hamiltonian};
    use crate::GasSpace;

    /// The conformance spaces at M_s = S, and at the other M_s down to -S.
    fn spaces_at_every_ms() -> Vec<(String, CiSpace, u64)> {
        let mut out = Vec::new();
        for (label, space, seed) in conformance_spaces() {
            let two_s = space.two_s() as i64;
            for two_ms in (-two_s..=two_s).rev().step_by(2) {
                if let Ok(at) = space.with_ms(two_ms) {
                    out.push((format!("{label}, CSFs at 2M_s = {two_ms}"), at, seed));
                }
            }
        }
        out
    }

    /// Sigma with integrals of no t <-> u symmetry (the response's one-index-transformed Hamiltonian).
    #[test]
    fn the_csf_engine_takes_a_hamiltonian_without_index_symmetry() {
        for (label, space, seed) in spaces_at_every_ms() {
            let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
            conformance_general(&label, &mut engine, &space, seed);
        }
    }

    #[test]
    fn the_csf_engine_passes_the_conformance_suite_at_every_ms() {
        for (label, space, seed) in spaces_at_every_ms() {
            let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
            conformance(&label, &mut engine, &space, seed);
        }
    }

    /// Conversions of a random CSF vector: back from determinants unchanged, the norm kept, and
    /// S² = S(S+1) |x|². Works on any number of ranks (the parts are random per rank).
    fn round_trip(label: &str, engine: &mut CsfEngine, seed: u64) {
        let space = engine.space().clone();
        let s = space.two_s() as f64 / 2.0;
        let (core, h, eri) = random_hamiltonian(space.n_orbitals(), 4);
        let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
        let bound = engine.bind(&hamiltonian).unwrap();
        let mut rng = crate::tests::Lcg(seed + 1000 * bound.rank() as u64);
        let x: Vec<f64> = (0..bound.local_dimension()).map(|_| rng.next()).collect();
        let mut back = vec![0.0; x.len()];
        let mut det = vec![0.0; bound.det.local_dimension()];
        let mut norms = [x.iter().map(|v| v * v).sum::<f64>(), 0.0];
        {
            let mut scratch = bound.scratch.borrow_mut();
            to_determinants(bound.classes, bound.exchange, &x, &mut det, &mut scratch.buffers).unwrap();
            norms[1] = det.iter().map(|v| v * v).sum();
            to_csfs(bound.classes, bound.exchange, &det, &mut back, &mut scratch.buffers).unwrap();
        }
        for (i, (a, b)) in x.iter().zip(&back).enumerate() {
            assert!((a - b).abs() < 1e-12, "{label}: round trip [{i}]: {a} vs {b}");
        }
        bound.sum_over_ranks(&mut norms).unwrap();
        assert!((norms[0] - norms[1]).abs() < 1e-10 * norms[0], "{label}: norm {} in CSFs, {} in determinants", norms[0], norms[1]);
        let s2 = bound.s2(&x).unwrap();
        assert!((s2 - s * (s + 1.0) * norms[0]).abs() < 1e-10 * norms[0].max(1.0), "{label}: S² {s2}, expected {}", s * (s + 1.0) * norms[0]);
    }

    #[test]
    fn csf_counts_and_conversions_round_trip() {
        // Singlet CAS(6,6): 175 CSFs (Weyl), against 400 determinants.
        let space = CiSpace::cas(6, 6, 1).unwrap();
        let engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
        assert_eq!((engine.dimension, engine.local_dimension), (175, 175));
        for (label, space, seed) in spaces_at_every_ms() {
            round_trip(&label, &mut CsfEngine::new(&space, &Communicator::single()).unwrap(), seed);
        }
    }

    /// One rank under `cargo test`; every rank under `mpirun -n k <test binary> on_all_ranks`
    /// (tools/mpi-ci-tests.sh), where the results must not depend on k.
    #[cfg(feature = "mpi")]
    #[test]
    fn the_csf_engine_passes_the_conformance_suite_on_all_ranks() {
        let _mpi = crate::tests::mpi_lock();
        for (label, space, seed) in spaces_at_every_ms() {
            let mut engine = CsfEngine::new(&space, &runtime::communicator::world_for_tests()).unwrap();
            let mut parts = [engine.local_dimension as f64];
            runtime::communicator::world_for_tests().sum(&mut parts).unwrap();
            assert_eq!(parts[0] as usize, engine.dimension, "{label}: the ranks' CSFs add up");
            round_trip(&label, &mut engine, seed);
            conformance(&label, &mut engine, &space, seed);
        }
    }

    #[test]
    fn refuses_a_spin_without_csfs() {
        // Two electrons, the first orbital held doubly occupied by its GAS limits: the M_s = 0
        // sector has a determinant (the closed shell) but no configuration with two open shells,
        // so no triplet CSF.
        let spaces = vec![GasSpace { cumulative_orbitals: 1, min_electrons: 2, max_electrons: 2 }, GasSpace { cumulative_orbitals: 2, min_electrons: 2, max_electrons: 2 }];
        let triplet = CiSpace::gas(spaces.clone(), 3).unwrap().with_ms(0).unwrap();
        assert!(DeterminantEngine::new(&triplet, CiBasis::Determinants, &Communicator::single()).is_ok());
        let error = CsfEngine::new(&triplet, &Communicator::single()).err().expect("no triplet CSFs");
        assert!(error.contains("no CSFs"), "{error}");
        assert_eq!(CsfEngine::new(&CiSpace::gas(spaces, 1).unwrap(), &Communicator::single()).unwrap().dimension, 1);
    }

    /// Sigma in determinants and in CSFs, and the two conversions alone, on singlet CAS spaces
    /// (`cargo test --release -- --ignored csf_timing --nocapture`).
    #[test]
    #[ignore]
    fn csf_timing() {
        for n in [8, 10, 12] {
            let space = CiSpace::cas(n, n, 1).unwrap();
            let (core, h, eri) = random_hamiltonian(n, 99);
            let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
            let mut det_engine = DeterminantEngine::new(&space, CiBasis::Determinants, &Communicator::single()).unwrap();
            let mut csf_engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
            let sigma_time = |ham: &dyn Fn(&CiVectors, &mut CiVectors), len: usize| {
                let mut c = CiVectors::zeros(len, 1);
                c.col_mut(0).iter_mut().enumerate().for_each(|(i, x)| *x = ((i * 7919) % 101) as f64 / 101.0 - 0.5);
                let mut out = CiVectors::zeros(len, 1);
                let t = std::time::Instant::now();
                ham(&c, &mut out);
                t.elapsed().as_secs_f64()
            };
            let det = det_engine.bind(&hamiltonian).unwrap();
            let n_det = det.dimension();
            let t_det = sigma_time(&|c, out| det.sigma(c, 0..1, out).unwrap(), n_det);
            let csf = csf_engine.bind(&hamiltonian).unwrap();
            let n_csf = csf.dimension();
            let t_csf = sigma_time(&|c, out| csf.sigma(c, 0..1, out).unwrap(), n_csf);
            let (x, mut d, mut back) = (vec![0.1; n_csf], vec![0.0; n_det], vec![0.0; n_csf]);
            let mut scratch = csf.scratch.borrow_mut();
            let t = std::time::Instant::now();
            to_determinants(csf.classes, csf.exchange, &x, &mut d, &mut scratch.buffers).unwrap();
            let t_to_det = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            to_csfs(csf.classes, csf.exchange, &d, &mut back, &mut scratch.buffers).unwrap();
            let t_to_csf = t.elapsed().as_secs_f64();
            eprintln!(
                "CAS({n},{n}) {n_det:>7} determinants {n_csf:>7} CSFs: sigma det {t_det:.3} s, CSF {t_csf:.3} s; CSF->det {t_to_det:.3} s, det->CSF {t_to_csf:.3} s"
            );
        }
    }

    /// After the engine is built, binding, sigma, the diagonal, the densities and S² allocate
    /// nothing.
    #[test]
    fn the_hot_paths_allocate_nothing() {
        let space = crate::tests::ras_6_orbitals(1);
        let n = space.n_orbitals();
        let (core, h, eri) = random_hamiltonian(n, 5);
        let (_, h2, eri2) = random_hamiltonian(n, 6);
        let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
        let first = ActiveHamiltonian::new(core, &h, &eri);
        let d = engine.bind(&first).unwrap().local_dimension();
        let mut c = CiVectors::zeros(d, 6);
        for (i, x) in c.cols_mut(0..6).iter_mut().enumerate() {
            *x = ((i * 7919) % 101) as f64 / 101.0 - 0.5;
        }
        let mut out = CiVectors::zeros(d, 6);
        let mut diagonal = vec![0.0; d];
        let mut gamma = Matrix::<f64>::new(n, n);
        let mut big_gamma = Array4D::<f64>::new(n, n, n, n);
        let before = instrumentation::memory::thread_allocations();
        for (hh, ee) in [(&h, &eri), (&h2, &eri2)] {
            let hamiltonian = ActiveHamiltonian::new(core, hh, ee);
            let bound = engine.bind(&hamiltonian).unwrap();
            bound.sigma(&c, 0..6, &mut out).unwrap();
            bound.diagonal(&mut diagonal).unwrap();
            let mut g1 = MatrixViewMut::new(n, n, gamma.get_data_mut());
            let mut g2 = Array4DViewMut::new(n, n, n, n, big_gamma.get_data_mut());
            bound.rdm12(c.col(0), c.col(1), &mut g1, Some(&mut g2)).unwrap();
            bound.s2(c.col(2)).unwrap();
        }
        let after = instrumentation::memory::thread_allocations();
        assert_eq!(after - before, 0, "allocations on the hot paths");
    }
}
