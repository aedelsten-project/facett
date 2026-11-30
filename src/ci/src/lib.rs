// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Configuration interaction: the interface every CI engine implements (`CiEngine`, and the
// `CiHamiltonian` it gives when bound to a Hamiltonian), the CI space it works in (`CiSpace`), the
// vectors it works on (`CiVectors`), the Hamiltonian it borrows (`ActiveHamiltonian`), and the
// Davidson solver that finds roots through it.
//
// Engines: the determinant engine (`determinant`), the CSF layer on top of it (`csf`), and the
// brute-force reference (`reference`, tests only), the oracle both are checked against. `tests`
// is the conformance suite every engine has to pass. `ic_reference` is the brute-force
// internally contracted MRPT2 (CASPT2, NEVPT2), the oracle of the rspt2 code. Both oracles are
// exported to other crates' tests by the feature `test-support`.
//
// The rules the interface keeps, so that the basis (determinants or CSFs) and the
// distribution over ranks can change without touching any driver:
// - A CI vector is this rank's part of the coefficients, in the engine's own basis and order.
//   Drivers combine and scale them but never interpret an index.
// - Every reduction over ranks goes through the engine (`sum_over_ranks`), which knows how its
//   vectors are spread; an engine that holds everything on every rank just does nothing there.
// - Every density takes a bra and a ket, so transition densities need no second API.
// - Persistent data and scratch are separate, and nothing is allocated on a hot path: an engine
//   builds what depends on its space once, `bind` refills what depends on the Hamiltonian in
//   place and borrows the integrals (never copies them), and the operations write into storage
//   the caller provides. The bound Hamiltonian borrows the integrals for as long as it lives, so
//   the owner can only rewrite them (the next CASSCF iteration) once it is gone.

mod citations;
/// The CSF basis, a layer over the determinant engine.
pub mod csf;
/// The Davidson solver.
pub mod davidson;
mod guess;
mod leading;
/// The determinant engine.
pub mod determinant;
mod normal_order;
/// The reduced triplet densities between states of different spin.
pub mod spin_coupling;
/// The brute-force internally contracted MRPT2, the oracle of the RDM-based code.
#[cfg(any(test, feature = "test-support"))]
pub mod ic_reference;
/// The brute-force full CI, the oracle of the engines.
#[cfg(any(test, feature = "test-support"))]
pub mod reference;
#[cfg(test)]
pub mod tests;

/// The timed phases of this crate: the labels of their spans.
pub mod phases {
    /// The determinant engine's exchange of vector parts between ranks (sigma, densities, S^2, the ladders, the
    /// 3-RDM), wherever it is called from.
    pub const EXCHANGE: &str = "CI vector exchange";
    /// The barrier before each exchange (the `profile` feature): its time in MPI is the waiting for the partner
    /// ranks, so the exchange's own is the transfer.
    pub const EXCHANGE_WAIT: &str = "CI vector exchange: waiting";
    /// The CSF engine's all-to-alls between the ranks owning configurations and those owning alpha strings.
    pub const CSF_EXCHANGE: &str = "CSF vector all-to-all";
    pub const CSF_EXCHANGE_WAIT: &str = "CSF vector all-to-all: waiting";
}

/// Runs the exchange `f` over `comm`, timed under `phase`; with the `profile` feature after a barrier timed under
/// `waiting`, so that the exchange's time in MPI is the transfer alone.
fn timed_exchange(comm: &runtime::communicator::Communicator, phase: &'static str, waiting: &'static str, f: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    if cfg!(feature = "profile") {
        report::timed(waiting, || comm.barrier()).map_err(|e| e.to_string())?;
    }
    report::timed(phase, f)
}

use std::ops::Range;

use aedelsten::arrays::array4d::{Array4D, Array4DTrait, Array4DView, Array4DViewMut};
use aedelsten::arrays::array6d::{Array6DTrait, Array6DViewMut};
use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixView, MatrixViewMut};
use aedelsten::arrays::scratch::Arena;

/// One GAS space, in cumulative numbers: the space ends after `cumulative_orbitals` active
/// orbitals, and the spaces up to and including it hold between `min_electrons` and
/// `max_electrons` electrons. A CAS is one space with min == max; the last space must always have
/// min == max (the number of active electrons).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GasSpace {
    /// The active orbitals up to and including this space.
    pub cumulative_orbitals: usize,
    /// The fewest electrons in the spaces up to and including this one.
    pub min_electrons: usize,
    /// The most electrons in the spaces up to and including this one.
    pub max_electrons: usize,
}

/// The space a CI works in: the active orbitals with their GAS limits, the electrons by spin (the
/// determinant sector, `n_alpha - n_beta = 2 M_s`), and the spin wanted (`multiplicity`, 2S + 1).
/// By default M_s = S; any component -S <= M_s <= S may be asked for (`with_ms`), in either basis:
/// determinants of that sector then hold every spin >= |M_s| (M_s = 0 for a triplet also holds the
/// singlets), while CSFs hold spin S only, expanded in that sector's determinants.
///
/// This is the spin-free kind of CI space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CiSpace {
    /// The GAS spaces, in order (one for a CAS).
    pub spaces: Vec<GasSpace>,
    /// The alpha electrons.
    pub n_alpha: usize,
    /// The beta electrons.
    pub n_beta: usize,
    /// The spin wanted, 2S + 1.
    pub multiplicity: usize,
}

impl CiSpace {
    /// `n_electrons` in `n_orbitals`, with the given multiplicity (2S + 1), in the M_s = S sector.
    pub fn cas(n_electrons: usize, n_orbitals: usize, multiplicity: usize) -> Result<CiSpace, String> {
        let spaces = vec![GasSpace { cumulative_orbitals: n_orbitals, min_electrons: n_electrons, max_electrons: n_electrons }];
        CiSpace::gas(spaces, multiplicity)
    }

    /// General GAS limits (RAS is three spaces), with the given multiplicity, M_s = S.
    pub fn gas(spaces: Vec<GasSpace>, multiplicity: usize) -> Result<CiSpace, String> {
        let last = *spaces.last().ok_or("a CI space needs at least one GAS space")?;
        let n_electrons = last.max_electrons;
        if last.min_electrons != n_electrons {
            return Err("the last GAS space must fix the number of active electrons (min == max)".into());
        }
        if multiplicity == 0 || (n_electrons + multiplicity - 1) % 2 != 0 {
            return Err(format!("multiplicity {multiplicity} is impossible with {n_electrons} electrons"));
        }
        let two_s = multiplicity - 1;
        if two_s > n_electrons {
            return Err(format!("multiplicity {multiplicity} needs at least {two_s} electrons"));
        }
        let n_alpha = (n_electrons + two_s) / 2;
        let space = CiSpace { spaces, n_alpha, n_beta: n_electrons - n_alpha, multiplicity };
        if n_alpha > space.n_orbitals() {
            return Err(format!("{n_alpha} alpha electrons do not fit in {} orbitals", space.n_orbitals()));
        }
        Ok(space)
    }

    /// The same space in the determinant sector `2 M_s = two_ms` (-S <= M_s <= S, same parity as S).
    pub fn with_ms(&self, two_ms: i64) -> Result<CiSpace, String> {
        let two_s = self.two_s() as i64;
        if two_ms.abs() > two_s || (two_s - two_ms) % 2 != 0 {
            return Err(format!("2M_s = {two_ms} is not a component of 2S = {two_s}"));
        }
        let n = self.n_electrons() as i64;
        let space = CiSpace { n_alpha: ((n + two_ms) / 2) as usize, n_beta: ((n - two_ms) / 2) as usize, ..self.clone() };
        if space.n_alpha.max(space.n_beta) > space.n_orbitals() {
            return Err(format!("M_s = {two_ms}/2 puts more electrons of one spin than there are orbitals ({})", space.n_orbitals()));
        }
        Ok(space)
    }

    /// The active orbitals.
    pub fn n_orbitals(&self) -> usize {
        self.spaces.last().map_or(0, |s| s.cumulative_orbitals)
    }

    /// The active electrons.
    pub fn n_electrons(&self) -> usize {
        self.n_alpha + self.n_beta
    }

    /// The spin wanted, `2S`.
    pub fn two_s(&self) -> usize {
        self.multiplicity - 1
    }

    /// The determinant sector, `2 M_s` (negative when beta electrons outnumber alpha).
    pub fn two_ms(&self) -> i64 {
        self.n_alpha as i64 - self.n_beta as i64
    }
}

/// The basis an engine's vectors are expressed in: **a choice made by whoever builds the engine,
/// per calculation**, never implied by the engine type. An engine that cannot provide the
/// requested basis refuses to be built. Drivers never depend on it beyond reporting it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CiBasis {
    /// Determinants of the space's M_s sector: every spin S >= M_s appears in the spectrum.
    Determinants,
    /// Configuration state functions of the space's spin S only (spin-free Hamiltonians only).
    Csfs,
}

/// A block of CI vectors: this rank's part of each, stored as consecutive columns. Built with the
/// capacity it will need (`with_capacity`, `zeros`), it never reallocates.
#[derive(Debug, Clone)]
pub struct CiVectors {
    local_len: usize,
    /// Kept explicitly: a rank may hold no coefficients at all and still has to know how many
    /// vectors there are.
    count: usize,
    data: Vec<f64>,
}

impl CiVectors {
    /// Room for `capacity` vectors, none yet.
    pub fn with_capacity(local_len: usize, capacity: usize) -> CiVectors {
        CiVectors { local_len, count: 0, data: Vec::with_capacity(local_len * capacity) }
    }

    /// `count` zero vectors.
    pub fn zeros(local_len: usize, count: usize) -> CiVectors {
        CiVectors { local_len, count, data: vec![0.0; local_len * count] }
    }

    /// This rank's coefficients per vector.
    pub fn local_len(&self) -> usize {
        self.local_len
    }

    /// The coefficients there is room for, in all (`local_len` times the vectors).
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }

    /// Whether there are no vectors.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of vectors.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Appends a vector (this rank's part).
    pub fn push(&mut self, v: &[f64]) {
        assert_eq!(v.len(), self.local_len, "CI vector of the wrong length");
        self.data.extend_from_slice(v);
        self.count += 1;
    }

    /// Appends a zero vector.
    pub fn push_zero(&mut self) {
        self.data.resize(self.data.len() + self.local_len, 0.0);
        self.count += 1;
    }

    /// Grows to `count` vectors with zeros (no-op if it already has as many).
    pub fn resize(&mut self, count: usize) {
        self.data.resize(count * self.local_len, 0.0);
        self.count = count;
    }

    /// Vector i (this rank's part).
    pub fn col(&self, i: usize) -> &[f64] {
        &self.data[i * self.local_len..(i + 1) * self.local_len]
    }

    /// Vector i, to write.
    pub fn col_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.data[i * self.local_len..(i + 1) * self.local_len]
    }

    /// Columns `range`, contiguous.
    pub fn cols(&self, range: Range<usize>) -> &[f64] {
        &self.data[range.start * self.local_len..range.end * self.local_len]
    }

    /// Columns `range`, contiguous, to write.
    pub fn cols_mut(&mut self, range: Range<usize>) -> &mut [f64] {
        &mut self.data[range.start * self.local_len..range.end * self.local_len]
    }

    /// Keeps the first `count` vectors.
    pub fn truncate(&mut self, count: usize) {
        self.count = self.count.min(count);
        self.data.truncate(self.count * self.local_len);
    }

    /// `out = sum_k coeffs[k] * self_k` (this rank's part).
    pub fn combine_into(&self, coeffs: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (k, &c) in coeffs.iter().enumerate() {
            if c != 0.0 {
                for (o, x) in out.iter_mut().zip(self.col(k)) {
                    *o += c * x;
                }
            }
        }
    }
}

/// The active-space Hamiltonian, borrowed from whoever owns the integrals:
/// `H = core + sum_tu h_tu E_tu + 1/2 sum_tuvw (tu|vw) (E_tu E_vw - delta_uv E_tw)`, with `h`
/// n x n and `eri[(t, u, v, w)] = (tu|vw)` (chemists' notation; the dense active-space ERIs as
/// `IntegralInput::dense_eris` and the arrays library hold them).
pub struct ActiveHamiltonian<'h> {
    /// The core energy.
    pub core: f64,
    /// The one-electron integrals, n x n.
    pub h: MatrixView<'h, f64>,
    /// The two-electron integrals `(tu|vw)`.
    pub eri: Array4DView<'h, f64>,
}

impl<'h> ActiveHamiltonian<'h> {
    /// From the owner's matrices.
    pub fn new(core: f64, h: &'h Matrix<f64>, eri: &'h Array4D<f64>) -> ActiveHamiltonian<'h> {
        ActiveHamiltonian {
            core,
            h: MatrixView::new(h.rows(), h.cols(), h.get_data()),
            eri: Array4DView::new(eri.dim0(), eri.dim1(), eri.dim2(), eri.dim3(), eri.get_data()),
        }
    }

    /// From views the caller already has (e.g. `IntegralInput::dense_eris`).
    #[allow(dead_code)] // for drivers that hold the integrals in their own buffers
    pub fn from_views(core: f64, h: MatrixView<'h, f64>, eri: Array4DView<'h, f64>) -> ActiveHamiltonian<'h> {
        ActiveHamiltonian { core, h, eri }
    }

    /// The number of active orbitals.
    pub fn n_orbitals(&self) -> usize {
        self.h.rows()
    }

    /// Fails unless the Hamiltonian is over `n` orbitals.
    pub fn check(&self, n: usize) -> Result<(), String> {
        let e = &self.eri;
        if self.h.rows() != n || self.h.cols() != n || [e.dim0(), e.dim1(), e.dim2(), e.dim3()] != [n; 4] {
            return Err(format!("Hamiltonian over {} orbitals given for a CI space of {n}", self.h.rows()));
        }
        Ok(())
    }
}

/// A CI engine: a fixed space and basis (both chosen when it is built) and everything that depends
/// on them alone. Binding it to a Hamiltonian gives the operations.
pub trait CiEngine {
    type Bound<'s>: CiHamiltonian
    where
        Self: 's;

    fn space(&self) -> &CiSpace;
    fn basis(&self) -> CiBasis;
    /// Vectors per pass through the engine's kernels (sigma on more columns runs in passes of this many): the pass
    /// scratch grows with them, a knob of memory plans. The engine's own choice when not set; 1 without pass scratch.
    fn preferred_vectors_per_pass(&self) -> usize {
        1
    }
    /// The pass scratch with `k` vectors per pass, in bytes.
    fn pass_bytes(&self, _k: usize) -> usize {
        0
    }
    /// The pass scratch resized to `k` vectors per pass (at least 1).
    fn set_vectors_per_pass(&mut self, _k: usize) -> Result<(), String> {
        Ok(())
    }
    /// Prepares the engine for `hamiltonian` (whatever it precomputes from it is refilled in
    /// place) and gives the operations, borrowing both until the result is dropped.
    fn bind<'s>(&'s mut self, hamiltonian: &'s ActiveHamiltonian<'s>) -> Result<Self::Bound<'s>, String>;
}

/// A CI engine bound to a Hamiltonian: what the methods need. Errors are strings, as everywhere in
/// this program. Outputs go into storage the caller provides.
pub trait CiHamiltonian {
    fn space(&self) -> &CiSpace;
    fn basis(&self) -> CiBasis;
    /// Length of a whole CI vector (all ranks).
    fn dimension(&self) -> usize;
    /// This rank's part of it.
    fn local_dimension(&self) -> usize;

    /// The diagonal of H in the engine's basis (this rank's part), into `out`.
    fn diagonal(&self, out: &mut [f64]) -> Result<(), String>;
    /// `out_k = H c_k` for every column k in `columns`; `out` must hold at least `columns.end`
    /// vectors, and its other columns are left alone.
    fn sigma(&self, c: &CiVectors, columns: Range<usize>, out: &mut CiVectors) -> Result<(), String>;
    /// Spin-summed transition densities `gamma[(t, u)] = <bra| E_tu |ket>` and, if given,
    /// `Gamma[(t, u, v, w)] = <bra| E_tu E_vw - delta_uv E_tw |ket>`, summed over ranks, into the
    /// caller's storage (overwritten). With these, `<bra|H|ket> = core <bra|ket> + sum h gamma +
    /// 1/2 sum (tu|vw) Gamma`.
    fn rdm12(&self, bra: &[f64], ket: &[f64], gamma: &mut MatrixViewMut<'_, f64>, big_gamma: Option<&mut Array4DViewMut<'_, f64>>) -> Result<(), String>;
    /// `<c| S^2 |c>`.
    fn s2(&self, c: &[f64]) -> Result<f64, String>;
    /// The spin transition density `<bra| E^alpha_tu - E^beta_tu |ket>` (alpha minus beta), summed over ranks, into
    /// `out` (n x n, overwritten): with `rdm12`'s gamma it gives the alpha and beta densities apart, for spin
    /// populations. Allocates nothing (scratch from the engine's buffer). Collective.
    fn spin_density(&self, bra: &[f64], ket: &[f64], out: &mut MatrixViewMut<'_, f64>) -> Result<(), String>;
    /// `rdm12`'s gamma (no 2-RDM) and `spin_density` in one pass, into the caller's storage, for the state
    /// interaction's pair loop: allocates nothing. Collective. The default makes the two calls.
    fn rdm1_spin(&self, bra: &[f64], ket: &[f64], gamma: &mut MatrixViewMut<'_, f64>, spin: &mut MatrixViewMut<'_, f64>) -> Result<(), String> {
        self.rdm12(bra, ket, gamma, None)?;
        self.spin_density(bra, ket, spin)
    }
    /// The spin-summed, normal-ordered transition 3-RDM `gamma3[(p, q, r, s, t, u)] = <bra| a+_p a+_r a+_t a_u a_s a_q
    /// |ket>` (`<bra| E_pq E_rs E_tu |ket>` less its contractions: `rdm12`'s pairing with one more pair) and, with
    /// `fock = Some((f, out))`, the Fock-contracted 4-RDM `out[(p, q, r, s, t, u)] = sum_vw f[(v, w)] <bra| a+_p a+_r
    /// a+_t a+_v a_w a_u a_s a_q |ket>` for any n x n `f` (CASPT2's H0; the 4-RDM itself is never formed). Summed over
    /// ranks, into the caller's storage (overwritten). Scratch from `arena`, whose size sets how many pairs are done
    /// at once (`rdm3_scratch_bytes`); allocates nothing. CAS spaces only. Collective.
    fn rdm3(
        &self,
        bra: &[f64],
        ket: &[f64],
        arena: &Arena<'_>,
        gamma3: &mut Array6DViewMut<'_, f64>,
        fock: Option<(&MatrixView<'_, f64>, &mut Array6DViewMut<'_, f64>)>,
    ) -> Result<(), String>;
    /// Bytes of scratch `rdm3` needs on this rank to treat `batch` (1 to n^2) of the n^2 pairs tu at once: `transition`
    /// for a bra other than the ket, `fock` with the Fock-contracted 4-RDM. With `batch = 1`, the least it runs with.
    fn rdm3_scratch_bytes(&self, transition: bool, fock: bool, batch: usize) -> usize;
    /// `E_pq x` for every pair pq, spin-summed: column `p + n q` of `out` (n^2 columns of this rank's length,
    /// overwritten), in the engine's basis (E_pq keeps the spin, so a CSF vector stays one). For intermediates built
    /// from single excitations of CI vectors (NEVPT2's Dyall blocks). CAS spaces only (E_pq can leave a GAS space).
    /// Scratch from `arena` (`singles_scratch_bytes`); allocates nothing. Collective.
    fn singles(&self, x: &[f64], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String>;
    /// Bytes of scratch `singles` needs on this rank.
    fn singles_scratch_bytes(&self) -> usize;
    /// `singles` for some pairs only: `E_pq x` for each `pairs[k] = p + n q` (distinct) into column `k` of `out`
    /// (`pairs.len()` columns of this rank's length, overwritten). Scratch from `arena`
    /// (`singles_of_scratch_bytes(pairs.len())`); allocates nothing. CAS spaces only. Collective.
    fn singles_of(&self, x: &[f64], pairs: &[usize], arena: &Arena<'_>, out: &mut [f64]) -> Result<(), String>;
    /// Bytes of scratch `singles_of` needs on this rank for `count` pairs.
    fn singles_of_scratch_bytes(&self, count: usize) -> usize;
    /// What each of this rank's basis functions is, in local order, three integers per function into `out` (room for
    /// `3 local_dimension()`): a determinant's alpha and beta strings and 0, or a CSF's doubly occupied and open masks
    /// and its coupling path (bit k set when the k-th open shell raises the spin). Keys, not positions, identify a
    /// function on file: they do not depend on the engine's order or the number of ranks.
    fn basis_keys(&self, out: &mut [u64]) -> Result<(), String>;
    /// The `count` basis functions of `c` with the largest |coefficient| (fewer if the vector is shorter), largest
    /// first, labelled (`Contribution`): the same list on every rank, for the report of what a state is made of.
    /// Collective.
    fn leading(&self, c: &[f64], count: usize) -> Result<Vec<Contribution>, String>;

    /// This process's position among the ranks the vectors are spread over (0 if not spread), and
    /// how many there are.
    fn rank(&self) -> usize;
    fn ranks(&self) -> usize;
    /// Sums `values` over the ranks this engine's vectors are spread over, in place.
    fn sum_over_ranks(&self, values: &mut [f64]) -> Result<(), String>;
    /// Every rank's `local` (same length on all), concatenated in rank order, into `out` (room for
    /// `ranks() * local.len()`).
    fn gather_from_ranks(&self, local: &[f64], out: &mut [f64]) -> Result<(), String>;

    /// H, exactly, among about `size` basis functions of lowest diagonal (all ranks agree on the
    /// selection), for Davidson's guess: the lowest eigenvectors of this small matrix overlap every
    /// low root, whatever its symmetry, where unit vectors on the lowest diagonal elements can miss
    /// a root entirely. An engine may round `size` to whole groups (the CSF engine takes whole
    /// configurations). `None`: not available (Davidson then starts from unit vectors). Collective.
    fn explicit_subspace(&self, size: usize) -> Result<Option<ExplicitSubspace>, String> {
        let _ = size;
        Ok(None)
    }
}

/// Fails unless `space` is a CAS and the 3-RDM arguments are over its `n` orbitals (`CiHamiltonian::rdm3`).
fn check_rdm3(space: &CiSpace, gamma3: &Array6DViewMut<'_, f64>, fock: Option<&(&MatrixView<'_, f64>, &mut Array6DViewMut<'_, f64>)>) -> Result<(), String> {
    let n = space.n_orbitals();
    if space.spaces.len() != 1 {
        return Err("the 3-RDM is for CAS spaces only (in a GAS space E_pq|Psi> can leave the space)".into());
    }
    let shapes_fit = gamma3.get_data().len() == n.pow(6)
        && fock.is_none_or(|(f, out)| (f.rows(), f.cols()) == (n, n) && out.get_data().len() == n.pow(6));
    if !shapes_fit {
        return Err(format!("3-RDM arrays not over the {n} active orbitals"));
    }
    Ok(())
}

/// One basis function's part in a CI vector (`CiHamiltonian::leading`): its coefficient and what it is, one character
/// per active orbital: 2 doubly occupied, 0 empty; for a CSF u or d an open shell whose coupling raises or lowers the
/// intermediate spin (the genealogical path, in orbital order, as in Molcas's printout), for a determinant a or b an
/// alpha or a beta electron.
#[derive(Debug, Clone, PartialEq)]
pub struct Contribution {
    /// The coefficient.
    pub coefficient: f64,
    /// The basis function, one character per active orbital.
    pub label: String,
}

/// H among a selection of basis functions (`explicit_subspace`): the same `h` on every rank, and
/// for each selected function this rank owns, (its index in `h`, its position in this rank's part
/// of a vector).
pub struct ExplicitSubspace {
    /// H among the selected functions.
    pub h: Matrix<f64>,
    /// Per selected function this rank owns: its index in `h` and its position in the local vector.
    pub local: Vec<(usize, usize)>,
}
