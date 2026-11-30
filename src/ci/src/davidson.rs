// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Block Davidson for the lowest roots of a CI Hamiltonian, through `CiHamiltonian` only, so it
// works unchanged for every engine, basis and distribution.
//
// Davidson's method (E. R. Davidson, J. Comput. Phys. 17, 87 (1975)) in its usual block form: an
// orthonormal subspace V with W = H V, the Ritz pairs of V^T W, and for each unconverged root a
// diagonally preconditioned correction as a new direction. The correction is Olsen's (J. Olsen,
// P. Jørgensen and J. Simons, Chem. Phys. Lett. 169, 463 (1990)):
//   t = (theta - D)^-1 r - eps (theta - D)^-1 x,  eps = <x|(theta - D)^-1|r> / <x|(theta - D)^-1|x>,
// which removes the part of the plain Davidson step (theta - D)^-1 r that lies along x. Without it
// the step points almost along x once the diagonal is a good approximation of H, and convergence
// crawls (the collapse test takes 100 iterations to 5e-6 without it). When the subspace is full it
// collapses onto 2 n_roots vectors and their sigma vectors (V C and W C, so the collapse costs no
// sigma): the Ritz vectors, and the previous iteration's Ritz vectors (GD+k: A. Stathopoulos and
// Y. Saad, Electron. Trans. Numer. Anal. 7, 163 (1998)), which keep the direction the iteration was
// moving in, as a conjugate-gradient step does; these lie in the subspace, so they are kept as its
// coefficients, not as vectors. Keeping only the n_roots wanted Ritz vectors loses what a slow root
// needs (on CAS(5,5) a root stays near 4e-8 for 100 iterations). Every dot product is local and then
// reduced over ranks through the engine.
//
// Memory: the subspace (V and W, `max_subspace` vectors each) is what a CI calculation's memory is
// (1.33 GB per vector at CAS(16,16)), so the default is small: 4 vectors per root. Every buffer,
// vector-sized or not (the subspace eigenproblem's matrices and LAPACK scratch, the guess
// selection), is in a `DavidsonVectors`, made once for a Hamiltonian's dimensions and the settings,
// and the result goes into a `DavidsonResult` made once: repeated solves (an MCSCF's macro-iterations,
// warm-started from their Ritz vectors) allocate nothing (tested in mcscf). `davidson` makes
// both for a single solve. The guess from an explicit subspace allocates (its matrix and
// eigenvectors): a first solve, or a warm start that spans too few directions.

use std::fmt;

use aedelsten::arrays::matrix::{eigenvectors_work_len, ColumnFactor, Factor, MatrixMath, MatrixTrait, MatrixView, MatrixViewMut};
use aedelsten::arrays::vector_math;

use super::{CiHamiltonian, CiVectors, ExplicitSubspace};

/// How a Davidson solve runs; `new` gives the defaults.
#[derive(Debug, Clone)]
pub struct DavidsonSettings {
    /// The roots wanted.
    pub n_roots: usize,
    /// Converged when every root's residual norm |H x - theta x| is below this.
    pub residual_threshold: f64,
    /// Iterations before the solve stops unconverged.
    pub max_iterations: usize,
    /// Largest subspace before collapsing onto the Ritz vectors (at least 3 * n_roots is used).
    pub max_subspace: usize,
    /// Size of the explicit subspace the guess diagonalizes (`CiHamiltonian::explicit_subspace`);
    /// 0: unit vectors on the lowest diagonal elements, which can miss a root whose symmetry
    /// none of them carries.
    pub explicit_subspace: usize,
    /// Roots solved for beyond `n_roots` (they get corrections while the wanted roots are
    /// unconverged, but need not converge themselves): room for a state whose direction enters
    /// the subspace late, which would otherwise be skipped for a higher one. Each costs a sigma
    /// per iteration.
    pub extra_roots: usize,
    /// One line per iteration on rank 0: the subspace size and every root's Ritz value and residual norm, after a
    /// line with the solve's settings.
    pub print_iterations: bool,
    /// The norm of a generic vector added to each guess vector from the explicit subspace (0: none), so that no guess
    /// is orthogonal to a state by a symmetry of H (`perturb`). Default 1e-2: a guess of one symmetry otherwise
    /// converges to the lowest state of that symmetry, the true lowest state coming in from rounding only, late or not
    /// at all; degenerate states stay degenerate.
    pub guess_perturbation: f64,
    /// A collapse keeps the previous iteration's Ritz vectors beside the current ones (GD+k); else the lowest
    /// 2 (wanted + extra) Ritz vectors.
    pub keep_previous: bool,
}

impl DavidsonSettings {
    /// The defaults for `n_roots` roots.
    pub fn new(n_roots: usize) -> DavidsonSettings {
        // Extra roots for excited states only: a lone ground state is what the explicit subspace
        // guess finds reliably, and an extra root there would triple the cost of an iteration.
        let extra_roots = if n_roots > 1 { 2 } else { 0 };
        DavidsonSettings {
            n_roots,
            residual_threshold: 1e-6,
            max_iterations: 100,
            max_subspace: (4 * n_roots).max(8),
            explicit_subspace: 400,
            extra_roots,
            print_iterations: false,
            guess_perturbation: 1e-2,
            keep_previous: true,
        }
    }
}

/// What a Davidson solve found.
#[derive(Debug, Clone)]
pub struct DavidsonResult {
    /// Eigenvalues of the lowest roots, ascending (H includes the core energy).
    pub energies: Vec<f64>,
    /// The normalized eigenvectors, one per root.
    pub vectors: CiVectors,
    /// Each root's residual norm at the end.
    pub residual_norms: Vec<f64>,
    /// The lowest extra root's Ritz value (an upper bound on the next root's energy; not converged), when extra roots
    /// are solved for.
    pub next_energy: Option<f64>,
    /// Iterations taken.
    pub iterations: usize,
    /// Whether every wanted root converged.
    pub converged: bool,
}

impl DavidsonResult {
    /// Room for `n_roots` roots of `local` coefficients on this rank, for `davidson_into`.
    pub fn with_capacity(local: usize, n_roots: usize) -> DavidsonResult {
        DavidsonResult {
            energies: Vec::with_capacity(n_roots),
            vectors: CiVectors::with_capacity(local, n_roots),
            residual_norms: Vec::with_capacity(n_roots),
            next_energy: None,
            iterations: 0,
            converged: false,
        }
    }
}

/// Every buffer of a solve, made once (`new`) for a Hamiltonian's dimensions and the settings, and kept
/// between solves with the Ritz vectors of every root solved for (wanted and extra: `ritz_vector`), the
/// warm start of the next solve. Holds 2 `max_subspace` + 4 (wanted + extra) + 3 vectors of the local length.
pub struct DavidsonVectors {
    b: Buffers,
    local: usize,
    dimension: usize,
    n_roots: usize,
    max_subspace: usize,
    norms: Vec<f64>,
}

impl DavidsonVectors {
    /// For `ham`'s dimensions (local and whole, its ranks) and `settings`; a solve with other sizes is refused.
    pub fn new<H: CiHamiltonian + ?Sized>(ham: &H, settings: &DavidsonSettings) -> Result<DavidsonVectors, String> {
        let dim = ham.dimension();
        let wanted = settings.n_roots;
        if wanted == 0 || wanted > dim {
            return Err(format!("asked for {wanted} roots of a CI space of dimension {dim}"));
        }
        let (n_roots, max_subspace) = Self::sizes(dim, settings);
        let local = ham.local_dimension();
        let b = Buffers {
            v: CiVectors::with_capacity(local, max_subspace),
            w: CiVectors::with_capacity(local, max_subspace),
            ritz: CiVectors::zeros(local, 2 * n_roots),
            ritz_sigma: CiVectors::zeros(local, 2 * n_roots),
            residuals: CiVectors::zeros(local, n_roots),
            diagonal: vec![0.0; local],
            correction: vec![0.0; local],
            preconditioned_x: vec![0.0; local],
            g: vec![0.0; max_subspace * max_subspace],
            dots: vec![0.0; max_subspace],
            coefficients: vec![0.0; max_subspace],
            a: vec![0.0; max_subspace * max_subspace],
            theta: vec![0.0; max_subspace],
            y: vec![0.0; max_subspace * max_subspace],
            work: vec![0.0; eigenvectors_work_len(max_subspace)],
            previous: vec![0.0; max_subspace * n_roots],
            restart: vec![0.0; max_subspace * 2 * n_roots],
            g_restart: vec![0.0; max_subspace * 2 * n_roots],
            local_best: vec![((0.0, 0), ()); max_subspace],
            offer: vec![0.0; 2 * max_subspace],
            gathered: vec![0.0; 2 * max_subspace * ham.ranks()],
            global_best: vec![((0.0, 0, 0), ()); max_subspace],
        };
        Ok(DavidsonVectors { b, local, dimension: dim, n_roots, max_subspace, norms: vec![0.0; n_roots] })
    }

    /// How many roots a solve finds (wanted and extra), each with a Ritz vector after it (`ritz_vector`).
    pub fn roots_solved(&self) -> usize {
        self.n_roots
    }

    /// The `k`-th Ritz vector of the last solve (this rank's part), wanted and extra roots alike, lowest first.
    pub fn ritz_vector(&self, k: usize) -> &[f64] {
        self.b.ritz.col(k)
    }

    /// The roots solved for (the wanted and the extra ones; only the wanted must converge) and the largest subspace,
    /// in a space of dimension `dim`.
    fn sizes(dim: usize, settings: &DavidsonSettings) -> (usize, usize) {
        let n_roots = (settings.n_roots + settings.extra_roots).min(dim);
        (n_roots, settings.max_subspace.max(3 * n_roots).min(dim.max(n_roots)))
    }

    /// The bytes `new` allocates for a space of dimension `dim`, `local` of it on this rank, over `ranks` ranks, with
    /// `settings`: for memory plans, before it is made.
    pub fn bytes(dim: usize, local: usize, ranks: usize, settings: &DavidsonSettings) -> usize {
        let (n_roots, m) = Self::sizes(dim, settings);
        let f64s = (2 * m + 5 * n_roots + 3) * local + 3 * m * m + 5 * m * n_roots + 3 * m + eigenvectors_work_len(m) + 2 * m + 2 * m * ranks + n_roots;
        f64s * size_of::<f64>() + m * (size_of::<((f64, usize), ())>() + size_of::<((f64, usize, usize), ())>())
    }

    /// Bytes held.
    pub fn memory_bytes(&self) -> usize {
        let b = &self.b;
        let vectors = [&b.v, &b.w, &b.ritz, &b.ritz_sigma, &b.residuals].iter().map(|v| v.capacity()).sum::<usize>();
        let f64s = [&b.diagonal, &b.correction, &b.preconditioned_x, &b.g, &b.dots, &b.coefficients, &b.a, &b.theta, &b.y, &b.work, &b.previous, &b.restart, &b.g_restart, &b.offer, &b.gathered, &self.norms]
            .iter()
            .map(|v| v.capacity())
            .sum::<usize>();
        (vectors + f64s) * size_of::<f64>() + b.local_best.capacity() * size_of::<((f64, usize), ())>() + b.global_best.capacity() * size_of::<((f64, usize, usize), ())>()
    }
}

/// The guess from an explicit subspace: its lowest eigenvectors, scattered into this rank's part of a vector (every
/// rank diagonalizes the same matrix, so all agree), each orthonormalized against `v` (dropped if it adds nothing),
/// until `v` holds `target` vectors or the subspace runs out. On an empty `v`, the lowest `target` of them; after a
/// short guess, its completion.
fn explicit_guess<H: CiHamiltonian + ?Sized>(ham: &H, b: &mut Buffers, sub: &ExplicitSubspace, target: usize, limit: usize, perturbation: f64) -> Result<(), String> {
    // Past `target` while the next eigenvalue is within DEGENERATE of the last one taken (up to `limit` vectors, the
    // subspace's size, the same on every rank): the block's eigenvalues approximate the states' by far more than this,
    // so a set it cannot tell apart, a degenerate one or one whose degeneracy the block's truncation broke, is taken
    // whole.
    const DEGENERATE: f64 = 1e-3;
    let (values, vectors) = sub.h.eigenvectors();
    // A block of the whole space has the exact eigenvectors, which nothing need perturb.
    let keys = if perturbation > 0.0 && sub.h.rows() < ham.dimension() {
        let mut keys = vec![0; 3 * ham.local_dimension()];
        ham.basis_keys(&mut keys)?;
        Some(keys)
    } else {
        None
    };
    for k in 0..sub.h.rows() {
        let whole = k == 0 || values[k] - values[k - 1] > DEGENERATE;
        if b.v.len() >= limit || (b.v.len() >= target && whole) {
            break;
        }
        b.correction.fill(0.0);
        let column = vectors.get_col(k);
        for &(i, position) in &sub.local {
            b.correction[position] = column[i];
        }
        if let Some(keys) = &keys {
            perturb(ham, keys, k as u64, perturbation, &mut b.correction)?;
        }
        add_orthonormal(ham, &mut b.v, &mut b.correction, &mut b.dots)?;
    }
    Ok(())
}

/// Adds `norm` times a generic unit vector to `x`: each basis function's component from a hash of its key and `seed`
/// (`CiHamiltonian::basis_keys`), so the vector is the same on any number of ranks and has a part in every invariant
/// subspace of H whatever the symmetry. Collective.
fn perturb<H: CiHamiltonian + ?Sized>(ham: &H, keys: &[u64], seed: u64, norm: f64, x: &mut [f64]) -> Result<(), String> {
    let component = |key: &[u64]| {
        // SplitMix64 over the key's three words and the seed, mapped to [-1, 1).
        let mix = |mut z: u64| {
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        let h = key.iter().fold(mix(seed.wrapping_add(0x9e3779b97f4a7c15)), |h, &w| mix(h ^ w.wrapping_add(0x9e3779b97f4a7c15)));
        (h >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let mut sum = [keys.chunks_exact(3).map(|key| component(key).powi(2)).sum::<f64>()];
    ham.sum_over_ranks(&mut sum)?;
    let scale = norm / sum[0].sqrt();
    for (xi, key) in x.iter_mut().zip(keys.chunks_exact(3)) {
        *xi += scale * component(key);
    }
    Ok(())
}

/// Every vector-sized buffer of one solve.
struct Buffers {
    v: CiVectors,
    w: CiVectors,
    /// Ritz vectors and their sigma vectors (W y), room for the 2 n_roots a collapse keeps; residuals,
    /// one per root.
    ritz: CiVectors,
    ritz_sigma: CiVectors,
    residuals: CiVectors,
    diagonal: Vec<f64>,
    correction: Vec<f64>,
    preconditioned_x: Vec<f64>,
    /// The subspace matrix G = V^T W, `max_subspace` x `max_subspace`, column-major: G(i, j) at
    /// `i + j * max_subspace`, so its leading m x m block has columns `max_subspace` apart.
    g: Vec<f64>,
    dots: Vec<f64>,
    coefficients: Vec<f64>,
    /// The subspace eigenproblem: its symmetrized matrix, eigenvalues, eigenvectors (m x m,
    /// column-major, in buffers for the largest m) and LAPACK scratch.
    a: Vec<f64>,
    theta: Vec<f64>,
    y: Vec<f64>,
    work: Vec<f64>,
    /// The previous iteration's Ritz vectors as coefficients in the current subspace (columns `max_subspace` long,
    /// zero past the vectors they were formed from); a collapse's coefficients C (m x keep, the same stride) and G C.
    previous: Vec<f64>,
    restart: Vec<f64>,
    g_restart: Vec<f64>,
    /// The guess selection: this rank's lowest diagonal elements, what it offers the others, what
    /// they all offer, and the lowest overall.
    local_best: Vec<((f64, usize), ())>,
    offer: Vec<f64>,
    gathered: Vec<f64>,
    global_best: Vec<((f64, usize, usize), ())>,
}

/// The `settings.n_roots` lowest roots of the Hamiltonian. `guess`, if given, seeds the subspace (it is
/// orthonormalized; vectors that add nothing are dropped), completed when it spans fewer directions than the roots
/// solved for (the wanted and the extra ones: a warm start from a previous solve, whose result holds the wanted roots
/// only, or a file holding fewer roots than requested) from the same source a guess-less start uses: the explicit
/// subspace, else unit vectors on the lowest diagonal elements. Returns the best roots found even when not converged;
/// check `converged`.
pub fn davidson<H: CiHamiltonian + ?Sized>(ham: &H, settings: &DavidsonSettings, guess: Option<&CiVectors>) -> Result<DavidsonResult, String> {
    let mut vectors = DavidsonVectors::new(ham, settings)?;
    let mut result = DavidsonResult::with_capacity(ham.local_dimension(), settings.n_roots);
    davidson_into(ham, settings, guess, &mut vectors, &mut result)?;
    Ok(result)
}

/// `davidson` in `vectors` made for `ham` and `settings` (`DavidsonVectors::new`), the result into `out`
/// (`DavidsonResult::with_capacity`): nothing is allocated unless the guess has to be completed from the explicit
/// subspace. A warm start passes the previous solve's Ritz vectors (`DavidsonVectors::ritz_vector`, copied out of the
/// vectors first: they are overwritten).
pub fn davidson_into<H: CiHamiltonian + ?Sized>(
    ham: &H,
    settings: &DavidsonSettings,
    guess: Option<&CiVectors>,
    vectors: &mut DavidsonVectors,
    out: &mut DavidsonResult,
) -> Result<(), String> {
    let dim = ham.dimension();
    let wanted = settings.n_roots;
    let (n_roots, max_subspace, local) = (vectors.n_roots, vectors.max_subspace, vectors.local);
    if dim != vectors.dimension || ham.local_dimension() != local || (wanted + settings.extra_roots).min(dim) != n_roots {
        return Err("the Davidson vectors were made for another space or other settings".to_string());
    }
    let DavidsonVectors { b, norms, .. } = vectors;
    b.v.truncate(0);
    b.w.truncate(0);
    ham.diagonal(&mut b.diagonal)?;

    let n_guess = (2 * n_roots).max(n_roots + 4).min(dim).min(max_subspace);
    match guess {
        Some(g) => {
            for k in 0..g.len().min(max_subspace) {
                b.correction.copy_from_slice(g.col(k));
                add_orthonormal(ham, &mut b.v, &mut b.correction, &mut b.dots)?;
            }
            if b.v.len() < n_roots {
                match explicit_subspace(ham, settings, n_roots)? {
                    Some(sub) => explicit_guess(ham, b, &sub, n_guess, max_subspace, settings.guess_perturbation)?,
                    None => top_up_with_units(ham, b, n_guess)?,
                }
            }
        }
        None => match explicit_subspace(ham, settings, n_roots)? {
            Some(sub) => explicit_guess(ham, b, &sub, n_guess, max_subspace, settings.guess_perturbation)?,
            None => lowest_diagonal_units(ham, b, n_guess)?,
        },
    }
    if b.v.len() < n_roots {
        return Err(format!(
            "the Davidson guess spans {} directions, fewer than the {n_roots} roots (rank {}, {local} of {dim} coefficients here)",
            b.v.len(),
            ham.rank()
        ));
    }

    let mut iterations = 0;
    let finish = |b: &Buffers, norms: &[f64], iterations: usize, converged: bool, out: &mut DavidsonResult| {
        out.energies.clear();
        out.energies.extend_from_slice(&b.theta[..wanted]);
        out.residual_norms.clear();
        out.residual_norms.extend_from_slice(&norms[..wanted]);
        out.next_energy = (n_roots > wanted).then(|| b.theta[wanted]);
        out.vectors.truncate(0);
        for k in 0..wanted {
            out.vectors.push(b.ritz.col(k));
        }
        out.iterations = iterations;
        out.converged = converged;
    };
    let mut has_previous = false;
    let mut kept_previous = false;
    loop {
        extend_sigma_and_subspace_matrix(ham, b, max_subspace)?;
        let m = b.v.len();
        eigen(b, m, max_subspace)?;

        // Ritz vectors, their sigma vectors and residuals of the lowest roots.
        for k in 0..n_roots {
            b.coefficients[..m].copy_from_slice(&b.y[k * m..(k + 1) * m]);
            b.v.combine_into(&b.coefficients[..m], b.ritz.col_mut(k));
            b.w.combine_into(&b.coefficients[..m], b.ritz_sigma.col_mut(k));
            let (x, hx) = (b.ritz.col(k), b.ritz_sigma.col(k));
            let mut r2 = 0.0;
            for ((r, &h), &xi) in b.residuals.col_mut(k).iter_mut().zip(hx).zip(x) {
                *r = h - b.theta[k] * xi;
                r2 += *r * *r;
            }
            norms[k] = r2;
        }
        ham.sum_over_ranks(norms)?;
        norms.iter_mut().for_each(|x| *x = x.sqrt());
        if settings.print_iterations {
            if iterations == 0 {
                report::say!(
                    "  Davidson: {wanted} root(s), {} extra, residual threshold {:.1e}, subspace {max_subspace}, guess {}",
                    n_roots - wanted,
                    settings.residual_threshold,
                    if guess.is_some() { "given" } else { "explicit subspace or units" }
                );
                report::say!("{}", IterationLine { iteration: None, m, theta: &b.theta[..n_roots], norms: &norms[..n_roots] });
            }
            report::say!("{}", IterationLine { iteration: Some(iterations), m, theta: &b.theta[..n_roots], norms: &norms[..n_roots] });
        }
        let converged = norms[..wanted].iter().all(|&r| r < settings.residual_threshold);
        if converged || iterations >= settings.max_iterations {
            finish(b, norms, iterations, converged, out);
            crate::citations::davidson(kept_previous);
            return Ok(());
        }
        iterations += 1;

        // Collapse when the new directions would not fit; either way, this iteration's Ritz vectors become the next
        // one's previous ones, as coefficients in the subspace it will have.
        let unconverged = norms.iter().filter(|&&r| r >= settings.residual_threshold).count();
        if m + unconverged > max_subspace {
            let room = (2 * n_roots).min(m).min(max_subspace - unconverged).max(n_roots);
            collapse(b, m, n_roots, room, max_subspace, settings.keep_previous && has_previous);
            kept_previous |= settings.keep_previous && has_previous;
            // The Ritz vectors are the first n_roots of the collapsed subspace.
            b.previous.fill(0.0);
            for k in 0..n_roots {
                b.previous[k + k * max_subspace] = 1.0;
            }
        } else {
            b.previous.fill(0.0);
            for (previous, y) in b.previous.chunks_exact_mut(max_subspace).zip(b.y.chunks_exact(m)).take(n_roots) {
                previous[..m].copy_from_slice(y);
            }
        }
        has_previous = true;

        // Olsen corrections of the unconverged roots, each added as soon as it is formed.
        let before = b.v.len();
        for k in 0..n_roots {
            if norms[k] < settings.residual_threshold || b.v.len() == max_subspace {
                continue;
            }
            let mut sums = [0.0; 2];
            for (((t, px), (&r, &x)), &d) in
                b.correction.iter_mut().zip(b.preconditioned_x.iter_mut()).zip(b.residuals.col(k).iter().zip(b.ritz.col(k))).zip(&b.diagonal)
            {
                let inverse = 1.0 / guarded(b.theta[k] - d);
                *t = r * inverse;
                *px = x * inverse;
                sums[0] += x * *t;
                sums[1] += x * *px;
            }
            ham.sum_over_ranks(&mut sums)?;
            if sums[1].abs() > 1e-14 {
                let eps = sums[0] / sums[1];
                for (t, &px) in b.correction.iter_mut().zip(&b.preconditioned_x) {
                    *t -= eps * px;
                }
            }
            add_orthonormal(ham, &mut b.v, &mut b.correction, &mut b.dots)?;
        }
        if b.v.len() == before {
            // Nothing new to add: the subspace cannot improve any further.
            finish(b, norms, iterations, false, out);
            crate::citations::davidson(kept_previous);
            return Ok(());
        }
    }
}

/// One line of the iteration log (`DavidsonSettings::print_iterations`), or its column header (`iteration` `None`):
/// the iteration (0: the guess), the subspace size, each root's Ritz value and residual norm. Formats in place.
struct IterationLine<'a> {
    iteration: Option<usize>,
    m: usize,
    theta: &'a [f64],
    norms: &'a [f64],
}

impl fmt::Display for IterationLine<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.iteration {
            None => {
                write!(f, "  {:>4} {:>4}", "it", "dim")?;
                for k in 1..=self.theta.len() {
                    write!(f, "  {:>18}{k:<2} {:>9}", "E", "|r|")?;
                }
            }
            Some(iteration) => {
                write!(f, "  {iteration:>4} {:>4}", self.m)?;
                for (theta, r) in self.theta.iter().zip(self.norms) {
                    write!(f, "  {theta:>20.12} {r:>9.2e}")?;
                }
            }
        }
        Ok(())
    }
}

/// Keeps |theta - D| away from zero in the preconditioner.
fn guarded(denominator: f64) -> f64 {
    const FLOOR: f64 = 1e-4;
    if denominator.abs() >= FLOOR { denominator } else if denominator < 0.0 { -FLOOR } else { FLOOR }
}

/// Appends `t` to `v` after orthogonalizing it against `v` (twice, Gram-Schmidt) and normalizing,
/// unless it is (numerically) already in the span of `v`. `t` is overwritten; `dots` has room for
/// every vector of `v`.
fn add_orthonormal<H: CiHamiltonian + ?Sized>(ham: &H, v: &mut CiVectors, t: &mut [f64], dots: &mut [f64]) -> Result<bool, String> {
    let mut start = [t.iter().map(|x| x * x).sum::<f64>()];
    ham.sum_over_ranks(&mut start)?;
    let start = start[0].sqrt();
    if start == 0.0 {
        return Ok(false);
    }
    let m = v.len();
    for _ in 0..2 {
        for (k, d) in dots[..m].iter_mut().enumerate() {
            *d = v.col(k).iter().zip(t.iter()).map(|(a, b)| a * b).sum();
        }
        ham.sum_over_ranks(&mut dots[..m])?;
        for (k, &d) in dots[..m].iter().enumerate() {
            for (ti, vi) in t.iter_mut().zip(v.col(k)) {
                *ti -= d * vi;
            }
        }
    }
    let mut norm = [t.iter().map(|x| x * x).sum::<f64>()];
    ham.sum_over_ranks(&mut norm)?;
    let norm = norm[0].sqrt();
    if norm < 1e-6 * start || norm < 1e-14 {
        return Ok(false);
    }
    t.iter_mut().for_each(|x| *x /= norm);
    v.push(t);
    Ok(true)
}

/// Keeps the `n` smallest of the offered (key, payload) pairs in `best` (sorted, `count` of them so
/// far): an insertion list, so picking a few lowest of many costs no sort and no allocation.
fn keep_lowest<K: PartialOrd + Copy, P: Copy>(best: &mut [(K, P)], count: &mut usize, key: K, payload: P) {
    let n = best.len();
    if *count == n && !(key < best[n - 1].0) {
        return;
    }
    let mut at = (*count).min(n - 1);
    if *count < n {
        *count += 1;
    }
    while at > 0 && key < best[at - 1].0 {
        best[at] = best[at - 1];
        at -= 1;
    }
    best[at] = (key, payload);
}

/// The explicit subspace the settings ask for, if the engine has one that holds at least `n_roots` functions.
fn explicit_subspace<H: CiHamiltonian + ?Sized>(ham: &H, settings: &DavidsonSettings, n_roots: usize) -> Result<Option<ExplicitSubspace>, String> {
    let sub = match settings.explicit_subspace {
        0 => None,
        size => ham.explicit_subspace(size.min(ham.dimension()))?,
    };
    Ok(sub.filter(|sub| sub.h.rows() >= n_roots))
}

/// Unit vectors on the `n` lowest diagonal elements over all ranks (ties broken by rank, then
/// position, so every rank picks the same set), appended to `v`. Uses the solve's own buffers.
fn lowest_diagonal_units<H: CiHamiltonian + ?Sized>(ham: &H, b: &mut Buffers, n: usize) -> Result<(), String> {
    let count = select_lowest_diagonal(ham, b, n)?;
    let me = ham.rank();
    for &((_, rank, i), ()) in &b.global_best[..count] {
        b.v.push_zero();
        if rank == me {
            let last = b.v.len() - 1;
            b.v.col_mut(last)[i] = 1.0;
        }
    }
    Ok(())
}

/// The same unit vectors, each orthonormalized against `v` before it is added (dropped if it adds nothing), until
/// `v` holds `target` vectors or the candidates run out: a guess that is too short, completed. Collective.
fn top_up_with_units<H: CiHamiltonian + ?Sized>(ham: &H, b: &mut Buffers, target: usize) -> Result<(), String> {
    let candidates = (target + b.v.len()).min(b.global_best.len()).min(ham.dimension());
    let count = select_lowest_diagonal(ham, b, candidates)?;
    let me = ham.rank();
    for k in 0..count {
        if b.v.len() >= target {
            break;
        }
        let ((_, rank, i), ()) = b.global_best[k];
        b.correction.fill(0.0);
        if rank == me {
            b.correction[i] = 1.0;
        }
        add_orthonormal(ham, &mut b.v, &mut b.correction, &mut b.dots)?;
    }
    Ok(())
}

/// The `n` lowest diagonal elements over all ranks, as (value, rank, local index) into `b.global_best[..count]`;
/// returns `count` (fewer than `n` only if the space is smaller). Every rank gets the same list.
fn select_lowest_diagonal<H: CiHamiltonian + ?Sized>(ham: &H, b: &mut Buffers, n: usize) -> Result<usize, String> {
    // This rank's n lowest, as (value, local index) pairs; padded with (infinity, -1).
    let local = &mut b.local_best[..n];
    let mut count = 0;
    for (i, &d) in b.diagonal.iter().enumerate() {
        keep_lowest(local, &mut count, (d, i), ());
    }
    let offer = &mut b.offer[..2 * n];
    for (k, pair) in offer.chunks_exact_mut(2).enumerate() {
        if k < count {
            pair.copy_from_slice(&[local[k].0 .0, local[k].0 .1 as f64]);
        } else {
            pair.copy_from_slice(&[f64::INFINITY, -1.0]);
        }
    }
    let ranks = ham.ranks();
    let gathered = &mut b.gathered[..2 * n * ranks];
    ham.gather_from_ranks(&b.offer[..2 * n], gathered)?;
    // The n lowest over all ranks, keyed (value, rank, index) so that every rank agrees.
    let global = &mut b.global_best[..n];
    let mut count = 0;
    for (rank, chunk) in gathered.chunks_exact(2 * n).enumerate() {
        for pair in chunk.chunks_exact(2) {
            if pair[1] >= 0.0 {
                keep_lowest(global, &mut count, (pair[0], rank, pair[1] as usize), ());
            }
        }
    }
    Ok(count)
}

/// Forms H on the vectors of `v` that `w` does not have yet, and the new rows and columns of the
/// subspace matrix (column-major, columns `stride` apart).
fn extend_sigma_and_subspace_matrix<H: CiHamiltonian + ?Sized>(ham: &H, b: &mut Buffers, stride: usize) -> Result<(), String> {
    let (old, m) = (b.w.len(), b.v.len());
    if old == m {
        return Ok(());
    }
    b.w.resize(m);
    ham.sigma(&b.v, old..m, &mut b.w)?;
    // G[i][j] = v_i . w_j for every pair with j new (i <= j), mirrored; one reduction per column.
    for j in old..m {
        for i in 0..=j {
            b.dots[i] = b.v.col(i).iter().zip(b.w.col(j)).map(|(a, c)| a * c).sum();
        }
        ham.sum_over_ranks(&mut b.dots[..=j])?;
        for i in 0..=j {
            b.g[i + j * stride] = b.dots[i];
            b.g[j + i * stride] = b.dots[i];
        }
    }
    Ok(())
}

/// Collapses the subspace of `m` vectors onto at most `room`: the Ritz vectors of the `n_roots` roots, then the
/// previous iteration's Ritz vectors (`with_previous`: GD+k, A. Stathopoulos and Y. Saad, Electron. Trans. Numer. Anal.
/// 7, 163 (1998)), then the next Ritz vectors, each orthonormalized against those before it and dropped when nothing is
/// left of it. Works on the subspace's coefficients C (m x keep, in `b.restart`), the same on every rank: the new V and
/// W are V C and W C (the first `n_roots` already in `b.ritz` and `b.ritz_sigma`), the new subspace matrix C^T G C
/// (into `b.g`, columns `stride` apart).
fn collapse(b: &mut Buffers, m: usize, n_roots: usize, room: usize, stride: usize, with_previous: bool) {
    // What is left of a candidate (a unit vector) after orthogonalization, below which it adds nothing.
    const NOTHING_LEFT: f64 = 1e-8;
    let c = &mut b.restart[..m * room];
    for (column, y) in c.chunks_exact_mut(m).zip(b.y.chunks_exact(m)).take(n_roots) {
        column.copy_from_slice(y);
    }
    let previous = b.previous.chunks_exact(stride).take(if with_previous { n_roots } else { 0 }).map(|p| &p[..m]);
    let next = b.y[..m * m].chunks_exact(m).skip(n_roots);
    let mut keep = n_roots;
    for candidate in previous.chain(next) {
        if keep == room {
            break;
        }
        let (done, rest) = c.split_at_mut(keep * m);
        let t = &mut rest[..m];
        t.copy_from_slice(candidate);
        for _ in 0..2 {
            for q in done.chunks_exact(m) {
                let d = vector_math::dot(q, t);
                vector_math::add_scaled_in_place(t, q, -d);
            }
        }
        let norm = vector_math::norm(t);
        if norm > NOTHING_LEFT {
            vector_math::scale_in_place(t, 1.0 / norm);
            keep += 1;
        }
    }

    let c = MatrixView::new(m, keep, &b.restart[..m * keep]);
    for k in n_roots..keep {
        b.v.combine_into(c.get_col(k), b.ritz.col_mut(k));
        b.w.combine_into(c.get_col(k), b.ritz_sigma.col_mut(k));
    }
    b.v.truncate(0);
    b.w.truncate(0);
    for k in 0..keep {
        b.v.push(b.ritz.col(k));
        b.w.push(b.ritz_sigma.col(k));
    }
    // C^T G C, G the symmetrized subspace matrix `eigen` left in `b.a`.
    let mut gc = MatrixViewMut::new(m, keep, &mut b.g_restart[..m * keep]);
    MatrixView::new(m, m, &b.a[..m * m]).matmul_prealloc(&c, &mut gc);
    c.view_transposed().matmul_prealloc(&gc, &mut MatrixViewMut::new(keep, keep, &mut b.a[..keep * keep]));
    b.g.fill(0.0);
    for (g, small) in b.g.chunks_exact_mut(stride).zip(b.a[..keep * keep].chunks_exact(keep)) {
        g[..keep].copy_from_slice(small);
    }
}

/// Eigenvalues (ascending, into `b.theta`) and eigenvectors (columns of the m x m column-major
/// `b.y`) of the leading m x m block of the symmetric subspace matrix (`b.g`, columns `stride`
/// apart), symmetrized as it is copied into the contiguous m x m `b.a`.
fn eigen(b: &mut Buffers, m: usize, stride: usize) -> Result<(), String> {
    let a = &mut b.a[..m * m];
    for j in 0..m {
        for i in 0..m {
            a[i + j * m] = 0.5 * (b.g[i + j * stride] + b.g[j + i * stride]);
        }
    }
    let a = MatrixView::new(m, m, &b.a[..m * m]);
    let mut y = MatrixViewMut::new(m, m, &mut b.y[..m * m]);
    if !a.eigenvectors_prealloc(&mut b.theta[..m], &mut y, &mut b.work) {
        return Err(format!("the {m} x {m} Davidson subspace eigenproblem failed"));
    }
    Ok(())
}
