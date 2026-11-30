// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The polarizable environment's response to the transitions of one run's states (the linear-response term, beside
// the state-specific one the mean-field environment already gives every state's energy): the kernel
// `K(rho_1, rho_2) = -f(rho_1) . R f(rho_2)` between the transition densities from a ground component g, and the RPA in
// the space of the excitations from g,
//   A_nm = omega_n delta_nm + K(rho_gn*, rho_gm),   B_nm = K(rho_gn*, rho_gm*),   omega_n = E_n - E_g,
// with the transition moments `M = Sum_n (X_n mu_gn + Y_n mu_gn*)`. Real states (spin-free): A - B = Omega and
//   Omega^(1/2) (Omega + 2 K) Omega^(1/2) T = omega^2 T,   M = Sum_n T_n (omega_n / omega)^(1/2) mu_gn.
// SO states: the charge density of an SO transition is a combination of the spin-free ones of the same spin,
// `rho_ab = Sum_IJ W_IJ gamma_IJ`, `W_IJ = Sum_M c*_(IM),a c_(JM),b`, so the kernel is the spin-free pair kernel
// contracted with W; A is complex Hermitian and B complex symmetric, solved in their real form of twice the dimension
// (each excitation twice, as the two phases of one). The spectrum is averaged over the ground level's components.
// Method: S. Corni, R. Cammi, B. Mennucci, J. Tomasi, J. Chem. Phys. 123, 134512 (2005) (the two-level analysis);
// the RPA as in linear response with polarizable embedding.

use std::ops::Range;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixViewMut, SplitComplexMatrix};
use properties::levels::{group_levels, Level, HARTREE_IN_CM, HARTREE_IN_EV};
use runtime::budget::{Budget, Plan};

use crate::soc::{so_offsets, SpinOrbitStates};
use crate::transition::TransitionDensities;

/// The environment's couplings between densities: `K_mn` for `n_mat` AO densities (consecutive `n x n` blocks of
/// `densities`) into `couplings` (`n_mat x n_mat`, column-major), the induction energy's second derivative along two
/// densities; and the bytes a call over `n_mat` densities holds besides them. Collective under MPI.
pub trait InductionCouplings {
    fn couplings(&self, densities: &[f64], n_mat: usize, couplings: &mut [f64]) -> Result<(), String>;
    fn call_bytes(&self, n_mat: usize) -> usize;
}

/// The coupled excitations of one set: their energies (ascending) and squared transition moments `|M_x|^2`, x, y, z.
#[derive(Debug, Clone, PartialEq)]
pub struct Excitations {
    /// The excitation energies (Eh), ascending.
    pub energies: Vec<f64>,
    /// Per excitation, `|M_x|^2`, `|M_y|^2`, `|M_z|^2`.
    pub strengths: Vec<[f64; 3]>,
}

fn check_excitations(omega: &[f64]) -> Result<(), String> {
    match omega.iter().find(|&&w| !(w > 0.0)) {
        Some(w) => Err(format!("the RPA needs excitations above the ground level; one has energy {w:.3e} Eh")),
        None => Ok(()),
    }
}

fn unstable(lowest: f64) -> String {
    format!("the environment's coupling makes an excitation unstable (omega^2 = {lowest:.3e} Eh^2)")
}

/// The RPA of real excitations of energies `omega` (positive) with transition moments `mu`, coupled by the symmetric
/// kernel `k` (`n x n`; its symmetric part is taken): `A = Omega + K`, `B = K`. An error if the coupling makes an
/// excitation unstable (omega^2 <= 0).
pub fn rpa(omega: &[f64], k: &Matrix<f64>, mu: &[[f64; 3]]) -> Result<Excitations, String> {
    let n = omega.len();
    if k.rows() != n || k.cols() != n || mu.len() != n {
        return Err(format!("the RPA of {n} excitations: a {}x{} kernel and {} moments given", k.rows(), k.cols(), mu.len()));
    }
    check_excitations(omega)?;
    let root: Vec<f64> = omega.iter().map(|w| w.sqrt()).collect();
    let mut m = Matrix::<f64>::new(n, n);
    for j in 0..n {
        for i in 0..n {
            let coupling = k[(i, j)] + k[(j, i)];
            m[(i, j)] = root[i] * (if i == j { omega[i] } else { 0.0 } + coupling) * root[j];
        }
    }
    let (values, vectors) = m.eigenvectors();
    if let Some(&lowest) = values.first().filter(|&&v| !(v > 0.0)) {
        return Err(unstable(lowest));
    }
    let energies: Vec<f64> = values.iter().map(|v| v.sqrt()).collect();
    let strengths = energies
        .iter()
        .zip(vectors.iter())
        .map(|(&w, t)| {
            let mut moment = [0.0; 3];
            for (n_index, &t_n) in t.iter().enumerate() {
                let weight = t_n * (omega[n_index] / w).sqrt();
                moment.iter_mut().zip(mu[n_index]).for_each(|(m_x, mu_x)| *m_x += weight * mu_x);
            }
            moment.map(|m| m * m)
        })
        .collect();
    Ok(Excitations { energies, strengths })
}

/// `q^power` of a symmetric positive definite `q`; `None` if it is not positive definite.
fn symmetric_power(q: &Matrix<f64>, power: f64) -> Option<Matrix<f64>> {
    let (values, vectors) = q.eigenvectors();
    if values.iter().any(|&v| !(v > 0.0)) {
        return None;
    }
    let mut scaled = vectors.clone();
    for (column, &v) in scaled.iter_mut().zip(values.iter()) {
        column.iter_mut().for_each(|e| *e *= v.powf(power));
    }
    Some(scaled.matmul(&vectors.view_transposed()))
}

/// The RPA of complex excitations: `A = Omega + a` (a complex Hermitian, `n x n`) and `B = b` (complex symmetric),
/// the transition moments `mu` complex (re, im per component). Solved in the real form of dimension 2n,
///   A~ = [[Re A, -Im A], [Im A, Re A]],   B~ = [[Re B, Im B], [Im B, -Re B]],
/// for `X~ = (Re X, Im X)`, `Y~ = (Re Y, -Im Y)`: `Q = A~ - B~` (positive definite),
/// `Q^(1/2) (A~ + B~) Q^(1/2) T = omega^2 T`, `X~ + Y~ = omega^(-1/2) Q^(1/2) T`, `X~ - Y~ = omega^(1/2) Q^(-1/2) T`;
/// `Re M = (X~ + Y~) . (Re mu, -Im mu)`, `Im M = (X~ - Y~) . (Im mu, Re mu)`. Every excitation comes twice (the two
/// phases of one solution), each with half its strength. An error if the coupling makes an excitation unstable.
pub fn rpa_complex(omega: &[f64], a: &SplitComplexMatrix, b: &SplitComplexMatrix, mu: &[[(f64, f64); 3]]) -> Result<Excitations, String> {
    let n = omega.len();
    if a.rows() != n || a.cols() != n || b.rows() != n || b.cols() != n || mu.len() != n {
        return Err(format!("the RPA of {n} excitations: {}x{} and {}x{} kernels and {} moments given", a.rows(), a.cols(), b.rows(), b.cols(), mu.len()));
    }
    check_excitations(omega)?;
    let (ar, ai, br, bi) = (a.re(), a.im(), b.re(), b.im());
    let (mut minus, mut plus) = (Matrix::<f64>::new(2 * n, 2 * n), Matrix::<f64>::new(2 * n, 2 * n));
    for j in 0..n {
        for i in 0..n {
            // The Hermitian and symmetric parts, against rounding in the kernel.
            let (are, aim) = ((ar[(i, j)] + ar[(j, i)]) / 2.0 + if i == j { omega[i] } else { 0.0 }, (ai[(i, j)] - ai[(j, i)]) / 2.0);
            let (bre, bim) = ((br[(i, j)] + br[(j, i)]) / 2.0, (bi[(i, j)] + bi[(j, i)]) / 2.0);
            let tilde_a = [[are, -aim], [aim, are]];
            let tilde_b = [[bre, bim], [bim, -bre]];
            for (r, (row_a, row_b)) in tilde_a.iter().zip(&tilde_b).enumerate() {
                for c in 0..2 {
                    minus[(i + r * n, j + c * n)] = row_a[c] - row_b[c];
                    plus[(i + r * n, j + c * n)] = row_a[c] + row_b[c];
                }
            }
        }
    }
    let root = symmetric_power(&minus, 0.5).ok_or_else(|| unstable(f64::NAN))?;
    let inverse_root = symmetric_power(&minus, -0.5).ok_or_else(|| unstable(f64::NAN))?;
    let (values, vectors) = root.matmul(&plus.matmul(&root)).eigenvectors();
    if let Some(&lowest) = values.first().filter(|&&v| !(v > 0.0)) {
        return Err(unstable(lowest));
    }
    let energies: Vec<f64> = values.iter().map(|v| v.sqrt()).collect();
    let sum = root.matmul(&vectors);
    let difference = inverse_root.matmul(&vectors);
    let strengths = energies
        .iter()
        .enumerate()
        .map(|(k, &w)| {
            let (s, d) = (sum.get_col(k), difference.get_col(k));
            std::array::from_fn(|x| {
                let (mut re, mut im) = (0.0, 0.0);
                for (m, moment) in mu.iter().enumerate() {
                    let (c, e) = moment[x];
                    re += s[m] * c - s[m + n] * e;
                    im += d[m] * e + d[m + n] * c;
                }
                let (re, im) = (re / w.sqrt(), im * w.sqrt());
                (re * re + im * im) / 2.0
            })
        })
        .collect();
    Ok(Excitations { energies, strengths })
}

/// A level of the coupled spectrum: its energy above the ground level and its oscillator strength from it, summed over
/// the level's excitations and averaged over the ground level's components, in total and by polarization.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledLevel {
    /// The energy above the ground level (Eh).
    pub energy: f64,
    /// The oscillator strength.
    pub f: f64,
    /// The oscillator strength by polarization, x, y, z.
    pub f_xyz: [f64; 3],
}

/// What the environment's response did to one run's spectrum, spin-free or SO.
pub struct EnvironmentResponse {
    /// Whether the states are SO states.
    pub spin_orbit: bool,
    /// The ground level's roots.
    pub ground: Range<usize>,
    /// The roots above the ground level, which the excitations go to.
    pub excited: Range<usize>,
    /// Per level of the uncoupled spectrum above the ground level: its index and the first-order shift `K_nn`,
    /// averaged over its roots and the ground level's components.
    pub first_order: Vec<(usize, f64)>,
    /// Per ground component, its coupled excitations.
    pub components: Vec<Excitations>,
    /// The coupled spectrum, by level.
    pub levels: Vec<CoupledLevel>,
}

/// The memory plan of a response over `n_mat` AO densities of `n^2` doubles against `budget` (what is held now).
fn plan_response(couplings: &dyn InductionCouplings, n: usize, n_mat: usize, what: &str, budget: &Budget) -> Result<(), String> {
    let mut plan = Plan::new("the environment's response");
    plan.phase(crate::phases::ENVIRONMENT_RESPONSE, "Transition densities (AO)", n * n * n_mat * size_of::<f64>(), format!("{n_mat} {what}"))
        .phase(crate::phases::ENVIRONMENT_RESPONSE, "Their fields at the sites", couplings.call_bytes(n_mat), "");
    let budget = budget.held_now();
    report::memory_plan(&plan, &budget);
    if !plan.fits(&budget) {
        return Err(report::memory_overrun(&plan, &budget));
    }
    Ok(())
}

/// `C_A gamma C_A^T` into `block` (n x n), through `half` (n x n_act).
fn to_ao(c_active: &Matrix<f64>, gamma: &impl Factor, half: &mut Matrix<f64>, block: &mut [f64]) {
    let n = c_active.rows();
    c_active.matmul_prealloc(gamma, half);
    half.matmul_prealloc(&c_active.view_transposed(), &mut MatrixViewMut::new(n, n, block));
}

/// The first-order shifts per uncoupled level above the ground one, from the kernel's diagonal over `excited`.
fn first_order(levels: &[Level], excited: &Range<usize>, diagonal: &[f64]) -> Vec<(usize, f64)> {
    levels
        .iter()
        .enumerate()
        .skip(1)
        .map(|(index, level)| {
            let shifts = &diagonal[level.states.start - excited.start..level.states.end - excited.start];
            (index, shifts.iter().sum::<f64>() / shifts.len() as f64)
        })
        .collect()
}

/// The environment's response to the spin-free transitions from the ground level (`levels[0]`) of states with
/// `energies` to every root above it: the AO transition densities `C_A gamma_gn C_A^T` (`c_active`, n x n_act), one
/// `couplings` call per ground component, its RPA with the transition dipoles `dipoles` (a row per pair,
/// `TransitionDensities::pair`); the coupled excitations grouped into levels within `degeneracy` Eh. `None` without a
/// root above the ground level. One-shot: the densities of one component, `n^2` doubles each, planned against
/// `budget`. Collective under MPI.
#[allow(clippy::too_many_arguments)]
pub fn response(
    couplings: &dyn InductionCouplings,
    densities: &TransitionDensities,
    energies: &[f64],
    levels: &[Level],
    c_active: &Matrix<f64>,
    dipoles: &Matrix<f64>,
    degeneracy: f64,
    budget: &Budget,
) -> Result<Option<EnvironmentResponse>, String> {
    let Some(ground_level) = levels.first() else { return Ok(None) };
    let ground = ground_level.states.clone();
    let excited = ground.end..energies.len();
    if excited.is_empty() {
        return Ok(None);
    }
    let (n, n_act) = (c_active.rows(), c_active.cols());
    let n_exc = excited.len();
    plan_response(couplings, n, n_exc, "transitions from one ground component", budget)?;
    let mut ao = vec![0.0; n * n * n_exc];
    let mut half = Matrix::<f64>::new(n, n_act);
    let mut k = Matrix::<f64>::new(n_exc, n_exc);
    let mut diagonal = vec![0.0; n_exc];
    let mut components = Vec::with_capacity(ground.len());
    for g in ground.clone() {
        for (block, j) in ao.chunks_exact_mut(n * n).zip(excited.clone()) {
            to_ao(c_active, &densities.of(g, j), &mut half, block);
        }
        couplings.couplings(&ao, n_exc, k.get_data_mut())?;
        for (d, i) in diagonal.iter_mut().zip(0..n_exc) {
            *d += k[(i, i)] / ground.len() as f64;
        }
        let omega: Vec<f64> = excited.clone().map(|j| energies[j] - energies[g]).collect();
        let mu: Vec<[f64; 3]> = excited.clone().map(|j| std::array::from_fn(|x| dipoles[(TransitionDensities::pair(g, j), x)])).collect();
        components.push(rpa(&omega, &k, &mu)?);
    }
    let first_order = first_order(levels, &excited, &diagonal);
    let levels = coupled_levels(&components, degeneracy);
    Ok(Some(EnvironmentResponse { spin_orbit: false, ground, excited, first_order, components, levels }))
}

/// A basis of states for the pair kernel: the transitions' charge densities are combinations of the pair densities of
/// `pairs` (`(i, j)` with `i <= j`, states of one spin), each state `i` taking the rows `offsets[i]..offsets[i] +
/// widths[i]` of the final states' vectors (its M_s components; one row for spin-free states).
pub struct PairBasis<'a> {
    /// The pairs of states, `i <= j`.
    pub pairs: &'a [(usize, usize)],
    /// Per state, its first row in the final states' vectors.
    pub offsets: &'a [usize],
    /// Per state, its number of rows (M_s components).
    pub widths: &'a [usize],
}

/// The environment's response to the transitions from the ground level (`levels[0]`) of final states (`vectors`,
/// columns over the rows of `basis`, energies `energies`, dipoles between them `dipoles`, x, y, z) to every state above
/// it, through the pair kernel: `fill(p, block)` writes pair p's AO density `<i| rho |j>` (n x n, bra index first) into
/// `block`; one `couplings` call over all of them; per ground component `W` over the pairs (`Sum_M c*_(iM),g c_(jM),b`
/// and the transposed pair's), A's kernel `W^+ K W` and `B = W^+ K W*`, the complex RPA. One-shot: the pair densities,
/// `n^2` doubles each, planned against `budget`. Collective under MPI.
#[allow(clippy::too_many_arguments)]
pub fn pair_response(
    couplings: &dyn InductionCouplings,
    n: usize,
    basis: &PairBasis<'_>,
    fill: &mut dyn FnMut(usize, &mut [f64]),
    vectors: &SplitComplexMatrix,
    energies: &[f64],
    levels: &[Level],
    dipoles: &[SplitComplexMatrix; 3],
    degeneracy: f64,
    spin_orbit: bool,
    budget: &Budget,
) -> Result<Option<EnvironmentResponse>, String> {
    let Some(ground_level) = levels.first() else { return Ok(None) };
    let ground = ground_level.states.clone();
    let excited = ground.end..energies.len();
    if excited.is_empty() {
        return Ok(None);
    }
    let pairs = basis.pairs;
    plan_response(couplings, n, pairs.len(), "pair densities", budget)?;
    let mut ao = vec![0.0; n * n * pairs.len()];
    for (p, block) in ao.chunks_exact_mut(n * n).enumerate() {
        fill(p, block);
    }
    let mut kernel = Matrix::<f64>::new(pairs.len(), pairs.len());
    couplings.couplings(&ao, pairs.len(), kernel.get_data_mut())?;
    drop(ao);

    let (vr, vi) = (vectors.re(), vectors.im());
    let n_exc = excited.len();
    let mut diagonal = vec![0.0; n_exc];
    let mut components = Vec::with_capacity(ground.len());
    for g in ground.clone() {
        // W over the pairs (rows) for each transition g -> b (columns); the transposed pair's term for i < j (the field
        // of a density's transpose is its own).
        let (mut wr, mut wi) = (Matrix::<f64>::new(pairs.len(), n_exc), Matrix::<f64>::new(pairs.len(), n_exc));
        for (column, b) in excited.clone().enumerate() {
            for (p, &(i, j)) in pairs.iter().enumerate() {
                let (mut re, mut im) = (0.0, 0.0);
                for k in 0..basis.widths[i].min(basis.widths[j]) {
                    let mut add = |left: usize, right: usize| {
                        let (lr, li) = (vr[(left, g)], -vi[(left, g)]);
                        let (rr, ri) = (vr[(right, b)], vi[(right, b)]);
                        re += lr * rr - li * ri;
                        im += lr * ri + li * rr;
                    };
                    add(basis.offsets[i] + k, basis.offsets[j] + k);
                    if i != j {
                        add(basis.offsets[j] + k, basis.offsets[i] + k);
                    }
                }
                wr[(p, column)] = re;
                wi[(p, column)] = im;
            }
        }
        // With KW = K Wr + i K Wi: Re A = Wr^T K Wr + Wi^T K Wi, Im A = Wr^T K Wi - Wi^T K Wr,
        // Re B = Wr^T K Wr - Wi^T K Wi, Im B = -(Wr^T K Wi + Wi^T K Wr).
        let (kwr, kwi) = (kernel.matmul(&wr), kernel.matmul(&wi));
        let (rr, ii) = (wr.view_transposed().matmul(&kwr), wi.view_transposed().matmul(&kwi));
        let (ri, ir) = (wr.view_transposed().matmul(&kwi), wi.view_transposed().matmul(&kwr));
        let mut a = SplitComplexMatrix::new(n_exc, n_exc);
        let mut b = SplitComplexMatrix::new(n_exc, n_exc);
        for c in 0..n_exc {
            for r in 0..n_exc {
                a.re_mut()[(r, c)] = rr[(r, c)] + ii[(r, c)];
                a.im_mut()[(r, c)] = ri[(r, c)] - ir[(r, c)];
                b.re_mut()[(r, c)] = rr[(r, c)] - ii[(r, c)];
                b.im_mut()[(r, c)] = -(ri[(r, c)] + ir[(r, c)]);
            }
            diagonal[c] += a.re()[(c, c)] / ground.len() as f64;
        }
        let omega: Vec<f64> = excited.clone().map(|j| energies[j] - energies[g]).collect();
        let mu: Vec<[(f64, f64); 3]> = excited.clone().map(|j| std::array::from_fn(|x| (dipoles[x].re()[(g, j)], dipoles[x].im()[(g, j)]))).collect();
        components.push(rpa_complex(&omega, &a, &b, &mu)?);
    }
    let first_order = first_order(levels, &excited, &diagonal);
    let levels = coupled_levels(&components, degeneracy);
    Ok(Some(EnvironmentResponse { spin_orbit, ground, excited, first_order, components, levels }))
}

/// The environment's response to the SO transitions of one run's SO states `so` (one spin; `so.levels` grouped) from
/// their ground level to every SO state above it (`pair_response`): the pairs of the run's states, their AO densities
/// `C_A gamma_IJ C_A^T` (`c_active`, n x n_act; the doubly occupied part, the same in every state of one run, cancels
/// between orthogonal states), the SO transition dipoles `dipoles` (x, y, z in the SO states, `soc::so_dipoles`).
pub fn spin_orbit_response(
    couplings: &dyn InductionCouplings,
    densities: &TransitionDensities,
    so: &SpinOrbitStates,
    c_active: &Matrix<f64>,
    dipoles: &[SplitComplexMatrix; 3],
    degeneracy: f64,
    budget: &Budget,
) -> Result<Option<EnvironmentResponse>, String> {
    let two_s = so.states.first().map_or(0, |s| s.two_s);
    if so.states.iter().any(|s| s.two_s != two_s) {
        return Err("the environment's response to SO transitions: the states of one run (one spin) only".to_string());
    }
    let n_states = so.states.len();
    let pairs: Vec<(usize, usize)> = (0..n_states).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
    let (_, offsets) = so_offsets(&so.states);
    let widths = vec![two_s + 1; n_states];
    let mut half = Matrix::<f64>::new(c_active.rows(), c_active.cols());
    let mut fill = |p: usize, block: &mut [f64]| {
        let (i, j) = pairs[p];
        to_ao(c_active, &densities.of(i, j), &mut half, block);
    };
    let basis = PairBasis { pairs: &pairs, offsets: &offsets, widths: &widths };
    pair_response(couplings, c_active.rows(), &basis, &mut fill, &so.vectors, &so.energies, &so.levels, dipoles, degeneracy, true, budget)
}

/// Every component's excitations as lines of `f/g` (g the components), sorted by energy and grouped within
/// `degeneracy` Eh: the oscillator strength summed over a level's excitations and averaged over the components.
pub fn coupled_levels(components: &[Excitations], degeneracy: f64) -> Vec<CoupledLevel> {
    let share = 1.0 / components.len() as f64;
    let mut lines: Vec<(f64, [f64; 3])> = components
        .iter()
        .flat_map(|c| c.energies.iter().zip(&c.strengths).map(|(&w, s)| (w, s.map(|s| share * 2.0 / 3.0 * w * s))))
        .collect();
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    let energies: Vec<f64> = lines.iter().map(|l| l.0).collect();
    group_levels(&energies, degeneracy)
        .into_iter()
        .map(|level| {
            let mut f_xyz = [0.0; 3];
            for (_, f) in &lines[level.states] {
                f_xyz.iter_mut().zip(f).for_each(|(a, b)| *a += b);
            }
            CoupledLevel { energy: level.energy, f: f_xyz.iter().sum(), f_xyz }
        })
        .collect()
}

impl EnvironmentResponse {
    /// The report: the first-order shifts of the uncoupled levels, then every level of the coupled spectrum (there are
    /// as many as roots above the ground level, at most). `uncoupled`: the uncoupled levels, the ground level first.
    pub fn print(&self, uncoupled: &[Level]) {
        report::section(if self.spin_orbit { "The environment's response to the SO transitions" } else { "The environment's response to the transitions" });
        report::kv("Model", "the induced dipoles' response to the transition densities from the ground level: RPA over the computed roots");
        let ground = match self.ground.len() {
            1 => format!("{} {}", if self.spin_orbit { "SO state" } else { "root" }, self.ground.start + 1),
            g => format!("{} {}-{} ({g} components)", if self.spin_orbit { "SO states" } else { "roots" }, self.ground.start + 1, self.ground.end),
        };
        let what = if self.spin_orbit { "SO states" } else { "roots" };
        report::kv("Ground level", format!("{ground}, {} {what} above it", self.excited.len()));
        let e0 = uncoupled[0].energy;
        report::say!("\n  First order (omega_n + K_nn), averaged over each level's roots and the ground level's components");
        report::say!("  {:>5}  {:>10}  {:>11}  {:>11}  {:>10}  {:>11}", "Level", "dE (eV)", "dE (cm-1)", "K (cm-1)", "+K (eV)", "+K (cm-1)");
        for &(index, shift) in &self.first_order {
            let de = uncoupled[index].energy - e0;
            report::say!(
                "  {:>5}  {:>10.4}  {:>11.1}  {:>11.1}  {:>10.4}  {:>11.1}",
                index + 1, de * HARTREE_IN_EV, de * HARTREE_IN_CM, shift * HARTREE_IN_CM, (de + shift) * HARTREE_IN_EV, (de + shift) * HARTREE_IN_CM
            );
        }
        report::say!("\n  Coupled (RPA): oscillator strengths summed over each level's excitations, averaged over the ground level's components");
        report::say!("  {:>5}  {:>14}  {:>10}  {:>11}  {:>9}  {:>11}  {:>11}  {:>11}  {:>11}", "Level", "omega (Eh)", "(eV)", "(cm-1)", "nm", "f", "f_x", "f_y", "f_z");
        for (index, level) in self.levels.iter().enumerate() {
            let cm = level.energy * HARTREE_IN_CM;
            report::say!(
                "  {:>5}  {:>14.10}  {:>10.5}  {:>11.1}  {:>9.1}  {:>11.4e}  {:>11.4e}  {:>11.4e}  {:>11.4e}",
                index + 1, level.energy, level.energy * HARTREE_IN_EV, cm, 1e7 / cm, level.f, level.f_xyz[0], level.f_xyz[1], level.f_xyz[2]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soc::{so_dipoles, SpinFreeState};
    use aedelsten::arrays::array3d::Array3DTraitMut;

    fn kernel(n: usize, values: &[f64]) -> Matrix<f64> {
        Matrix::<f64>::new_from_vec(n, n, values.to_vec().into_boxed_slice())
    }

    const OMEGA: [f64; 4] = [0.21, 0.33, 0.47, 0.52];
    const MU: [[f64; 3]; 4] = [[0.1, 0.0, 0.3], [0.0, -0.2, 0.05], [0.4, 0.1, 0.0], [0.02, 0.3, -0.1]];
    #[rustfmt::skip]
    const K: [f64; 16] = [
        -0.010, 0.003, -0.002, 0.001,
         0.003, -0.006, 0.004, 0.000,
        -0.002, 0.004, -0.008, 0.002,
         0.001, 0.000, 0.002, -0.004,
    ];

    #[test]
    fn without_a_coupling_the_excitations_are_unchanged() {
        let omega = [0.2, 0.35, 0.5];
        let mu = [[0.1, 0.0, 0.3], [0.0, -0.2, 0.0], [0.4, 0.1, 0.0]];
        let out = rpa(&omega, &Matrix::<f64>::new(3, 3), &mu).unwrap();
        for (k, w) in omega.iter().enumerate() {
            assert!((out.energies[k] - w).abs() < 1e-14);
            assert!(out.strengths[k].iter().zip(mu[k]).all(|(s, m)| (s - m * m).abs() < 1e-14));
        }
    }

    /// One excitation: omega = (omega_n (omega_n + 2 K))^(1/2), the moment scaled by (omega_n / omega)^(1/2).
    #[test]
    fn one_excitation_has_the_closed_form() {
        let (w, k) = (0.3, -0.012);
        let out = rpa(&[w], &kernel(1, &[k]), &[[0.0, 0.0, 0.5]]).unwrap();
        let expected = (w * (w + 2.0 * k)).sqrt();
        assert!((out.energies[0] - expected).abs() < 1e-15);
        assert!((out.strengths[0][2] - 0.25 * w / expected).abs() < 1e-15);
    }

    /// The RPA's sum rule: Sum_k omega_k |M_k|^2 = mu^T (A - B) mu = Sum_n omega_n |mu_n|^2, whatever K.
    #[test]
    fn the_coupling_keeps_the_sum_rule() {
        let out = rpa(&OMEGA, &kernel(4, &K), &MU).unwrap();
        for x in 0..3 {
            let before: f64 = OMEGA.iter().zip(&MU).map(|(w, m)| w * m[x] * m[x]).sum();
            let after: f64 = out.energies.iter().zip(&out.strengths).map(|(w, s)| w * s[x]).sum();
            assert!((before - after).abs() < 1e-14, "component {x}: {before} vs {after}");
        }
        // A negative kernel lowers the excitations (a red shift): the lowest below the lowest uncoupled one.
        assert!(out.energies[0] < OMEGA[0]);
    }

    #[test]
    fn an_unstable_coupling_is_an_error() {
        assert!(rpa(&[0.1], &kernel(1, &[-0.06]), &[[0.0, 0.0, 1.0]]).unwrap_err().contains("unstable"));
        assert!(rpa(&[0.0], &kernel(1, &[0.0]), &[[0.0, 0.0, 1.0]]).is_err());
    }

    /// The complex RPA of the real problem with every excited state given a phase e^(i phi_n): A_nm -> e^(-i phi_n)
    /// A_nm e^(i phi_m), B_nm -> e^(-i phi_n) B_nm e^(-i phi_m), mu_n -> e^(i phi_n) mu_n. Its excitations are the real
    /// RPA's, each twice with half the strength; with no phases too.
    #[test]
    fn the_complex_rpa_of_a_rephased_real_problem_is_the_real_one() {
        let real = rpa(&OMEGA, &kernel(4, &K), &MU).unwrap();
        for phases in [[0.0f64; 4], [0.3, -1.2, 2.5, 0.7]] {
            let (mut a, mut b) = (SplitComplexMatrix::new(4, 4), SplitComplexMatrix::new(4, 4));
            for j in 0..4 {
                for i in 0..4 {
                    let k = K[i + 4 * j];
                    let (pa, pb) = (phases[j] - phases[i], -phases[i] - phases[j]);
                    a.re_mut()[(i, j)] = k * pa.cos();
                    a.im_mut()[(i, j)] = k * pa.sin();
                    b.re_mut()[(i, j)] = k * pb.cos();
                    b.im_mut()[(i, j)] = k * pb.sin();
                }
            }
            let mu: Vec<[(f64, f64); 3]> = MU.iter().zip(&phases).map(|(m, p)| m.map(|v| (v * p.cos(), v * p.sin()))).collect();
            let complex = rpa_complex(&OMEGA, &a, &b, &mu).unwrap();
            assert_eq!(complex.energies.len(), 8);
            for (k, w) in real.energies.iter().enumerate() {
                for copy in [2 * k, 2 * k + 1] {
                    assert!((complex.energies[copy] - w).abs() < 1e-13, "phases {phases:?}, root {k}: {} vs {w}", complex.energies[copy]);
                }
                for x in 0..3 {
                    let pair = complex.strengths[2 * k][x] + complex.strengths[2 * k + 1][x];
                    assert!((pair - real.strengths[k][x]).abs() < 1e-13, "phases {phases:?}, root {k}, {x}: {pair} vs {}", real.strengths[k][x]);
                }
            }
        }
    }

    /// A stand-in for the environment: a symmetric bilinear form on the AO densities' symmetric parts, negative.
    struct Bilinear;

    impl InductionCouplings for Bilinear {
        fn couplings(&self, densities: &[f64], n_mat: usize, couplings: &mut [f64]) -> Result<(), String> {
            let n2 = densities.len() / n_mat;
            let n = (n2 as f64).sqrt() as usize;
            let symmetric = |d: &[f64], i: usize, j: usize| (d[i + j * n] + d[j + i * n]) / 2.0;
            for b in 0..n_mat {
                for a in 0..n_mat {
                    let (da, db) = (&densities[a * n2..(a + 1) * n2], &densities[b * n2..(b + 1) * n2]);
                    let mut sum = 0.0;
                    for j in 0..n {
                        for i in 0..n {
                            sum -= 0.004 * (1.0 + (i + 2 * j) as f64 / 7.0) * symmetric(da, i, j) * symmetric(db, i, j);
                        }
                    }
                    couplings[a + b * n_mat] = sum;
                }
            }
            Ok(())
        }
        fn call_bytes(&self, _: usize) -> usize {
            0
        }
    }

    /// The SO route on singlets, whose SO states are the spin-free ones with phases: the spin-free route's response.
    #[test]
    fn the_spin_orbit_route_on_singlets_is_the_spin_free_one() {
        let (n_act, n_states) = (3, 4);
        let energies = [-1.0, -0.78, -0.61, -0.45];
        let mut densities = TransitionDensities::new(n_act, n_states, false);
        for j in 0..n_states {
            for i in 0..=j {
                let mut gamma = densities.gamma.view_sub_matrix_mut(TransitionDensities::pair(i, j));
                for c in 0..n_act {
                    for r in 0..n_act {
                        gamma[(r, c)] = (((3 * i + 5 * j + 2 * r + 7 * c) % 9) as f64 - 4.0) / 5.0;
                    }
                }
            }
        }
        let c_active = Matrix::<f64>::new_from_vec(n_act, n_act, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0].into_boxed_slice());
        let mut dipoles = Matrix::<f64>::new(n_states * (n_states + 1) / 2, 3);
        for p in 0..dipoles.rows() {
            for x in 0..3 {
                dipoles[(p, x)] = (((2 * p + 3 * x) % 5) as f64 - 2.0) / 4.0;
            }
        }
        let levels = group_levels(&energies, 1e-8);
        let budget = Budget::given_gib(1.0).unwrap();
        let spin_free = response(&Bilinear, &densities, &energies, &levels, &c_active, &dipoles, 1e-8, &budget).unwrap().unwrap();

        let phases = [0.4f64, -0.9, 1.7, 2.6];
        let mut vectors = SplitComplexMatrix::new(n_states, n_states);
        for (k, p) in phases.iter().enumerate() {
            vectors.re_mut()[(k, k)] = p.cos();
            vectors.im_mut()[(k, k)] = p.sin();
        }
        let states: Vec<SpinFreeState> = energies.iter().map(|&energy| SpinFreeState { energy, two_s: 0 }).collect();
        let so_mu = so_dipoles(&states, &vectors, |i, j| std::array::from_fn(|x| dipoles[(TransitionDensities::pair(i, j), x)]), None);
        let so = SpinOrbitStates {
            states,
            energies: energies.to_vec(),
            vectors,
            weights: Matrix::<f64>::new(n_states, n_states),
            levels: levels.clone(),
            transitions: Vec::new(),
            dipole_spin: None,
            g_tensor: None,
            environment: None,
        };
        let through_so = spin_orbit_response(&Bilinear, &densities, &so, &c_active, &so_mu, 1e-8, &budget).unwrap().unwrap();
        assert_eq!(spin_free.levels.len(), through_so.levels.len());
        for (a, b) in spin_free.levels.iter().zip(&through_so.levels) {
            assert!((a.energy - b.energy).abs() < 1e-13 && (a.f - b.f).abs() < 1e-13, "{a:?} vs {b:?}");
        }
        for ((la, sa), (lb, sb)) in spin_free.first_order.iter().zip(&through_so.first_order) {
            assert!(la == lb && (sa - sb).abs() < 1e-14, "first order {la}: {sa} vs {sb}");
        }
        assert!(spin_free.levels[0].energy < energies[1] - energies[0], "the stand-in lowers the first excitation");
    }

    /// Two components with the same excitations give one level per energy, the strength averaged.
    #[test]
    fn components_are_averaged_into_levels() {
        let a = Excitations { energies: vec![0.2, 0.3], strengths: vec![[0.0, 0.0, 1.0], [0.25, 0.0, 0.0]] };
        let b = Excitations { energies: vec![0.2, 0.3], strengths: vec![[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]] };
        let levels = coupled_levels(&[a, b], 1e-8);
        assert_eq!(levels.len(), 2);
        let f = 2.0 / 3.0 * 0.2;
        assert!((levels[0].f - f).abs() < 1e-15 && (levels[0].f_xyz[1] - f / 2.0).abs() < 1e-15);
        assert!((levels[1].f - 2.0 / 3.0 * 0.3 * 0.25 / 2.0).abs() < 1e-15);
    }
}
