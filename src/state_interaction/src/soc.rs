// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Spin-orbit coupling between spin-free states, a posteriori (SO-RASSI: P.-Å. Malmqvist, B. O. Roos,
// B. Schimmelpfennig, Chem. Phys. Lett. 357, 230 (2002)): the spin-free states times their M_s components as the basis,
// the spin-free energies on the diagonal, and the one-electron spin-orbit operator between them from the reduced
// triplet densities (`ci::spin_coupling`) by the Wigner-Eckart theorem. Only the reduced densities are computed; every
// M_s component follows from them.
//
// The operator: `H_SO = i sum_k sum_tu A^k_tu V^k_tu`, `A^k` real antisymmetric (x, y, z) over the active orbitals,
// `V^k_tu = sum_{s s'} (sigma_k)_{s s'} a+_{t s} a_{u s'}`. Doubly occupied orbitals contribute nothing (a closed shell
// has no spin density). In spherical components, `sum_k A_k V_k = sum_p (-1)^p A_{-p} V_p` with
// `A_{+1} = -(A_x + i A_y)/sqrt 2`, `A_0 = A_z`, `A_{-1} = (A_x - i A_y)/sqrt 2` (and V likewise; `V_0 = E^alpha -
// E^beta`), and by Wigner-Eckart (the convention of `ci::spin_coupling`):
//
//   <I S M| H_SO |J S' M'> = i (-1)^p <S' M'; 1 p | S M> sum_tu A_{-p,tu} R^{IJ}_tu,   p = M - M'.
//
// The basis: state by state, each M from S down to -S.

use aedelsten::arrays::matrix::SplitComplexMatrix;
use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixMathMut, MatrixTrait, MatrixTraitMut, MatrixView};
use ci::spin_coupling::clebsch_gordan_rank1;

/// A spin-free state of the SO basis: its energy (the diagonal) and its spin, `2S`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinFreeState {
    /// The energy (the diagonal).
    pub energy: f64,
    /// The spin, `2S`.
    pub two_s: usize,
}

/// The size of the SO basis, `sum (2S + 1)`, and where each state's components start.
pub fn so_offsets(states: &[SpinFreeState]) -> (usize, Vec<usize>) {
    let mut offsets = Vec::with_capacity(states.len());
    let mut total = 0;
    for state in states {
        offsets.push(total);
        total += state.two_s + 1;
    }
    (total, offsets)
}

/// `H = diag(E) + H_SO` in the SO basis of `states` (complex Hermitian, both triangles filled), `H_SO` the triplet
/// operator of the spin-orbit planes (`so_triplet_operator`). One-shot.
pub fn so_hamiltonian<'r>(states: &[SpinFreeState], a: &[Matrix<f64>; 3], reduced: impl Fn(usize, usize) -> Option<MatrixView<'r, f64>>) -> SplitComplexMatrix {
    let (_, offsets) = so_offsets(states);
    let mut h = so_triplet_operator(states, a, reduced);
    for (state, &at) in states.iter().zip(&offsets) {
        for k in 0..=state.two_s {
            h.re_mut()[(at + k, at + k)] += state.energy;
        }
    }
    h
}

/// A one-electron triplet operator `i sum_k sum_tu A^k_tu V^k_tu` (the spin-orbit operator; the spin part of a
/// picture-changed property) in the SO basis of `states` (complex Hermitian, both triangles filled), by Wigner-Eckart:
/// `a` the three real antisymmetric `A^k` (x, y, z) over the active orbitals the densities are in, `reduced(I, J)` for
/// `I <= J` the reduced triplet density `R^{IJ}` (`ci::spin_coupling::reduced_triplet_density`, bra I), `None` where
/// the operator cannot couple the two (`|S - S'| > 1`, two singlets). One-shot: the basis is small (states times
/// components).
pub fn so_triplet_operator<'r>(states: &[SpinFreeState], a: &[Matrix<f64>; 3], reduced: impl Fn(usize, usize) -> Option<MatrixView<'r, f64>>) -> SplitComplexMatrix {
    so_triplet_coupling(states, |i, j| reduced(i, j).map(|r| [0, 1, 2].map(|k| a[k].frobenius_inner(&r))))
}

/// `so_triplet_operator` from the contracted couplings `coupling(i, j) = sum_tu A^k_tu R^{IJ}_tu` (x, y, z) for `i <=
/// j`, `None` where there is none: the form for states of several runs, where every pair of runs has its own planes
/// (in its biorthonormal orbitals) and its own doubly occupied factor. One-shot.
pub fn so_triplet_coupling(states: &[SpinFreeState], coupling: impl Fn(usize, usize) -> Option<[f64; 3]>) -> SplitComplexMatrix {
    let (n, offsets) = so_offsets(states);
    let mut h = SplitComplexMatrix::new(n, n);
    let (re, im) = h.parts_mut();
    for (i, si) in states.iter().enumerate() {
        for (j, sj) in states.iter().enumerate().skip(i) {
            let Some([cx, cy, cz]) = coupling(i, j) else { continue };
            // The spherical components a_{+1}, a_0, a_{-1} as (re, im).
            let spherical = |p: i64| -> (f64, f64) {
                match p {
                    1 => (-cx / 2f64.sqrt(), -cy / 2f64.sqrt()),
                    0 => (cz, 0.0),
                    _ => (cx / 2f64.sqrt(), -cy / 2f64.sqrt()),
                }
            };
            for (bi, two_m) in (0..=si.two_s).map(|k| (k, si.two_s as i64 - 2 * k as i64)) {
                for (bj, two_m_ket) in (0..=sj.two_s).map(|k| (k, sj.two_s as i64 - 2 * k as i64)) {
                    let p = (two_m - two_m_ket) / 2;
                    if p.abs() > 1 {
                        continue;
                    }
                    let cg = clebsch_gordan_rank1(sj.two_s, p, two_m, si.two_s);
                    if cg == 0.0 {
                        continue;
                    }
                    // i (-1)^p cg a_{-p}: i (x + i y) = -y + i x.
                    let (ar, ai) = spherical(-p);
                    let factor = if p % 2 == 0 { cg } else { -cg };
                    let (value_re, value_im) = (-ai * factor, ar * factor);
                    let (row, col) = (offsets[i] + bi, offsets[j] + bj);
                    re[(row, col)] += value_re;
                    im[(row, col)] += value_im;
                    if i != j {
                        re[(col, row)] += value_re;
                        im[(col, row)] -= value_im;
                    }
                }
            }
        }
    }
    h
}

/// The SO energies (ascending) and states (columns over the SO basis) of `h`. One-shot.
pub fn so_states(h: &SplitComplexMatrix) -> (Vec<f64>, SplitComplexMatrix) {
    let (values, vectors) = h.eigenvectors();
    (values.to_vec(), vectors)
}

/// The SO states of a set of spin-free states: their energies (ascending), their vectors over the SO basis (columns)
/// and, for each, its weight on every spin-free state (`weights[(I, k)]`, the squared components summed over M_s); with
/// `spectrum`, the SO states grouped into levels and the oscillator strengths between them.
pub struct SpinOrbitStates {
    /// The spin-free states, the SO basis.
    pub states: Vec<SpinFreeState>,
    /// The SO energies, ascending.
    pub energies: Vec<f64>,
    /// The SO states, columns over the SO basis.
    pub vectors: SplitComplexMatrix,
    /// Each SO state's weight on every spin-free state, `weights[(I, k)]`.
    pub weights: Matrix<f64>,
    /// The SO states grouped into levels, with `spectrum`.
    pub levels: Vec<crate::Level>,
    /// The oscillator strengths between the levels, with `spectrum`.
    pub transitions: Vec<crate::LevelTransition>,
    /// The spin-dependent part of the picture-changed dipole in the SO basis (`<-r>`, x, y, z), when there is one.
    pub dipole_spin: Option<[SplitComplexMatrix; 3]>,
    /// The g-tensor of the lowest SO states, when it was asked for.
    pub g_tensor: Option<GTensor>,
    /// With a polarizable environment, its response to the SO transitions.
    pub environment: Option<crate::environment::EnvironmentResponse>,
}

/// The transition dipoles between SO states, x, y, z: `D = C^dagger M C` for each component, `M` the dipole in the SO
/// basis: its spin-free part `<I M| mu |J M'> = delta_{M M'} delta_{S S'} mu_IJ` (`mu(i, j)` for `i <= j`, symmetric; a
/// state's own `mu_II` included: the parts every state shares, inactive and nuclear, cancel between orthogonal SO
/// states), plus with `spin` the spin-dependent part of a picture-changed dipole (`so_triplet_operator` of its planes,
/// complex Hermitian). The plain dipole is spin-free, so without the picture change SOC alone gives spin-forbidden
/// transitions their intensity. One-shot.
pub fn so_dipoles(states: &[SpinFreeState], vectors: &SplitComplexMatrix, mu: impl Fn(usize, usize) -> [f64; 3], spin: Option<&[SplitComplexMatrix; 3]>) -> [SplitComplexMatrix; 3] {
    let n = vectors.cols();
    std::array::from_fn(|x| {
        let mut m = so_spin_free(states, |i, j| (mu(i, j)[x], 0.0));
        if let Some(q) = spin.map(|s| &s[x]) {
            let (re, im) = m.parts_mut();
            re.add_in_place(q.re());
            im.add_in_place(q.im());
        }
        in_so_states(&m, vectors, 0..n)
    })
}

/// A spin-free operator in the SO basis of `states`: `<I M| O |J M'> = delta_{M M'} delta_{S S'} O_IJ`, `value(i, j)`
/// the matrix element `O_IJ` as (re, im) for `i <= j` (the other triangle by Hermiticity; a state's own must be real).
/// The spin-free part of every property (the dipole, the orbital angular momentum). One-shot.
pub fn so_spin_free(states: &[SpinFreeState], value: impl Fn(usize, usize) -> (f64, f64)) -> SplitComplexMatrix {
    let (n, offsets) = so_offsets(states);
    let mut m = SplitComplexMatrix::new(n, n);
    let (re, im) = m.parts_mut();
    for (i, si) in states.iter().enumerate() {
        for (j, _) in states.iter().enumerate().skip(i).filter(|(_, sj)| sj.two_s == si.two_s) {
            let (vr, vi) = value(i, j);
            for k in 0..=si.two_s {
                let (row, col) = (offsets[i] + k, offsets[j] + k);
                re[(row, col)] = vr;
                im[(row, col)] = vi;
                re[(col, row)] = vr;
                im[(col, row)] = -vi;
            }
        }
    }
    m
}

/// The spin operators S_x, S_y, S_z in the SO basis of `states`: within each state the spin matrices of its S (M from
/// S down to -S, Condon-Shortley: `S_+ |S M> = sqrt(S(S+1) - M(M+1)) |S M+1>`), nothing between states. One-shot.
pub fn so_spin(states: &[SpinFreeState]) -> [SplitComplexMatrix; 3] {
    so_spin_overlap(states, |i, j| if i == j { 1.0 } else { 0.0 })
}

/// `so_spin` for states that need not be orthogonal (states of several runs): `<I M| S_a |J M'> = S_IJ (S_a)_{MM'}` for
/// states of one spin, `overlap(i, j)` their spin-free overlap. One-shot.
pub fn so_spin_overlap(states: &[SpinFreeState], overlap: impl Fn(usize, usize) -> f64) -> [SplitComplexMatrix; 3] {
    let (n, offsets) = so_offsets(states);
    let mut s = [SplitComplexMatrix::new(n, n), SplitComplexMatrix::new(n, n), SplitComplexMatrix::new(n, n)];
    for (i, si) in states.iter().enumerate() {
        for (j, _) in states.iter().enumerate().filter(|(_, sj)| sj.two_s == si.two_s) {
            let o = overlap(i, j);
            if o == 0.0 {
                continue;
            }
            let spin = si.two_s as f64 / 2.0;
            let (at, bt) = (offsets[i], offsets[j]);
            for k in 0..=si.two_s {
                let m = spin - k as f64;
                s[2].re_mut()[(at + k, bt + k)] = o * m;
                if k > 0 {
                    let raise = o * (spin * (spin + 1.0) - m * (m + 1.0)).sqrt() / 2.0;
                    s[0].re_mut()[(at + k - 1, bt + k)] = raise;
                    s[0].re_mut()[(at + k, bt + k - 1)] = raise;
                    s[1].im_mut()[(at + k - 1, bt + k)] = -raise;
                    s[1].im_mut()[(at + k, bt + k - 1)] = raise;
                }
            }
        }
    }
    s
}


/// `C^dagger M C` for the SO states `columns` of `vectors` (columns over the SO basis): an operator from the SO basis
/// into those SO states. With `C = A + iB` and `M = P + iQ`, `MC = (PA - QB) + i(PB + QA) = X + iY` and
/// `C^dagger M C = (A^T X + B^T Y) + i (A^T Y - B^T X)`. One-shot.
pub fn in_so_states(m: &SplitComplexMatrix, vectors: &SplitComplexMatrix, columns: std::ops::Range<usize>) -> SplitComplexMatrix {
    use aedelsten::arrays::matrix::{ColumnFactor, Factor};
    let (a, b) = (vectors.re().view_columns(columns.clone()), vectors.im().view_columns(columns));
    let (p, q) = (m.re(), m.im());
    let (mut x, mut y) = (p.matmul(&a), p.matmul(&b));
    q.matmul_scaled_prealloc(&b, &mut x, -1.0, 1.0);
    q.matmul_scaled_prealloc(&a, &mut y, 1.0, 1.0);
    let mut re = a.view_transposed().matmul(&x);
    b.view_transposed().matmul_scaled_prealloc(&y, &mut re, 1.0, 1.0);
    let mut im = a.view_transposed().matmul(&y);
    b.view_transposed().matmul_scaled_prealloc(&x, &mut im, -1.0, 1.0);
    SplitComplexMatrix::from_parts(re, im)
}

impl GTensor {
    /// The report: the pseudospin, the SO states, their energy spread and the gap above them, the gauge origin, the
    /// principal values and axes. `energies`: the SO energies; `picture_change`: what to say about L and S, if
    /// anything.
    pub fn print(&self, energies: &[f64], picture_change: Option<&str>) {
        const HARTREE_IN_CM: f64 = 219474.6313632;
        report::section("g-tensor");
        report::kv("Method", "pseudospin projection (Chibotaru, Ungur), Zeeman operator L + g_e S");
        report::kv("Pseudospin", format!("S~ = {}/2: SO states {}-{}", self.two_pseudospin, self.states.start + 1, self.states.end));
        let group = &energies[self.states.clone()];
        let spread = group.iter().fold(f64::NEG_INFINITY, |m, &e| m.max(e)) - group.iter().fold(f64::INFINITY, |m, &e| m.min(e));
        let gap = energies.get(self.states.end).map(|&next| (next - group[group.len() - 1]) * HARTREE_IN_CM);
        report::kv("Their spread", format!("{:.3} cm-1{}", spread * HARTREE_IN_CM, gap.map_or(String::new(), |g| format!("; next SO state {g:.1} cm-1 above"))));
        let o = self.gauge_origin;
        report::kv("Gauge origin", format!("{:.4} {:.4} {:.4} bohr (centre of mass)", o[0], o[1], o[2]));
        if let Some(picture_change) = picture_change {
            report::kv("Picture change", picture_change);
        }
        report::say!("\n  {:>10}  {:>10}  {:>10}  {:>10}", "g", "x", "y", "z");
        for k in 0..3 {
            report::say!("  {:>10.6}  {:>10.6}  {:>10.6}  {:>10.6}", self.g[k], self.axes[(0, k)], self.axes[(1, k)], self.axes[(2, k)]);
        }
    }
}

/// `X = V lambda^-1/2` over the eigenvectors of the real symmetric `overlap` with eigenvalues from `threshold` up, so
/// `X^T S X = 1`; and how many were dropped (near-linear dependencies). One-shot.
pub fn orthonormalizer(overlap: &Matrix<f64>, threshold: f64) -> (Matrix<f64>, usize) {
    let (values, vectors) = overlap.eigenvectors();
    let kept: Vec<usize> = (0..values.len()).filter(|&k| values[k] >= threshold).collect();
    let mut x = Matrix::<f64>::new(overlap.rows(), kept.len());
    for (column, &k) in x.iter_mut().zip(&kept) {
        for (out, v) in column.iter_mut().zip(vectors.get_col(k)) {
            *out = v / values[k].sqrt();
        }
    }
    (x, values.len() - kept.len())
}

/// `h c = S c E` for real symmetric matrices (the spin-free states of one spin from several runs), through
/// `orthonormalizer`: the energies, the vectors (columns over the basis), the number dropped. One-shot.
pub fn generalized_real(h: &Matrix<f64>, overlap: &Matrix<f64>, threshold: f64) -> (Vec<f64>, Matrix<f64>, usize) {
    use aedelsten::arrays::matrix::{ColumnFactor, Factor};
    let (x, dropped) = orthonormalizer(overlap, threshold);
    let (values, u) = x.view_transposed().matmul(&h.matmul(&x)).eigenvectors();
    (values.to_vec(), x.matmul(&u), dropped)
}

/// The free-electron g-factor.
pub const G_ELECTRON: f64 = 2.00231930436256;

/// A g-tensor by pseudospin projection (Chibotaru and Ungur, J. Chem. Phys. 137, 064112 (2012)): the Zeeman operator
/// `mu = L + g_e S` (units of mu_B; the sign does not matter here) restricted to `2S~ + 1` SO states, and
/// `g g^T = 3 / (S~(S~+1)(2S~+1)) Tr(mu_a mu_b)` (from `mu_a = sum_b g_ab S~_b` and `Tr(S~_a S~_b) = delta_ab
/// S~(S~+1)(2S~+1)/3`); the principal values the square roots of its eigenvalues (signs are not determined), the axes
/// its eigenvectors. Exact for a Zeeman operator linear in the pseudospin; for S~ >= 3/2 a higher-rank part, if any,
/// adds to the trace.
pub struct GTensor {
    /// The pseudospin, `2S~`.
    pub two_pseudospin: usize,
    /// The SO states the tensor is of.
    pub states: std::ops::Range<usize>,
    /// The gauge origin of the orbital angular momentum.
    pub gauge_origin: [f64; 3],
    /// The principal values.
    pub g: [f64; 3],
    /// The principal axes, one per column.
    pub axes: Matrix<f64>,
}
/// One run's SO states (the automatic SOC of an SA-CASSCF of spin S > 0): its states' energies, their spin transition
/// densities at M_s = S (`TransitionDensities::spin`), the spin-orbit planes `a_active` over the active orbitals.
/// Within one spin the reduced density is `sqrt((S+1)/S)` times the spin density (`<S S; 1 0 | S S> = S/sqrt(S(S+1))`),
/// and H_SO is linear in it, so the planes are scaled instead. With `position_spin` (the spin planes of the
/// picture-changed position, over the active orbitals: `PictureChangedPosition::spin`) also the spin part of the dipole
/// `<-r>` in the SO basis, the same way. One-shot.
pub fn one_run(energies: &[f64], two_s: usize, spin: &aedelsten::arrays::array3d::Array3D<f64>, a_active: &[Matrix<f64>; 3], position_spin: Option<&[[Matrix<f64>; 3]; 3]>) -> Result<SpinOrbitStates, String> {
    use aedelsten::arrays::array3d::Array3DTrait;
    if two_s == 0 {
        return Err("no spin-orbit coupling within singlets (it needs states of other spins: several runs)".to_string());
    }
    let s = two_s as f64 / 2.0;
    let mut scaled = a_active.clone();
    for plane in scaled.iter_mut() {
        plane.scale_in_place(((s + 1.0) / s).sqrt());
    }
    let states: Vec<SpinFreeState> = energies.iter().map(|&energy| SpinFreeState { energy, two_s }).collect();
    let reduced = |i: usize, j: usize| Some(spin.view_sub_matrix(crate::TransitionDensities::pair(i, j)));
    let h = so_hamiltonian(&states, &scaled, reduced);
    // The electronic dipole is -r: its spin planes scaled by -sqrt((S+1)/S).
    let dipole_spin = position_spin.map(|planes| {
        std::array::from_fn(|x| {
            let mut b = planes[x].clone();
            b.iter_mut().for_each(|plane| plane.scale_in_place(-((s + 1.0) / s).sqrt()));
            so_triplet_operator(&states, &b, reduced)
        })
    });
    Ok(SpinOrbitStates::from_hamiltonian(states, &h, dipole_spin))
}

impl SpinOrbitStates {
    /// The SO states of `h` over a basis that need not be orthonormal (`overlap`, real, the spin-free overlap in the SO
    /// basis: states of several runs): `h c = S c E` through `S^-1/2` with the eigenvalues of S below `threshold`
    /// dropped (near-linear dependencies), so `C^dagger S C = 1`; the weights `Re(c* (S c))` summed over M_s. Also how
    /// many directions were dropped. One-shot.
    pub fn from_generalized(states: Vec<SpinFreeState>, h: &SplitComplexMatrix, overlap: &Matrix<f64>, threshold: f64, dipole_spin: Option<[SplitComplexMatrix; 3]>) -> (SpinOrbitStates, usize) {
        use aedelsten::arrays::matrix::{ColumnFactor, Factor};
        let (x, dropped) = orthonormalizer(overlap, threshold);
        let (hr, hi) = (x.view_transposed().matmul(&h.re().matmul(&x)), x.view_transposed().matmul(&h.im().matmul(&x)));
        let (energies, u) = so_states(&SplitComplexMatrix::from_parts(hr, hi));
        let vectors = SplitComplexMatrix::from_parts(x.matmul(u.re()), x.matmul(u.im()));
        let (n_so, offsets) = so_offsets(&states);
        let (sr, si) = (overlap.matmul(vectors.re()), overlap.matmul(vectors.im()));
        let mut weights = Matrix::<f64>::new(states.len(), vectors.cols());
        for (k, column) in weights.iter_mut().enumerate() {
            let (re, im, s_re, s_im) = (vectors.re().get_col(k), vectors.im().get_col(k), sr.get_col(k), si.get_col(k));
            for ((w, &at), state) in column.iter_mut().zip(&offsets).zip(&states) {
                *w = (at..at + state.two_s + 1).map(|r| re[r] * s_re[r] + im[r] * s_im[r]).sum();
            }
        }
        let _ = n_so;
        crate::citations::spin_orbit();
        (SpinOrbitStates { states, energies, vectors, weights, levels: Vec::new(), transitions: Vec::new(), dipole_spin, g_tensor: None, environment: None }, dropped)
    }

    /// The SO states of `h` (the SO Hamiltonian over `states`): energies, vectors, spin-free weights; `dipole_spin`
    /// the spin part of a picture-changed dipole in the SO basis, if any. One-shot.
    pub fn from_hamiltonian(states: Vec<SpinFreeState>, h: &SplitComplexMatrix, dipole_spin: Option<[SplitComplexMatrix; 3]>) -> SpinOrbitStates {
        let (energies, vectors) = so_states(h);
        let (n_so, offsets) = so_offsets(&states);
        let mut weights = Matrix::<f64>::new(states.len(), n_so);
        for (k, column) in weights.iter_mut().enumerate() {
            let (re, im) = (vectors.re().get_col(k), vectors.im().get_col(k));
            for ((w, &at), state) in column.iter_mut().zip(&offsets).zip(&states) {
                *w = (at..at + state.two_s + 1).map(|r| re[r] * re[r] + im[r] * im[r]).sum();
            }
        }
        crate::citations::spin_orbit();
        SpinOrbitStates { states, energies, vectors, weights, levels: Vec::new(), transitions: Vec::new(), dipole_spin, g_tensor: None, environment: None }
    }

    /// The SO states grouped into levels (`degeneracy` Eh, as the spin-free ones: Kramers pairs and the components of
    /// a degenerate level are one level) and the oscillator strengths between them, from the spin-free transition
    /// dipoles `mu(i, j)` (`i <= j`, with the states' own; `Spectrum::dipoles`). One-shot.
    pub fn spectrum(&mut self, mu: impl Fn(usize, usize) -> [f64; 3], degeneracy: f64) {
        let d = so_dipoles(&self.states, &self.vectors, mu, self.dipole_spin.as_ref());
        self.levels = properties::levels::group_levels(&self.energies, degeneracy);
        self.transitions = properties::levels::level_transitions(&self.energies, &self.levels, |a, b| {
            std::array::from_fn(|x| d[x].re()[(a, b)].powi(2) + d[x].im()[(a, b)].powi(2))
        });
    }

    /// The g-tensor of the SO states `first..first + 2S~ + 1` (`GTensor`): `angular(i, j)` for `i <= j` the spin-free
    /// `tr(A_k gamma^IJ)`, x, y, z, with `A` the angular-momentum planes over the active orbitals about `gauge_origin`
    /// (`<mu| L |nu> = -i A`, so `<I| L |J> = -i tr(A gamma^IJ)`; doubly occupied orbitals contribute nothing between
    /// states of one set of orbitals, nor to a state's own, A being antisymmetric). L is the plain operator, as S: a
    /// picture-changed Zeeman operator would add its scalar part to `angular` and its spin part as a triplet operator,
    /// as the dipole does. One-shot.
    /// `overlap(i, j)`: the spin-free states' overlap (1 and 0 for one run's; several runs' need not be orthogonal).
    pub fn g_tensor(&self, angular: impl Fn(usize, usize) -> [f64; 3], overlap: impl Fn(usize, usize) -> f64, two_pseudospin: usize, first: usize, gauge_origin: [f64; 3]) -> Result<GTensor, String> {
        use aedelsten::arrays::matrix::MatrixMathMut;
        let count = two_pseudospin + 1;
        if two_pseudospin == 0 || first + count > self.energies.len() {
            return Err(format!("g-tensor: no pseudospin {two_pseudospin}/2 from SO state {} among {}", first + 1, self.energies.len()));
        }
        let spin = so_spin_overlap(&self.states, overlap);
        let mu: [SplitComplexMatrix; 3] = std::array::from_fn(|x| {
            let mut m = so_spin_free(&self.states, |i, j| (0.0, -angular(i, j)[x]));
            let (re, im) = m.parts_mut();
            re.add_scaled_in_place(spin[x].re(), G_ELECTRON);
            im.add_scaled_in_place(spin[x].im(), G_ELECTRON);
            in_so_states(&m, &self.vectors, first..first + count)
        });
        let s = two_pseudospin as f64 / 2.0;
        let scale = 3.0 / (s * (s + 1.0) * (2.0 * s + 1.0));
        let mut gg = Matrix::<f64>::new(3, 3);
        for a in 0..3 {
            for b in 0..3 {
                // Re Tr(mu_a mu_b) of two Hermitian matrices: sum_ij Re(mu_a[i, j] mu_b[j, i]).
                let (ar, ai, br, bi) = (mu[a].re(), mu[a].im(), mu[b].re(), mu[b].im());
                let mut trace = 0.0;
                for j in 0..count {
                    for i in 0..count {
                        trace += ar[(i, j)] * br[(j, i)] - ai[(i, j)] * bi[(j, i)];
                    }
                }
                gg[(a, b)] = scale * trace;
            }
        }
        let (values, axes) = gg.eigenvectors();
        let g = [0, 1, 2].map(|k| values[k].max(0.0).sqrt());
        crate::citations::g_tensor();
        Ok(GTensor { two_pseudospin, states: first..first + count, gauge_origin, g, axes })
    }

    /// The report: the SO states' energies above the lowest, how far the lowest lies below the lowest spin-free state,
    /// each SO state's largest spin-free weights, and the oscillator strengths between the SO levels from `f_threshold`
    /// up (`picture_change`: what the report says about the dipoles' picture change, if anything).
    pub fn print(&self, f_threshold: f64, picture_change: Option<&str>) {
        const HARTREE_IN_CM: f64 = 219474.6313632;
        const HARTREE_IN_EV: f64 = 27.211386245988;
        report::section("Spin-orbit states");
        report::kv("Hamiltonian", "spin-free energies + the spin-orbit coupling of the setup's integrals (Spin-orbit coupling), by Wigner-Eckart");
        report::kv("Basis", format!("{} spin-free states, {} SO states", self.states.len(), self.energies.len()));
        let lowest = self.energies.first().copied().unwrap_or(0.0);
        let lowest_spin_free = self.states.iter().map(|s| s.energy).fold(f64::INFINITY, f64::min);
        report::kv("Lowest SO state", format!("{lowest:.10} Eh ({:+.2} cm-1 from the lowest spin-free state)", (lowest - lowest_spin_free) * HARTREE_IN_CM));
        report::say!("\n  {:>5}  {:>20}  {:>12}  {:>10}  {}", "State", "Energy (Eh)", "E - E(1) cm-1", "eV", "Spin-free states (weight)");
        for (k, &e) in self.energies.iter().enumerate() {
            let mut parts: Vec<(usize, f64)> = self.weights.get_col(k).iter().copied().enumerate().filter(|(_, w)| *w > 0.01).collect();
            parts.sort_by(|a, b| b.1.total_cmp(&a.1));
            let described: Vec<String> = parts.iter().take(4).map(|(i, w)| format!("{} ({w:.3})", i + 1)).collect();
            report::say!("  {:>5}  {:>20.10}  {:>12.2}  {:>10.6}  {}", k + 1, e, (e - lowest) * HARTREE_IN_CM, (e - lowest) * HARTREE_IN_EV, described.join(", "));
        }
        if !self.levels.is_empty() {
            report::say!("\n  SO levels: {}", self.levels.iter().enumerate().map(|(k, l)| {
                if l.states.len() == 1 { format!("{} = state {}", k + 1, l.states.start + 1) } else { format!("{} = states {}-{}", k + 1, l.states.start + 1, l.states.end) }
            }).collect::<Vec<_>>().join(", "));
            if let Some(picture_change) = picture_change {
                report::kv("Picture change", picture_change);
            }
            properties::levels::print_transitions(&self.transitions, f_threshold, "SO states");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{integrals, spin_orbital_fci};


    use ci::csf::CsfEngine;
    use ci::davidson::{davidson, DavidsonSettings};
    use ci::spin_coupling::reduced_triplet_density;
    use ci::{ActiveHamiltonian, CiEngine, CiHamiltonian, CiSpace};
    use runtime::communicator::Communicator;

    /// The exact test of the SO machinery: SI over every spin-free state of every multiplicity of CAS(2,3) and
    /// CAS(3,3) (singlets and triplets; doublets and the quartet), with a random Hamiltonian and random spin-orbit
    /// integrals, equals the diagonalization of H + H_SO over every determinant of every M_s. Checks the reduced
    /// densities, Wigner-Eckart, the M_s bookkeeping, the signs and the phases at once.
    #[test]
    fn spin_orbit_states_equal_the_spin_orbital_full_ci() {
        for (n_el, spins, seed) in [(2usize, vec![0usize, 2], 5u64), (3, vec![1, 3], 6)] {
            let n = 3;
            let (core, h, eri, a) = integrals(n, seed);
            let hamiltonian = ActiveHamiltonian::new(core, &h, &eri);
            // Every spin-free state of each spin, CSF vectors (M_s-independent), from a full Davidson solve.
            let mut states = Vec::new();
            let mut vectors: Vec<(usize, Vec<f64>)> = Vec::new();
            for &two_s in &spins {
                let space = CiSpace::cas(n_el, n, two_s + 1).unwrap();
                let mut engine = CsfEngine::new(&space, &Communicator::single()).unwrap();
                let bound = engine.bind(&hamiltonian).unwrap();
                let d = bound.dimension();
                let found = davidson(&bound, &DavidsonSettings { residual_threshold: 1e-12, ..DavidsonSettings::new(d) }, None).unwrap();
                assert!(found.converged);
                for k in 0..d {
                    states.push(SpinFreeState { energy: found.energies[k], two_s });
                    vectors.push((two_s, found.vectors.col(k).to_vec()));
                }
            }
            // The reduced densities of every coupled pair, each at M_s = min(S, S').
            let count = states.len();
            let mut reduced: Vec<Option<Matrix<f64>>> = vec![None; count * count];
            for i in 0..count {
                for j in i..count {
                    let (two_s, two_s_ket) = (vectors[i].0, vectors[j].0);
                    if two_s.abs_diff(two_s_ket) > 2 || two_s + two_s_ket == 0 {
                        continue;
                    }
                    let two_m = two_s.min(two_s_ket) as i64;
                    let mut e_bra = CsfEngine::new(&CiSpace::cas(n_el, n, two_s + 1).unwrap().with_ms(two_m).unwrap(), &Communicator::single()).unwrap();
                    let mut e_ket = CsfEngine::new(&CiSpace::cas(n_el, n, two_s_ket + 1).unwrap().with_ms(two_m).unwrap(), &Communicator::single()).unwrap();
                    let (b_bra, b_ket) = (e_bra.bind(&hamiltonian).unwrap(), e_ket.bind(&hamiltonian).unwrap());
                    let local = b_bra.determinants().local_dimension();
                    let (mut d_bra, mut d_ket) = (vec![0.0; local], vec![0.0; local]);
                    let mut r = Matrix::<f64>::new(n, n);
                    reduced_triplet_density(&b_bra, &vectors[i].1, &b_ket, &vectors[j].1, &mut d_bra, &mut d_ket, &mut r.view_mut()).unwrap();
                    reduced[i * count + j] = Some(r);
                }
            }
            let so = so_hamiltonian(&states, &a, |i, j| reduced[i * count + j].as_ref().map(|r| r.view()));
            // Hermitian.
            for c in 0..so.cols() {
                for r in 0..so.rows() {
                    assert!((so.re()[(r, c)] - so.re()[(c, r)]).abs() < 1e-14 && (so.im()[(r, c)] + so.im()[(c, r)]).abs() < 1e-14);
                }
            }
            let (si, _) = so_states(&so);
            let fci = spin_orbital_fci(n, n_el as u32, core, &h, &eri, &a);
            assert_eq!(si.len(), fci.len(), "{n_el} electrons: the SO basis spans every determinant");
            for (k, (x, y)) in si.iter().zip(&fci).enumerate() {
                assert!((x - y).abs() < 1e-10, "{n_el} electrons, SO state {k}: SI {x} vs full CI {y}");
            }
            // The coupling is not trivial: the SO energies are not the spin-free ones.
            let mut spin_free: Vec<f64> = states.iter().flat_map(|s| std::iter::repeat_n(s.energy, s.two_s + 1)).collect();
            spin_free.sort_by(f64::total_cmp);
            assert!(si.iter().zip(&spin_free).any(|(x, y)| (x - y).abs() > 1e-4), "{n_el} electrons: SOC changed nothing");
        }
    }
}
