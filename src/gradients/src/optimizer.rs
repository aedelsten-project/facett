// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// A minimization in Cartesian coordinates: the step from the rational function model (A. Banerjee, N. Adams, J. Simons,
// R. Shepard, J. Phys. Chem. 89, 52 (1985)) restricted to a trust radius (E. Besalú, J. M. Bofill, Theor. Chem. Acc.
// 100, 265 (1998)), the Hessian from a model updated by BFGS (C. G. Broyden, IMA J. Appl. Math. 6, 76 (1970);
// R. Fletcher, Comput. J. 13, 317 (1970); D. Goldfarb, Math. Comp. 24, 23 (1970); D. F. Shanno, Math. Comp. 24, 647
// (1970)).
//
// The coordinates are the 3 n_centres Cartesians; the search runs in an orthonormal basis Q of the ones that move
// (`coordinate_space`: frozen components left out, a free molecule's rigid motions projected out), and so does the
// Hessian: the start's Q^T H Q, its eigenvalues raised to at least MIN_CURVATURE (a model has no curvature along what
// it leaves out, such as a rotation the environment alone hinders, and an update along a zero mode is singular). In
// the eigenbasis of the Hessian (eigenvalues h_i, gradient components g_i) the step is
//
//   s_i = -g_i / (h_i - nu)
//
// with nu the lowest eigenvalue of the augmented Hessian [[H, g], [g^T, 0]] (the rational function step); when that
// step is longer than the trust radius R, nu is lowered until |s| = R (the restricted step). The energy change the
// step predicts is the quadratic model's, g.s + s.H s / 2. The trust radius follows the ratio of the actual to the
// predicted change: a quarter of the step below 0.25, doubled (to MAX_TRUST_RADIUS) above 0.75 when the step reached
// it. A step that raises the energy by more than the energy criterion is taken back and tried again with a quarter of
// its length, until the radius reaches MIN_TRUST_RADIUS. The Hessian is updated after each accepted step with the step
// and the change of the gradient in Q, skipped when the curvature y.s is not positive: it stays positive definite.
//
// Converged when the gradient's largest and RMS element (over the moving coordinates), the next step's largest and RMS
// element and the energy change of the last step (at the first geometry, the change the next step predicts) are all
// below their thresholds; or when the four but the energy change are, the gradient's two at most 1/GRADIENT_MARGIN of
// theirs (the last step's energy change then belongs to a step larger than any still to come).

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math::{add_scaled_in_place, dot, norm};

use crate::frozen::FrozenCoordinates;
use crate::symmetry::{check_frozen, symmetric_projector, CentreOperation};

/// The trust radius never grows beyond this (bohr).
pub const MAX_TRUST_RADIUS: f64 = 1.0;
/// A rejected step's trust radius never shrinks below this (bohr).
pub const MIN_TRUST_RADIUS: f64 = 1e-3;

/// The least curvature of the start Hessian in the searched coordinates (Eh/bohr^2): the model Hessian's torsion
/// constant, the softest it has.
pub const MIN_CURVATURE: f64 = 0.005;

/// A geometry whose gradient is at most this fraction of the gradient thresholds, its step below the step ones, is
/// converged whatever its energy change.
pub const GRADIENT_MARGIN: f64 = 3.0;

/// The thresholds a converged geometry is below (Eh/bohr, bohr, Eh).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Convergence {
    /// The gradient's largest element (Eh/bohr).
    pub max_gradient: f64,
    /// The gradient's RMS element (Eh/bohr).
    pub rms_gradient: f64,
    /// The step's largest element (bohr).
    pub max_step: f64,
    /// The step's RMS element (bohr).
    pub rms_step: f64,
    /// The energy change of the last step (Eh).
    pub energy_change: f64,
}

impl Default for Convergence {
    fn default() -> Self {
        Convergence { max_gradient: 4.5e-4, rms_gradient: 3e-4, max_step: 1.8e-3, rms_step: 1.2e-3, energy_change: 1e-6 }
    }
}

/// An orthonormal basis of the coordinates that move, `(3 n_centres, k)`: the Cartesians not frozen, with the six
/// rigid motions about the centroid (five for a linear molecule) projected out when `project` (every centre moving),
/// and, with a point group (`symmetry` not empty), only the displacements every operation leaves unchanged. The three
/// projectors commute (the group maps the frozen set onto itself, `symmetry::check_frozen`, and fixes the centroid),
/// so their product is the projector onto the space wanted.
pub fn coordinate_space(frozen: &FrozenCoordinates, positions: &[[f64; 3]], project: bool, symmetry: &[CentreOperation]) -> Result<Matrix<f64>, String> {
    let n = 3 * frozen.n_centres();
    if positions.len() != frozen.n_centres() {
        return Err(format!("{} positions for {} centres", positions.len(), frozen.n_centres()));
    }
    let mut projector = Matrix::<f64>::new(n, n);
    for (centre, axis) in frozen.moving() {
        projector[(3 * centre + axis, 3 * centre + axis)] = 1.0;
    }
    if project {
        let rigid = rigid_motions(positions);
        for (j, column) in projector.iter_col_mut().enumerate() {
            for motion in rigid.iter_col() {
                add_scaled_in_place(column, motion, -motion[j]);
            }
        }
    }
    if !symmetry.is_empty() {
        check_frozen(symmetry, frozen)?;
        let product = symmetric_projector(symmetry, frozen.n_centres())?.matmul(&projector);
        for i in 0..n {
            for j in 0..n {
                projector[(i, j)] = 0.5 * (product[(i, j)] + product[(j, i)]);
            }
        }
    }
    let (values, vectors) = projector.eigenvectors();
    let first = values.iter().position(|&v| v > 0.5).unwrap_or(n);
    let mut space = Matrix::<f64>::new(n, n - first);
    for (column, vector) in space.iter_col_mut().zip(vectors.iter_col().skip(first)) {
        column.copy_from_slice(vector);
    }
    Ok(space)
}

/// The translations and the rotations about the centroid of `positions`, orthonormalized, `(3 n, m)` with m 6, or 5
/// for collinear positions (fewer for one or no centre).
pub fn rigid_motions(positions: &[[f64; 3]]) -> Matrix<f64> {
    let n = positions.len();
    let mut centroid = [0.0; 3];
    for p in positions {
        for (c, x) in centroid.iter_mut().zip(p) {
            *c += x / n.max(1) as f64;
        }
    }
    let mut candidates = Matrix::<f64>::new(3 * n, 6);
    for (motion, column) in candidates.iter_col_mut().enumerate() {
        for (p, xyz) in positions.iter().zip(column.as_chunks_mut::<3>().0) {
            let r = [p[0] - centroid[0], p[1] - centroid[1], p[2] - centroid[2]];
            match motion {
                0..=2 => xyz[motion] = 1.0,
                // The rotation about axis a: e_a x r.
                _ => {
                    let a = motion - 3;
                    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                    xyz[c] = r[b];
                    xyz[b] = -r[c];
                }
            }
        }
    }
    // Gram-Schmidt, a candidate dropped when what is left of it is below 1e-6 of the motions' scale.
    let scale = positions.iter().map(|p| p.iter().map(|x| x * x).sum::<f64>()).sum::<f64>().sqrt().max(1.0);
    let mut orthonormal = Matrix::<f64>::new(3 * n, 6);
    let mut kept = 0;
    let mut v = vec![0.0; 3 * n];
    for candidate in candidates.iter_col() {
        v.copy_from_slice(candidate);
        for _ in 0..2 {
            for u in orthonormal.iter_col().take(kept) {
                let overlap = dot(u, &v);
                add_scaled_in_place(&mut v, u, -overlap);
            }
        }
        let length = norm(&v);
        if length > 1e-6 * scale {
            for (o, x) in orthonormal.get_col_mut(kept).iter_mut().zip(&v) {
                *o = x / length;
            }
            kept += 1;
        }
    }
    let mut motions = Matrix::<f64>::new(3 * n, kept);
    for (column, kept_column) in motions.iter_col_mut().zip(orthonormal.iter_col()) {
        column.copy_from_slice(kept_column);
    }
    motions
}

/// The largest and the root-mean-square element of `values` over `count` coordinates.
fn max_and_rms(values: &[f64], count: usize) -> (f64, f64) {
    let largest = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    (largest, (dot(values, values) / count.max(1) as f64).sqrt())
}

/// One accepted geometry: positions (bohr), energy, gradient projected onto the moving coordinates.
struct Point {
    positions: Box<[f64]>,
    energy: f64,
    gradient: Box<[f64]>,
}

/// A step from the last accepted point: the displacement, the energy change it predicts.
struct Trial {
    step: Box<[f64]>,
    predicted: f64,
}

/// What a geometry's energy decides before its gradient is computed.
#[derive(Debug)]
pub enum Judgement {
    /// The geometry stays: compute its gradient and pass it to `Optimizer::accept`.
    Accept,
    /// The energy rose: the step is taken back, and these positions (a shorter step from the last accepted
    /// geometry) are tried instead.
    Retry { positions: Box<[f64]>, rise: f64, trust_radius: f64 },
}

/// The values a step is judged by, for the report.
#[derive(Debug, Clone, Copy)]
pub struct StepReport {
    /// The geometry's energy.
    pub energy: f64,
    /// The change from the last accepted geometry; `None` at the first.
    pub energy_change: Option<f64>,
    /// The gradient's largest element over the moving coordinates.
    pub max_gradient: f64,
    /// Its RMS element.
    pub rms_gradient: f64,
    /// The next step's largest element.
    pub max_step: f64,
    /// The next step's RMS element.
    pub rms_step: f64,
    /// The next step's length.
    pub step_length: f64,
    /// The trust radius the next step was made with.
    pub trust_radius: f64,
    /// The actual over the predicted energy change of the last step; `None` at the first geometry.
    pub ratio: Option<f64>,
    /// Whether the Hessian was updated with the last step (`None` at the first geometry).
    pub updated: Option<bool>,
    /// Which criteria are met: largest and RMS gradient, largest and RMS step, energy change.
    pub met: [bool; 5],
    /// Whether the gradient and the step criteria are met with the gradient at most 1/`GRADIENT_MARGIN` of its
    /// thresholds: converged whatever the energy change.
    pub gradient_well_below: bool,
}

impl StepReport {
    /// Whether every criterion is met, or the gradient is well below its thresholds.
    pub fn converged(&self) -> bool {
        self.met.iter().all(|&m| m) || self.gradient_well_below
    }
}

/// What to do after a gradient.
#[derive(Debug)]
pub enum Next {
    Converged(StepReport),
    Step { positions: Box<[f64]>, report: StepReport },
}

/// The optimizer's state between geometries: the coordinate space Q (`(3 n_centres, k)`), the Hessian in it (`k^2`),
/// the trust radius, the last accepted geometry and the step taken from it. Its matrices are of the moving coordinates
/// (k <= 3 n_centres) and its scratch is made once per geometry, beside that geometry's SCF and gradient.
pub struct Optimizer {
    convergence: Convergence,
    space: Matrix<f64>,
    hessian: Matrix<f64>,
    trust_radius: f64,
    /// The number of moving coordinates the RMS values are over.
    n_moving: usize,
    accepted: Option<Point>,
    trial: Option<Trial>,
}

impl Optimizer {
    /// From a start Hessian over all Cartesians, the coordinate space (`coordinate_space`) and the starting trust
    /// radius.
    pub fn new(hessian: Matrix<f64>, space: Matrix<f64>, n_moving: usize, trust_radius: f64, convergence: Convergence) -> Result<Optimizer, String> {
        if space.cols() == 0 {
            return Err("nothing moves: every coordinate is frozen".to_string());
        }
        if hessian.rows() != space.rows() || hessian.cols() != space.rows() {
            return Err(format!("a {} x {} Hessian for {} coordinates", hessian.rows(), hessian.cols(), space.rows()));
        }
        if hessian.get_data().iter().any(|v| !v.is_finite()) {
            return Err("the start Hessian has a value that is not finite".to_string());
        }
        let reduced = space.view_transposed().matmul(&hessian.matmul(&space));
        let (values, vectors) = reduced.eigenvectors();
        let mut scaled = vectors.clone();
        for (column, &value) in scaled.iter_col_mut().zip(values.iter()) {
            column.iter_mut().for_each(|x| *x *= value.max(MIN_CURVATURE));
        }
        let hessian = scaled.matmul(&vectors.view_transposed());
        Ok(Optimizer { convergence, space, hessian, trust_radius: trust_radius.clamp(MIN_TRUST_RADIUS, MAX_TRUST_RADIUS), n_moving, accepted: None, trial: None })
    }

    /// `Q Q^T v`: `v` projected onto the moving coordinates.
    fn project(&self, v: &[f64]) -> Box<[f64]> {
        let reduced = self.space.view_transposed().matvec(v);
        self.space.matvec(&*reduced)
    }

    /// The restricted rational function step at `gradient` (projected) with the current Hessian and trust radius, and
    /// the energy change it predicts.
    fn step(&self, gradient: &[f64]) -> Trial {
        let gq = self.space.view_transposed().matvec(gradient);
        let (h, u) = self.hessian.eigenvectors();
        let g = u.view_transposed().matvec(&*gq);
        let k = h.len();
        // The augmented Hessian in the eigenbasis: its lowest eigenvalue is the rational function step's nu.
        let mut augmented = Matrix::<f64>::new(k + 1, k + 1);
        for (i, (&hi, &gi)) in h.iter().zip(g.iter()).enumerate() {
            augmented[(i, i)] = hi;
            augmented[(i, k)] = gi;
            augmented[(k, i)] = gi;
        }
        let lowest = augmented.eigenvalues()[0];
        let length = |nu: f64| h.iter().zip(g.iter()).map(|(hi, gi)| (gi / (hi - nu)).powi(2)).sum::<f64>().sqrt();
        // Strictly below the lowest curvature, where the step's length rises monotonically with nu.
        let ceiling = lowest.min(h[0] - 1e-12 * (1.0 + h[0].abs()));
        let nu = if length(ceiling) <= self.trust_radius {
            ceiling
        } else {
            // At h_0 - |g| / R every component is within R |g_i| / |g|, so the step is within R.
            let (mut low, mut high) = (h[0] - norm(&g) / self.trust_radius, ceiling);
            for _ in 0..200 {
                let middle = 0.5 * (low + high);
                if length(middle) > self.trust_radius {
                    high = middle;
                } else {
                    low = middle;
                }
                if high - low <= 1e-14 * (1.0 + middle.abs()) {
                    break;
                }
            }
            low
        };
        let s: Box<[f64]> = h.iter().zip(g.iter()).map(|(hi, gi)| -gi / (hi - nu)).collect();
        let predicted = dot(&g, &s) + 0.5 * h.iter().zip(s.iter()).map(|(hi, si)| hi * si * si).sum::<f64>();
        let step = self.space.matmul(&u).matvec(&*s);
        Trial { step, predicted }
    }

    /// The energy at the geometry of the last step. At the first geometry, and once the trust radius is at its least,
    /// it is accepted; a rise beyond the energy criterion is a retry from the last accepted geometry.
    pub fn judge(&mut self, energy: f64) -> Judgement {
        let (Some(point), Some(trial)) = (self.accepted.as_ref(), self.trial.as_ref()) else {
            return Judgement::Accept;
        };
        let rise = energy - point.energy;
        if rise <= self.convergence.energy_change || self.trust_radius <= MIN_TRUST_RADIUS {
            return Judgement::Accept;
        }
        self.trust_radius = (0.25 * norm(&trial.step)).max(MIN_TRUST_RADIUS);
        let retry = self.step(&point.gradient);
        let mut positions = point.positions.clone();
        add_scaled_in_place(&mut positions, &retry.step, 1.0);
        self.trial = Some(retry);
        Judgement::Retry { positions, rise, trust_radius: self.trust_radius }
    }

    /// The gradient at the geometry `judge` accepted: the Hessian updated with the last step, the trust radius with its
    /// ratio, the next step made, and the criteria checked.
    pub fn accept(&mut self, positions: &[f64], energy: f64, gradient: &[f64]) -> Next {
        let gradient = self.project(gradient);
        let (mut ratio, mut updated, mut energy_change) = (None, None, None);
        if let (Some(point), Some(trial)) = (self.accepted.take(), self.trial.take()) {
            let change = energy - point.energy;
            energy_change = Some(change);
            let length = norm(&trial.step);
            // Below the energy criterion both changes are noise.
            if change.abs() > self.convergence.energy_change || trial.predicted.abs() > self.convergence.energy_change {
                let r = change / trial.predicted;
                ratio = Some(r);
                if r < 0.25 {
                    self.trust_radius = (0.25 * length).max(MIN_TRUST_RADIUS);
                } else if r > 0.75 && length > 0.8 * self.trust_radius {
                    self.trust_radius = (2.0 * self.trust_radius).min(MAX_TRUST_RADIUS);
                }
            }
            let mut s: Box<[f64]> = positions.into();
            add_scaled_in_place(&mut s, &point.positions, -1.0);
            let mut y = gradient.clone();
            add_scaled_in_place(&mut y, &point.gradient, -1.0);
            let (s, y) = (self.space.view_transposed().matvec(&*s), self.space.view_transposed().matvec(&*y));
            updated = Some(self.bfgs(&s, &y));
        }
        let trial = self.step(&gradient);
        let (max_gradient, rms_gradient) = max_and_rms(&gradient, self.n_moving);
        let (max_step, rms_step) = max_and_rms(&trial.step, self.n_moving);
        let c = &self.convergence;
        let met = [
            max_gradient < c.max_gradient,
            rms_gradient < c.rms_gradient,
            max_step < c.max_step,
            rms_step < c.rms_step,
            energy_change.unwrap_or(trial.predicted).abs() < c.energy_change,
        ];
        let gradient_well_below =
            met[..4].iter().all(|&m| m) && max_gradient * GRADIENT_MARGIN < c.max_gradient && rms_gradient * GRADIENT_MARGIN < c.rms_gradient;
        let report = StepReport {
            energy,
            energy_change,
            max_gradient,
            rms_gradient,
            max_step,
            rms_step,
            step_length: norm(&trial.step),
            trust_radius: self.trust_radius,
            ratio,
            updated,
            met,
            gradient_well_below,
        };
        let mut next = positions.to_vec().into_boxed_slice();
        add_scaled_in_place(&mut next, &trial.step, 1.0);
        self.accepted = Some(Point { positions: positions.into(), energy, gradient });
        if report.converged() {
            return Next::Converged(report);
        }
        self.trial = Some(trial);
        Next::Step { positions: next, report }
    }

    /// The BFGS update `H + y y^T / (y.s) - (H s)(H s)^T / (s.H s)` with the step and the gradient's change in Q;
    /// skipped (false) when either denominator is not positive.
    fn bfgs(&mut self, s: &[f64], y: &[f64]) -> bool {
        let hs = self.hessian.matvec(s);
        let (ys, shs) = (dot(y, s), dot(s, &hs));
        if ys <= 0.0 || shs <= 0.0 {
            return false;
        }
        for (column, (&y_j, &hs_j)) in self.hessian.iter_col_mut().zip(y.iter().zip(hs.iter())) {
            add_scaled_in_place(column, y, y_j / ys);
            add_scaled_in_place(column, &hs, -hs_j / shs);
        }
        true
    }

    /// The current trust radius (bohr).
    pub fn trust_radius(&self) -> f64 {
        self.trust_radius
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frozen::FrozenSpec;

    /// A Morse triatomic: every pair bound by D (1 - exp(-a (r - r0)))^2.
    fn morse(positions: &[f64]) -> (f64, Box<[f64]>) {
        let (d, a, r0) = (0.2, 1.1, 1.8);
        let mut energy = 0.0;
        let mut gradient = vec![0.0; positions.len()].into_boxed_slice();
        let n = positions.len() / 3;
        for i in 0..n {
            for j in i + 1..n {
                let diff: [f64; 3] = std::array::from_fn(|k| positions[3 * i + k] - positions[3 * j + k]);
                let r = diff.iter().map(|x| x * x).sum::<f64>().sqrt();
                let e = (-a * (r - r0)).exp();
                energy += d * (1.0 - e).powi(2);
                let de_dr = 2.0 * d * (1.0 - e) * a * e;
                for k in 0..3 {
                    gradient[3 * i + k] += de_dr * diff[k] / r;
                    gradient[3 * j + k] -= de_dr * diff[k] / r;
                }
            }
        }
        (energy, gradient)
    }

    fn optimize(start: &[[f64; 3]], frozen: &str, project: bool, max_steps: usize) -> (Box<[f64]>, usize) {
        let frozen = FrozenSpec::parse(frozen).unwrap().resolve(&vec![true; start.len()]).unwrap();
        let space = coordinate_space(&frozen, start, project, &[]).unwrap();
        let atoms: Vec<_> = start.iter().enumerate().map(|(centre, &position)| crate::model_hessian::ModelAtom { atomic_number: 8, position, centre: Some(centre) }).collect();
        let hessian = crate::model_hessian::lindh(&atoms, start.len());
        let mut optimizer = Optimizer::new(hessian, space, frozen.n_moving(), 0.3, Convergence::default()).unwrap();
        let mut positions: Box<[f64]> = start.iter().flatten().copied().collect();
        for step in 0..max_steps {
            loop {
                let (energy, _) = morse(&positions);
                match optimizer.judge(energy) {
                    Judgement::Accept => break,
                    Judgement::Retry { positions: retry, .. } => positions = retry,
                }
            }
            let (energy, gradient) = morse(&positions);
            match optimizer.accept(&positions, energy, &gradient) {
                Next::Converged(_) => return (positions, step),
                Next::Step { positions: next, .. } => positions = next,
            }
        }
        panic!("not converged in {max_steps} steps");
    }

    fn distance(p: &[f64], i: usize, j: usize) -> f64 {
        (0..3).map(|k| (p[3 * i + k] - p[3 * j + k]).powi(2)).sum::<f64>().sqrt()
    }

    #[test]
    fn a_distorted_morse_triangle_goes_to_the_equilateral_one() {
        let start = [[0.0, 0.0, 0.0], [2.6, 0.2, 0.1], [0.4, 1.3, -0.3]];
        let (end, steps) = optimize(&start, "", true, 50);
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            assert!((distance(&end, i, j) - 1.8).abs() < 2e-3, "r{i}{j} = {}", distance(&end, i, j));
        }
        // The rigid motions were projected out: the centroid did not move.
        for k in 0..3 {
            let before: f64 = start.iter().map(|p| p[k]).sum();
            let after: f64 = (0..3).map(|i| end[3 * i + k]).sum();
            assert!((before - after).abs() < 1e-10);
        }
        assert!(steps < 20, "{steps} steps");
    }

    #[test]
    fn frozen_components_stay_put() {
        let start = [[0.0, 0.0, 0.0], [2.6, 0.2, 0.1], [0.4, 1.3, -0.3]];
        let (end, _) = optimize(&start, "0, 1z", false, 80);
        assert_eq!(&end[..3], &[0.0, 0.0, 0.0]);
        assert_eq!(end[5], 0.1);
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            assert!((distance(&end, i, j) - 1.8).abs() < 2e-3, "r{i}{j} = {}", distance(&end, i, j));
        }
    }

    /// Far from the minimum the first step is held to the trust radius.
    #[test]
    fn a_long_step_is_restricted_to_the_trust_radius() {
        let start = [[0.0, 0.0, 0.0], [4.5, 0.0, 0.0], [0.0, 4.0, 0.0]];
        let frozen = FrozenSpec::default().resolve(&[true; 3]).unwrap();
        let space = coordinate_space(&frozen, &start, true, &[]).unwrap();
        assert_eq!(space.cols(), 3);
        let mut identity = Matrix::<f64>::new(9, 9);
        for k in 0..9 {
            identity[(k, k)] = 0.01;
        }
        let mut optimizer = Optimizer::new(identity, space, 9, 0.3, Convergence::default()).unwrap();
        let positions: Box<[f64]> = start.iter().flatten().copied().collect();
        let (energy, gradient) = morse(&positions);
        assert!(matches!(optimizer.judge(energy), Judgement::Accept));
        let Next::Step { report, .. } = optimizer.accept(&positions, energy, &gradient) else { panic!("converged at the start") };
        assert!((report.step_length - 0.3).abs() < 1e-9, "{}", report.step_length);
    }

    #[test]
    fn a_linear_molecule_has_five_rigid_motions() {
        assert_eq!(rigid_motions(&[[0.0, 0.0, -1.0], [0.0, 0.0, 0.5], [0.0, 0.0, 2.0]]).cols(), 5);
        assert_eq!(rigid_motions(&[[0.0, 0.0, -1.0], [0.0, 0.3, 0.5], [0.0, 0.0, 2.0]]).cols(), 6);
        let r = rigid_motions(&[[0.1, 0.0, -1.0], [0.0, 0.3, 0.5], [0.4, 0.0, 2.0]]);
        let overlap = r.view_transposed().matmul(&r);
        for (j, column) in overlap.iter_col().enumerate() {
            for (i, value) in column.iter().enumerate() {
                assert!((value - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn everything_frozen_is_an_error() {
        let frozen = FrozenSpec::parse("0-1").unwrap().resolve(&[true; 2]).unwrap();
        let space = coordinate_space(&frozen, &[[0.0; 3], [1.0, 0.0, 0.0]], false, &[]).unwrap();
        assert!(Optimizer::new(Matrix::new(6, 6), space, 0, 0.3, Convergence::default()).is_err());
    }
}
