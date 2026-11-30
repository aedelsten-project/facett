// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The molecular integration grid: an atomic grid (atomic_grid.rs) on every grid centre, each point's weight multiplied
// by its centre's share of Becke's fuzzy-cell partition (A. D. Becke, J. Chem. Phys. 88, 2547 (1988)), with the
// atomic size adjustment of the paper's appendix from the Bragg-Slater radii. The cell function is taken as exactly 0
// or 1 where it is within 1.3e-14 of it, so that most pairs of centres leave a point's weight unchanged and give it
// no derivative.
//
// The weights' derivatives with respect to the centres, the points moving with their own centre (B. G. Johnson,
// P. M. W. Gill, J. A. Pople, J. Chem. Phys. 98, 5612 (1993)): with P_B = prod_{C != B} s(nu_BC), the share
// w_A = P_A / Z, Z = sum_B P_B and q_B = P_B / Z,
//
//   dw_A/dR_D = w_A sum_B (delta_AB - q_B) d ln P_B / dR_D,
//   d ln P_B / dR_D = sum_{C != B} s'(nu_BC) / s(nu_BC) (1 - 2 a_BC mu_BC) d mu_BC / dR_D,
//
// mu_BC = (r_B - r_C) / R_BC, r_B the point's distance from B, with r = R_A + t: d mu_BC / dR_D has terms for D = A,
// B and C only.

use aedelsten::arrays::matrix::{Matrix, MatrixTrait, MatrixTraitMut};
use aedelsten::arrays::vector_math::distance;
use aedelsten::{AedelstenContext, AtomKind, CentreGeometry};

use instrumentation::{cite, Citation};

use crate::atomic_grid::{atomic_grid, treutler_ahlrichs_xi, AtomicGrid};
use crate::grid::GridSpec;

const GRID_TOPIC: &str = "DFT integration grid";

static BECKE_1988: Citation = Citation {
    authors: "A. D. Becke",
    title: "A multicenter numerical integration scheme for polyatomic molecules",
    journal: "J. Chem. Phys.",
    volume: "88",
    pages: "2547-2553",
    year: 1988,
    doi: "10.1063/1.454033",
};

static TREUTLER_AHLRICHS_1995: Citation = Citation {
    authors: "O. Treutler, R. Ahlrichs",
    title: "Efficient molecular numerical integration schemes",
    journal: "J. Chem. Phys.",
    volume: "102",
    pages: "346-354",
    year: 1995,
    doi: "10.1063/1.469408",
};

static LEBEDEV_LAIKOV_1999: Citation = Citation {
    authors: "V. I. Lebedev, D. N. Laikov",
    title: "A quadrature formula for the sphere of the 131st algebraic order of accuracy",
    journal: "Dokl. Math.",
    volume: "59",
    pages: "477-481",
    year: 1999,
    doi: "",
};

static JOHNSON_GILL_POPLE_1993: Citation = Citation {
    authors: "B. G. Johnson, P. M. W. Gill, J. A. Pople",
    title: "The performance of a family of density functional methods",
    journal: "J. Chem. Phys.",
    volume: "98",
    pages: "5612-5626",
    year: 1993,
    doi: "10.1063/1.464906",
};

/// The topic of the exchange-correlation part of nuclear gradients.
const GRADIENT_TOPIC: &str = "Nuclear gradients";

/// The exchange-correlation gradient with the grid's weights differentiated.
pub(crate) fn cite_weight_derivatives() {
    cite(GRADIENT_TOPIC, &JOHNSON_GILL_POPLE_1993);
}

/// The grid's points (3 x n, bohr), their atomic quadrature weights and Becke's partition. Built once per geometry; n
/// is the sum of the atomic grids' sizes. The partitioned weights are evaluated for the points a caller asks for
/// (`weights`): each costs a product over the pairs of centres, so a rank evaluates only its own.
pub struct MolecularGrid {
    /// 3 x n, bohr.
    pub points: Matrix<f64>,
    /// Each point's weight in its centre's atomic grid.
    atomic_weights: Box<[f64]>,
    /// The first point of every centre's atomic grid, and the number of points last.
    starts: Box<[usize]>,
    partition: BeckePartition,
}

impl MolecularGrid {
    /// The grid on the context's centres: atoms and ghost atoms, not the orthogonality functions of an embedding AIMP.
    pub fn from_context(ctx: &AedelstenContext, spec: GridSpec) -> Result<Self, String> {
        let mut geometry = vec![CentreGeometry { atomic_number: 0, position: [0.0; 3], kind: AtomKind::Real }; ctx.get_n_centres()];
        ctx.get_centre_geometry(&mut geometry).map_err(|e| format!("the grid's centres: {e}"))?;
        let (positions, atomic_numbers): (Vec<[f64; 3]>, Vec<u8>) = geometry
            .iter()
            .filter(|c| c.kind != AtomKind::OrthogonalityGhost)
            .map(|c| (c.position, c.atomic_number))
            .unzip();
        Self::new(&positions, &atomic_numbers, spec)
    }

    /// The grid `spec` on centres at `positions` (bohr) of elements `atomic_numbers`, the centres' grids in this order.
    pub fn new(positions: &[[f64; 3]], atomic_numbers: &[u8], spec: GridSpec) -> Result<Self, String> {
        // One atomic grid per element, shared by its atoms.
        let mut templates: Vec<(u8, AtomicGrid)> = Vec::new();
        for &z in atomic_numbers {
            if !templates.iter().any(|(t, _)| *t == z) {
                let (n_radial, n_angular) = spec.sizes.of(z);
                templates.push((z, atomic_grid(n_radial, treutler_ahlrichs_xi(z)?, n_angular, spec.pruning)?));
            }
        }
        let template_of = |z: u8| &templates.iter().find(|(t, _)| *t == z).expect("one template per element").1;
        let starts: Box<[usize]> = std::iter::once(0)
            .chain(atomic_numbers.iter().scan(0, |end, &z| {
                *end += template_of(z).weights.len();
                Some(*end)
            }))
            .collect();
        let n_points = starts[atomic_numbers.len()];

        let mut points = Matrix::<f64>::new(3, n_points);
        let mut atomic_weights = vec![0.0; n_points].into_boxed_slice();
        let mut columns = points.iter_col_mut().zip(atomic_weights.iter_mut());
        for (centre, &z) in positions.iter().zip(atomic_numbers) {
            let template = template_of(z);
            for ((t_point, t_weight), (point, weight)) in template.points.iter_col().zip(template.weights.iter()).zip(columns.by_ref()) {
                for (p, (t, c)) in point.iter_mut().zip(t_point.iter().zip(centre)) {
                    *p = t + c;
                }
                *weight = *t_weight;
            }
        }
        for entry in [&TREUTLER_AHLRICHS_1995, &LEBEDEV_LAIKOV_1999, &BECKE_1988] {
            cite(GRID_TOPIC, entry);
        }
        Ok(MolecularGrid { points, atomic_weights, starts, partition: BeckePartition::new(positions, atomic_numbers) })
    }

    /// The number of points.
    pub fn n_points(&self) -> usize {
        self.atomic_weights.len()
    }

    /// The number of centres.
    pub fn n_centres(&self) -> usize {
        self.starts.len() - 1
    }

    /// The centre whose atomic grid point `g` belongs to.
    pub fn owner(&self, g: usize) -> usize {
        self.starts.partition_point(|&s| s <= g) - 1
    }

    /// The weight of point `g` and its derivatives with respect to every centre's position into `gradient` (3 x
    /// n_centres, column-major, overwritten), the point moving with its owner. `scratch` holds `5 n_centres` values.
    pub fn weight_gradient(&self, g: usize, gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        let owner = self.owner(g);
        let share = self.partition.share_gradient(self.points.get_col(g), owner, gradient, scratch);
        let w = self.atomic_weights[g];
        aedelsten::arrays::vector_math::scale_in_place(gradient, w);
        w * share
    }

    /// The weights of the points `indices` (columns of `points`) into `out`: the atomic weight times the share of the
    /// point's centre.
    pub fn weights(&self, indices: &[usize], out: &mut [f64]) {
        let n_centres = self.starts.len() - 1;
        let (mut distances, mut cells) = (vec![0.0; n_centres], vec![0.0; n_centres]);
        for (w, &g) in out.iter_mut().zip(indices) {
            let owner = self.owner(g);
            *w = self.atomic_weights[g] * self.partition.share(self.points.get_col(g), owner, &mut distances, &mut cells);
        }
    }
}

/// Becke's partition of space into fuzzy cells around the centres.
struct BeckePartition {
    positions: Box<[[f64; 3]]>,
    /// 1 / R_AB between centres A and B (n x n; the diagonal unused).
    inverse_separation: Matrix<f64>,
    /// The size adjustment a_AB (n x n, antisymmetric): Becke's eq. (A6) with chi = R_A / R_B from the Bragg-Slater
    /// radii, kept within [-1/2, 1/2] (eq. (A4)).
    size_adjustment: Matrix<f64>,
}

impl BeckePartition {
    fn new(positions: &[[f64; 3]], atomic_numbers: &[u8]) -> Self {
        let n = positions.len();
        let mut inverse_separation = Matrix::<f64>::new(n, n);
        let mut size_adjustment = Matrix::<f64>::new(n, n);
        for ((sep_col, adj_col), (b, &z_b)) in
            inverse_separation.iter_col_mut().zip(size_adjustment.iter_col_mut()).zip(positions.iter().zip(atomic_numbers))
        {
            let r_b = constants::BRAGG_RADII[z_b as usize];
            for ((sep, adj), (a, &z_a)) in sep_col.iter_mut().zip(adj_col.iter_mut()).zip(positions.iter().zip(atomic_numbers)) {
                if a == b {
                    continue;
                }
                *sep = 1.0 / distance(a, b);
                // u = (chi - 1) / (chi + 1), a = u / (u^2 - 1) = (1 / chi - chi) / 4.
                let chi = constants::BRAGG_RADII[z_a as usize] / r_b;
                *adj = (0.25 * (1.0 / chi - chi)).clamp(-0.5, 0.5);
            }
        }
        BeckePartition { positions: positions.into(), inverse_separation, size_adjustment }
    }

    /// The share w_owner(r) = P_owner(r) / sum_B P_B(r) of the point r, P_A = prod_{B != A} s(nu_AB) (eqs. (13), (21)
    /// and (22)); `distances` and `cells` are scratch of one value per centre.
    fn share(&self, point: &[f64], owner: usize, distances: &mut [f64], cells: &mut [f64]) -> f64 {
        for (d, centre) in distances.iter_mut().zip(&self.positions) {
            *d = distance(point, centre);
        }
        cells.fill(1.0);
        // Each pair once: s(nu_BA) = 1 - s(nu_AB), since mu and a are antisymmetric.
        for (b, (sep_col, adj_col)) in self.inverse_separation.iter_col().zip(self.size_adjustment.iter_col()).enumerate() {
            let (head, tail) = cells.split_at_mut(b + 1);
            let cell_b = &mut head[b];
            let d_b = distances[b];
            for (cell_a, ((d_a, sep), adj)) in
                tail.iter_mut().zip(distances[b + 1..].iter().zip(&sep_col[b + 1..]).zip(&adj_col[b + 1..]))
            {
                let mu = (d_a - d_b) * sep;
                let nu = mu + adj * (1.0 - mu * mu);
                *cell_a *= cell(nu).0;
                *cell_b *= cell(-nu).0;
            }
        }
        cells[owner] / cells.iter().sum::<f64>()
    }

    /// The share of the point r (a point of `owner`'s grid) and its derivatives with respect to every centre's
    /// position into `gradient` (3 x n, overwritten); `scratch` holds `5 n` values.
    fn share_gradient(&self, point: &[f64], owner: usize, gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        let n = self.positions.len();
        let (distances, rest) = scratch.split_at_mut(n);
        let (units, cells) = rest.split_at_mut(3 * n);
        let cells = &mut cells[..n];
        gradient.fill(0.0);
        for ((d, unit), centre) in distances.iter_mut().zip(units.chunks_exact_mut(3)).zip(&self.positions) {
            *d = distance(point, centre);
            for (u, (p, c)) in unit.iter_mut().zip(point.iter().zip(centre)) {
                *u = if *d > 0.0 { (p - c) / *d } else { 0.0 };
            }
        }
        cells.fill(1.0);
        for (b, sep_col) in self.inverse_separation.iter_col().enumerate() {
            let adj_col = self.size_adjustment.get_col(b);
            for a in b + 1..n {
                let mu = (distances[a] - distances[b]) * sep_col[a];
                let nu = mu + adj_col[a] * (1.0 - mu * mu);
                cells[a] *= cell(nu).0;
                cells[b] *= cell(-nu).0;
            }
        }
        let z: f64 = cells.iter().sum();
        let share = cells[owner] / z;
        if share == 0.0 {
            return 0.0;
        }
        // Each pair (a, b) once: d ln P_a gets s'(nu)/s(nu) dnu, d ln P_b gets -s'(nu)/s(-nu) dnu, nu = nu_ab.
        let weight = |c: usize| if c == owner { 1.0 } else { 0.0 } - cells[c] / z;
        for (b, sep_col) in self.inverse_separation.iter_col().enumerate() {
            let adj_col = self.size_adjustment.get_col(b);
            for a in b + 1..n {
                let inverse = sep_col[a];
                let mu = (distances[a] - distances[b]) * inverse;
                let nu = mu + adj_col[a] * (1.0 - mu * mu);
                let (s_ab, ds) = cell(nu);
                if ds == 0.0 {
                    continue;
                }
                let s_ba = cell(-nu).0;
                let factor = share * (weight(a) / s_ab - weight(b) / s_ba) * ds * (1.0 - 2.0 * adj_col[a] * mu);
                // d mu_ab / dR_D: (u_a - u_b) / R for the owner, -(u_a + mu e_ab) / R for a, (u_b + mu e_ab) / R
                // for b, e_ab the unit vector from b to a.
                for k in 0..3 {
                    let (u_a, u_b) = (units[3 * a + k], units[3 * b + k]);
                    let e_ab = (self.positions[a][k] - self.positions[b][k]) * inverse;
                    let scaled = factor * inverse;
                    gradient[3 * owner + k] += scaled * (u_a - u_b);
                    gradient[3 * a + k] -= scaled * (u_a + mu * e_ab);
                    gradient[3 * b + k] += scaled * (u_b + mu * e_ab);
                }
            }
        }
        share
    }
}

/// Where Becke's cell function is taken as exactly 0 (nu above) or 1 (nu below minus it): within 1.3e-14 of them.
const CELL_CUTOFF: f64 = 0.986;

/// Becke's cell function s(nu) = (1 - f_3(nu)) / 2, f_3 the polynomial p(x) = 3x/2 - x^3/2 iterated three times
/// (eqs. (19) and (20)), and its derivative. Evaluated through g_k = 1 - f_k, g_(k+1) = g_k^2 (3 - g_k) / 2, which
/// keeps its relative accuracy where s is small.
fn cell(nu: f64) -> (f64, f64) {
    if nu >= CELL_CUTOFF {
        return (0.0, 0.0);
    }
    if nu <= -CELL_CUTOFF {
        return (1.0, 0.0);
    }
    let next = |g: f64| 0.5 * g * g * (3.0 - g);
    let g1 = next(1.0 - nu);
    let g2 = next(g1);
    let g3 = next(g2);
    // p'(x) = 3 (1 - x^2) / 2 with x = 1 - g: 3 g (2 - g) / 2.
    let slope = |g: f64| 1.5 * g * (2.0 - g);
    (0.5 * g3, -0.5 * slope(g2) * slope(g1) * slope(1.0 - nu))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic_grid::Pruning;
    use crate::grid::GridSizes;

    fn fixed(n_radial: usize, n_angular: usize, pruning: Pruning) -> GridSpec {
        GridSpec { sizes: GridSizes::Fixed { n_radial, n_angular }, pruning }
    }

    /// sum_g w_g sum_k exp(-a |r_g - c_k|^2).
    fn integrate(points: &Matrix<f64>, weights: &[f64], a: f64, centres: &[[f64; 3]]) -> f64 {
        points
            .iter_col()
            .zip(weights)
            .map(|(p, w)| w * centres.iter().map(|c| (-a * distance(p, c).powi(2)).exp()).sum::<f64>())
            .sum()
    }

    /// Every point's weight.
    fn all_weights(grid: &MolecularGrid) -> Vec<f64> {
        let indices: Vec<usize> = (0..grid.n_points()).collect();
        let mut weights = vec![0.0; indices.len()];
        grid.weights(&indices, &mut weights);
        weights
    }

    /// Water, and LiH for a large size adjustment.
    const MOLECULES: [(&[[f64; 3]], &[u8]); 2] = [
        (&[[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867], [0.0, -1.4309, -0.8867]], &[8, 1, 1]),
        (&[[0.0, 0.0, 0.0], [0.0, 0.0, 3.015]], &[3, 1]),
    ];

    /// The unpruned grids of water and LiH against recorded integrals of Gaussians (tight and diffuse ones on the
    /// atoms, one between the first two): the same grid (75 Treutler-Ahlrichs shells of 302 Lebedev-Laikov points,
    /// Becke's partition with the size adjustment) from an independent implementation.
    #[test]
    fn the_unpruned_grid_reproduces_recorded_integrals() {
        let recorded: [[f64; 4]; 2] = [
            [1.67050866803033771e-2, 1.67049846585705701e1, 1.49414267956107687e3, 1.96870122940010983e0],
            [1.11366567059397337e-2, 1.11366626319487683e1, 9.96094634163754449e2, 1.96870121414660959e0],
        ];
        for ((positions, atomic_numbers), expected) in MOLECULES.into_iter().zip(recorded) {
            let grid = MolecularGrid::new(positions, atomic_numbers, fixed(75, 302, Pruning::None)).unwrap();
            assert_eq!(grid.n_points(), positions.len() * 75 * 302);
            let weights = all_weights(&grid);
            let midpoint = [0, 1, 2].map(|d| 0.5 * (positions[0][d] + positions[1][d]));
            for ((a, centres), expected) in [(100.0, positions), (1.0, positions), (0.05, positions), (2.0, &[midpoint][..])].into_iter().zip(expected) {
                let value = integrate(&grid.points, &weights, a, centres);
                assert!((value - expected).abs() < 1e-12 * expected.abs().max(1.0), "{atomic_numbers:?}, a = {a}: {value} against {expected}");
            }
        }
    }

    /// Gaussians integrate to pi^(3/2) a^(-3/2) each, to the grid's accuracy (worst on LiH at a = 3: 6.5e-6 unpruned,
    /// 3.4e-5 pruned).
    #[test]
    fn the_grid_integrates_gaussians_on_every_atom() {
        for (positions, atomic_numbers) in MOLECULES {
            for (pruning, tolerance) in [(Pruning::None, 1e-5), (Pruning::TreutlerAhlrichs, 1e-4)] {
                let grid = MolecularGrid::new(positions, atomic_numbers, fixed(75, 302, pruning)).unwrap();
                let weights = all_weights(&grid);
                for a in [0.3, 3.0, 300.0] {
                    let exact = positions.len() as f64 * (std::f64::consts::PI / a).powf(1.5);
                    let value = integrate(&grid.points, &weights, a, positions);
                    assert!((value / exact - 1.0).abs() < tolerance, "{atomic_numbers:?}, {pruning:?}, a = {a}: {value} against {exact}");
                }
            }
        }
    }

    #[test]
    fn a_grid_cites_its_quadratures_and_partition() {
        let (positions, atomic_numbers) = MOLECULES[1];
        MolecularGrid::new(positions, atomic_numbers, fixed(20, 26, Pruning::None)).unwrap();
        let cited = instrumentation::citations();
        for entry in [&TREUTLER_AHLRICHS_1995, &LEBEDEV_LAIKOV_1999, &BECKE_1988] {
            let found = cited.iter().any(|r| {
                matches!(r.reference, instrumentation::Reference::Entry(c) if std::ptr::eq(c, entry)) && r.topics.iter().any(|t| t == GRID_TOPIC)
            });
            assert!(found, "{} not cited", entry.title);
        }
    }

    /// The share's derivatives against central differences, the point moving with its owner, for water and LiH (a
    /// large size adjustment) and points near and far from the centres; their sum over the centres is zero (a common
    /// translation moves nothing relative to anything).
    #[test]
    fn the_share_derivatives_match_finite_differences() {
        let offsets = [[0.1, 0.2, 0.3], [0.4, -0.9, 0.2], [-1.1, 0.3, 0.6], [0.0, 0.0, 1.6], [0.7, 0.7, -0.7]];
        for (positions, atomic_numbers) in MOLECULES {
            let n = positions.len();
            let (mut distances, mut cells) = (vec![0.0; n], vec![0.0; n]);
            let mut scratch = vec![0.0; 5 * n];
            let mut gradient = vec![0.0; 3 * n];
            for owner in 0..n {
                for offset in offsets {
                    let point: Vec<f64> = (0..3).map(|k| positions[owner][k] + offset[k]).collect();
                    let partition = BeckePartition::new(positions, atomic_numbers);
                    let share = partition.share_gradient(&point, owner, &mut gradient, &mut scratch);
                    assert_eq!(share, partition.share(&point, owner, &mut distances, &mut cells));
                    for k in 0..3 {
                        let sum: f64 = (0..n).map(|d| gradient[3 * d + k]).sum();
                        assert!(sum.abs() < 1e-13, "{atomic_numbers:?}: the derivatives sum to {sum}");
                    }
                    let h = 1e-5;
                    for d in 0..n {
                        for k in 0..3 {
                            let shifted = |step: f64| {
                                let mut moved = positions.to_vec();
                                moved[d][k] += step;
                                let mut p = point.clone();
                                if d == owner {
                                    p[k] += step;
                                }
                                BeckePartition::new(&moved, atomic_numbers).share(&p, owner, &mut vec![0.0; n], &mut vec![0.0; n])
                            };
                            let difference = (shifted(h) - shifted(-h)) / (2.0 * h);
                            let analytic = gradient[3 * d + k];
                            assert!((analytic - difference).abs() < 1e-8, "{atomic_numbers:?}, owner {owner}, {offset:?}, centre {d}, axis {k}: {analytic} against {difference}");
                        }
                    }
                }
            }
        }
    }

    /// The cell function and its derivative: s(nu) + s(-nu) = 1, the slope against central differences, exactly 0 and
    /// 1 beyond the cutoff and continuous there to 1.3e-14.
    #[test]
    fn the_cell_function_and_its_slope() {
        for nu in [-0.98, -0.7, -0.2, 0.0, 0.3, 0.6, 0.9, 0.985] {
            let (s, ds) = cell(nu);
            assert!((s + cell(-nu).0 - 1.0).abs() < 1e-15, "{nu}");
            let h = 1e-6;
            let difference = (cell(nu + h).0 - cell(nu - h).0) / (2.0 * h);
            assert!((ds - difference).abs() < 1e-8, "{nu}: {ds} against {difference}");
        }
        assert_eq!(cell(CELL_CUTOFF), (0.0, 0.0));
        assert_eq!(cell(-CELL_CUTOFF), (1.0, 0.0));
        assert!(cell(CELL_CUTOFF - 1e-12).0 < 1.3e-14);
    }

    #[test]
    fn the_shares_of_a_point_sum_to_one() {
        let (positions, atomic_numbers) = MOLECULES[0];
        let partition = BeckePartition::new(positions, atomic_numbers);
        let (mut distances, mut cells) = (vec![0.0; 3], vec![0.0; 3]);
        for point in [[0.1, 0.2, 0.3], [0.0, 1.0, -0.5], [2.0, -3.0, 1.0]] {
            let total: f64 = (0..3).map(|owner| partition.share(&point, owner, &mut distances, &mut cells)).sum();
            assert!((total - 1.0).abs() < 1e-14, "{point:?}: {total}");
        }
    }
}
