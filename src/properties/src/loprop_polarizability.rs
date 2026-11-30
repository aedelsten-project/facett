// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! A static dipole polarizability divided between the atoms by LoProp (L. Gagliardi, R. Lindh, G. Karlström, J. Chem.
//! Phys. 121, 4494 (2004)), from the first-order densities `dD/dF_j` of a static response.
//!
//! In the LoProp basis T, `D1'_j = T^T S D1_j S T`. Per atom A and field component j the charge changes by `dq_A =
//! -sum_{i in A} D1'_j,ii` and the electronic dipole about the atom's centre by `dmu_A`, from the atom's rows of
//! `D1'_j` (the bond blocks half to each atom). The charge changes are carried by flows between atom pairs, `dQ_AB =
//! -(lambda_A - lambda_B) w_AB` (from B to A, so `dq_A = sum_B dQ_AB`), with the weights `w_AB = exp(-a R_AB^2 / (r_A +
//! r_B)^2) / 2` of the atoms' radii r and an exponent a ([`ChargeFlowModel`]); the lambdas solve the weighted Laplacian
//! `L lambda = dq`. Each pair's flow dipole `dQ_AB (R_A - R_B)` goes half to each of its atoms:
//!
//! `alpha_A,ij = sym(dmu_A,i / dF_j) + sym(sum_B dQ_AB,j (R_A - R_B)_i / 2)`, sym the symmetrization in i and j.
//!
//! The atoms' tensors add up to the molecule's, `dmu_i / dF_j = -Tr(D1_j r_i)`, for any weights: the weights decide
//! only how the flow is divided.

use super::*;
use crate::radii::RadiiKind;

/// Relative accuracy to which the atoms' tensors must add up to the molecule's, and the flows reproduce the charges.
const SUM_RULE: f64 = 1e-8;
/// Charge changes (e per a.u. of field) below this are rounding.
const CHARGE_FLOOR: f64 = 1e-10;

/// An atom of the partition: a centre that carries basis functions (real atoms, ghosts and orthogonality centres).
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionAtom {
    /// The centre's index in the context (from 0).
    pub centre: usize,
    /// The centre's label.
    pub label: String,
    /// The element; 0 for a centre without one.
    pub atomic_number: u8,
    /// Real atom, ghost or orthogonality centre.
    pub kind: AtomKind,
    /// Bohr.
    pub position: [f64; 3],
}

/// The atoms LoProp divides a property between, in the order the partition reports them.
pub fn partition_atoms(ctx: &AedelstenContext) -> Result<Vec<PartitionAtom>, String> {
    let (centres, _) = centres_with_basis(ctx)?;
    Ok(centres.iter().map(partition_atom).collect())
}

fn partition_atom(c: &Centre) -> PartitionAtom {
    PartitionAtom { centre: c.index, label: c.label.clone(), atomic_number: c.atomic_number, kind: c.kind, position: c.position }
}

/// The charge-flow weights `w_AB = exp(-a R_AB^2 / (r_A + r_B)^2) / 2`.
#[derive(Debug, Clone, Copy)]
pub struct ChargeFlowModel<'a> {
    /// Each atom's radius in bohr, for the atoms of [`partition_atoms`] in their order.
    pub radii: &'a [f64],
    /// Where the radii come from (reported and cited).
    pub kind: RadiiKind,
    /// The exponent a.
    pub exponent: f64,
}

impl ChargeFlowModel<'_> {
    /// The weights in words, for the report.
    pub fn describe(&self) -> String {
        format!("{} radii, exponent {}", self.kind.name(), self.exponent)
    }

    fn weight(&self, a: usize, b: usize, atoms: &[Centre]) -> f64 {
        let r2: f64 = (0..3).map(|x| (atoms[a].position[x] - atoms[b].position[x]).powi(2)).sum();
        let r0 = self.radii[a] + self.radii[b];
        0.5 * (-self.exponent * r2 / (r0 * r0)).exp()
    }
}

/// An ion's description for Shannon's radii: element, charge, coordination in the crystal and, where the table has
/// both, spin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IonSpec {
    /// The element.
    pub z: u8,
    /// The ion's charge.
    pub charge: i32,
    /// Its coordination in the crystal.
    pub coordination: usize,
    /// High or low spin, where the table has both.
    pub spin: Option<crate::radii::Spin>,
}

/// How a job asks for the partition: the radii, the exponent and, for Shannon's, every element's ion.
#[derive(Debug, Clone, PartialEq)]
pub struct ChargeFlowSettings {
    /// Which radii the weights take.
    pub radii: RadiiKind,
    /// The exponent a of the weights.
    pub exponent: f64,
    /// Shannon's: every element's ion.
    pub ions: Vec<IonSpec>,
}

impl Default for ChargeFlowSettings {
    fn default() -> Self {
        ChargeFlowSettings { radii: RadiiKind::BraggSlater, exponent: crate::radii::DEFAULT_EXPONENT, ions: Vec::new() }
    }
}

impl ChargeFlowSettings {
    /// `shannon-ions`: `"Mg 2 6, O -2 6"`, per element its symbol, charge and coordination, and `high` or `low` where
    /// the table has both spins.
    pub fn parse_ions(value: &str) -> Result<Vec<IonSpec>, String> {
        value
            .split(',')
            .map(|entry| {
                let f: Vec<&str> = entry.split_whitespace().collect();
                let bad = || format!("shannon-ions: '{}' is not 'element charge coordination [high|low]'", entry.trim());
                if f.len() < 3 || f.len() > 4 {
                    return Err(bad());
                }
                let z = constants::ELEMENT_SYMBOLS.iter().position(|s| s.eq_ignore_ascii_case(f[0])).filter(|&z| z > 0).ok_or_else(bad)? as u8;
                let charge = f[1].trim_start_matches('+').parse::<i32>().map_err(|_| bad())?;
                let coordination = f[2].parse::<usize>().map_err(|_| bad())?;
                let spin = match f.get(3).map(|s| s.to_lowercase()) {
                    None => None,
                    Some(s) if s == "high" => Some(crate::radii::Spin::High),
                    Some(s) if s == "low" => Some(crate::radii::Spin::Low),
                    Some(_) => return Err(bad()),
                };
                Ok(IonSpec { z, charge, coordination, spin })
            })
            .collect()
    }

    /// Each atom's radius (bohr): Bragg-Slater's by element, or Shannon's of its element's ion; a ghost or an element
    /// without an ion is an error.
    pub fn radii_for(&self, atoms: &[PartitionAtom]) -> Result<Vec<f64>, String> {
        atoms
            .iter()
            .map(|a| match self.radii {
                RadiiKind::BraggSlater => crate::radii::bragg_slater(a.atomic_number),
                RadiiKind::Shannon => {
                    let element = constants::ELEMENT_SYMBOLS.get(a.atomic_number as usize).copied().unwrap_or("?");
                    let ion = self.ions.iter().find(|i| i.z == a.atomic_number).ok_or_else(|| format!("{}: Shannon's radii need its ion (shannon-ions = \"{element} <charge> <coordination>\")", a.label))?;
                    crate::radii::shannon(ion.z, ion.charge, ion.coordination, ion.spin).map_err(|e| format!("{}: {e}", a.label))
                }
            })
            .collect()
    }

    /// The settings in words, for the report.
    pub fn describe(&self) -> String {
        format!("{} radii, exponent {}", self.radii.name(), self.exponent)
    }
}

/// One atom's share of the polarizability (a.u.), symmetric tensors.
#[derive(Debug, Clone)]
pub struct AtomPolarizability {
    /// The atom.
    pub atom: PartitionAtom,
    /// From the change of the atom's own dipole.
    pub local: [[f64; 3]; 3],
    /// From its half of the charge flows to and from the other atoms.
    pub flow: [[f64; 3]; 3],
}

impl AtomPolarizability {
    /// The local and the flow part summed.
    pub fn total(&self) -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| self.local[i][j] + self.flow[i][j]))
    }
}

/// The partition of a static polarizability.
#[derive(Debug, Clone)]
pub struct LoPropPolarizabilities {
    /// Every atom's share, in the partition's order.
    pub atoms: Vec<AtomPolarizability>,
    /// The molecule's tensor from the first-order densities, `-Tr(D1_j r_i)` symmetrized, which the atoms add up to.
    pub total: [[f64; 3]; 3],
}

/// The isotropic mean of a tensor.
pub fn isotropic(tensor: &[[f64; 3]; 3]) -> f64 {
    (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0
}

/// The LoProp partition of the static polarizability whose first-order densities are `first_order` (AO, x, y, z;
/// `dD/dF_j` with the field entering as `-mu . F`), with the charge-flow weights of `model`. `position`: in an X2C run
/// the picture-changed position's scalar part, as the response's dipole used; `None`, the plain operator's. An error
/// when the atoms' tensors do not add up to the molecule's (the flows cannot carry the charges: weights that underflow
/// between parts of the system) or the basis does not allow LoProp. One-shot; every rank computes.
pub fn loprop_polarizabilities(
    ctx: &AedelstenContext,
    overlap: &Matrix<f64>,
    first_order: &[Matrix<f64>],
    position: Option<&[Matrix<f64>; 3]>,
    model: &ChargeFlowModel,
) -> Result<LoPropPolarizabilities, String> {
    if first_order.len() != 3 {
        return Err(format!("LoProp polarizabilities: three first-order densities needed, {} given", first_order.len()));
    }
    let (centres, ids) = centres_with_basis(ctx)?;
    if model.radii.len() != centres.len() {
        return Err(format!("LoProp polarizabilities: {} radii for {} atoms", model.radii.len(), centres.len()));
    }
    if let Some(bad) = model.radii.iter().position(|&r| !(r > 0.0)) {
        return Err(format!("LoProp polarizabilities: the radius of {} is not positive", centres[bad].label));
    }
    let occupied_shells: Vec<[usize; 4]> = centres.iter().map(loprop_occupied_shells).collect::<Result<_, _>>()?;
    let t = loprop_basis(overlap, &centres, &ids, &occupied_shells)?;
    let t_t = t.transpose();
    let first_ao = match position {
        Some(position) => position.to_vec(),
        None => moment_integrals(ctx, 1)?,
    };
    let first: Vec<Matrix<f64>> = first_ao.iter().map(|m| t_t.matmul(&m.matmul(&t))).collect();

    let n_atoms = centres.len();
    let laplacian = laplacian(&centres, model);
    let mut local = vec![[[0.0; 3]; 3]; n_atoms];
    let mut flow = vec![[[0.0; 3]; 3]; n_atoms];
    let mut total = [[0.0; 3]; 3];
    for (j, d1) in first_order.iter().enumerate() {
        let d1_loprop = t_t.matmul(&overlap.matmul(d1).matmul(overlap)).matmul(&t);
        let d_first: Vec<Vec<f64>> = first.iter().map(|m| diagonal_of_product(&d1_loprop, m)).collect();
        for (a, dipole) in local_dipoles_of(&centres, &d1_loprop, &d_first).iter().enumerate() {
            for i in 0..3 {
                local[a][i][j] = dipole[i];
            }
        }
        let dq: Vec<f64> = centres.iter().map(|c| -c.aos.iter().map(|&i| d1_loprop[(i, i)]).sum::<f64>()).collect();
        let flows = charge_flows(&laplacian, &dq, &centres, model)?;
        for a in 0..n_atoms {
            for b in 0..n_atoms {
                for i in 0..3 {
                    flow[a][i][j] += 0.5 * flows[a][b] * (centres[a].position[i] - centres[b].position[i]);
                }
            }
        }
        for i in 0..3 {
            total[i][j] = -trace_of_product(d1, &first_ao[i]);
        }
    }
    let symmetric = |m: &[[f64; 3]; 3]| -> [[f64; 3]; 3] { std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (m[i][j] + m[j][i]))) };
    let total = symmetric(&total);
    let atoms: Vec<AtomPolarizability> = centres
        .iter()
        .zip(local.iter().zip(&flow))
        .map(|(c, (l, f))| AtomPolarizability { atom: partition_atom(c), local: symmetric(l), flow: symmetric(f) })
        .collect();

    let scale = (0..3).map(|i| total[i][i].abs()).fold(1e-300, f64::max);
    for i in 0..3 {
        for j in 0..3 {
            let sum: f64 = atoms.iter().map(|a| a.total()[i][j]).sum();
            if (sum - total[i][j]).abs() > SUM_RULE * scale {
                return Err(format!("LoProp polarizabilities: the atoms add up to {sum:.10} in alpha_{i}{j}, the molecule has {:.10}", total[i][j]));
            }
        }
    }
    citations::loprop_polarizabilities(model.kind);
    Ok(LoPropPolarizabilities { atoms, total })
}

/// The weighted Laplacian `L_AB = w_AB`, `L_AA = -sum_B w_AB`.
fn laplacian(centres: &[Centre], model: &ChargeFlowModel) -> Matrix<f64> {
    let n = centres.len();
    let mut l = Matrix::<f64>::new(n, n);
    for a in 0..n {
        for b in 0..a {
            let w = model.weight(a, b, centres);
            l[(a, b)] = w;
            l[(b, a)] = w;
            l[(a, a)] -= w;
            l[(b, b)] -= w;
        }
    }
    l
}

/// The flows `dQ_AB` (from B to A) that carry the charge changes `dq`: `L lambda = dq` solved on the Laplacian's range
/// (its null space, a common shift of lambda, carries no flow). An error when they do not reproduce `dq`.
fn charge_flows(laplacian: &Matrix<f64>, dq: &[f64], centres: &[Centre], model: &ChargeFlowModel) -> Result<Vec<Vec<f64>>, String> {
    let n = dq.len();
    let (eigenvalues, vectors) = laplacian.eigenvectors();
    let largest = eigenvalues.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
    let mut lambda = vec![0.0; n];
    for (k, &e) in eigenvalues.iter().enumerate() {
        if e.abs() > 1e-12 * largest {
            let v = vectors.get_col(k);
            let projection = vector_dot(v, dq) / e;
            lambda.iter_mut().zip(v).for_each(|(l, vk)| *l += projection * vk);
        }
    }
    let flows: Vec<Vec<f64>> = (0..n).map(|a| (0..n).map(|b| if a == b { 0.0 } else { -(lambda[a] - lambda[b]) * model.weight(a, b, centres) }).collect()).collect();
    // Relative to the largest charge change, with a floor for a field that moves no charge (rounding alone).
    let tolerance = SUM_RULE.sqrt() * dq.iter().fold(0.0, |m: f64, q| m.max(q.abs())) + CHARGE_FLOOR;
    for (a, row) in flows.iter().enumerate() {
        let carried: f64 = row.iter().sum();
        if (carried - dq[a]).abs() > tolerance {
            return Err(format!(
                "LoProp polarizabilities: the charge flows cannot carry the charge change of {} ({carried:.3e} of {:.3e}): the weights vanish between parts of the system",
                centres[a].label, dq[a]
            ));
        }
    }
    Ok(flows)
}

fn vector_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The partition's report: per atom (printed atoms only) the isotropic mean of its tensor, of its local and its flow
/// part, and its diagonal; the sum and the molecule's tensor. `model` describes the weights (radii, exponent).
pub fn print(result: &LoPropPolarizabilities, title: &str, model: &str) {
    report::section(title);
    report::kv("Charge flow", model);
    report::say!("  {:<10} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}", "Atom", "isotropic", "local", "flow", "xx", "yy", "zz");
    for a in result.atoms.iter().filter(|a| a.atom.kind != AtomKind::OrthogonalityGhost) {
        let t = a.total();
        report::say!("  {:<10} {:>12.6} {:>12.6} {:>12.6} {:>12.6} {:>12.6} {:>12.6}", a.atom.label, isotropic(&t), isotropic(&a.local), isotropic(&a.flow), t[0][0], t[1][1], t[2][2]);
    }
    let hidden: Vec<&AtomPolarizability> = result.atoms.iter().filter(|a| a.atom.kind == AtomKind::OrthogonalityGhost).collect();
    if !hidden.is_empty() {
        let sum: f64 = hidden.iter().map(|a| isotropic(&a.total())).sum();
        report::say!("  {:<10} {:>12.6}   ({} orthogonality centres)", "embedding", sum, hidden.len());
    }
    let sum: f64 = result.atoms.iter().map(|a| isotropic(&a.total())).sum();
    report::say!("  {:<10} {:>12.6}", "Sum", sum);
    let t = &result.total;
    report::say!("  {:<10} {:>12.6} {:>12} {:>12} {:>12.6} {:>12.6} {:>12.6}", "Molecule", isotropic(t), "", "", t[0][0], t[1][1], t[2][2]);
}
