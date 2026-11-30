// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

//! Population analysis of a one-particle density in the AO basis, twice: Mulliken (in the AO basis;
//! R. S. Mulliken, J. Chem. Phys. 23, 1833 (1955)) and LoProp (in the LoProp basis; L. Gagliardi, R. Lindh,
//! G. Karlström, J. Chem. Phys. 121, 4494 (2004)). Both report populations per shell and per atom, bond orders
//! (I. Mayer, Chem. Phys. Lett. 97, 270 (1983)) and atomic valences (R. A. Evarestov, V. A. Veryazov, Theor. Chim.
//! Acta 81, 95 (1991)) through the same code; LoProp adds local dipoles and second moments.
//!
//! The two differ only in the matrix handed to that code: one whose diagonal holds the populations
//! and whose (i,j)(j,i) products give the bond orders. For Mulliken that is DS; in the LoProp basis,
//! which is orthonormal, it is the transformed density D' = T^T S D S T itself.
//!
//! Everything works from an [`AoDensity`], not from orbitals, so any method that can produce a
//! one-particle density (SCF, MP2, CASSCF/CASPT2 natural orbitals, ...) can hand one in. For a
//! correlated density the bond orders use the same one-particle formula, which is the usual
//! generalization but no longer derivable from the exchange hole the way it is for a determinant.

mod citations;
/// Levels of states and the oscillator strengths between them.
pub mod levels;
pub mod loprop_polarizability;
pub mod radii;
/// Natural transition orbitals, and CASSCF starting orbitals from them.
pub mod nto;
/// One-electron operators as properties, and their matrix elements between states.
pub mod operators;

pub use operators::{oscillator_strength, Hermiticity, OneElectronOperator, OperatorInBasis, SpinDependence};

use std::collections::BTreeMap;

use aedelsten::arrays::matrix::Factor;

use aedelsten::{AedelstenContext, AtomKind, BasisFunctionId, CentreGeometry, MomentOrigin};
use aedelsten::arrays::matrix::{Matrix, MatrixMath, MatrixTrait, MatrixTraitMut};

use report;
use scf::SCFResult;

const SHELL_LABELS: [&str; 10] = ["s", "p", "d", "f", "g", "h", "i", "k", "l", "m"];
/// Bond orders below this are not printed (they are still summed into the valences).
const BOND_ORDER_PRINT_THRESHOLD: f64 = 0.01;
/// Smallest overlap eigenvalue accepted in the two Loewdin steps of the LoProp basis.
const LOPROP_LINEAR_DEPENDENCY: f64 = 1e-10;
/// The Cartesian second-moment components, in the integral library's order.
const SECOND_MOMENT_COMPONENTS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// The spin part of an [`AoDensity`].
pub enum SpinDensity {
    /// No spin density: a closed shell.
    ClosedShell,
    /// alpha - beta.
    Collinear(Matrix<f64>),
}

/// A one-particle density in the AO basis: the total (alpha + beta) and the spin part.
pub struct AoDensity {
    /// alpha + beta.
    pub total: Matrix<f64>,
    /// The spin part.
    pub spin: SpinDensity,
}

impl AoDensity {
    /// The density of an SCF result: its total, and the spin part of an unrestricted one. With a point group the SCF's
    /// final orbitals are symmetry-adapted (call_scf), so this density is symmetric.
    pub fn from_scf(result: &SCFResult) -> Self {
        let d_alpha = density_from_orbitals(&result.alpha.orbitals, &result.alpha.occupations);
        match &result.beta {
            Some(beta) => {
                let d_beta = density_from_orbitals(&beta.orbitals, &beta.occupations);
                let mut spin = Matrix::<f64>::new(d_alpha.rows(), d_alpha.cols());
                for ((s, a), b) in spin.get_data_mut().iter_mut().zip(d_alpha.get_data()).zip(d_beta.get_data()) {
                    *s = a - b;
                }
                AoDensity { total: d_alpha.add(&d_beta), spin: SpinDensity::Collinear(spin) }
            }
            // Restricted: occupations are already 0/2.
            None => AoDensity { total: d_alpha, spin: SpinDensity::ClosedShell },
        }
    }
}

/// D = sum_k n_k c_k c_k^T over the columns of `orbitals` (AO x MO). Takes every orbital with a
/// nonzero occupation, in whatever order they come, so natural orbitals of a correlated density
/// (small, possibly negative occupations included) work as well as SCF orbitals.
pub fn density_from_orbitals(orbitals: &Matrix<f64>, occupations: &[f64]) -> Matrix<f64> {
    let n = orbitals.rows();
    let mut d = Matrix::<f64>::new(n, n);
    for (&occ, c) in occupations.iter().zip(orbitals.iter_col()) {
        if occ == 0.0 {
            continue;
        }
        for (d_col, &c_j) in d.iter_col_mut().zip(c.iter()) {
            for (d_ij, &c_i) in d_col.iter_mut().zip(c.iter()) {
                *d_ij += occ * c_i * c_j;
            }
        }
    }
    d
}

/// <S^2> of an unrestricted determinant and the exact S(S+1) for its S_z:
/// <S^2> = S_z(S_z + 1) + N_beta - Tr(D^a S D^b S). `None` for anything but an unrestricted solve.
/// This takes the SCF result, not an [`AoDensity`], on purpose: it is a two-electron quantity, and
/// the formula holds only for a single determinant (a correlated method needs its own 2-RDM).
pub fn unrestricted_spin_square(result: &SCFResult, overlap: &Matrix<f64>) -> Option<(f64, f64)> {
    let beta = result.beta.as_ref()?;
    let d_alpha_s = density_from_orbitals(&result.alpha.orbitals, &result.alpha.occupations).matmul(overlap);
    let d_beta_s = density_from_orbitals(&beta.orbitals, &beta.occupations).matmul(overlap);
    let n_alpha: f64 = result.alpha.occupations.iter().sum();
    let n_beta: f64 = beta.occupations.iter().sum();
    let s_z = 0.5 * (n_alpha - n_beta);
    let s_z_term = s_z * (s_z + 1.0);
    Some((s_z_term + n_beta - trace_of_product(&d_alpha_s, &d_beta_s), s_z_term))
}

/// A centre that carries basis functions, with its AOs.
struct Centre {
    index: usize, // In the context, from 0.
    label: String,
    charge: f64, // Nuclear (or effective core) charge; 0 for a ghost.
    atomic_number: u8,
    kind: AtomKind,
    position: [f64; 3], // Bohr.
    aos: Vec<usize>,
}

impl Centre {
    /// Real atoms and ghosts are printed. An orthogonality centre is analysed like a ghost (so the partition stays
    /// complete) but not printed: it is part of the embedding, not of the system. Its population is summed into one
    /// line of the charge summary.
    fn is_printed(&self) -> bool {
        self.kind != AtomKind::OrthogonalityGhost
    }
}

fn centres_with_basis(ctx: &AedelstenContext) -> Result<(Vec<Centre>, Vec<BasisFunctionId>), String> {
    let mut ids = vec![BasisFunctionId::default(); ctx.get_n_cont()];
    ctx.get_basis_function_ids(&mut ids).map_err(|e| e.to_string())?;
    let n_centres = ctx.get_n_centres();
    let mut charges = vec![0.0; n_centres];
    ctx.get_nuclear_charges(&mut charges).map_err(|e| e.to_string())?;
    let mut geometry = vec![CentreGeometry { atomic_number: 0, position: [0.0; 3], kind: AtomKind::Real }; n_centres];
    ctx.get_centre_geometry(&mut geometry).map_err(|e| e.to_string())?;

    let mut aos = vec![Vec::new(); n_centres];
    for (i, id) in ids.iter().enumerate() {
        aos[id.get_centre() - 1].push(i);
    }
    let centres = aos
        .into_iter()
        .enumerate()
        .filter(|(_, aos)| !aos.is_empty())
        .map(|(k, aos)| {
            let label = ctx.get_centre_label(k).map_or_else(|| format!("#{}", k + 1), |l| l.to_string());
            let g = &geometry[k];
            Centre { index: k, label, charge: charges[k], atomic_number: g.atomic_number, kind: g.kind, position: g.position, aos }
        })
        .collect();
    Ok((centres, ids))
}

/// Which population analyses a run prints (`--properties`): Mulliken alone (the default), LoProp alone, both, or none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Analyses {
    #[default]
    Mulliken,
    LoProp,
    Both,
    None,
}

impl Analyses {
    /// `mulliken`, `loprop`, `both` (also `mulliken+loprop`, `all`) or `none` (also `off`), in any case.
    pub fn parse(value: &str) -> Option<Analyses> {
        match value.to_lowercase().as_str() {
            "none" | "off" => Some(Analyses::None),
            "mulliken" => Some(Analyses::Mulliken),
            "loprop" => Some(Analyses::LoProp),
            "both" | "all" | "mulliken+loprop" | "mulliken,loprop" => Some(Analyses::Both),
            _ => None,
        }
    }

    /// The analyses' names, for the output.
    pub fn describe(self) -> &'static str {
        match self {
            Analyses::Mulliken => "Mulliken",
            Analyses::LoProp => "LoProp",
            Analyses::Both => "Mulliken and LoProp",
            Analyses::None => "none",
        }
    }
}

/// The `analyses` of `density` (Mulliken, LoProp, both or none), printed under `title` (e.g. "SCF", "MP2"). Every rank
/// computes; only the root prints. A LoProp failure (an element outside its tables, a basis too small
/// for the minimal set) is a warning; Mulliken, when asked for, is printed regardless. `position`: in an X2C run the
/// picture-changed position's scalar part (AO, x, y, z), for LoProp's dipoles; `None`, the plain operator's.
pub fn population_analysis(ctx: &AedelstenContext, overlap: &Matrix<f64>, density: &AoDensity, title: &str, analyses: Analyses, position: Option<&[Matrix<f64>; 3]>) -> Result<(), String> {
    if analyses == Analyses::None {
        return Ok(());
    }
    let (centres, ids) = centres_with_basis(ctx)?;
    let spin = match &density.spin {
        SpinDensity::Collinear(spin) => Some(spin),
        SpinDensity::ClosedShell => None,
    };

    if analyses != Analyses::LoProp {
        report::section(&format!("{title} Mulliken population analysis"));
        let mulliken = Partition { pd: density.total.matmul(overlap), spin_pd: spin.map(|s| s.matmul(overlap)) };
        print_partition(&centres, &ids, &mulliken, "Mulliken gross populations", "Mayer bond orders");
        citations::mulliken();
    }
    if analyses == Analyses::Mulliken {
        return Ok(());
    }

    report::section(&format!("{title} LoProp analysis"));
    report::say!("  LoProp is well defined only for ANO-type basis sets, whose first contracted functions of each l");
    report::say!("  are the free atom's occupied orbitals. For Dunning-style (cc-pVXZ) sets it is usually reasonable;");
    report::say!("  for segmented sets it is not.\n");
    match loprop(ctx, overlap, &density.total, spin, &centres, &ids, position) {
        Ok(()) => citations::loprop(),
        Err(e) => report::warn(format!("LoProp analysis skipped: {e}")),
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The shared analysis
// ---------------------------------------------------------------------------------------------

/// A density expressed so that it can be partitioned by atom: `pd`'s diagonal holds the populations
/// of the basis functions and sum_{i in A, j in B} pd_ij pd_ji is the bond order. DS for Mulliken
/// (AO basis), D' for LoProp (orthonormal basis). `spin_pd` is the same for the spin density.
struct Partition {
    pd: Matrix<f64>,
    spin_pd: Option<Matrix<f64>>,
}

/// Prints the per-shell populations, the per-atom summary and the bond orders; returns the charges.
fn print_partition(centres: &[Centre], ids: &[BasisFunctionId], p: &Partition, populations_title: &str, bond_orders_title: &str) -> Vec<f64> {
    print_shell_populations(centres, ids, p, populations_title);

    let charges: Vec<f64> = centres.iter().map(|c| c.charge - c.aos.iter().map(|&i| p.pd[(i, i)]).sum::<f64>()).collect();
    let spin_populations: Option<Vec<f64>> =
        p.spin_pd.as_ref().map(|spd| centres.iter().map(|c| c.aos.iter().map(|&i| spd[(i, i)]).sum()).collect());

    let b = bond_orders(centres, p);
    // Evarestov and Veryazov: V_A = (C_A + sqrt(C_A^2 + 4 Q_A^2)) / 2, C_A the covalency (sum of A's bond orders).
    let valences: Vec<f64> = charges
        .iter()
        .enumerate()
        .map(|(a, &q)| {
            let covalency: f64 = (0..centres.len()).filter(|&c| c != a).map(|c| b[a][c]).sum();
            0.5 * (covalency + (covalency * covalency + 4.0 * q * q).sqrt())
        })
        .collect();

    print_atom_summary(centres, &charges, spin_populations.as_deref(), &valences);
    print_bond_orders(centres, &b, bond_orders_title);
    charges
}

/// B_AB = sum_{i in A, j in B} pd_ij pd_ji + spin_pd_ij spin_pd_ji. With pd = DS this is Mayer's bond
/// order (for a determinant, 2 sum [(D^a S)(D^a S) + (D^b S)(D^b S)]); in an orthonormal basis it is
/// Wiberg's. For a closed shell the spin term vanishes. Symmetric; the diagonal is not a bond order.
fn bond_orders(centres: &[Centre], p: &Partition) -> Vec<Vec<f64>> {
    let n_centres = centres.len();
    let mut b = vec![vec![0.0; n_centres]; n_centres];
    for a in 0..n_centres {
        for c in a + 1..n_centres {
            let mut sum = 0.0;
            for &i in &centres[a].aos {
                for &j in &centres[c].aos {
                    sum += p.pd[(i, j)] * p.pd[(j, i)];
                    if let Some(spd) = &p.spin_pd {
                        sum += spd[(i, j)] * spd[(j, i)];
                    }
                }
            }
            b[a][c] = sum;
            b[c][a] = sum;
        }
    }
    b
}

// ---------------------------------------------------------------------------------------------
// LoProp
// ---------------------------------------------------------------------------------------------

/// The LoProp analysis: builds the LoProp basis, transforms the density into it, runs the shared
/// analysis, then prints the local dipoles and second moments.
fn loprop(
    ctx: &AedelstenContext,
    overlap: &Matrix<f64>,
    total: &Matrix<f64>,
    spin: Option<&Matrix<f64>>,
    centres: &[Centre],
    ids: &[BasisFunctionId],
    position: Option<&[Matrix<f64>; 3]>,
) -> Result<(), String> {
    let occupied_shells: Vec<[usize; 4]> = centres.iter().map(loprop_occupied_shells).collect::<Result<_, _>>()?;
    let t = loprop_basis(overlap, centres, ids, &occupied_shells)?;
    print_occupied_sets(centres, &occupied_shells);

    // D' = T^-1 D T^-T, and T^-1 = T^T S since T^T S T = 1.
    let t_t = t.transpose();
    let to_loprop = |d: &Matrix<f64>| t_t.matmul(&overlap.matmul(d).matmul(overlap)).matmul(&t);
    let p = Partition { pd: to_loprop(total), spin_pd: spin.map(to_loprop) };
    let charges = print_partition(centres, ids, &p, "LoProp populations", "Wiberg bond orders (LoProp basis)");

    // Moment integrals around the origin, into the LoProp basis (operators transform as T^T M T).
    let first_ao = match position {
        Some(position) => position.to_vec(),
        None => moment_integrals(ctx, 1)?,
    };
    let first: Vec<Matrix<f64>> = first_ao.iter().map(|m| t_t.matmul(&m.matmul(&t))).collect();
    let second: Vec<Matrix<f64>> = moment_integrals(ctx, 2)?.iter().map(|m| t_t.matmul(&m.matmul(&t))).collect();
    let (dipoles, second_moments) = local_moments(centres, &p.pd, &first, &second);

    // The local terms must add up to the molecule's dipole, sum_A Z_A R_A - Tr(D M).
    let mut reference = [0.0; 3];
    let mut from_local = [0.0; 3];
    for x in 0..3 {
        reference[x] = centres.iter().map(|c| c.charge * c.position[x]).sum::<f64>() - trace_of_product(total, &first_ao[x]);
        from_local[x] = centres.iter().zip(&charges).zip(&dipoles).map(|((c, q), mu)| q * c.position[x] + mu[x]).sum();
    }
    if (0..3).any(|x| (reference[x] - from_local[x]).abs() > 1e-6) {
        report::warn(format!("LoProp local dipoles do not add up to the molecular dipole ({from_local:?} vs {reference:?})"));
    }
    // About the origin the molecular dipole of an ion depends on where the coordinates put it, so it
    // is reported about two physical points instead: mu_C = mu_0 - Q C, Q the total charge.
    let total_charge: f64 = charges.iter().sum();
    let nuclear_charge: f64 = centres.iter().map(|c| c.charge).sum();
    let mut charge_centre = [0.0; 3];
    for x in 0..3 {
        charge_centre[x] = centres.iter().map(|c| c.charge * c.position[x]).sum::<f64>() / nuclear_charge;
    }
    let about = |c: [f64; 3]| -> [f64; 3] { std::array::from_fn(|x| reference[x] - total_charge * c[x]) };
    let molecular = [
        (ctx.compute_centre_of_mass(), "centre of mass"),
        (charge_centre, "nuclear-charge centre (Z_eff)"),
    ]
    .map(|(c, name)| MolecularDipole { dipole: about(c), origin: c, name });
    match position {
        Some(_) => report::kv("Picture change", "X2C-transformed dipole integrals (scalar part); the second moments are the plain operator's"),
        None => print_picture_change(ctx, "the moment integrals (dipoles, second moments)"),
    }
    print_local_moments(centres, &dipoles, &second_moments, &molecular, total_charge.abs() > 1e-6);
    Ok(())
}

/// Occupied shells per l (s, p, d, f) in the free atom's ground-state configuration, all electrons.
/// For the lanthanides and actinides both the (n-1)d and the (n-2)f shell count as occupied.
fn minimal_shells(z: u8) -> Option<[usize; 4]> {
    Some(match z {
        1..=2 => [1, 0, 0, 0],
        3..=4 => [2, 0, 0, 0],
        5..=10 => [2, 1, 0, 0],
        11..=12 => [3, 1, 0, 0],
        13..=18 => [3, 2, 0, 0],
        19..=20 => [4, 2, 0, 0],
        21..=30 => [4, 2, 1, 0],
        31..=36 => [4, 3, 1, 0],
        37..=38 => [5, 3, 1, 0],
        39..=48 => [5, 3, 2, 0],
        49..=54 => [5, 4, 2, 0],
        55..=56 => [6, 4, 2, 0],
        57..=80 => [6, 4, 3, 1],
        81..=86 => [6, 5, 3, 1],
        87..=88 => [7, 5, 3, 1],
        89..=103 => [7, 5, 4, 2],
        _ => return None,
    })
}

/// The number of basis functions per l taken as occupied on `centre`: the free atom's occupied shells
/// minus those in a core AIMP (the core is Z minus the effective charge). A ghost has none.
fn loprop_occupied_shells(centre: &Centre) -> Result<[usize; 4], String> {
    if centre.kind != AtomKind::Real {
        return Ok([0; 4]);
    }
    let z = centre.atomic_number;
    let minimal = minimal_shells(z).ok_or_else(|| format!("no minimal basis defined for element Z = {z} ({})", centre.label))?;
    let frozen = core_shells(centre)?;
    let mut occupied = [0; 4];
    for l in 0..4 {
        occupied[l] = minimal[l].checked_sub(frozen[l]).ok_or_else(|| format!("the core of {} removes more {} shells than the atom has", centre.label, SHELL_LABELS[l]))?;
    }
    Ok(occupied)
}

/// The shells per l (s, p, d, f) a core AIMP on `centre` removes; its core is Z minus the effective
/// charge. None for an all-electron atom or a ghost.
fn core_shells(centre: &Centre) -> Result<[usize; 4], String> {
    if centre.kind != AtomKind::Real {
        return Ok([0; 4]);
    }
    let z = centre.atomic_number;
    let n_core = f64::from(z) - centre.charge;
    if n_core < -1e-8 || (n_core - n_core.round()).abs() > 1e-8 {
        return Err(format!("the charge of {} ({}) is not Z = {z} minus a whole core", centre.label, centre.charge));
    }
    orbitals::core::closed_core_shells(n_core.round() as u32).ok_or_else(|| format!("a core of {} electrons on {} is not a closed standard core", n_core.round(), centre.label))
}

fn is_occupied(id: &BasisFunctionId, occupied: &[usize; 4]) -> bool {
    let l = id.get_l().unsigned_abs() as usize;
    l < 4 && id.get_shell() <= occupied[l]
}

/// The LoProp basis T (AO x LoProp, column i derived from AO i, so it keeps AO i's centre, l and
/// ordinal): (1) Gram-Schmidt within each atom, occupied functions first; (2) Loewdin over all
/// occupied functions; (3) the occupied space projected out of the virtual functions; (4) Loewdin
/// over all virtual functions. T^T S T = 1.
fn loprop_basis(s: &Matrix<f64>, centres: &[Centre], ids: &[BasisFunctionId], occupied_shells: &[[usize; 4]]) -> Result<Matrix<f64>, String> {
    let n = s.rows();
    let mut t = Matrix::<f64>::new(n, n);
    let mut occupied = vec![false; n];

    for (centre, occ) in centres.iter().zip(occupied_shells) {
        for l in 0..4 {
            let available = centre.aos.iter().filter(|&&i| ids[i].get_l().unsigned_abs() as usize == l).map(|&i| ids[i].get_shell()).max().unwrap_or(0);
            if available < occ[l] {
                return Err(format!("{} has {available} {} function(s), fewer than the {} occupied in the free atom", centre.label, SHELL_LABELS[l], occ[l]));
            }
        }
        let mut order = centre.aos.clone();
        order.sort_by_key(|&i| !is_occupied(&ids[i], occ));
        let m = order.len();
        let s_local = |a: usize, b: usize| s[(order[a], order[b])];
        let inner = |u: &[f64], v: &[f64]| -> f64 { (0..m).map(|a| u[a] * (0..m).map(|b| s_local(a, b) * v[b]).sum::<f64>()).sum() };

        let mut done: Vec<Vec<f64>> = Vec::with_capacity(m);
        for k in 0..m {
            let mut v = vec![0.0; m];
            v[k] = 1.0;
            for u in &done {
                let projection = inner(u, &v);
                v.iter_mut().zip(u).for_each(|(vi, ui)| *vi -= projection * ui);
            }
            let norm = inner(&v, &v).sqrt();
            if norm < 1e-8 {
                return Err(format!("the basis on {} is linearly dependent", centre.label));
            }
            v.iter_mut().for_each(|vi| *vi /= norm);
            let column = order[k];
            for a in 0..m {
                t[(order[a], column)] = v[a];
            }
            occupied[column] = is_occupied(&ids[column], occ);
            done.push(v);
        }
    }

    let (occ_cols, virt_cols): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| occupied[i]);
    let gather = |cols: &[usize]| {
        let mut m = Matrix::<f64>::new(n, cols.len());
        for (k, &c) in cols.iter().enumerate() {
            m.get_col_mut(k).copy_from_slice(t.get_col(c));
        }
        m
    };
    let mut t_occ = gather(&occ_cols);
    let mut t_virt = gather(&virt_cols);

    if !occ_cols.is_empty() {
        t_occ = t_occ.matmul(&inverse_sqrt(&t_occ.transpose().matmul(&s.matmul(&t_occ)), "occupied")?);
    }
    if !virt_cols.is_empty() {
        if !occ_cols.is_empty() {
            let projection = t_occ.matmul(&t_occ.transpose().matmul(&s.matmul(&t_virt)));
            t_virt.get_data_mut().iter_mut().zip(projection.get_data()).for_each(|(v, p)| *v -= p);
        }
        t_virt = t_virt.matmul(&inverse_sqrt(&t_virt.transpose().matmul(&s.matmul(&t_virt)), "virtual")?);
    }
    for (k, &c) in occ_cols.iter().enumerate() {
        t.get_col_mut(c).copy_from_slice(t_occ.get_col(k));
    }
    for (k, &c) in virt_cols.iter().enumerate() {
        t.get_col_mut(c).copy_from_slice(t_virt.get_col(k));
    }
    Ok(t)
}

/// M^-1/2 of a symmetric positive definite M.
fn inverse_sqrt(m: &Matrix<f64>, space: &str) -> Result<Matrix<f64>, String> {
    let (eigenvalues, v) = m.eigenvectors();
    let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    if smallest < LOPROP_LINEAR_DEPENDENCY {
        return Err(format!("the {space} LoProp space is linearly dependent (smallest overlap eigenvalue {smallest:.1e})"));
    }
    let mut v_scaled = v.clone();
    for (k, &lambda) in eigenvalues.iter().enumerate() {
        v_scaled.get_col_mut(k).iter_mut().for_each(|x| *x /= lambda.sqrt());
    }
    Ok(v_scaled.matmul(&v.transpose()))
}

/// The orbital angular momentum about `origin` (AO basis): three real antisymmetric planes A, x, y, z, with
/// `<i| L |j> = -i A(i, j)`, `L = -i (r - origin) x nabla`. The plain operator (no picture change). One-shot.
pub fn angular_momentum_integrals(ctx: &AedelstenContext, origin: [f64; 3]) -> Result<[Matrix<f64>; 3], String> {
    let n = ctx.get_n_cont();
    let mut buffer = vec![0.0; 3 * n * n];
    ctx.compute_one_electron_integrals(&mut buffer, aedelsten::OneElectronOperator::angular_momentum(origin), false).map_err(|e| e.to_string())?;
    let mut planes = buffer.chunks_exact(n * n).map(|plane| Matrix::new_from_vec(n, n, plane.to_vec().into_boxed_slice()));
    Ok([0, 1, 2].map(|_| planes.next().expect("three planes")))
}

/// After an X2C run (the context keeps its picture-change transforms), a "Picture change" line saying that `what`
/// (e.g. "the moment integrals") are the plain operator's, not X2C-transformed: every property printed so far is, which
/// is a small error for valence properties and a large one for core ones. Nothing for a non-relativistic run.
pub fn print_picture_change(ctx: &AedelstenContext, what: &str) {
    if ctx.has_picture_change() {
        report::kv("Picture change", format!("none: {what} are the plain operator's, not X2C-transformed"));
    }
}

/// The Cartesian moment integrals <i|x^a y^b z^c|j> of total order `order` around the origin, one
/// matrix per component (order 1: x, y, z; order 2: xx, xy, xz, yy, yz, zz).
pub fn moment_integrals(ctx: &AedelstenContext, order: usize) -> Result<Vec<Matrix<f64>>, String> {
    let n = ctx.get_n_cont();
    let n_components = (order + 1) * (order + 2) / 2;
    let mut buffer = vec![0.0; n * n * n_components];
    ctx.compute_one_electron_integrals(&mut buffer, ctx.get_moment_operator(MomentOrigin::new([0.0; 3], order)), false).map_err(|e| e.to_string())?;
    Ok(buffer.chunks_exact(n * n).map(|plane| Matrix::new_from_vec(n, n, plane.to_vec().into_boxed_slice())).collect())
}

/// sum_j a_ij b_ji for every i.
fn diagonal_of_product(a: &Matrix<f64>, b: &Matrix<f64>) -> Vec<f64> {
    (0..a.rows()).map(|i| (0..a.cols()).map(|j| a[(i, j)] * b[(j, i)]).sum()).collect()
}

fn trace_of_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    diagonal_of_product(a, b).iter().sum()
}

/// The electronic dipole and Cartesian second moment of each atom about its own centre, in the
/// LoProp basis. Atom A takes the rows of its functions: its own block in full and half of every bond
/// block (the other half goes to the other atom), which is the equal split of the bond terms, each
/// moved to the atom exactly. Bond blocks carry no charge here (the basis is orthonormal), so the
/// split does not move any charge. The nuclei contribute nothing about their own centre.
fn local_moments(centres: &[Centre], d: &Matrix<f64>, first: &[Matrix<f64>], second: &[Matrix<f64>]) -> (Vec<[f64; 3]>, Vec<[f64; 6]>) {
    let d_first: Vec<Vec<f64>> = first.iter().map(|m| diagonal_of_product(d, m)).collect();
    let d_second: Vec<Vec<f64>> = second.iter().map(|m| diagonal_of_product(d, m)).collect();
    let dipoles = local_dipoles_of(centres, d, &d_first);
    let second_moments = centres
        .iter()
        .map(|c| {
            let r = c.position;
            let mut second_moment = [0.0; 6];
            for &i in &c.aos {
                let population = d[(i, i)];
                for (k, &(x, y)) in SECOND_MOMENT_COMPONENTS.iter().enumerate() {
                    second_moment[k] -= d_second[k][i] - r[x] * d_first[y][i] - r[y] * d_first[x][i] + r[x] * r[y] * population;
                }
            }
            second_moment
        })
        .collect();
    (dipoles, second_moments)
}

/// The electronic dipole of each atom about its own centre, in the LoProp basis, from the density `d` and the
/// diagonals `d_first[x]_i = sum_j d_ij first[x]_ji` (as `local_moments`).
fn local_dipoles_of(centres: &[Centre], d: &Matrix<f64>, d_first: &[Vec<f64>]) -> Vec<[f64; 3]> {
    centres
        .iter()
        .map(|c| {
            let r = c.position;
            let mut dipole = [0.0; 3];
            for &i in &c.aos {
                let population = d[(i, i)];
                for x in 0..3 {
                    // <(r - R)_x> = <x> - R_x <1>, and <1> = delta_ij in this basis.
                    dipole[x] -= d_first[x][i] - r[x] * population;
                }
            }
            dipole
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Printing
// ---------------------------------------------------------------------------------------------

/// Populations per shell, one block per centre, several blocks side by side.
fn print_shell_populations(centres: &[Centre], ids: &[BasisFunctionId], p: &Partition, title: &str) {
    let spin = p.spin_pd.as_ref();
    let blocks: Vec<Vec<String>> = centres
        .iter()
        .filter(|centre| centre.is_printed())
        .map(|centre| {
            // (l, ordinal) -> (total, spin); sorted by l, then ordinal within l.
            let mut shells: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
            // Shells are labelled like principal quantum numbers: the k-th contracted function of l
            // is n = k + l, plus the shells of that l in a core AIMP. A label, not an orbital
            // assignment. An unrecognised core (LoProp reports it) is labelled as all-electron.
            let core = core_shells(centre).unwrap_or([0; 4]);
            for &i in &centre.aos {
                let id = &ids[i];
                let entry = shells.entry((id.get_l().unsigned_abs() as usize, id.get_shell())).or_default();
                entry.0 += p.pd[(i, i)];
                entry.1 += spin.map_or(0.0, |s| s[(i, i)]);
            }
            let row = |label: &str, total: f64, s: f64| match spin {
                Some(_) => format!("{label:<6}{:>9.4}{:>9.4}", tidy(total), tidy(s)),
                None => format!("{label:<6}{:>9.4}", tidy(total)),
            };
            let mut lines = vec![match spin {
                Some(_) => format!("{:<6}{:>9}{:>9}", centre.label, "total", "spin"),
                None => centre.label.clone(),
            }];
            let width = if spin.is_some() { 24 } else { 15 };
            lines.push("-".repeat(width));
            let (mut total, mut spin_total) = (0.0, 0.0);
            for ((l, ordinal), (t, s)) in &shells {
                let n = ordinal + l + core.get(*l).copied().unwrap_or(0);
                let shell = format!("{n:>2}{}", SHELL_LABELS.get(*l).unwrap_or(&"?"));
                lines.push(row(&shell, *t, *s));
                total += t;
                spin_total += s;
            }
            lines.push("-".repeat(width));
            lines.push(row("Sum", total, spin_total));
            lines.push(format!("{:<6}{:>9.4}", "Charge", tidy(centre.charge - total)));
            lines
        })
        .collect();
    report::say!("  {title} per shell (n = k + l for the k-th function of each l, after any AIMP core)\n");
    let (width, per_row) = if spin.is_some() { (24, 3) } else { (15, 4) };
    print_side_by_side(&blocks, width, per_row);
}

fn print_atom_summary(centres: &[Centre], charges: &[f64], spin_populations: Option<&[f64]>, valences: &[f64]) {
    let mut header = format!("  {:<8}{:>10}", "Centre", "Charge");
    if spin_populations.is_some() {
        header += &format!("{:>10}", "Spin");
    }
    header += &format!("{:>10}", "Valence");
    report::say!("{header}");
    report::say!("  {}", "-".repeat(header.len() - 2));
    for (k, centre) in centres.iter().enumerate().filter(|(_, centre)| centre.is_printed()) {
        let mut line = format!("  {:<8}{:>10.4}", centre.label, tidy(charges[k]));
        if let Some(spin) = spin_populations {
            line += &format!("{:>10.4}", tidy(spin[k]));
        }
        line += &format!("{:>10.4}", tidy(valences[k]));
        report::say!("{line}");
    }
    // The orthogonality centres together, so that the column still adds up to the total.
    let hidden: Vec<usize> = (0..centres.len()).filter(|&k| !centres[k].is_printed()).collect();
    if !hidden.is_empty() {
        let mut line = format!("  {:<8}{:>10.4}", "Orth.", tidy(hidden.iter().map(|&k| charges[k]).sum::<f64>()));
        if let Some(spin) = spin_populations {
            line += &format!("{:>10.4}", tidy(hidden.iter().map(|&k| spin[k]).sum::<f64>()));
        }
        report::say!("{line}   ({} orthogonality centre{})", hidden.len(), if hidden.len() == 1 { "" } else { "s" });
    }
    report::say!("  {}", "-".repeat(header.len() - 2));
    report::say!("  {:<8}{:>10.4}\n", "Total", tidy(charges.iter().sum::<f64>()));
}

fn print_bond_orders(centres: &[Centre], b: &[Vec<f64>], title: &str) {
    let entries: Vec<Vec<String>> = (0..centres.len())
        .flat_map(|a| (a + 1..centres.len()).map(move |c| (a, c)))
        .filter(|&(a, c)| b[a][c] >= BOND_ORDER_PRINT_THRESHOLD && centres[a].is_printed() && centres[c].is_printed())
        .map(|(a, c)| vec![format!("{:<11}{:>7.4}", format!("{}-{}", centres[a].label, centres[c].label), b[a][c])])
        .collect();
    report::say!("  {title} (>= {BOND_ORDER_PRINT_THRESHOLD})\n");
    if entries.is_empty() {
        report::say!("  none\n");
    } else {
        print_side_by_side(&entries, 18, 4);
    }
}

/// One line with the occupied (minimal) set used for each distinct element and core, e.g. "O 2s1p".
fn print_occupied_sets(centres: &[Centre], occupied_shells: &[[usize; 4]]) {
    let mut seen: Vec<(u8, AtomKind, [usize; 4])> = Vec::new();
    let mut parts = Vec::new();
    for (centre, occ) in centres.iter().zip(occupied_shells).filter(|(centre, _)| centre.is_printed()) {
        if seen.contains(&(centre.atomic_number, centre.kind, *occ)) {
            continue;
        }
        seen.push((centre.atomic_number, centre.kind, *occ));
        let set: String = occ.iter().enumerate().filter(|&(_, &n)| n > 0).map(|(l, n)| format!("{n}{}", SHELL_LABELS[l])).collect();
        let element: String = centre.label.chars().take_while(|c| c.is_alphabetic()).collect();
        parts.push(format!("{element} {}", if set.is_empty() { "none" } else { &set }));
    }
    report::say!("  Occupied (minimal) sets: {}\n", parts.join(", "));
}

/// The molecule's dipole about one named origin (Bohr).
struct MolecularDipole {
    dipole: [f64; 3],
    origin: [f64; 3],
    name: &'static str,
}

/// `charged`: the molecular dipole depends on the origin, so every entry of `molecular` is printed;
/// otherwise they are all the same and one line says so.
fn print_local_moments(centres: &[Centre], dipoles: &[[f64; 3]], second_moments: &[[f64; 6]], molecular: &[MolecularDipole], charged: bool) {
    let norm = |v: &[f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    report::say!("  Local dipoles (a.u., about each centre; bond terms split equally between the two atoms)\n");
    report::say!("  {:<8}{:>10}{:>10}{:>10}{:>10}", "Centre", "x", "y", "z", "|mu|");
    report::say!("  {}", "-".repeat(48));
    for (centre, mu) in centres.iter().zip(dipoles).filter(|(centre, _)| centre.is_printed()) {
        report::say!("  {:<8}{:>10.4}{:>10.4}{:>10.4}{:>10.4}", centre.label, tidy(mu[0]), tidy(mu[1]), tidy(mu[2]), tidy(norm(mu)));
    }
    report::say!("  {}", "-".repeat(48));
    let line = |m: &[f64; 3]| format!("  {:<8}{:>10.4}{:>10.4}{:>10.4}{:>10.4}", "Total", tidy(m[0]), tidy(m[1]), tidy(m[2]), tidy(norm(m)));
    if charged {
        for m in molecular {
            let o = m.origin;
            report::say!("{}   (about the {} at {:.4} {:.4} {:.4} bohr)", line(&m.dipole), m.name, tidy(o[0]), tidy(o[1]), tidy(o[2]));
        }
        report::say!("  The system is charged, so its dipole depends on the origin.\n");
    } else {
        report::say!("{}   (molecular; neutral, so independent of the origin)\n", line(&molecular[0].dipole));
    }

    report::say!("  Local second moments (a.u., Cartesian, not traceless, about each centre)\n");
    report::say!("  {:<8}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}", "Centre", "xx", "xy", "xz", "yy", "yz", "zz");
    report::say!("  {}", "-".repeat(68));
    for (centre, q) in centres.iter().zip(second_moments).filter(|(centre, _)| centre.is_printed()) {
        let v: Vec<String> = q.iter().map(|x| format!("{:>10.4}", tidy(*x))).collect();
        report::say!("  {:<8}{}", centre.label, v.concat());
    }
    report::say!("");
}

/// `x`, with anything that would print as -0.0000 printed as 0.0000.
fn tidy(x: f64) -> f64 {
    if x.abs() < 5e-5 { 0.0 } else { x }
}

/// Prints `blocks` (each a list of lines) `per_row` at a time, next to each other, each padded to
/// `width`, with a blank line after every row of blocks.
fn print_side_by_side(blocks: &[Vec<String>], width: usize, per_row: usize) {
    for group in blocks.chunks(per_row) {
        let height = group.iter().map(Vec::len).max().unwrap_or(0);
        for line in 0..height {
            let row: Vec<String> = group.iter().map(|b| format!("{:<width$}", b.get(line).map_or("", String::as_str))).collect();
            report::say!("  {}", row.join("    ").trim_end());
        }
        report::say!("");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both analyses of H2 (cc-pVDZ, bundled with aedelsten) run and cite their references.
    #[test]
    fn the_analyses_cite_their_references() {
        let input = "Basis set\n    H.cc-pVDZ-2\n    H 0.0 0.0 0.0\n    H 0.0 1.4 0.0\nEnd of Basis\n";
        let path = std::env::temp_dir().join(format!("properties_citations_{}.inp", std::process::id()));
        std::fs::write(&path, input).unwrap();
        let ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &aedelsten_mpi::Communicator::single());
        std::fs::remove_file(&path).ok();
        let mut ctx = ctx.unwrap();
        // Far more than H2 in cc-pVDZ needs; LoProp's moment integrals take the shell pairs.
        ctx.set_shell_pairs(None).unwrap();
        ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
        let n = ctx.get_n_cont();
        let mut overlap = Matrix::<f64>::new(n, n);
        ctx.compute_overlap_with(&ctx, overlap.get_data_mut()).unwrap();
        // The first function of each atom doubly occupied, unnormalized: enough to analyse.
        let mut total = Matrix::<f64>::new(n, n);
        total[(0, 0)] = 1.0;
        total[(n / 2, n / 2)] = 1.0;
        let density = AoDensity { total, spin: SpinDensity::ClosedShell };
        population_analysis(&ctx, &overlap, &density, "Test", Analyses::Both, None).unwrap();
        let cited = instrumentation::citations();
        for doi in ["10.1063/1.1740588", "10.1016/0009-2614(83)80005-0", "10.1007/BF01113380", "10.1063/1.1778131"] {
            assert!(cited.iter().any(|r| r.reference.doi() == Some(doi)), "{doi} not cited");
        }
    }
}
