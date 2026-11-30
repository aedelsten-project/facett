// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// PC- and SC-NEVPT2 (C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, J.-P. Malrieu, J. Chem. Phys. 114, 10252
// (2001); C. Angeli, R. Cimiraglia, J.-P. Malrieu, J. Chem. Phys. 117, 9138 (2002)), on the CASPT2 cases with Dyall's
// H0, which does not couple them. Per case and set of external indices the block of H_D - E_0 is K + Delta_ext S
// (`dyall`; Delta_ext the external orbital energies, as `fock_block`). In the case's orthonormal basis X,
// X^T K X = W e W^T; with v = (X W)^T V,
//
//   PC: E2 = - sum_k v_k^2 / (e_k + Delta_ext),
//   SC: one function per set, P H|0>, of norm N = sum_k v_k^2 and energy D = sum_k v_k^2 (e_k + Delta_ext) above E_0:
//       E2 = - N^2 / D.
//
// SC is contracted in two ways: per case (OpenMolcas's), or per set of external indices with the + and - couplings of
// a pair case together (Angeli's, the oracle's): H_D does not couple them, so the merged function has N and D summed.
//
// Dyall's H0 does not couple the cases, so no amplitude vector is held: a class's cases (a pair case's + and -
// together) are worked group by group of external sets (`Case::group_columns`: the sets sharing the class's slowest
// indices, which hold the + and - sets of the same indices together), a chunk of groups at a time, their amplitudes
// made from V's chunk and used at once. Over the ranks each takes a contiguous run of every class's groups; the
// energies are summed. For QD-NEVPT2 a root keeps its cases' bases (`Nevpt2Bases`), and a coupling remakes the root's
// own V beside the pair's, chunk by chunk.

use std::ops::Range;

use aedelsten::arrays::matrix::{ColumnFactor, Factor, Matrix, MatrixMath, MatrixTrait, MatrixTraitMut, MatrixViewMut};
use aedelsten::arrays::vector_math;
use runtime::communicator::Communicator;

use crate::cases::Case;
use crate::densities::Densities;
use crate::dyall::{dyall_block, ActiveIntegrals, Inserted, Kollmar};
use crate::fock_block::external_energy;
use crate::integrals::IntegralClasses;
use crate::orthonormal::{orthonormal_basis, LinearDependence};
use crate::overlap::overlap;
use crate::rhs::rhs;
use crate::second_order::{self, WithinSpace};

/// The second-order energies, per case in case order.
#[derive(Debug, Clone)]
pub struct Nevpt2Result {
    /// PC-NEVPT2.
    pub pc: Vec<(Case, f64)>,
    /// SC contracted per case (OpenMolcas's).
    pub sc: Vec<(Case, f64)>,
    /// SC contracted per set of external indices (Angeli's): per case group (B, E, F, G, H their + and - together,
    /// reported under the + case).
    pub sc_external: Vec<(Case, f64)>,
    /// The reference weights `1 / (1 + <Psi1|Psi1>)` of PC and of SC (per case).
    pub pc_reference_weight: f64,
    /// SC (per case).
    pub sc_reference_weight: f64,
}

impl Nevpt2Result {
    /// The sum of a by-case list.
    pub fn total(by_case: &[(Case, f64)]) -> f64 {
        by_case.iter().map(|(_, e)| e).sum()
    }
}

/// The columns of a case's V made at once: at most this many doubles before projection, or one group.
const RHS_CHUNK: usize = 1 << 20;

/// One case of a root in the basis Y = X W that diagonalizes Dyall's block in the case's orthonormal basis X: the
/// metric S (labels x labels), Y (labels x k) and the eigenvalues e (k).
struct Member {
    case: Case,
    s: Matrix<f64>,
    y: Matrix<f64>,
    e: Vec<f64>,
}

/// What a root keeps of its NEVPT2 for QD-NEVPT2's couplings (`couplings`): its cases' bases (`Member`), the orbital
/// energies, and H's PC and SC (per case) energies. Memory: each case's S and Y, at most 2 m^2 doubles.
pub struct Nevpt2Bases {
    members: Vec<Member>,
    energies: Vec<f64>,
    dims: [usize; 3],
    h: [f64; 2],
    comm: Communicator,
}

/// The chunks of `groups` of the class of `plus`: runs of groups whose V over `labels` rows (the class's largest) holds
/// at most `RHS_CHUNK` doubles in the + case, at least one group each.
fn chunks(plus: Case, groups: Range<usize>, ni: usize, labels: usize) -> impl Iterator<Item = Range<usize>> {
    let width = (RHS_CHUNK / labels.max(1)).max(1);
    let mut start = groups.start;
    std::iter::from_fn(move || {
        if start >= groups.end {
            return None;
        }
        let first = plus.group_columns(start, ni).start;
        let mut end = start + 1;
        while end < groups.end && plus.group_columns(end, ni).end - first <= width {
            end += 1;
        }
        let chunk = start..end;
        start = end;
        Some(chunk)
    })
}

/// The first `rows x columns` of `scratch`'s data as a matrix: a chunk's part of scratch sized for the largest.
fn leading(scratch: &mut Matrix<f64>, rows: usize, columns: usize) -> MatrixViewMut<'_, f64> {
    MatrixViewMut::new(rows, columns, &mut scratch.get_data_mut()[..rows * columns])
}

/// The case's basis for the root (`Member`), or none if it has no function (no label, no external set, or nothing left
/// after the linear-dependence cut).
fn member(case: Case, d: &Densities, inserted: &Inserted, kollmar: &Kollmar, h: &ActiveIntegrals<'_>, cut: &LinearDependence, [ni, na, ns]: [usize; 3]) -> Result<Option<Member>, String> {
    let m = case.label_count(na);
    if m == 0 || case.external_count(ni, ns) == 0 {
        return Ok(None);
    }
    let mut s = Matrix::<f64>::new(m, m);
    overlap(case, d, &mut s.view_mut());
    let (x, _) = orthonormal_basis(&s, cut);
    if x.cols() == 0 {
        return Ok(None);
    }
    let mut k = Matrix::<f64>::new(m, m);
    dyall_block(case, d, inserted, Some(kollmar), h, &mut k.view_mut())?;
    let (e, w) = x.view_transposed().matmul(&k.matmul(&x)).eigenvectors();
    Ok(Some(Member { case, s, y: x.matmul(&w), e: e.to_vec() }))
}

/// The positions in `Case::ALL`.
fn index(case: Case) -> usize {
    Case::ALL.iter().position(|&c| c == case).expect("a case")
}

/// PC- and SC-NEVPT2 for the densities `d`, the integral classes `g`, the orbital energies `energies` over the
/// correlated orbitals (inactive, active, secondary; the diagonal of the state's Fock matrix) and Dyall's active
/// integrals `h` with their intermediates (`Inserted`, `Kollmar`, of the same reference), the same on every rank of
/// `comm`, the external sets split over them; with the root's bases for QD-NEVPT2's couplings; with `density`, the
/// within-space blocks of PC's second-order density added to it (`second_order::WithinSpace::over_ranks`: the
/// amplitudes of every case but H kept over this rank's groups, H's remade from its V). Collective.
#[allow(clippy::too_many_arguments)]
pub fn nevpt2(d: &Densities, g: &IntegralClasses, energies: &[f64], h: &ActiveIntegrals<'_>, inserted: &Inserted, kollmar: &Kollmar, cut: &LinearDependence, comm: &Communicator, mut density: Option<&mut WithinSpace>) -> Result<(Nevpt2Result, Nevpt2Bases), String> {
    let dims @ [ni, na, ns] = [g.inactive, g.active, g.secondary];
    let (inactive, rest) = energies.split_at(ni);
    let secondary = &rest[na..na + ns];
    let cases = Case::ALL.len();
    // Per case PC and SC (per case); per class Angeli's SC (under its + case); <Psi1|Psi1> of PC and SC: one sum.
    let mut sums = vec![0.0; 3 * cases + 2];
    let mut members = Vec::new();
    // With the density, every case's PC amplitudes but H's over this rank's columns (k x columns), by case.
    let mut kept: Vec<Option<Matrix<f64>>> = Case::ALL.iter().map(|_| None).collect();
    for plus in Case::ALL.into_iter().filter(|&case| case.plus() == case) {
        let _class = instrumentation::fine_span(plus.span_label());
        let class: Vec<Member> = Case::ALL.into_iter().filter(|case| case.plus() == plus).map(|case| member(case, d, inserted, kollmar, h, cut, dims)).collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect();
        let labels = class.iter().map(|m| m.y.rows()).max().unwrap_or(0);
        let groups = plus.rank_groups(ni, ns, comm.rank(), comm.size());
        // Scratch for the largest chunk: V and V in the basis per case, N and D per set of the + case.
        let width = chunks(plus, groups.clone(), ni, labels).map(|chunk| plus.columns_of_groups(&chunk, ni).len()).max().unwrap_or(0);
        let (mut raw, mut projected) = (Matrix::<f64>::new(labels, width), Matrix::<f64>::new(labels, width));
        let mut merged = vec![[0.0; 2]; width];
        if density.is_some() && plus != Case::HPlus {
            for member in &class {
                kept[index(member.case)] = Some(Matrix::new(member.y.cols(), member.case.columns_of_groups(&groups, ni).len()));
            }
        }
        for chunk in chunks(plus, groups.clone(), ni, labels) {
            let first = plus.columns_of_groups(&chunk, ni).start;
            merged.fill([0.0; 2]);
            for member in &class {
                let (case, (m, k)) = (member.case, (member.y.rows(), member.y.cols()));
                let held = case.columns_of_groups(&groups, ni).start;
                let columns = case.columns_of_groups(&chunk, ni);
                let (mut raw, mut projected) = (leading(&mut raw, m, columns.len()), leading(&mut projected, k, columns.len()));
                rhs(case, d, g, &member.s.view(), columns.clone(), &mut raw);
                member.y.view_transposed().matmul_prealloc(&raw, &mut projected);
                let (mut e_pc, mut e_sc, mut cc_pc, mut cc_sc) = (0.0, 0.0, 0.0, 0.0);
                for ((column, external), global) in projected.iter_col().zip(case.external_sets_in(columns.clone(), ni, ns)).zip(columns) {
                    let shift = external_energy(case, external, inactive, secondary);
                    let (mut norm, mut energy) = (0.0, 0.0);
                    if let Some(kept) = kept[index(case)].as_mut() {
                        for (t, (v, e)) in kept.get_col_mut(global - held).iter_mut().zip(column.iter().zip(&member.e)) {
                            *t = -v / (e + shift);
                        }
                    }
                    for (v, e) in column.iter().zip(&member.e) {
                        let c = v / (e + shift);
                        e_pc -= v * c;
                        cc_pc += c * c;
                        norm += v * v;
                        energy += v * v * (e + shift);
                    }
                    if norm > 1e-14 {
                        e_sc -= norm * norm / energy;
                        cc_sc += norm * norm * norm / (energy * energy);
                    }
                    let set = &mut merged[plus.external_index(external, ni) - first];
                    set[0] += norm;
                    set[1] += energy;
                }
                let at = index(case);
                sums[at] += e_pc;
                sums[cases + at] += e_sc;
                sums[3 * cases] += cc_pc;
                sums[3 * cases + 1] += cc_sc;
            }
            sums[2 * cases + index(plus)] -= merged.iter().filter(|[norm, _]| *norm > 1e-14).map(|[norm, energy]| norm * norm / energy).sum::<f64>();
        }
        members.extend(class);
    }
    comm.sum(&mut sums).map_err(|e| e.to_string())?;
    if let Some(density) = density.as_deref_mut() {
        let member_of = |case: Case| members.iter().find(|member| member.case == case);
        let held = |case: Case| member_of(case).map_or(0..0, |_| case.columns_of_groups(&case.rank_groups(ni, ns, comm.rank(), comm.size()), ni));
        let mut make = |case: Case, columns: Range<usize>, out: &mut [f64]| -> Result<(), String> {
            let member = member_of(case).ok_or_else(|| format!("NEVPT2 density: case {} has no functions", case.name()))?;
            if let Some(kept) = &kept[index(case)] {
                let first = held(case).start;
                out.copy_from_slice(kept.view_columns(columns.start - first..columns.end - first).get_data());
                return Ok(());
            }
            // H: one function per column, -v / (e + Delta_ext), v = Y^T V.
            let mut raw = Matrix::<f64>::new(member.y.rows(), columns.len());
            rhs(case, d, g, &member.s.view(), columns.clone(), &mut raw.view_mut());
            let projected = member.y.view_transposed().matmul(&raw);
            for ((o, column), external) in out.chunks_exact_mut(member.e.len()).zip(projected.iter_col()).zip(case.external_sets_in(columns, ni, ns)) {
                let shift = external_energy(case, external, inactive, secondary);
                for ((o, v), e) in o.iter_mut().zip(column).zip(&member.e) {
                    *o = -v / (e + shift);
                }
            }
            Ok(())
        };
        let blocks = WithinSpace::over_ranks([ni, ns], &|case| member_of(case).map_or(0, |member| member.y.cols()), &held, &mut make, second_order::BUFFER, comm)?;
        vector_math::add_in_place(density.holes.get_data_mut(), blocks.holes.get_data());
        vector_math::add_in_place(density.particles.get_data_mut(), blocks.particles.get_data());
    }
    let by_case = |offset: usize| -> Vec<(Case, f64)> { Case::ALL.iter().enumerate().map(|(k, &case)| (case, sums[offset + k])).collect() };
    let (pc, sc) = (by_case(0), by_case(cases));
    let sc_external = Case::ALL.iter().enumerate().filter(|&(_, &case)| case.plus() == case).map(|(k, &case)| (case, sums[2 * cases + k])).collect();
    let h_part = |by_case: &[(Case, f64)]| by_case.iter().filter(|(case, _)| case.plus() == Case::HPlus).map(|(_, e)| e).sum::<f64>();
    let bases = Nevpt2Bases { members, energies: energies.to_vec(), dims, h: [h_part(&pc), h_part(&sc)], comm: comm.clone() };
    let result = Nevpt2Result { pc, sc, sc_external, pc_reference_weight: 1.0 / (1.0 + sums[3 * cases]), sc_reference_weight: 1.0 / (1.0 + sums[3 * cases + 1]) };
    Ok((result, bases))
}

impl Nevpt2Bases {
    /// `<I|H|Psi1_J>` of PC and of SC (per case), this root being J (QD-NEVPT2): with its own densities `own` (as for
    /// `nevpt2`) and those of the pair (bra J, ket I) `pair`, and the integral classes `g`, all in J's orbitals. Per
    /// case the sum over its sets of c . (Y^T V^JI), c the root's amplitudes remade from its own V (PC -v / (e +
    /// Delta), SC -(N / D) v), each rank its groups. H's V is its metric (4 gamma0, 12 gamma0) times integrals alone,
    /// so its V^JI is gamma0^JI / gamma0^JJ times its own V and its part is that times its E2. Once per pair.
    /// Collective.
    pub fn couplings(&self, own: &Densities, pair: &Densities, g: &IntegralClasses) -> Result<(f64, f64), String> {
        let [ni, na, ns] = self.dims;
        let (inactive, rest) = self.energies.split_at(ni);
        let secondary = &rest[na..na + ns];
        let mut sum = [0.0; 2];
        for member in self.members.iter().filter(|member| member.case.plus() != Case::HPlus) {
            let (case, (m, k)) = (member.case, (member.y.rows(), member.y.cols()));
            let mut s = Matrix::<f64>::new(m, m);
            overlap(case, pair, &mut s.view_mut());
            let groups = case.rank_groups(ni, ns, self.comm.rank(), self.comm.size());
            // Scratch for the largest chunk: both V, and both in the basis.
            let width = chunks(case.plus(), groups.clone(), ni, m).map(|chunk| case.columns_of_groups(&chunk, ni).len()).max().unwrap_or(0);
            let mut scratch = [m, m, k, k].map(|rows| Matrix::<f64>::new(rows, width));
            for chunk in chunks(case.plus(), groups, ni, m) {
                let columns = case.columns_of_groups(&chunk, ni);
                let [own_raw, pair_raw, v, w] = &mut scratch;
                let width = columns.len();
                let (mut own_raw, mut pair_raw, mut v, mut w) = (leading(own_raw, m, width), leading(pair_raw, m, width), leading(v, k, width), leading(w, k, width));
                rhs(case, own, g, &member.s.view(), columns.clone(), &mut own_raw);
                rhs(case, pair, g, &s.view(), columns.clone(), &mut pair_raw);
                member.y.view_transposed().matmul_prealloc(&own_raw, &mut v);
                member.y.view_transposed().matmul_prealloc(&pair_raw, &mut w);
                for ((v, w), external) in v.iter_col().zip(w.iter_col()).zip(case.external_sets_in(columns.clone(), ni, ns)) {
                    let shift = external_energy(case, external, inactive, secondary);
                    let (mut norm, mut energy, mut overlap) = (0.0, 0.0, 0.0);
                    for ((v, w), e) in v.iter().zip(w).zip(&member.e) {
                        sum[0] -= v / (e + shift) * w;
                        norm += v * v;
                        energy += v * v * (e + shift);
                        overlap += v * w;
                    }
                    if norm > 1e-14 {
                        sum[1] -= norm / energy * overlap;
                    }
                }
            }
        }
        self.comm.sum(&mut sum).map_err(|e| e.to_string())?;
        let ratio = pair.gamma0 / own.gamma0;
        Ok((sum[0] + ratio * self.h[0], sum[1] + ratio * self.h[1]))
    }
}

/// What `nevpt2` holds on a rank of its cases at most, in bytes, over `ni` inactive, `na` active and `ns` secondary
/// orbitals (memory plans): every case's S and Y kept (2 m^2), and per class the chunk's V and V in the basis and
/// N and D per set (`RHS_CHUNK` each, or one group).
pub fn cases_bytes([ni, na, ns]: [usize; 3]) -> usize {
    let bases: usize = Case::ALL.iter().map(|case| 2 * case.label_count(na).pow(2)).sum();
    let chunk = Case::ALL
        .iter()
        .map(|&case| {
            let (m, group) = (case.label_count(na), if case.group_count(ni, ns) > 0 { case.group_columns(case.group_count(ni, ns) - 1, ni).len() } else { 0 });
            (2 * m + 2) * group.max(RHS_CHUNK / m.max(1))
        })
        .max()
        .unwrap_or(0);
    8 * (bases + chunk)
}

/// What `Nevpt2Bases::couplings` holds at once on a rank, in bytes, at most (memory plans): the pair's S and, for a
/// chunk, both V and both projections.
pub fn couplings_bytes([ni, na, ns]: [usize; 3]) -> usize {
    let largest = Case::ALL.iter().map(|&case| {
        let (m, group) = (case.label_count(na), if case.group_count(ni, ns) > 0 { case.group_columns(case.group_count(ni, ns) - 1, ni).len() } else { 0 });
        m * m + 4 * m * group.max(RHS_CHUNK / m.max(1))
    });
    8 * largest.max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use ci::ic_reference::{ic_energies, IcEnergies, Orbitals, Problem};
    use ci::CiSpace;

    use super::*;
    use crate::test_support::{active_integrals, chain, Chain, ReferenceVectors};

    /// PC-NEVPT2 per class and SC-NEVPT2 per class (Angeli's contraction) against the brute-force oracle in the same
    /// orbitals; a singlet, a doublet and a triplet. OpenMolcas's per-case SC differs from Angeli's only where a pair
    /// case has its + and - parts both (checked to differ here, so the comparison is not empty).
    #[test]
    fn nevpt2_matches_the_brute_force_reference() {
        for (ni, na, ns, n_alpha, n_beta, seed) in [(2, 2, 2, 1, 1, 101), (2, 3, 2, 2, 1, 102), (2, 3, 2, 2, 0, 103)] {
            let label = format!("{ni} inactive, CAS({}, {na}) 2S = {}, {ns} secondary", n_alpha + n_beta, n_alpha - n_beta);
            let spaces = [ni, na, ns];
            let Chain { d, classes, f, h, eri, active, c } = chain(spaces, n_alpha, n_beta, seed, 0.0);
            let (k, g) = active_integrals(&h, &eri, spaces);
            let integrals = ActiveIntegrals { k: &k, g: &g };
            let inserted = Inserted::new(&d, &integrals);
            let kollmar = Kollmar::new(&ReferenceVectors(&active), &c, &g).unwrap();
            let energies: Vec<f64> = (0..ni + na + ns).map(|p| f[(p, p)]).collect();
            let (ours, _) = nevpt2(&d, &classes, &energies, &integrals, &inserted, &kollmar, &LinearDependence::default(), &Communicator::single(), None).unwrap();

            let space = CiSpace::cas(n_alpha + n_beta, na, n_alpha - n_beta + 1).unwrap();
            let oracle = ic_energies(&Problem { core: 0.0, h: &h, eri: &eri, orbitals: Orbitals { inactive: ni, active: na, secondary: ns }, space: &space, root: 0 });
            for ((class, pc_expected), (_, sc_expected)) in oracle.pc_nevpt2.iter().zip(&oracle.sc_nevpt2) {
                let of_class = |by_case: &[(Case, f64)]| -> f64 { by_case.iter().filter(|(case, _)| case.external() == (class.holes, class.particles)).map(|(_, e)| e).sum() };
                assert!((of_class(&ours.pc) - pc_expected).abs() < 1e-9, "{label}: PC {class:?}: ours {}, brute force {pc_expected}", of_class(&ours.pc));
                assert!((of_class(&ours.sc_external) - sc_expected).abs() < 1e-9, "{label}: SC {class:?}: ours {}, brute force {sc_expected}", of_class(&ours.sc_external));
            }
            assert!((Nevpt2Result::total(&ours.pc) - IcEnergies::total(&oracle.pc_nevpt2)).abs() < 1e-9, "{label}: PC total");
            assert!((Nevpt2Result::total(&ours.sc) - Nevpt2Result::total(&ours.sc_external)).abs() > 1e-8, "{label}: the two SC contractions should differ here");
        }
    }

    /// Over the ranks (each its run of every class's groups, some none at 4 ranks with 2 secondary) every energy, both
    /// reference weights and <0|H|Psi1> (the coupling of the root with itself: its E2) equal one rank's. One rank under
    /// `cargo test`; every rank under `mpirun -n k <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[test]
    fn nevpt2_over_the_ranks_equals_one_rank_on_all_ranks() {
        let world = runtime::communicator::world_for_tests();
        for (ni, na, ns, seed) in [(2, 3, 5, 121), (3, 2, 6, 122), (2, 2, 2, 123)] {
            let label = format!("{ni} inactive, {na} active, {ns} secondary, {} rank(s)", world.size());
            let spaces = [ni, na, ns];
            let Chain { d, classes, f, h, eri, active, c } = chain(spaces, 2, 1.min(na - 1), seed, 0.05);
            let (k, g) = active_integrals(&h, &eri, spaces);
            let integrals = ActiveIntegrals { k: &k, g: &g };
            let inserted = Inserted::new(&d, &integrals);
            let kollmar = Kollmar::new(&ReferenceVectors(&active), &c, &g).unwrap();
            let energies: Vec<f64> = (0..ni + na + ns).map(|p| f[(p, p)]).collect();
            let run = |comm: &Communicator| nevpt2(&d, &classes, &energies, &integrals, &inserted, &kollmar, &LinearDependence::default(), comm, None).unwrap();
            let ((one, one_bases), (many, many_bases)) = (run(&Communicator::single()), run(&world));
            let close = |a: f64, b: f64, what: &str| assert!((a - b).abs() < 1e-11, "{label}: {what} {a} on one rank, {b} over the ranks");
            for (name, a, b) in [("PC", &one.pc, &many.pc), ("SC", &one.sc, &many.sc), ("Angeli's SC", &one.sc_external, &many.sc_external)] {
                for ((case, x), (_, y)) in a.iter().zip(b) {
                    close(*x, *y, &format!("{name} of {}", case.name()));
                }
            }
            close(one.pc_reference_weight, many.pc_reference_weight, "PC reference weight");
            close(one.sc_reference_weight, many.sc_reference_weight, "SC reference weight");
            let ((pc, sc), (pc_many, sc_many)) = (one_bases.couplings(&d, &d, &classes).unwrap(), many_bases.couplings(&d, &d, &classes).unwrap());
            close(pc, pc_many, "<0|H|Psi1> of PC");
            close(sc, sc_many, "<0|H|Psi1> of SC");
            close(pc, Nevpt2Result::total(&one.pc), "<0|H|Psi1> of PC against its E2");
            close(sc, Nevpt2Result::total(&one.sc), "<0|H|Psi1> of SC against its E2");
        }
    }

    /// QD-NEVPT2's couplings: per state J its own Fock matrix and pseudocanonical orbitals (integrals, densities and
    /// pairs rotated as the stage does; Kollmar from J's CI vector in the original orbitals, then rotated), its PC and
    /// SC first-order functions, and <I|H|Psi1_J> for every I. QD-PC against the oracle (|couplings| and H_eff's
    /// eigenvalues, to 1e-9); for both, <J|H|Psi1_J> is the state's E2. A singlet with two roots, a doublet with three.
    #[test]
    fn qd_nevpt2_couplings_match_the_brute_force_reference() {
        use aedelsten::arrays::matrix::MatrixMathMut;
        use aedelsten::arrays::scratch::{Scratch, ByteUnit};
        use ci::ic_reference::qd_pc_nevpt2;

        use crate::pseudocanonical::pseudocanonical;
        use crate::test_support::{cas_states, inactive_fock, pair_densities, rotate, separated_hamiltonian, state_fock};

        for (ni, na, ns, n_alpha, n_beta, roots, seed) in [(2, 2, 2, 1, 1, vec![0, 1], 111), (1, 3, 2, 2, 1, vec![0, 1, 2], 112)] {
            let spaces = [ni, na, ns];
            let label = format!("{ni} inactive, CAS({}, {na}) 2S = {}, {ns} secondary, roots {roots:?}", n_alpha + n_beta, n_alpha - n_beta);
            let (h, eri) = separated_hamiltonian(spaces, seed);
            let (active, states) = cas_states(&h, &eri, spaces, n_alpha, n_beta, &roots);
            let (_, g_original) = active_integrals(&h, &eri, spaces);
            let k = roots.len();
            let (mut pc, mut sc) = (Matrix::<f64>::new(k, k), Matrix::<f64>::new(k, k));
            let mut scratch = Scratch::new(64, ByteUnit::MiB).unwrap();
            let block = |m: &Matrix<f64>| {
                let mut out = Matrix::<f64>::new(na, na);
                for (target, source) in out.iter_mut().zip(m.view_columns(ni..ni + na).iter()) {
                    target.copy_from_slice(&source[ni..ni + na]);
                }
                out
            };
            for ((_, cj), (pc_column, sc_column)) in states.iter().zip(pc.iter_mut().zip(sc.iter_mut())) {
                let f = state_fock(&h, &eri, ni, &active.rdm1(cj, cj));
                let rotation = pseudocanonical(&f, spaces).rotation;
                let f_pseudo = rotation.view_transposed().matmul(&f.matmul(&rotation));
                let (f_active, u_active) = (block(&f), block(&rotation));
                let (h_j, eri_j) = rotate(&h, &eri, &rotation);
                let classes = IntegralClasses::from_dense(ni, na, ns, inactive_fock(&h_j, &eri_j, ni), &eri_j);
                let mut d = pair_densities(&active, cj, cj, Some(&f_active));
                d.rotate(&u_active.view(), &scratch.get_arena()).unwrap();
                let (k_j, g_j) = active_integrals(&h_j, &eri_j, spaces);
                let integrals = ActiveIntegrals { k: &k_j, g: &g_j };
                let inserted = Inserted::new(&d, &integrals);
                let mut kollmar = Kollmar::new(&ReferenceVectors(&active), cj, &g_original).unwrap();
                kollmar.rotate(&u_active.view(), &scratch.get_arena()).unwrap();
                let energies: Vec<f64> = (0..ni + na + ns).map(|p| f_pseudo[(p, p)]).collect();
                let (result, bases) = nevpt2(&d, &classes, &energies, &integrals, &inserted, &kollmar, &LinearDependence::default(), &Communicator::single(), None).unwrap();
                for ((pc_value, sc_value), (_, ci)) in pc_column.iter_mut().zip(sc_column.iter_mut()).zip(&states) {
                    let mut pair = pair_densities(&active, cj, ci, None);
                    pair.rotate(&u_active.view(), &scratch.get_arena()).unwrap();
                    (*pc_value, *sc_value) = bases.couplings(&d, &pair, &classes).unwrap();
                    if ci == cj {
                        assert!((*pc_value - Nevpt2Result::total(&result.pc)).abs() < 1e-11, "{label}: <J|H|Psi1_J> is PC's E2");
                        assert!((*sc_value - Nevpt2Result::total(&result.sc)).abs() < 1e-11, "{label}: <J|H|Psi1_J> is SC's E2");
                    }
                }
            }
            let space = CiSpace::cas(n_alpha + n_beta, na, n_alpha - n_beta + 1).unwrap();
            let oracle = qd_pc_nevpt2(&Problem { core: 0.0, h: &h, eri: &eri, orbitals: Orbitals { inactive: ni, active: na, secondary: ns }, space: &space, root: 0 }, &roots);
            for (ours, theirs) in pc.get_data().iter().zip(oracle.coupling.get_data()) {
                assert!((ours.abs() - theirs.abs()).abs() < 1e-9, "{label}: QD-PC coupling {ours} vs brute force {theirs}");
            }
            let mut heff = pc.transpose();
            heff.add_in_place(&pc);
            heff.scale_in_place(0.5);
            for (i, energy) in oracle.reference_energies.iter().enumerate() {
                heff[(i, i)] += energy;
            }
            let ((ours, _), (theirs, _)) = (heff.eigenvectors(), oracle.heff.eigenvectors());
            for (n, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
                assert!((a - b).abs() < 1e-9, "{label}: QD-PC-NEVPT2 energy {n}: {a} vs brute force {b}");
            }
        }
    }
}

