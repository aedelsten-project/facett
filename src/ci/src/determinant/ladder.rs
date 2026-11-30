// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The spin ladder operators between determinant sectors: `S+ = sum_p a+_p,alpha a_p,beta` takes a vector of one sector
// into the sector with one alpha electron more and one beta electron fewer, `S- = sum_p a+_p,beta a_p,alpha` the other
// way. A determinant CI solves its states in one sector; spin-orbit coupling needs states of different spin at a common
// M_s, and the spin densities are taken at M_s = S, so the states are carried there (`DeterminantEngine::into_ms`).
//
// Signs: a determinant is its alpha string followed by its beta string, so moving an electron between them passes it
// over the alpha electrons: S+ carries (-1)^N_alpha of the source sector, S- (-1)^(N_alpha - 1); the rest are the two
// strings' own signs (strings.rs).
//
// Distribution: S+ and S- change the alpha string, so a target row may be any rank's. As in the kernels, every rank's
// part of the source is broadcast in turn and each rank writes only its own target rows.

use super::kernels::Context;
use super::strings::apply;

/// The doubles of scratch `spin_ladder` takes: the broadcast buffer of one vector of the source sector.
pub fn scratch_len(from: &Context) -> usize {
    from.rank_buffer_len::<f64>(1)
}

/// `out = S+ x` (`raise`) or `S- x`: `x` this rank's part of a vector of `from`'s sector, `out` this rank's part of one
/// of `to`'s (one alpha electron more for S+, one fewer for S-; the caller checks). `buf` holds `scratch_len(from)`
/// doubles. Allocates nothing. Collective.
pub fn spin_ladder(from: &Context, x: &[f64], to: &Context, raise: bool, buf: &mut [f64], out: &mut [f64]) -> Result<(), String> {
    let (source, target, mine) = (from.sector, to.sector, to.mine());
    let n_alpha = source.alpha.n_electrons;
    let passed = if raise { n_alpha } else { n_alpha - 1 };
    let pass_sign = if passed % 2 == 0 { 1.0 } else { -1.0 };
    out.fill(0.0);
    let mut outside = false;
    from.for_each_rank(x, 1, buf, |layout, part, _| {
        for (b, lb) in layout.blocks.iter().enumerate() {
            let beta_first = source.beta.group_start[source.blocks[b].beta_group];
            let block = &part[lb.offset..lb.offset + lb.rows * lb.columns];
            for (col, values) in block.chunks_exact(lb.rows.max(1)).enumerate() {
                let beta = source.beta.strings[beta_first + col];
                for (alpha, &c) in source.alpha.strings[lb.first_alpha..lb.first_alpha + lb.rows].iter().zip(values) {
                    if c == 0.0 {
                        continue;
                    }
                    // The electron leaves `losing` and joins `gaining`, from an orbital the other spin leaves empty.
                    let (losing, gaining) = if raise { (beta, *alpha) } else { (*alpha, beta) };
                    let mut open = losing & !gaining;
                    while open != 0 {
                        let p = open.trailing_zeros() as usize;
                        open &= open - 1;
                        let (Some((lost, s1)), Some((gained, s2))) = (apply(losing, p, false), apply(gaining, p, true)) else { continue };
                        let (ta, tb) = if raise { (gained, lost) } else { (lost, gained) };
                        let (Some(ia), Some(ib)) = (target.alpha.index(ta), target.beta.index(tb)) else {
                            outside = true;
                            continue;
                        };
                        if !mine.owns(ia) {
                            continue;
                        }
                        let gb = target.beta.group_of[ib] as usize;
                        let Some(tb_block) = target.block(target.alpha.group_of[ia] as usize, gb) else {
                            outside = true;
                            continue;
                        };
                        out[mine.at(tb_block, ia, ib - target.beta.group_start[gb])] += pass_sign * s1 * s2 * c;
                    }
                }
            }
        }
    })?;
    // S+ and S- keep every orbital's occupation, so the GAS limits: a target outside the sector is a mismatch of
    // spaces.
    if outside {
        return Err("spin ladder: a determinant of the source has no image in the target sector (different spaces?)".to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use aedelsten::arrays::array4d::Array4D;
    use aedelsten::arrays::matrix::Matrix;

    use crate::csf::CsfEngine;
    use crate::determinant::DeterminantEngine;
    use crate::reference::Fci;
    use crate::tests::{conformance_spaces, ras_6_orbitals, Lcg};
    use crate::{ActiveHamiltonian, CiBasis, CiEngine, CiHamiltonian, CiSpace, CiVectors};
    use runtime::communicator::Communicator;

    /// `space` in the sector `2 M_s = two_ms`, whatever its spin (the ladder does not look at it): `None` if the
    /// sector does not exist.
    fn sector(space: &CiSpace, two_ms: i64) -> Option<CiSpace> {
        CiSpace { multiplicity: space.n_electrons() + 1, ..space.clone() }.with_ms(two_ms).ok()
    }

    /// The `Delta M_s = +-1` elements: S+ and S- of a random vector, from every conformance space's sector up and down,
    /// equal the reference's literal operators determinant by determinant, on every rank's part.
    fn ladders_match_the_reference(comm: &Communicator) {
        let mut compared = 0;
        for (label, space, seed) in conformance_spaces() {
            let n = space.n_orbitals();
            for step in [2i64, -2] {
                let Some(target) = sector(&space, space.two_ms() + step) else { continue };
                let (from, to) = (DeterminantEngine::new(&space, CiBasis::Determinants, comm).unwrap(), DeterminantEngine::new(&target, CiBasis::Determinants, comm).unwrap());
                let (fci_from, fci_to) = (Fci::new(n, space.n_alpha, space.n_beta, &space.spaces), Fci::new(n, target.n_alpha, target.n_beta, &target.spaces));
                let mut rng = Lcg(if step > 0 { seed } else { seed + 100 });
                let whole: Vec<f64> = (0..fci_from.len()).map(|_| rng.next()).collect();
                let split = |det: u64| (det & ((1u64 << n) - 1), det >> n);
                let mut x = vec![0.0; from.local_len()];
                for (&det, &value) in fci_from.determinants().iter().zip(&whole) {
                    let (alpha, beta) = split(det);
                    if let Some((rank, at)) = from.owner_and_position(alpha, beta) {
                        if rank == comm.rank() {
                            x[at] = value;
                        }
                    }
                }
                let mut out = vec![0.0; to.local_len()];
                from.spin_ladder(&x, &to, &mut out).unwrap();
                let expected = fci_from.spin_ladder(&whole, step > 0, &fci_to);
                let mut mine = 0;
                for (&det, &value) in fci_to.determinants().iter().zip(&expected) {
                    let (alpha, beta) = split(det);
                    let (rank, at) = to.owner_and_position(alpha, beta).expect("the engine has every determinant of the sector");
                    if rank == comm.rank() {
                        assert!((out[at] - value).abs() < 1e-13, "{label}, 2M_s {} -> {}: {} vs the reference's {value}", space.two_ms(), target.two_ms(), out[at]);
                        mine += 1;
                    }
                }
                assert_eq!(mine, to.local_len(), "{label}: every local coefficient compared");
                compared += 1;

                // Again, counted: once per state, but it should not need the heap.
                if comm.size() == 1 {
                    let before = instrumentation::memory::thread_allocations();
                    from.spin_ladder(&x, &to, &mut out).unwrap();
                    assert_eq!(instrumentation::memory::thread_allocations() - before, 0, "{label}: allocations in spin_ladder");
                }
            }
        }
        assert!(compared >= 10, "both directions in most spaces ({compared})");
    }

    #[test]
    fn spin_ladders_match_the_reference() {
        ladders_match_the_reference(&Communicator::single());
    }

    /// One rank under `cargo test`; every rank under `mpirun -n k <test binary> on_all_ranks` (tools/mpi-ci-tests.sh).
    #[cfg(feature = "mpi")]
    #[test]
    fn spin_ladders_match_the_reference_on_all_ranks() {
        let _mpi = crate::tests::mpi_lock();
        ladders_match_the_reference(&runtime::communicator::world_for_tests());
    }

    /// A CSF vector expanded at any M_s is the spin-S state's component there. Carried from each M_s to every other by
    /// `into_ms`, it equals the same CSF vector expanded at the target: the Condon-Shortley factors and the CSFs'
    /// phases agree, so the states keep their norms and their relative signs at every M_s.
    #[test]
    fn states_carried_to_another_ms_equal_their_csf_expansion_there() {
        for (label, space) in [("CAS(4,4) triplet", CiSpace::cas(4, 4, 3).unwrap()), ("CAS(5,5) quartet", CiSpace::cas(5, 5, 4).unwrap()), ("CAS(4,5) quintet", CiSpace::cas(4, 5, 5).unwrap()), ("RAS 2+2+2 triplet", ras_6_orbitals(3))] {
            let n = space.n_orbitals();
            let (h, eri) = (Matrix::<f64>::new(n, n), Array4D::<f64>::new(n, n, n, n));
            let zero = ActiveHamiltonian::new(0.0, &h, &eri);
            let two_s = space.two_s() as i64;
            // The CSF coefficients do not depend on M_s; their expansion at 2M_s = m, as the determinant engine holds
            // it.
            let expanded = |two_m: i64, csf: &[Vec<f64>]| -> CiVectors {
                let mut engine = CsfEngine::new(&space.with_ms(two_m).unwrap(), &Communicator::single()).unwrap();
                let bound = engine.bind(&zero).unwrap();
                let local = bound.determinants().local_dimension();
                let mut out = CiVectors::zeros(local, csf.len());
                for (k, c) in csf.iter().enumerate() {
                    bound.expand(c, out.col_mut(k)).unwrap();
                }
                out
            };
            let csf_dimension = CsfEngine::new(&space, &Communicator::single()).unwrap().bind(&zero).unwrap().local_dimension();
            let mut rng = Lcg(7);
            let csf: Vec<Vec<f64>> = (0..2).map(|_| (0..csf_dimension).map(|_| rng.next()).collect()).collect();
            for from in (-two_s..=two_s).step_by(2) {
                for to in (-two_s..=two_s).step_by(2) {
                    let engine = DeterminantEngine::new(&space.with_ms(from).unwrap(), CiBasis::Determinants, &Communicator::single()).unwrap();
                    let (engine, carried) = engine.into_ms(expanded(from, &csf), to).unwrap();
                    assert_eq!(engine.space().two_ms(), to);
                    let there = expanded(to, &csf);
                    for k in 0..csf.len() {
                        let difference = carried.col(k).iter().zip(there.col(k)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                        assert!(difference < 1e-12, "{label}, 2M_s {from} -> {to}, state {k}: differs from the CSF expansion by {difference}");
                    }
                }
            }
        }
    }
}
