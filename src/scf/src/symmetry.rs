// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Point-group symmetry in the SCF: the Fock matrix averaged over the
// group once per build, where it is complete, and the converged densities checked afterwards. The group is the
// context's (`set_symmetry`); without one there is no state and nothing happens.
//
// Averaged, not checked strictly: with exact (stored) ERIs the average of F[P] is F of the averaged density, so
// averaging is the SCF of the symmetrized density, well defined from any start; restart orbitals are symmetric only to
// the convergence of the run that wrote them, which a strict check (1e-10) would refuse. What averaging cannot be
// trusted with is a density that is not totally symmetric (a partly filled degenerate shell): its averaged Fock
// matrix belongs to a different state. `check_density` catches that at the end.

use aedelsten::arrays::matrix::Matrix;
use aedelsten::AedelstenContext;
use orbitals::{PointGroup, CONVERGED_ASYMMETRY_TOLERANCE, ITERATION_ASYMMETRY_TOLERANCE};

/// The averaging of one solve and what it removed. Scratch comes from the context's buffer, which must stay resident
/// for the solve; nothing allocates per build.
pub(crate) struct FockSymmetry<'a> {
    group: PointGroup<'a>,
    largest_change: f64,
    // Fock matrices averaged so far: none while the first build checks the starting density.
    builds: usize,
    // Why a build refused its density (the callback can only panic; `call_scf` reports this instead).
    failure: Option<String>,
}

/// What symmetry did over a whole solve, for the result.
#[derive(Clone, Copy, Debug)]
pub struct FockSymmetrisation {
    /// The largest change of a single AO element of a Fock matrix, over every build: rounding for a QM region with
    /// stored ERIs; the asymmetry of the DFT grid, of direct screening or of polarizable sites otherwise.
    pub largest_change: f64,
    /// The largest non-totally-symmetric element of a converged density, relative (within
    /// `CONVERGED_ASYMMETRY_TOLERANCE`, or the solve fails).
    pub density_asymmetry: f64,
}

impl<'a> FockSymmetry<'a> {
    /// `None` without a point group.
    pub(crate) fn new(ctx: &'a AedelstenContext) -> Option<Self> {
        Some(FockSymmetry { group: PointGroup::of(ctx)?, largest_change: 0.0, builds: 0, failure: None })
    }

    /// The density of a build, checked before its Fock matrix is built (`ITERATION_ASYMMETRY_TOLERANCE`): a partly
    /// filled degenerate shell is caught in the first build instead of after the solver has stalled on a Fock matrix
    /// that belongs to another state. A refusal ends the solve: kept for `failure`, then a panic, which the trampoline
    /// turns into a failed solve.
    pub(crate) fn check_build_density(&mut self, density: &Matrix<f64>, what: &str) {
        if let Err(mut message) = self.check(density, what, "", ITERATION_ASYMMETRY_TOLERANCE) {
            // The first build's density is the start's. From a guess Fock matrix that is the aufbau occupation of its
            // eigenvalues, which cuts a degenerate set when the guess orders the orbitals wrongly near the Fermi level,
            // also for a closed-shell state that is totally symmetric: the guess is what to change, not the group.
            if self.builds == 0 {
                message.push_str(
                    ". This is the starting density: if the state should be totally symmetric (a closed shell), the start \
                     occupies only part of a degenerate set. `facett guess` (the same input and flags) writes the \
                     guess orbitals with their irreps; swap type indices (I and S) in pegamoid and run the SCF with \
                     --start on the saved file",
                );
            }
            self.failure = Some(message.clone());
            panic!("{message}");
        }
    }

    pub(crate) fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    /// Averages `fock` (an AO matrix, complete) over the group in place. Averaging does not refuse; an error here is a
    /// broken setup (no scratch), which the Fock-build callback can only report by panicking, as the induction does.
    /// `m` averaged over the group (no count of the change), for a matrix that goes with the Fock matrices.
    pub(crate) fn average(&self, m: &mut Matrix<f64>) -> Result<(), String> {
        self.group.average(m).map(|_| ())
    }

    pub(crate) fn clean(&mut self, fock: &mut Matrix<f64>) {
        let change = self.group.average(fock).expect("Fock matrix symmetrization failed");
        self.largest_change = self.largest_change.max(change);
        self.builds += 1;
    }

    pub(crate) fn largest_change(&self) -> f64 {
        self.largest_change
    }

    /// The relative non-totally-symmetric part of a converged density, or an error naming the likely cause when it is
    /// more than noise.
    pub(crate) fn check_density(&self, density: &Matrix<f64>, what: &str) -> Result<f64, String> {
        self.check(density, what, "converged ", CONVERGED_ASYMMETRY_TOLERANCE)
    }

    fn check(&self, density: &Matrix<f64>, what: &str, stage: &str, tolerance: f64) -> Result<f64, String> {
        let relative = self.group.asymmetry(density)?;
        if relative > tolerance {
            let cause = if self.group.is_abelian() {
                // Every determinant of orbitals with pure irreps has a totally symmetric density in an Abelian group;
                // this one's orbitals are not pure: a start whose degenerate orbitals (of a molecule more symmetric
                // than the group) straddle the group's irreps. Accepted: symmetry is implicit, and a diagonalization
                // does not know the group.
                "the orbitals are not symmetry-adapted: the molecule has degenerate orbitals that the starting orbitals \
                 mix across this group's irreps. Another orientation of the subgroup (--symmetry-axis) may separate \
                 them, or run in C1"
            } else {
                "a partly filled degenerate shell, whose density no averaged Fock matrix describes. Run in an Abelian \
                 subgroup (--symmetry <name>, see `facett symmetry`), where every state's density is totally \
                 symmetric, or in C1"
            };
            return Err(format!(
                "the {stage}{what}density is not totally symmetric under {} (largest asymmetric element {relative:.1e} \
                 of the largest): {cause}",
                self.group.name()
            ));
        }
        Ok(relative)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aedelsten::arrays::matrix::MatrixTrait;
    use integrals::{EriStorage, IntegralInput, Screening};

    // Water, C2v: a symmetric h1 and S, with the group set and a scratch buffer for the cleaning's scratch.
    const WATER: &str = "Basis set\n    O.STO-3G\n    O1 0.0 0.0 0.2217\nEnd of Basis\n\
                         Basis set\n    H.STO-3G\n    H1 0.0 1.4309 -0.8867\n    H2 0.0 -1.4309 -0.8867\nEnd of Basis\n";

    // `tag` keeps the input files of tests running in parallel apart.
    fn water(tag: &str) -> (AedelstenContext, IntegralInput) {
        let path = std::env::temp_dir().join(format!("scf_symmetry_test_{}_{tag}.inp", std::process::id()));
        std::fs::write(&path, WATER).unwrap();
        let mut ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
        std::fs::remove_file(&path).ok();
        ctx.set_symmetry(aedelsten::PointGroupRequest::Highest, aedelsten::SymmetryOptions::default()).unwrap();
        let screening = Screening::from_thresholds(1e-14, 1e-14);
        ctx.set_shell_pairs(screening.overlap).unwrap();
        ctx.set_scratch((1, aedelsten::arrays::scratch::ByteUnit::MiB)).unwrap();
        let integrals = IntegralInput::set_integrals(&mut ctx, None, EriStorage::Stored, false, 0.0, screening).unwrap();
        (ctx, integrals)
    }

    /// The averaging and the density check run in every Fock build: after the first call, they allocate nothing.
    #[test]
    fn the_per_build_symmetry_work_allocates_nothing() {
        let (ctx, integrals) = water("alloc");
        let mut symmetry = FockSymmetry::new(&ctx).expect("water has a point group");
        let mut fock = integrals.h1.clone();
        symmetry.clean(&mut fock);
        symmetry.check_build_density(&integrals.overlap, "");
        let before = instrumentation::memory::thread_allocations();
        for _ in 0..3 {
            symmetry.clean(&mut fock);
            symmetry.check_build_density(&integrals.overlap, "");
        }
        assert_eq!(instrumentation::memory::thread_allocations(), before);
        assert!(symmetry.largest_change() < 1e-12, "h1 of water is C2v already: {}", symmetry.largest_change());
    }

    /// A matrix that is not totally symmetric (one hydrogen's diagonal raised) is refused as a density, averaged as a
    /// Fock matrix.
    #[test]
    fn an_asymmetric_density_is_refused_and_an_asymmetric_fock_matrix_averaged() {
        let (ctx, integrals) = water("asymmetric");
        let mut symmetry = FockSymmetry::new(&ctx).unwrap();
        let mut skewed = integrals.overlap.clone();
        let last = skewed.rows() - 1; // a function on H2 only
        skewed[(last, last)] += 0.5;
        assert!(symmetry.check_density(&skewed, "").is_err());
        assert!(symmetry.check_density(&integrals.overlap, "").unwrap() < 1e-12);
        symmetry.clean(&mut skewed);
        assert!((symmetry.largest_change() - 0.25).abs() < 1e-12, "half moved to H1's image: {}", symmetry.largest_change());
        assert!(symmetry.check_density(&skewed, "").unwrap() < 1e-12, "averaged, it is symmetric");
    }

    #[test]
    fn no_point_group_no_state() {
        let path = std::env::temp_dir().join(format!("scf_symmetry_c1_{}.inp", std::process::id()));
        std::fs::write(&path, WATER).unwrap();
        let ctx = AedelstenContext::new(path.to_str().unwrap(), aedelsten::ContractionType::General, &runtime::communicator::world_for_tests()).unwrap();
        std::fs::remove_file(&path).ok();
        assert!(FockSymmetry::new(&ctx).is_none());
    }
}
