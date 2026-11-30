// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Incremental Fock builds (J. Almlöf, K. Faegri, K. Korsell, J. Comput. Chem. 3, 385 (1982)): J and K are linear in
// the density, so a build computes only those of the change since the last build, D - D_ref, and adds the last
// build's. The direct build screens each quartet by the density elements it touches, and the change's shrink as the
// SCF converges, so late builds skip most quartets. The changes' rounding and screening errors add up from build to
// build: every `interval`-th build is full, so is the next one after the solver clears its history or asks for one,
// and every build once the solver asks for exact builds only (to confirm convergence). For direct ERIs only; a stored
// tensor costs the same for any density.
//
// A quartet the density screening skips leaves out up to the threshold times an element of the full density from the
// energy, however small the change's elements: in a full build that error moves little from one build to the next, in
// incremental ones it is new every build and adds up. Incremental builds therefore screen at
// `IncrementalSettings::threshold_scale` times the threshold. For 1056 functions at a Schwarz threshold of 1e-9 the
// error after the builds since the last full one is 2.1e-5 Eh at a scale of 1, 8.2e-7 at 0.1 and 1.6e-8 at 0.01; an
// incremental build there computes 58, 79 and 105 % of a full build's quartets. The pairs dropped when the ERI data is
// set up do not depend on the density and stay dropped: J and K without them are still linear in the density, so an
// incremental build reproduces their omission exactly.

use aedelsten::arrays::matrix::{Matrix, MatrixMathMut, MatrixTrait, MatrixTraitMut};

/// How the Fock builds go incremental: a full build every `interval` builds (1: every build full), the others screened
/// at `threshold_scale` times a full build's threshold.
#[derive(Clone, Copy, Debug)]
pub struct IncrementalSettings {
    /// A full build every this many builds (1: every build full).
    pub interval: usize,
    /// The incremental builds' screening threshold, as a factor on a full build's.
    pub threshold_scale: f64,
}

/// The last build's densities, J and K, per block (one restricted, alpha and beta unrestricted). Persistent memory:
/// `bytes(n, blocks)`, 3 matrices of `n^2` restricted, 6 unrestricted.
pub(crate) struct Incremental {
    interval: usize,
    threshold_scale: f64,
    builds_since_full: usize,
    full_next: bool,
    /// Every build full from now on.
    exact_only: bool,
    incremental: bool,
    /// The last build's density per block; during an incremental build, its change since then.
    densities: Vec<Matrix<f64>>,
    /// Unrestricted: the change of the total density, during an incremental build.
    total: Option<Matrix<f64>>,
    coulomb: Matrix<f64>,
    exchange: Vec<Matrix<f64>>,
}

impl Incremental {
    pub(crate) fn bytes(n: usize, blocks: usize) -> usize {
        let matrices = if blocks == 1 { 3 } else { 6 };
        matrices * n * n * size_of::<f64>()
    }

    /// For `blocks` blocks of `n` basis functions, a full build every `settings.interval` builds (at least 2).
    pub(crate) fn new(n: usize, blocks: usize, settings: IncrementalSettings) -> Self {
        let IncrementalSettings { interval, threshold_scale } = settings;
        assert!(interval >= 2, "an incremental build needs a full one at most every second build");
        let square = || Matrix::<f64>::new(n, n);
        Incremental {
            interval,
            threshold_scale,
            builds_since_full: 0,
            full_next: true,
            exact_only: false,
            incremental: false,
            densities: (0..blocks).map(|_| square()).collect(),
            total: (blocks == 2).then(square),
            coulomb: square(),
            exchange: (0..blocks).map(|_| square()).collect(),
        }
    }

    /// The next build is full.
    pub(crate) fn request_full(&mut self) {
        self.full_next = true;
    }

    /// Every build from the next on is full.
    pub(crate) fn request_exact(&mut self) {
        self.exact_only = true;
    }

    /// Builds may be incremental again after `request_exact`, the next one full.
    pub(crate) fn allow_incremental(&mut self) {
        self.exact_only = false;
        self.full_next = true;
    }

    /// Whether the last build was full.
    pub(crate) fn last_exact(&self) -> bool {
        !self.incremental
    }

    pub(crate) fn exact_from_next(&self) -> bool {
        self.exact_only
    }

    /// Starts a build of the `current` densities (per block; `total`, their sum, unrestricted). Returns whether it is
    /// incremental: then J and K are to be built from `density_change(block)` and `total_change()`.
    pub(crate) fn begin(&mut self, current: &[&Matrix<f64>]) -> bool {
        self.incremental = !self.exact_only && !self.full_next && self.builds_since_full + 1 < self.interval;
        if self.incremental {
            for (reference, &density) in self.densities.iter_mut().zip(current) {
                reference.scale_in_place(-1.0);
                reference.add_in_place(density);
            }
            if let Some(total) = self.total.as_mut() {
                total.get_data_mut().copy_from_slice(self.densities[0].get_data());
                total.add_in_place(&self.densities[1]);
            }
        }
        self.incremental
    }

    /// The screening threshold's scale for the build begun last.
    pub(crate) fn threshold_scale(&self) -> f64 {
        if self.incremental { self.threshold_scale } else { 1.0 }
    }

    pub(crate) fn density_change(&self, block: usize) -> &Matrix<f64> {
        &self.densities[block]
    }

    pub(crate) fn total_change(&self) -> &Matrix<f64> {
        self.total.as_ref().expect("the total density's change is kept for an unrestricted build only")
    }

    /// Ends the build begun with `current`: after an incremental build adds the last build's J and K to `coulomb`
    /// and `exchange` (those of the change), then keeps the densities, J and K as the next build's reference.
    pub(crate) fn finish(&mut self, current: &[&Matrix<f64>], coulomb: &mut Matrix<f64>, exchange: &mut [&mut Matrix<f64>]) {
        if self.incremental {
            coulomb.add_in_place(&self.coulomb);
            for (k, reference) in exchange.iter_mut().zip(&self.exchange) {
                k.add_in_place(reference);
            }
            self.builds_since_full += 1;
        } else {
            self.builds_since_full = 0;
            self.full_next = false;
        }
        for (reference, &density) in self.densities.iter_mut().zip(current) {
            reference.get_data_mut().copy_from_slice(density.get_data());
        }
        self.coulomb.get_data_mut().copy_from_slice(coulomb.get_data());
        for (reference, k) in self.exchange.iter_mut().zip(exchange.iter()) {
            reference.get_data_mut().copy_from_slice(k.get_data());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(n: usize, value: f64) -> Matrix<f64> {
        let mut m = Matrix::<f64>::new(n, n);
        m.get_data_mut().fill(value);
        m
    }

    /// A linear stand-in for J and K (J = 2 D_total, K_s = -D_s), so an incremental build must reproduce the full one.
    fn build(densities: &[&Matrix<f64>], total: &Matrix<f64>, coulomb: &mut Matrix<f64>, exchange: &mut [&mut Matrix<f64>]) {
        coulomb.get_data_mut().copy_from_slice(total.get_data());
        coulomb.scale_in_place(2.0);
        for (k, d) in exchange.iter_mut().zip(densities) {
            k.get_data_mut().copy_from_slice(d.get_data());
            k.scale_in_place(-1.0);
        }
    }

    #[test]
    fn incremental_builds_add_up_to_the_full_one_and_every_interval_th_is_full() {
        let n = 3;
        let mut incremental = Incremental::new(n, 2, IncrementalSettings { interval: 3, threshold_scale: 1.0 });
        let (mut j, mut ka, mut kb) = (filled(n, 0.0), filled(n, 0.0), filled(n, 0.0));
        let mut kinds = Vec::new();
        for step in 0..7 {
            let (a, b) = (filled(n, 1.0 + 0.1 * step as f64), filled(n, 0.5 - 0.05 * step as f64));
            let mut total = a.clone();
            total.add_in_place(&b);
            let is_incremental = incremental.begin(&[&a, &b]);
            kinds.push(is_incremental);
            if is_incremental {
                let (da, db) = (incremental.density_change(0).clone(), incremental.density_change(1).clone());
                build(&[&da, &db], incremental.total_change(), &mut j, &mut [&mut ka, &mut kb]);
            } else {
                build(&[&a, &b], &total, &mut j, &mut [&mut ka, &mut kb]);
            }
            incremental.finish(&[&a, &b], &mut j, &mut [&mut ka, &mut kb]);
            for (got, want) in [(&j, 2.0 * total[(0, 0)]), (&ka, -a[(0, 0)]), (&kb, -b[(0, 0)])] {
                assert!(got.get_data().iter().all(|v| (v - want).abs() < 1e-14), "step {step}");
            }
            if step == 4 {
                incremental.request_full();
            }
        }
        assert_eq!(kinds, [false, true, true, false, true, false, true]);
    }
}
