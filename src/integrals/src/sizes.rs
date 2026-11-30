// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Sizes for the integral library: its scratch (the integral scratch, measured from the basis by the driver's
// `integral_scratch`) and the pieces of the polarizable embedding's field passes.

use aedelsten::arrays::scratch::ByteUnit;

/// The pieces of the polarizable embedding's field passes over the sites not kept (aedelsten
/// `PolarizationOptions::chunking`): as many sites a piece, handed out over the ranks with a run of shell pairs, as a
/// buffer of their dense electric-field integrals (`3 n^2` doubles a site) of this size would hold; no such buffer is
/// allocated. The library's own default, chosen here so that it is this program's setting.
pub const POLARIZATION_CHUNK: (usize, ByteUnit) = (256, ByteUnit::MiB);

/// The densities one field pass of the induction's response serves (aedelsten `PolarizationOptions::response_batch`):
/// a pass evaluates each site's R tensor and each product's coefficients once for all of them, so a batch of k costs
/// about one pass and k contractions. Each slot holds a field and a dipole set, 48 bytes a site (16 slots: 52 MB on
/// 67360 sites), beside the integrals the pass reads.
pub const POLARIZATION_RESPONSE_BATCH: usize = 16;

/// A scratch buffer size in bytes.
pub fn bytes_of((size, unit): (usize, ByteUnit)) -> usize {
    size * unit.bytes_per_unit()
}

/// `bytes` as a scratch buffer size, in whole KiB (rounded up).
pub fn size_of_bytes(bytes: usize) -> (usize, ByteUnit) {
    (bytes.div_ceil(1024), ByteUnit::KiB)
}
