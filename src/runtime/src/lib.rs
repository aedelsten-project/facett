// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Process-level services that every part of the driver may use: the communicators (over aedelsten_mpi), the memory
// budget and its plans, the temporary directory, and the BLAS threads per rank. They are independent of each other,
// so they stay separate namespaces rather than one flattened API: `runtime::communicator::is_root()` reads better
// than `runtime::is_root()`.
//
// The process's Rust heap is measured by `instrumentation::memory`'s counting allocator, installed here, so that
// the program and every test binary of a crate that uses this one count their allocations (one atomic add each).

/// The memory budget of a rank and the plans made against it.
pub mod budget;
/// The communicators the distributed code works on.
pub mod communicator;
/// The options of a stage as a table of keys.
pub mod keys;
/// A stage's restart file.
pub mod restart;
/// The temporary directory.
pub mod temporary;
/// The BLAS threads per rank.
pub mod threads;

#[global_allocator]
static ALLOCATOR: instrumentation::memory::TrackingAllocator = instrumentation::memory::TrackingAllocator::new();
