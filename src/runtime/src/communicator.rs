// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The communicators the program's distributed code works on (`aedelsten_mpi`), and the world's, set once by the
// program from its MPI session before anything runs. Output that exists once (the report, the files) is the world
// root's. A group of ranks working apart (the SCEI's ion groups) runs its work inside `in_group`: there `world()` is
// the group, so the system, the SCF and the XC distribute over it without being told.

use std::cell::RefCell;
use std::sync::OnceLock;

pub use aedelsten_mpi::Communicator;
use aedelsten_mpi::ThreadLevel;

/// The thread level the program asks MPI for: only the main thread calls MPI; BLAS's threads never do.
pub const THREAD_LEVEL: ThreadLevel = ThreadLevel::Funneled;

static WORLD: OnceLock<Communicator> = OnceLock::new();

thread_local! {
    /// The group `in_group` runs work on, if any.
    static GROUP: RefCell<Option<Communicator>> = const { RefCell::new(None) };
}

/// Sets the world: once, by the program, from its MPI session (`aedelsten_mpi::Session::world`), before anything
/// that reports or distributes work.
pub fn set_world(world: Communicator) -> Result<(), String> {
    WORLD.set(world).map_err(|_| "the world communicator is set once".to_string())
}

/// The ranks the current work runs on: inside `in_group`, the group; otherwise every rank (this process alone while
/// the program has set no world, as in tests on one process).
pub fn world() -> Communicator {
    GROUP.with(|group| group.borrow().clone()).unwrap_or_else(full_world)
}

/// Every rank, inside a group too.
pub fn full_world() -> Communicator {
    WORLD.get().cloned().unwrap_or_else(Communicator::single)
}

/// Runs `work` with `group` as its `world()`. Groups do not nest.
pub fn in_group<R>(group: &Communicator, work: impl FnOnce() -> R) -> R {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            GROUP.with(|g| *g.borrow_mut() = None);
        }
    }
    GROUP.with(|g| {
        assert!(g.borrow().is_none(), "groups of ranks do not nest");
        *g.borrow_mut() = Some(group.clone());
    });
    let _restore = Restore;
    work()
}

/// Whether this process is the world's rank 0 (inside a group too), which writes the report and the shared files.
/// `true` while no world is set.
pub fn is_root() -> bool {
    WORLD.get().is_none_or(|world| world.is_root())
}

/// The world for tests, which share one process: MPI initialized unless it is up (and finalized when the process
/// exits, `aedelsten_mpi::Session::init_until_exit`), its world communicator; this process alone without the `mpi`
/// feature.
#[cfg(any(test, feature = "test-support"))]
pub fn world_for_tests() -> Communicator {
    let session = aedelsten_mpi::Session::init_until_exit(THREAD_LEVEL).expect("MPI for the tests");
    session.world().expect("the world communicator")
}
