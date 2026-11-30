// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The BLAS threads per rank (`--threads`: "auto" by default, or a count). The BLAS runs one thread everywhere, so that
// small products pay no threading overhead, except in the products large enough to share among threads (`threaded`:
// the CI's sigma passes, the 3-RDM, Kollmar's intermediates, the MRPT2 cases), which run the run's count.
//
// "auto" takes the count from the cores the rank may run on (`arrays::blas::available_cores`): all of them when the
// launcher bound the rank to a set of cores (`mpirun --map-by slot:PE=k --bind-to core`, Slurm's `--cpus-per-task`),
// else the node's cores shared evenly by the ranks on the node, so that the ranks of a node neither oversubscribe its
// cores nor leave them idle. A BLAS that switches its threading only on or off (Accelerate) chooses its own count and,
// on these products, runs no faster with it on while holding more memory, so "auto" leaves it off; a given count
// turns it on. A count above the cores the rank is bound to is refused. Set from the main thread only (MPI runs at
// `MPI_THREAD_FUNNELED`).

use std::sync::atomic::{AtomicUsize, Ordering};

use arrays::blas::{Cores, Info, Threading};

use crate::communicator::Communicator;

static THREADS: AtomicUsize = AtomicUsize::new(1);

/// The `threads` setting: from the cores available ("auto") or a count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Setting {
    #[default]
    Auto,
    Count(usize),
}

impl std::str::FromStr for Setting {
    type Err = String;

    /// "auto" or a count from 1.
    fn from_str(s: &str) -> Result<Setting, String> {
        match s {
            "auto" => Ok(Setting::Auto),
            _ => match s.parse::<usize>() {
                Ok(k) if k >= 1 => Ok(Setting::Count(k)),
                _ => Err(format!("'{s}' (auto or a count from 1)")),
            },
        }
    }
}

/// The count a run takes and where it came from, for the run's header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// The BLAS threads of the large products.
    pub count: usize,
    /// Where the count came from, as the header prints it.
    pub origin: String,
}

/// The count `setting` gives a rank with `cores` available, `ranks_on_node` ranks on its node (itself included) and
/// the BLAS `blas`; an explicit count above the cores the rank is bound to is refused.
pub fn resolve(setting: Setting, cores: Cores, ranks_on_node: usize, blas: Info) -> Result<Resolved, String> {
    let ranks = match ranks_on_node {
        1 => "1 rank on the node".to_string(),
        r => format!("{r} ranks on the node"),
    };
    match setting {
        Setting::Count(k) if cores.bound && k > cores.count => {
            Err(format!("threads = {k}: more than the {cores} (give at most {} or \"auto\")", cores.count))
        }
        Setting::Count(k) => Ok(Resolved { count: k, origin: "given".to_string() }),
        Setting::Auto if !blas.settable => Ok(Resolved { count: 1, origin: format!("auto: {} runs one thread", blas.library) }),
        Setting::Auto if cores.bound => Ok(Resolved { count: cores.count, origin: format!("auto: {cores}") }),
        Setting::Auto if blas.threading == Threading::OnOff => {
            Ok(Resolved { count: 1, origin: format!("auto: {} threading off, a count turns it on", blas.library) })
        }
        Setting::Auto => Ok(Resolved { count: (cores.count / ranks_on_node).max(1), origin: format!("auto: {cores}, {ranks}") }),
    }
}

/// Sets the run's count from `setting` (`resolve`, with the ranks of `comm` on this node: collective), checked
/// against the BLAS the build runs (`arrays::blas`: a count it cannot run is refused with its reason), and the BLAS
/// to one thread outside the large products. Once, at startup.
pub fn set_threads(setting: Setting, comm: &Communicator) -> Result<Resolved, String> {
    let ranks_on_node = comm.node().map_err(|e| format!("the ranks on this node: {e}"))?.size();
    let resolved = resolve(setting, arrays::blas::available_cores(), ranks_on_node, arrays::blas::info())?;
    let k = resolved.count;
    let refused = |e: arrays::blas::ThreadCountError| format!("threads = {k} ({}): {e}", resolved.origin);
    arrays::blas::set_threads(k).map_err(refused)?;
    arrays::blas::set_threads(1).map_err(refused)?;
    THREADS.store(k, Ordering::Relaxed);
    Ok(resolved)
}

/// The BLAS threads the large products run.
pub fn threads() -> usize {
    THREADS.load(Ordering::Relaxed)
}

/// Runs `f`, one of the large products, with the BLAS at the run's count (`threads`), and back at one after it.
pub fn threaded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match threads() {
        1 => f(),
        k => arrays::blas::with_threads(k, f).map_err(|e| format!("BLAS at {k} threads: {e}"))?,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrays::blas::{CoreSource, Library};

    const PERFORMANCE: Cores = Cores { count: 4, bound: false, source: CoreSource::PerformanceCores };
    const BOUND: Cores = Cores { count: 2, bound: true, source: CoreSource::AffinityPhysical };
    const OPENBLAS: Info = Info { library: Library::OpenBlas, threading: Threading::OpenMp, threads: 1, settable: true };
    const ACCELERATE: Info = Info { library: Library::Accelerate, threading: Threading::OnOff, threads: 1, settable: true };
    const SEQUENTIAL: Info = Info { library: Library::OpenBlas, threading: Threading::Sequential, threads: 1, settable: false };

    fn count(setting: Setting, cores: Cores, ranks: usize, blas: Info) -> usize {
        resolve(setting, cores, ranks, blas).unwrap().count
    }

    /// "auto": the bound cores whole; the node's shared by its ranks (at least one each); Accelerate and a sequential
    /// BLAS one; a given count turns Accelerate on.
    #[test]
    fn auto_shares_the_cores_among_the_ranks_on_the_node() {
        assert_eq!(count(Setting::Auto, BOUND, 4, OPENBLAS), 2);
        assert_eq!(count(Setting::Auto, PERFORMANCE, 1, OPENBLAS), 4);
        assert_eq!(count(Setting::Auto, PERFORMANCE, 2, OPENBLAS), 2);
        assert_eq!(count(Setting::Auto, PERFORMANCE, 3, OPENBLAS), 1);
        assert_eq!(count(Setting::Auto, PERFORMANCE, 8, OPENBLAS), 1);
        assert_eq!(count(Setting::Auto, PERFORMANCE, 1, ACCELERATE), 1);
        assert_eq!(count(Setting::Auto, PERFORMANCE, 2, ACCELERATE), 1);
        assert_eq!(count(Setting::Count(4), PERFORMANCE, 1, ACCELERATE), 4);
        assert_eq!(count(Setting::Auto, PERFORMANCE, 1, SEQUENTIAL), 1);
        let origin = resolve(Setting::Auto, PERFORMANCE, 2, OPENBLAS).unwrap().origin;
        assert_eq!(origin, "auto: 4 performance cores, node wide, 2 ranks on the node");
    }

    /// A given count is taken as it is, but refused above the cores the rank is bound to.
    #[test]
    fn a_given_count_is_refused_above_the_bound_cores() {
        assert_eq!(count(Setting::Count(8), PERFORMANCE, 4, OPENBLAS), 8);
        assert_eq!(count(Setting::Count(2), BOUND, 1, OPENBLAS), 2);
        let refused = resolve(Setting::Count(3), BOUND, 1, OPENBLAS).unwrap_err();
        assert!(refused.contains("more than the 2 physical cores in the affinity mask, bound"), "{refused}");
    }

    #[test]
    fn the_setting_is_auto_or_a_count_from_one() {
        assert_eq!("auto".parse(), Ok(Setting::Auto));
        assert_eq!("3".parse(), Ok(Setting::Count(3)));
        for bad in ["0", "many", "", "-1"] {
            assert!(bad.parse::<Setting>().is_err(), "{bad}");
        }
    }
}
