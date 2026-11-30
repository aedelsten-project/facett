// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The stored-or-direct ERI choice against the memory the budget leaves for the ERIs, and the detection of the
// machine's memory, which only checks the budget given (`--memory`: a warning when it exceeds what the machine or job
// has), never sets it. See eri_source::EriStorage's doc comment for why the only stored layout is dense (S1).
//
// The N^4 scaling of the stored tensor means the choice hinges entirely on
// n_cont; nothing here needs to actually derive shell pairs or eri_data to
// decide, so this runs once, early, right after basis parsing.

use crate::eri_source::EriStorage;

/// The most the auto-selector will ever spend on stored ERIs, whatever the
/// budget: 3 GiB holds one dense tensor up to n_cont = 141 (or a
/// range-separated long+short pair up to 119). Past that, an n^4 Fock build
/// is no faster than a screened Direct one, so a large machine shouldn't
/// keep storing just because it can. `--eri-storage s1` still forces it.
pub const STORED_ERI_CAP_BYTES: u64 = 3 << 30;

/// Detects the memory this process could have in bytes, or `None` if detection isn't
/// possible on this platform/configuration. Prefers a cgroup limit over
/// total/available system RAM on Linux: a SLURM or container job is often
/// capped well below the physical node's RAM. Used only to warn when the
/// budget (`--memory`) exceeds it.
pub fn detect_budget_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        detect_linux()
    }
    #[cfg(target_os = "macos")]
    {
        detect_macos()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
fn detect_linux() -> Option<u64> {
    read_cgroup_v2_limit()
        .or_else(read_cgroup_v1_limit)
        .or_else(read_proc_meminfo_available)
}

#[cfg(target_os = "linux")]
fn read_cgroup_v2_limit() -> Option<u64> {
    let contents = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
    let trimmed = contents.trim();
    if trimmed == "max" {
        return None; // Unlimited: not a real cap, fall through to system RAM.
    }
    trimmed.parse().ok()
}

#[cfg(target_os = "linux")]
fn read_cgroup_v1_limit() -> Option<u64> {
    let contents = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes").ok()?;
    let limit: u64 = contents.trim().parse().ok()?;
    // cgroup v1's "no limit" sentinel is a huge number (close to i64::MAX),
    // not a token like v2's "max" -- treat anything implausibly large
    // (beyond any real machine's RAM) as unlimited.
    if limit > (1u64 << 50) {
        None
    } else {
        Some(limit)
    }
}

#[cfg(target_os = "linux")]
fn read_proc_meminfo_available() -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn detect_macos() -> Option<u64> {
    // macOS has no clean "available" figure the way Linux's MemAvailable
    // is: "inactive" pages are a reclaimable disk cache in practice, so a
    // free-pages-only count badly underestimates what's really usable.
    // Falling back to total physical RAM is a deliberate overestimate
    // instead, so the warning it backs may miss a box that is busy with
    // other memory-heavy work.
    //
    // Asked of the kernel (sysctlbyname), not of the `sysctl` program: a
    // child process inherits this one's open files, and with them HDF5's
    // file locks, so a file another thread had just written could not be
    // opened while the child ran (errno 35).
    unsafe extern "C" {
        fn sysctlbyname(name: *const std::ffi::c_char, oldp: *mut std::ffi::c_void, oldlenp: *mut usize, newp: *mut std::ffi::c_void, newlen: usize) -> i32;
    }
    let mut bytes: u64 = 0;
    let mut len = size_of::<u64>();
    let status = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut bytes).cast(), &mut len, std::ptr::null_mut(), 0) };
    (status == 0 && len == size_of::<u64>() && bytes > 0).then_some(bytes)
}

/// Bytes the stored ERIs need for `n` contracted basis functions: one
/// dense n^4 tensor, or two (long- and short-range) when range-separated.
/// u128 since n^4 * 8 overflows u64 past n ~ 37k -- not a realistic basis,
/// but a silent wraparound would make one look tiny.
pub fn stored_size_bytes(n_cont: usize, range_separated: bool) -> u128 {
    let n = n_cont as u128;
    let tensors = if range_separated { 2 } else { 1 };
    tensors * n * n * n * n * 8
}

/// The automatic choice between Stored and Direct, given `n_cont`, whether
/// the run is range-separated, and the bytes the memory budget leaves for the
/// ERIs: Stored while the tensor(s) fit both those and STORED_ERI_CAP_BYTES.
pub fn choose_eri_storage(n_cont: usize, range_separated: bool, available_bytes: usize) -> EriStorage {
    let usable = (available_bytes as u128).min(STORED_ERI_CAP_BYTES as u128);
    if stored_size_bytes(n_cont, range_separated) <= usable {
        EriStorage::Stored
    } else {
        EriStorage::Direct
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LARGE: usize = 1 << 40;

    #[test]
    fn the_cap_switches_to_direct_just_past_141_basis_functions() {
        assert_eq!(choose_eri_storage(141, false, LARGE), EriStorage::Stored);
        assert_eq!(choose_eri_storage(142, false, LARGE), EriStorage::Direct);
    }

    #[test]
    fn range_separation_counts_both_tensors() {
        assert_eq!(choose_eri_storage(119, true, LARGE), EriStorage::Stored);
        assert_eq!(choose_eri_storage(120, true, LARGE), EriStorage::Direct);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_machines_memory_is_read_from_the_kernel() {
        assert!(detect_budget_bytes().is_some_and(|bytes| bytes >= 1 << 30), "{:?}", detect_budget_bytes());
    }

    #[test]
    fn a_small_budget_switches_earlier_than_the_cap() {
        // What the 2 GiB default leaves after the 64 MiB scratch (2.080e9 bytes) holds 126^4 * 8 = 2.016e9 but not
        // 127^4 * 8 = 2.081e9.
        let available = (2 << 30) - (64 << 20);
        assert_eq!(choose_eri_storage(126, false, available), EriStorage::Stored);
        assert_eq!(choose_eri_storage(127, false, available), EriStorage::Direct);
    }
}
