#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ernst D. Larsson
# SPDX-License-Identifier: MIT
# Runs the tests that use MPI_COMM_WORLD (named `..._on_all_ranks`) of the CI engines, MRPT2, the CASSCF response and
# the nuclear gradients on 1 to 4 ranks: `cargo test` itself cannot launch ranks, so each test binary is started under
# mpirun. Every rank runs the same tests in the same order, which keeps their collectives in step. The binaries are found in whichever target
# directory cargo uses (CARGO_TARGET_DIR, e.g. target-foundation, keeps a release build in target/ untouched).
set -e
cd "$(dirname "$0")/.."
for crate in ci rspt2 response gradients; do
    BIN=$(cargo test -p "$crate" --features mpi --no-run 2>&1 | grep -oE "[A-Za-z0-9_./-]*debug/deps/$crate-[a-f0-9]+" | head -1)
    for n in 1 2 3 4; do
        echo "== $crate, $n rank(s)"
        mpirun --oversubscribe -n "$n" "$BIN" on_all_ranks --test-threads=1 2>&1 | grep -E 'test result|panicked' | sort | uniq -c
    done
done
