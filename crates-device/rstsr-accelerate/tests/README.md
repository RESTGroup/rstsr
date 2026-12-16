# rstsr-accelerate tests

> **Run every test in this crate with `--test-threads=1`, on every host.**
> Device tests in every crate (CPU BLAS included) are single-threaded: parallel
> test threads oversubscribe/race a CPU BLAS thread pool and can deadlock
> CUDA/HIP device initialization. Pass the flag to `--lib`, `--doc`, filtered
> tests, release builds and CI commands alike; a GPU-less parallel run can
> appear green and hide the race.

Entry binaries (ADR-0012, entry-binary test matrix):

| Target | Body | Notes |
|---|---|---|
| `entry_row_accelerate` | `core_func/` + `test_utils/` + `test_issues/` (symlinked from rstsr-core) | shared device-agnostic body, row-major `TESTCFG` |
| `tests_driver_impl` | `driver_impl/` (symlinked from `rstsr-blas-traits/src/blas_tests_impl/`) | BLAS driver conformance, `DeviceBLAS` = `DeviceAccelerate` |
| `tests_linalg_func` | `linalg_func/` (same source, feature `linalg`) | LAPACK-backed linalg conformance |
| `tests_issues` | `issues/` | backend-specific regressions: thread-local model contract (`issue_accelerate_thread_local`) and the `#[ignore]`d timing probe (`accelerate_width_probe`) |

## Divergences from the shared bodies

None at entry level. Per-file dedicated exceptions (ADR-0012 §5): none.

## Local build notes

No `RSTSR_DEV`, no environment variables: the FFI crate links the `Accelerate` framework
itself (`#[link(name = "Accelerate", kind = "framework")]`) and the framework ships with macOS.
Requires macOS 15.0 or later (`BLASSetThreading` / `BLASGetThreading`).

```bash
cargo test -p rstsr-accelerate --release --features linalg -- --test-threads=1
# threading probe (once, quiet machine):
cargo test -p rstsr-accelerate --release --test tests_issues -- --ignored --nocapture
```

General guidance: `--test-threads=1` — parallel test threads oversubscribe the CPU, since each
test calls multi-threaded BLAS. Avoid `dynamic_loading` unless it is the only way to build —
runtime symbol resolution adds heavy per-call overhead in debug builds.
