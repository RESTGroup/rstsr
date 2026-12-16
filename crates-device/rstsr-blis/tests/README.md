# rstsr-blis tests

> **Run every test in this crate with `--test-threads=1`, on every host.**
> Device tests in every crate (CPU BLAS included) are single-threaded: parallel
> test threads oversubscribe/race a CPU BLAS thread pool and can deadlock
> CUDA/HIP device initialization. Pass the flag to `--lib`, `--doc`, filtered
> tests, release builds and CI-equivalent commands; GPU-less CI may pass in
> parallel and hide the problem.

Entry binaries (ADR-0012, entry-binary test matrix):

| Target | Body | Notes |
|---|---|---|
| `entry_row_blis` | `core_func/` + `test_utils/` + `test_issues/` (symlinked from rstsr-core) | shared device-agnostic body, row-major `TESTCFG` |
| `tests_driver_impl` | `driver_impl/` (symlinked from `rstsr-blas-traits/src/blas_tests_impl/`) | BLAS driver conformance, `DeviceBLAS` = `DeviceBLIS` |
| `tests_linalg_func` | `linalg_func/` (same source, feature `linalg`) | LAPACK-backed linalg conformance |

## Divergences from the shared bodies

None at entry level. Per-file dedicated exceptions (ADR-0012 §5): none yet.
