# rstsr-kml tests

> **Run every test in this crate with `--test-threads=1`, on every host.**
> Device tests in every crate (CPU BLAS included) are single-threaded: parallel
> test threads oversubscribe/race a CPU BLAS thread pool and can deadlock
> CUDA/HIP device initialization. Pass the flag to `--lib`, `--doc`, filtered
> tests, release builds and CI commands alike; a GPU-less parallel run can
> appear green and hide the race.

Entry binaries (ADR-0012, entry-binary test matrix):

| Target | Body | Notes |
|---|---|---|
| `entry_row_kml` | `core_func/` + `test_utils/` + `test_issues/` (symlinked from rstsr-core) | shared device-agnostic body, row-major `TESTCFG` |
| `tests_driver_impl` | `driver_impl/` (symlinked from `rstsr-blas-traits/src/blas_tests_impl/`) | BLAS driver conformance, `DeviceBLAS` = `DeviceKML` |
| `tests_linalg_func` | `linalg_func/` (same source, feature `linalg`) | LAPACK-backed linalg conformance |

## Divergences from the shared bodies

Dedicated-file exception (ADR-0012 §5):

- `driver_impl/f64/gesvd.rs` - real file, not a symlink. KML's `DGESVD`
  returns a non-unique `U` at zero singular values, so the shared test's
  `U` fingerprint check cannot apply; this copy drops it (see
  https://github.com/ajz34/issue-kml/tree/master/issue-dgesvd-full).

- n-D generalized `eigvalsh` - KML has not been extended to batched pencils:
  `src/linalg_spec_impl/eigvalsh.rs` asserts 2-D operands ("Currently we can
  only handle 2-D matrix."). `tests_linalg_func.rs` sets
  `GENERALIZED_ND_EIGVALSH = false`, so the shared
  `func_f64/eigvalsh.rs::test_eigvalsh_nd_generalized` skips instead of
  failing; other BLAS devices run that cell. Remove the flag when KML gains
  the batched path.
