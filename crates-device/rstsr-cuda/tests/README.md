# rstsr-cuda tests

This crate has two conformance entries, `entry_row_cuda` and
`entry_linalg_cuda`, and one development entry, `entry_develop`. `entry_row_cuda`
runs the device-agnostic `core_func/` body shared with `rstsr-core`, plus
selected shared issue regressions; `entry_linalg_cuda` runs the shared linalg
body for the four `rt::linalg` entries CUDA implements. The BLAS driver
conformance body does not apply: CUDA calls vendor libraries, not LAPACK.

| Target | Body | Notes |
|---|---|---|
| `entry_row_cuda` | `core_func/` + `test_issues/` + `test_utils/` (whole-directory symlinks from `rstsr-core/tests/`) | row-major `TESTCFG`; `entry_row_cuda.rs` selects the compiled subset |
| `entry_linalg_cuda` | `linalg_func/` (per-file symlinks and adapted copies from `rstsr-blas-traits/src/blas_tests_impl/linalg_func/`) | the four entries CUDA implements; see [Linalg conformance body](#linalg-conformance-body) |
| `entry_develop` | `entry_develop/` (real files) | CUDA-only development/hardware tests; add new CUDA development tests here |

`tests/entry_develop/main.rs` is the development entry, and its modules live
beside it. A positional filter selects one module, for example
`--test entry_develop test_kernels`. The entry also carries what its modules
share: the `require_cuda!` skip, the row-major host gather `host_nd`, and
the `witness!` cell of the ownership tests.

## Development tests

CUDA-only tests belong under `tests/entry_develop/` and are declared in
`tests/entry_develop/main.rs`. This covers device plumbing, kernel and
elementwise families, matmul/einsum drivers, pinned memory, and similar
development checks.

Do **not** add CUDA-only tests to `core_func`. That directory is the shared
`rstsr-core` conformance body, symlinked here and compiled only through the
selection in `entry_row_cuda.rs`; it changes when the shared core suite changes,
not for CUDA-specific coverage. Issue-numbered backend regressions follow the
device `tests/issues/` convention instead of `core_func`.

## Compile-time selection

CUDA does not implement every core function, and a missing trait implementation
is a compile error: runtime skips (`TESTCFG`) cannot hide it. The CUDA entry
therefore selects files at compile time, while still keeping the whole
`rstsr-core/tests/core_func` tree available through the `tests/core_func`
symlink:

- `tests/core_func` and `tests/test_issues` are whole-directory symlinks to the
  shared bodies.
- `entry_row_cuda.rs` declares only the selected files. Inline category modules
  set `CATEGORY`, and `#[path = "test_arange.rs"]` resolves inside the
  symlinked category directory.
- A shared file that is not declared in `entry_row_cuda.rs` is present but not
  compiled. Adding a test file to core does not require a new CUDA symlink; it
  becomes active only when the entry lists it.

This layout is deliberate for the incomplete CUDA backend (see ADR-0012 for the
general per-file rule). It keeps the shared source tree complete and makes the
compiled subset explicit in one entry file.

## Linalg conformance body

`entry_linalg_cuda` runs the shared `rt::linalg` body (35 tests, real and
complex) for `cholesky`, `cho_factor`, `cho_solve` and `solve_triangular`,
under the same per-file rule:

- `linalg_func/func_f64/solve_triangular.rs`, `func_c64/cholesky.rs` and
  `func_c64/solve_triangular.rs` are symlinks to the shared sources.
- The other five files are copies, each with a header naming its shared
  origin. The shared body uses idioms that are compile errors on CUDA (no
  element `Index`, no `raw().as_ptr()`/`raw().to_vec()`, no `asarray` of a
  host slice) or entries CUDA does not implement. The differences:

| Shared body | CUDA copy |
|---|---|
| `c[[i, j]]` element reads | one device read per tensor (`host_nd`, `host_rows` in `linalg_func/mod.rs`), then host indexing |
| `x.raw().as_ptr()` | `x.raw().device_ptr()`; the same aliasing checks |
| `x.raw().to_vec()`, `raw().iter()` | `host_nd(&x)` |
| `dirty.raw_mut()[idx] = v` | the junk written into a host copy, uploaded again |
| `asarray((&v[..n], …))` | `asarray((v[..n].to_vec(), …))` |
| parity with `solve_general` / `solve_symmetric` | dropped (not implemented); the residual check of the same test remains |
| a non-PD input raises `… (info = 2)` | both CUDA policies asserted: NaN-filled and recorded by default, the same error under `linalg_check_info` |

- `linalg_func/mod.rs` and the two `func_*/mod.rs` are real files: the
  shared `mod.rs` declares every linalg module and the stack helpers, the CUDA
  ones declare the four modules, the helpers, and the two host reads.

A change to a symlinked shared file reaches CUDA directly; a change to one
of the five copied files does not, and must be re-applied by the table above.
The failure contract specific to CUDA (the stack index of the first failed
slice, the opt-in error, ownership) is `entry_develop::test_linalg_entries`.

## Enabled subset (249 tests)

| Category | Shared files |
|---|---|
| `creation` | `test_arange`, `test_eye`, `test_full`, `test_linspace`, `test_ones`, `test_tril_triu`, `test_zeros` |
| `creation_from_tensor` | `test_atleast`, `test_concat`, `test_diag`, `test_hstack`, `test_meshgrid`, `test_stack`, `test_unstack`, `test_vstack` |
| `dtype` | `test_astype` |
| `linalg` | `test_matmul`, `test_matrix_transpose`, `test_outer` |
| `manipulation` | `test_broadcast`, `test_broadcast_shapes`, `test_expand_dims`, `test_flip`, `test_moveaxis`, `test_repeat`, `test_reshape`, `test_roll`, `test_squeeze`, `test_tile`, `test_to_contig`, `test_to_layout`, `test_transpose` |
| `math` | `test_unary_math` |
| `operators` | `test_comparison` |
| `reduction` | `test_all`, `test_any`, `test_argmax`, `test_argmin`, `test_count_nonzero`, `test_mean`, `test_nanargmax`, `test_nanargmin`, `test_std`, `test_var` |
| `test_issues` | `issue_83` (`vstack` regression, declared inline in `entry_row_cuda.rs`) |
| real file | `core_api_get_index`: `get_index`/`get_index_f`/`to_vec` (contiguous, strided, offset) smoke test on CUDA |

## Compile-time exclusions

These are current backend gaps, not expected result differences. Enable a file
by declaring it in `entry_row_cuda.rs` once the missing support lands.

| Category | Shared files | Reason |
|---|---|---|
| `creation` | `test_from_scalar` | mixed-dtype `where` promotion is not implemented |
| `manipulation` | `test_diff` | integer `diff` assignment path is not implemented |
| `linalg` | `test_cross` | borrowed-slice `asarray` input is not implemented |
| `linalg` | `test_tensordot` | integer tensordot is not implemented |
| `linalg` | `test_trace`, `test_vecdot` | only `f32`/`f64` reductions are implemented |
| `operators` | `test_arithmetic` | integer/unsigned power and negation bounds are incomplete |
| `operators` | `test_clip` | integer/unsigned elementwise bounds are incomplete |
| `operators` | `test_tri` | packed triangular pack/unpack is not implemented |
| `operators` | `test_where` | mixed-dtype and borrowed-input `where` forms are not implemented |
| `reduction` | `test_associated_methods` | custom integer reduction is not implemented |
| `reduction` | `test_max`, `test_min`, `test_prod`, `test_sum` | integer reductions are not implemented (`ReduceAcc` covers `f32`/`f64`) |
| `reduction` | `test_cumulative`, `test_reduce_args`, `test_reduce_custom`, `test_reduce_dtype`, `test_reduce_stride0` | integer/custom reductions and scan forms not covered by the current CUDA kernels |
| `indexing` | all files | `array_index`, boolean-mask indexing, and `nonzero` are not implemented (scalar `get_index` is available) |
| `searching` | all files | `nonzero` and `searchsorted` are not implemented |
| `set` | all files | `unique_*` and `isin` are not implemented |
| `sorting` | all files | `sort`/`argsort` kernels are not implemented |
| `test_issues` | `issue_7`, `issue_77` | not backend-parameterized: `issue_77` hardcodes `DeviceCpuSerial`, `issue_7` uses the device-less `asarray` overloads (`DeviceCpu`); neither exercises the entry device |

## Runtime skips

`TESTCFG` skips two tests whose *result* belongs to an implemented function but
whose layout is not accepted by the CUDA arg-reduction kernel:

- `reduction::custom_argmax_nan::test_nan_skipped`
- `reduction::custom_argmin_nan::test_nan_skipped`

The kernel rejects a non-C-contiguous contracted operand and asks the caller to
`to_contig` first; the core test intentionally exercises the strided case.

## Notes

- `OpAllCloseAPI::allclose_all` is the fused isclose kernel (`kernels::isclose`): the promoted
  `isclose` predicate is evaluated elementwise over the broadcast layouts (arbitrary strides,
  tolerances as kernel arguments), so the shared test assertions — including broadcast/NaN
  behavior — run natively on the device. `allclose_axes` stays `unimplemented!` like on the CPU.
  Hardware coverage: `entry_develop::test_allclose`.
- `TensorAny::as_ptr` on CUDA returns a device address. Tests compare it with
  other pointers from the same storage; they do not dereference it.
- Run with one test thread (the core body and the device share one GPU):

  ```bash
  CUDARC_CUDA_VERSION=13020 cargo test -p rstsr-cuda --test entry_row_cuda -- --test-threads=1
  CUDARC_CUDA_VERSION=13020 cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1
  CUDARC_CUDA_VERSION=13020 cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1
  CUDARC_CUDA_VERSION=13020 cargo test -p rstsr-cuda --test entry_develop test_kernels -- --test-threads=1
  ```

  Set `CUDARC_CUDA_VERSION` to the installed toolkit's pin when it differs;
  CI compiles the targets with its pinned CUDA versions but has no GPU runner.
  The `test_kernels` tensordot cases need a loadable `libcutensor`; without it
  they fail rather than skip. cuTENSOR is a separate download, not part of the
  CUDA toolkit: point `LD_LIBRARY_PATH` at a directory with the unversioned
  `libcutensor.so` (cudarc probes that name and CUDA-major variants, not the
  library's own `.so.2` soname).
