# rstsr-cuda tests

> **Run every test in this crate with `--test-threads=1`, on every host.**
> Device tests in every crate (CPU BLAS included) are single-threaded: parallel
> test threads oversubscribe/race a CPU BLAS thread pool and can deadlock
> CUDA/HIP device initialization. Pass the flag to `--lib`, `--doc`, filtered
> tests, release builds and CI commands alike; a GPU-less parallel run can
> appear green and hide the race.

This crate has two conformance entries, `entry_row_cuda` and
`entry_linalg_cuda`, one development entry, `entry_develop`, and one
issue-regression entry, `tests_issues`. `entry_row_cuda`
runs the device-agnostic `core_func/` body shared with `rstsr-core`, plus
selected shared issue regressions; `entry_linalg_cuda` runs the shared linalg
body for the twenty-six entries that have one (see
[Linalg conformance body](#linalg-conformance-body)). The BLAS driver
conformance body does not apply: CUDA calls vendor libraries, not LAPACK.

| Target | Body | Notes |
|---|---|---|
| `entry_row_cuda` | `core_func/` + `test_issues/` + `test_utils/` (whole-directory symlinks from `rstsr-core/tests/`) | row-major `TESTCFG`; `entry_row_cuda.rs` selects the compiled subset |
| `entry_linalg_cuda` | `linalg_func/` (per-file symlinks from `rstsr-blas-traits/src/blas_tests_impl/linalg_func/`) | the twenty-six shared-body entries; see [Linalg conformance body](#linalg-conformance-body) |
| `entry_develop` | `entry_develop/` (real files; a backend-neutral subset is symlinked into `rstsr-hip/tests/entry_develop/`) | development/hardware tests; add new CUDA development tests here |
| `tests_issues` | `issues/` (real files) | backend regressions, one file per issue; see [Issue regressions](#issue-regressions) |

`tests/entry_develop/main.rs` is the development entry, and its modules live
beside it. A positional filter selects one module, for example
`--test entry_develop test_kernels`. The entry also carries what its modules
share: the `require_device!` skip, the row-major host gather `host_nd`, and
the `witness!` cell of the ownership tests.

## Development tests

Tests belong under `tests/entry_develop/` and are declared in
`tests/entry_develop/main.rs`. This covers device plumbing, kernel and
elementwise families, matmul/einsum drivers, pinned memory, and similar
development checks.

### Shared with the HIP entry

The shared-source device crates expose the same module tree, so the
backend-neutral development tests are symlinked into
`rstsr-hip/tests/entry_develop/` one file at a time (ADR-0012's per-file rule).
A shared file references its own crate only through the seams each entry's
`main.rs` provides: `crate::backend` (the device crate alias), `crate::rt_backend`
(the facade's `rt::<backend>` module), `require_device!` (the visibility skip),
`require_geev!` (the standard-eig availability skip), `crate::DEVICE_LABEL`
(the `Display` device prefix), `crate::host_nd` (row-major host gather) and
`crate::witness_live`.
Shared files: `test_allclose`, `test_device_basic`, `test_host_read`,
`test_indexing`, `test_isin`, `test_kernels`, `test_linalg_builders`, `test_linalg_entries`,
`test_linalg_eig`, `test_linalg_lstsq`, `test_matmul_forms`, `test_matmul_naive`,
`test_matmul_tiled`, `test_ops_wave`, `test_pinned`, `test_reduce_complex`,
`test_reduce_integer`, `test_searching`, `test_sorting`, `test_tri`, `test_unique`.
`test_sorting` covers the 17-dtype sort/argsort matrix, special-value bits, both
kernel tiers, arbitrary raw layouts, validation, direct complex parity, foreign
streams and alloc-trace witnesses. `test_searching` covers the 17-dtype
`searchsorted` matrix against the CPU serial oracle, direct arbitrary-layout
calls, host sorter semantics, validation, foreign streams with pending
producers, grid-stride and alloc-trace witnesses. The three `test_kernels`
tensordot cells run
on the tensor-contraction engine, so on CUDA they fail hard when `libcutensor`
is absent; only the HIP build (`rstsr_hip`) compiles in the baseline-probe skip
for devices whose hipTensor probe declines.

`test_isin` covers the 17-dtype membership sweep against the CPU serial oracle,
special real values and half/bf16/complex membership, arbitrary public and raw
layouts with aliasing and both default orders, size routes and sort-tier
boundaries, grid-stride and broadcast expansion, direct validation errors and
precedence with canaries, 0-D/huge-empty/huge-broadcast allocation errors,
foreign streams with pending producers and alloc-trace witnesses. It is shared
with the HIP entry.

`test_unique` covers the 17-dtype unique sweep against the CPU serial oracle,
orderable ascending values with stable first-seen ties and NaN/±0 raw bits,
complex first-occurrence parity, arbitrary public and raw layouts in both default
orders, 0-D/empty/huge-empty shapes, compaction and long-sort tier boundaries,
direct validation errors and precedence with canaries, foreign streams with pending
producers and alloc-trace witnesses. It is shared with the HIP entry.

`test_reduce_integer` covers all ten integer dtypes through 64 bits, wrapping
sum/product (including both split-combine shapes), exact min/max identities,
empty inputs/outputs, trace offsets and stacks, explicit-dtype narrowing and
wrapping oracles, mixed-size split combines, finite float-to-integer casts,
half `count_nonzero`, and a tiny-component complex predicate smoke. It is shared with the HIP entry, which
also depends on the `half` types; the complex count cases primarily stay in
the shared body, whose predicate counts an element when either component is
nonzero.

`test_reduce_complex` covers plain complex folds and explicit-dtype
real/bool/integer-to-complex, `c64`/`c32` width changes, empty identities,
mixed-size split combines, layout parity and gapped-planner refusals.
`test_kernels` adds explicit-dtype scan pair/layout/empty coverage, exact
integer wrapping oracles, a condition-scaled floating cancellation fixture,
foreign-stream pending-producer controls for a mixed reduction and scan, and
`index_select`/`index_put` parity against CPU including duplicate-index
last-wins and range/shape error no-write cells. `test_indexing` is the shared direct-call
indexing suite: `nonzero` count/fill and coordinate order,
`mask_select`/`mask_fill`, fancy gather/scatter, duplicate last-write-wins,
in-range mixed casts and exact-bit same-dtype stores, foreign-stream ordering,
alloc-trace witnesses, capacity canaries and error/no-write cases, plus
`take_along_axis`/`put_along_axis` direct calls with arbitrary injective
output/destination layouts, 0-vs-1 empty selections, duplicate axis winners,
casts/exact bits and guard ordering; the HIP entry links the same source.

`test_kernels` also covers the unraveled argmin/argmax hardware contract against
the CPU authority: the common accepted matrix (`_all`, `_axes` k = 1 and k > 1,
`_with_args`/keepdims, `None`), layout parity with the raveled `arg*_axes` rows,
ties and plain NaN handling, the ordered dtype matrix, F-order `[1, 0]`
acceptance, stepped/offset/negative-stride single-axis layouts, 0-D/k = 0/empty
outputs, caller-order/gapped/transposed refusals, `to_contig` nuance,
empty-contraction `InvalidLayout` parity, structured axis errors, and the
multi-axis coordinate-decomposition foreign-stream guard.

`test_kernels` also carries the shared cross-parity cells for the rank-generic
fallback: rank-6 permuted/flipped operands in both orders for `f64`, `f32`,
`i32` and `c64`, a multi-block launch, a planned negative-stride rank-5 case
beside a rank-6 offset Generic case, a broadcast batch axis, and
direct-device/empty cases. The cross cells do not call the tensor-contraction
engine, so they run on either backend without the library probe.

CUDA-only files, with the reason:

| File | Reason |
|---|---|
| `test_cutensor_wrap` | cuTENSOR descriptor/plan API surface; HIP covers its wrapper through its own `test_hiptensor` |
| `test_einsum` | entirely behind the tensor-library baseline probe: on a declining device every cell skips, so sharing would add no executed coverage |
| `test_kernel_public_api` | raw `cudarc::driver` launch API and NVRTC-adjacent cells |
| `test_linalg_lstsq_cuda` | CUDA-only large-`m` resource/toolkit cell (`m = 2^23 + 1` f32 default-`rcond` clamp); the shared `test_linalg_lstsq` cells run on both entries |
| `test_linalg_policy` | expected compute-policy gates (Reduced/Pedantic accepted on cuBLAS/cuSOLVER) and `lstsq`'s deterministic no-rollback/policy allocation witnesses (f64 `Emulated` trigger) are CUDA-specific; HIP has its own `test_linalg_lstsq_policy` |
| `test_matmul_policy` | every Reduced/Emulated success/resolution cell is CUDA-specific (HIP refuses those policies) |
| `test_matmul_capabilities` | emulation machinery, `sm_X.Y` capability text and driver-resolution gates |
| `test_matmul_workspace` | exact GemmEx two-tier workspace sizing is route-specific (HIP has its own `test_gemm_workspace`) |
| `test_multi_device` | explicit CUDA contexts, peer-copy recovery, and cross-context source-event ordering |
| `test_path_parity`, `test_statement_parity` | CUDA-only CPU path/statement parity |

`test_multi_device` checks exact bidirectional `to_device`/`into_device` copies
and pending-source ordering on CUDA ordinals 0 and 1. It skips when fewer than
two devices are visible; `RSTSR_CUDA_REQUIRE_TWO_GPUS=1` turns that condition
into a hard failure. A completed hardware run prints `RSTSR_CUDA_TWO_GPU_PASS`.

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

`entry_linalg_cuda` runs the shared `rt::linalg` body (real and complex) for
the twenty-six entries: `cholesky`, `cho_factor`, `cho_solve`,
`solve_triangular`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `lu`, `lu_factor`, `lu_solve`,
`solve_general`, `solve_symmetric`, `ldl`, `matrix_power`, `det`, `slogdet`,
`inv`, `qr`, `svd`, `svdvals`, `pinv`, `matrix_rank`, `lstsq`, `vector_norm` and
`matrix_norm`. Every test file of `linalg_func/` is a symlink to the
shared source (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/`), as in
the BLAS crates: the shared body moves a result to the host as a tensor
(`host`: one device read through `DeviceChangeAPI`, contiguous in the
device's default order; `host_row_major` when the values meet row-major
fixture data), reads a buffer whole with `raw_vec` (one D2H), and
checks a triangle with
`rt::tril`/`rt::triu` on it, so a change to a shared file reaches CUDA
directly. `lstsq`'s shared body (`func_f64/lstsq.rs` and `func_c64/lstsq.rs`) runs
through the composite thin-GESVD + matmul route. Its backend-neutral development
cells (normal-range, max-finite/scaled, near-consistent residual, graded and
discriminating default-`rcond`/truncated-`x`, nonfinite `A`/`B` and `S`-guard
slice attribution, zero-size/k=0, ownership/in-place and the `alloc_trace`
witness) live in `entry_develop/test_linalg_lstsq.rs` (12 default cells plus
the witness; shared with HIP). The CUDA-only large-`m` default-clamp cell is in
`entry_develop/test_linalg_lstsq_cuda.rs`; the deterministic no-rollback
partial-failure and policy allocation witnesses are in
`entry_develop/test_linalg_policy.rs` (f64 `Emulated` trigger, unavailable on
HIP's `Effective`-only hipSOLVER; HIP has its own
`test_linalg_lstsq_policy` for default/refusal/`Effective`-rescue coverage).
The backend-neutral f32/c32 normal-range and ownership cells are also in
`entry_develop/test_linalg_entries.rs` (shared with HIP). The shared
nonfinite-`A` cell pins the measured path split by device label: measured CUDA
toolkits route the eight 2x2 matrix and vector cases through the invalid-`S`
guard (`guard=8`, `info=12`), while measured HIP sends all 20 cases through
GESVD `info > 0` (`guard=0`, `info=20`); per-case output, poison and error
assertions stay strict. At the integrated head `entry_develop` lists 522 tests
(536 with `alloc_trace`), `entry_linalg_cuda` lists 256, `--lib` lists 447 and
`--doc` runs 27 doctests.

The symmetric eigensolver files carry no device hook: their cells
are the BLAS devices' fingerprint values (1024 x 1024; the c64 generalized
cells at 128) and the residual/orthogonality checks on 5 x 5 stacks. The
non-symmetric `eig`/`eigvals` files use explicit capability hooks:
`eig_left_supported` and `eig_generalized_supported` default to full CPU
behavior and are false in the CUDA roots, and `eig_standard_supported`
defaults to full CPU behavior and answers in the CUDA roots with the GEEV
driver's runtime query (`cusolver_wrap::geev_available`), so a runtime older
than CUDA 12.6 Update 2 (cuSOLVER 11.7) skips the standard bodies instead of
failing them. `eig_mutable_input_destroyed` records whether the driver
overwrites an in-order mutable `A` (true on CUDA and the CPU backends; false
on HIP, where hipSOLVER leaves it intact), and the destruction assertions run
only when it is true. The shared bodies are not forked;
`entry_develop::test_linalg_eig` covers all four dtypes, paired signs,
residuals, homogeneous output, empty inputs, refusals and ownership. GEEV
nonfinite inputs pass through with `info` often 0 and no host finite check;
its poison/raise contract is covered at the kernel/report level only, not
end-to-end through a failing Xgeev call. The driver seam's invalid
`jobvr`/VR pairings and negative real VR strides are bounded unit tests in
`driver_impl::cusolver::eig::xgeev`.

- `linalg_func/func_f64/mod.rs` and `func_c64/mod.rs` are the two real files
  (the dedicated-file exception of ADR-0012): they list the shared-body
  modules — the entry set in `func_f64`, and in `func_c64` the same set plus
  the shared `generalized_eigh` — and carry the device hooks of the shared
  tests — `eig_left_supported`/`eig_generalized_supported` (false on CUDA),
  `eig_standard_supported` (the runtime query `cusolver_wrap::geev_available`),
  `eig_mutable_input_destroyed` (true on CUDA: in-order mutable `A` is
  overwritten), `raising_device` (a failed factorization raises only under the
  `linalg_check_info` flag), `DESTRUCTIVE_FAIL_IS_NAN` (the memory device's
  NaN fill) and the solve oracles (`Some`: the device implements
  `solve_general` and `solve_symmetric`).
- The default failure policy (NaN fill and a record, no error) cannot be
  asserted by the shared body, which expects the error, and the body is
  `f64`/`c64` only: those contracts (the first failed slice by index, the
  NaN fill, `f32`/`c32`, empty systems) are in
  `entry_develop::test_linalg_entries`.

## Enabled subset (561 tests)

| Category | Shared files |
|---|---|
| `creation` | `test_arange`, `test_eye`, `test_full`, `test_from_scalar`, `test_linspace`, `test_ones`, `test_tril_triu`, `test_zeros` |
| `creation_from_tensor` | `test_atleast`, `test_concat`, `test_diag`, `test_hstack`, `test_meshgrid`, `test_stack`, `test_unstack`, `test_vstack` |
| `dtype` | `test_astype` |
| `indexing` | `test_array_index`, `test_array_index_assign`, `test_indexing`, `test_index_put_mask_assign`, `test_mask_select`, `test_put_along_axis`, `test_take_along_axis` |
| `linalg` | `test_matmul`, `test_matrix_transpose`, `test_outer`, `test_trace`, `test_vecdot` |
| `manipulation` | `test_broadcast`, `test_broadcast_shapes`, `test_expand_dims`, `test_flip`, `test_moveaxis`, `test_repeat`, `test_reshape`, `test_roll`, `test_squeeze`, `test_tile`, `test_to_contig`, `test_to_layout`, `test_transpose` |
| `math` | `test_unary_math` |
| `operators` | `test_arithmetic`, `test_assignment`, `test_clip`, `test_comparison`, `test_tri`, `test_where` |
| `reduction` | `test_all`, `test_any`, `test_argmax`, `test_argmin`, `test_count_nonzero`, `test_cumulative`, `test_cumulative_dtype`, `test_max`, `test_mean`, `test_min`, `test_nanargmax`, `test_nanargmin`, `test_prod`, `test_reduce_args`, `test_reduce_dtype`, `test_std`, `test_sum`, `test_unraveled_arg`, `test_var` |
| `searching` | `test_nonzero`, `test_searchsorted` |
| `set` | `test_isin`, `test_unique` |
| `sorting` | `test_argsort`, `test_sort` |
| `test_issues` | `issue_83` (`vstack` regression, declared inline in `entry_row_cuda.rs`) |
| real file | `core_api_get_index`: `get_index`/`get_index_f`/`to_vec` (contiguous, strided, offset) smoke test on CUDA |

## Issue regressions

CUDA-specific issue regressions live in `tests/issues/`, one file per issue,
declared in `tests/issues/mod.rs` and run by the `tests_issues` target. This
follows the device-crate `tests/issues/` convention (ADR-0012) rather than the
shared `core_func` body; the shared `test_issues/` table above is for issues
that exercise the device-agnostic body.

## Compile-time exclusions

These are current backend gaps, not expected result differences. Enable a file
by declaring it in `entry_row_cuda.rs` once the missing support lands.

| Category | Shared files | Reason |
|---|---|---|
| `manipulation` | `test_diff` | integer `diff` assignment path is not implemented |
| `linalg` | `test_cross` | borrowed-slice `asarray` input is not implemented |
| `linalg` | `test_tensordot` | integer tensordot is not implemented |
| `linalg` | `test_vecdot_layout` | its vecdot fixtures include partial-broadcast output parts and a stepped view with no unit-stride run (both refused by the planner) |
| `reduction` | `test_associated_methods`, `test_reduce_custom` | host-closure custom reductions are not implementable on CUDA |
| `reduction` | `test_reduce_stride0` | whole-array and mixed-axis contractions combining stride-1 and stride-0 axes are refused as not one contiguous block; the complete file is 2/4 on CUDA hardware |
| `reduction` | `test_unraveled_arg_cpu` | CPU-general layouts (unsorted/gapped caller axes, transposed full reductions, multi-axis negative strides) are outside the CUDA caller-order gate; the enabled `test_unraveled_arg` file covers the common accepted matrix and the hardware suite covers refusals |
| `indexing` | `test_take_along_axis_sort` | the sort-dependent take tests use host `mapv` and remain in this CPU/Faer-only file so the rest of `test_take_along_axis` is enabled; GPU enablement is deferred even though `sort`/`argsort` are now implemented |
| `searching` | `test_nonzero_custom` | custom `ExtZero` predicates and `i128`/`u128` are outside the CUDA dtype set; `searchsorted` is implemented and enabled |
| `set` | `test_set_custom` | custom tests cover CPU-only types (`i128`/`u128` and custom `PartialEq`); `test_unique` (27 unique cells) and `test_isin` (16 cells) are implemented and enabled |
| `sorting` | `test_sort_custom` | custom-comparator overloads take a host closure; the custom sort tests stay CPU/Faer-only, while the built-in `sort`/`argsort` row files are enabled |
| `test_issues` | `issue_7`, `issue_77` | not backend-parameterized: `issue_77` hardcodes `DeviceCpuSerial`, `issue_7` uses the device-less `asarray` overloads (`DeviceCpu`); neither exercises the entry device |

## Runtime skips

`TESTCFG` skips three tests whose *result* belongs to an implemented function but
whose layout is not accepted by the CUDA reduce/arg-reduction planner:

- `reduction::custom_argmax_nan::test_nan_skipped`
- `reduction::custom_argmin_nan::test_nan_skipped`
- `reduction::custom_with_args::test_sum_keepdims_3d_gapped`

The two arg tests exercise a non-C-contiguous contracted operand, and the sum
test reduces gapped axes `[0, 2]` of a C-contiguous 3-D tensor; the kernel
requires one contiguous block (or caller-order C-order for arg rows) and asks
the caller to `to_contig` where that helps.

## Notes

- `OpAllCloseAPI::allclose_all` is the fused isclose kernel (`kernels::isclose`): the promoted
  `isclose` predicate is evaluated elementwise over the broadcast layouts (arbitrary strides,
  tolerances as kernel arguments), so the shared test assertions — including broadcast/NaN
  behavior — run natively on the device. `allclose_axes` stays `unimplemented!` like on the CPU.
  Hardware coverage: `entry_develop::test_allclose`.
- Mixed promotion is implemented for `where`, `clip`, `pow`, `maximum`,
  `minimum`, `floor_divide`, and the real special functions `atan2`, `copysign`,
  `hypot`, and `nextafter`; `logaddexp` remains same-dtype, and promoting
  families cast both operands to the promoted output before evaluation.
  Real special functions promote bool and integer tensor operands to the float
  type of the promoted result (`f32 x i16 -> f32`, `f32 x i32/isize/usize -> f64`,
  integer-only and bool/integer -> `f64`), excluding bool-only, half/bf16,
  complex, `i128`/`u128`, and `isize`/`usize` pairs; public scalar operands keep
  the tensor tier's `Num` bound. `maximum`/`minimum`/`floor_divide` exclude
  half/complex and bool-only outputs; `pow` excludes half/bool-only outputs, and
  `where` retains bool/half arms.
  `pow` preserves exact complex width and always wraps integer results (CPU
  debug builds panic on overflow) while truncating exponents to u32. A signed
  tensor exponent with an integer output
  costs O(broadcast-exponent-numel), using one gathered D2H scan and one
  synchronization; empty outputs return before validation or launch.
- `maximum`/`minimum` keep CPU NaN propagation and second-on-tie signed-zero
  behavior. `floor_divide` uses float `floor(x/y)` for float outputs (including
  mixed integers promoted to `f64`), returns zero for integer division by zero,
  and returns the signed dividend for `MIN/-1` at the promoted output width
  before division or remainder. Ordinary integer `/` truncates and integer `%`
  takes the dividend's sign; division/remainder zero yields `0`, and `MIN % -1`
  yields `0`. The ordinary signed `MIN/-1` guard yields the dividend at the
  operands' common computation width: `i32::MIN / -1i64` widens to `2^31`, while
  uniform `i32` `MIN/-1` yields `i32::MIN`. The CPU reference devices panic on
  zero and signed `MIN/-1` for `/` and `%` in debug and release builds.
  `entry_develop::test_ops_wave` covers mixed scalar/tensor
  methods, payloads, signed zeros, all signed widths, role/type cache separation,
  both device orders, strided/broadcast/empty layouts, and a non-singleton
  rank-five Generic layout whose planner classification is asserted by a unit
  test. It also pins signed division sentinels (including `isize`) across
  borrowed/owned, scalar, assign, consuming and `with_output` routes; unsigned
  zero/`MAX` controls; converted-width public scalars; `ext_div` integer
  sentinels and mixed `i64`/`u64` to `f64` IEEE results; and direct mixed
  computation-width cases. Signed narrowing outputs are measured CUDA and HIP
  values, not portable C++17 sentinels; unsigned destinations use modulo and float destinations use
  floating conversion rules. Signed-char/short minimum arms apply only when
  both operands and the output are that same type; wider outputs use C integer
  promotion. The remainder audit found no production gap: exact-expression tests
  and runtime routes cover the existing zero/`-1` guard, dividend-sign integer
  results, and tensor `%` tensor matmul versus scalar `%` remainder. Shared
  arithmetic tests add only non-edge sign/role cases, so CPU panic cells stay in
  this device-only module.
- The `OpRem` family's runtime dtype guard is covered in this module:
  direct `OpRemAPI` (tensor-tensor and both scalar roles), `OpRemAssignAPI` and
  the left/right-consume entries refuse a complex operand with a non-complex
  output and mixed integer/float operands with `InvalidValue`, exact messages
  and untouched output canaries, including on empty input. Valid mixed routes
  (complex widths in both directions and narrowing, real/int→complex, assign
  and consume forms) are compared against host num-complex `Rem` semantics and
  the CPU floored real remainder.
- Matmul dtype validity and the rank fallback are covered in
  `entry_develop::test_matmul_naive`: direct raw-buffer `matmul`/`matmul_uninit`
  invalid triples with exact messages and output-untouched canaries, error
  precedence (geometry → dtype → empty → rules → drivers), resolution
  `Err(InvalidValue)` for invalid/bool triples (including on empty inputs), valid mixed
  complex-width/real→complex/half→complex triples, and rank-17 singleton and
  non-affine batches (i32/f64/c64/mixed/f16/bf16, `k == 0`, `beta == 0`, empty,
  direct `matmul_uninit`, `rt::matmul_f`). `test_linalg_entries` adds rank-17
  non-affine f64/c64 `matrix_power` stacks. The rank-17 runtime-rank fallback
  is also exercised with negative batch and matrix strides, a lower-rank
  unbatched broadcast operand (leading-unit padding), a noncontiguous output view and a
  non-affine column-major batch.
- The real special-function contract is split between shared rows and this module:
  shared `test_arithmetic` rows (`custom_atan2`, `custom_copysign`, `custom_hypot`,
  `custom_nextafter`) pin promoted output dtypes, special values/zero signs, exact
  `copysign` bits including NaN payload/sign at the same width and for an f64 NaN
  magnitude with an f32 sign (widened f32 NaN magnitudes are class/sign only), and
  exact `nextafter` non-NaN IEEE bits (zero/subnormal/min-normal/MAX/infinity/equal,
  both scalar roles, NaN class
  only). `entry_develop::test_ops_wave` keeps compile-time promoted dtypes and
  direct trait launches, tensor/tensor and both scalar roles across widths
  (`usize`/`isize`, >32-bit payloads), sequential planned/Generic cache roles,
  layouts, finite ULP grids with the agreed caps (f32/f64: atan2 4/2, hypot 2/4;
  agreed finite domain excluding ±`f64::MAX`), a compact FTZ-sensitive
  `nextafter` f32/f64 exact-bit block, and the backend-specific boundary pin:
  for small finite nonzero partners (`±1`, `±2`), `hypot(±f64::MAX, y)` returns
  `+inf` on CUDA libdevice while CPU and measured HIP return `f64::MAX`; larger
  CUDA partners behave as measured below. The finite parity grids exclude ±MAX
  operands. `hypot`/`hypotf` use vendor libdevice evaluation, not a custom
  algorithm. On this host NumPy 2.4.6 delegates real `hypot` to the system C
  library; NumPy, Rust `std` and glibc 2.43 matched bit-for-bit on the probe
  set, while a `num-traits/libm`-only CPU build uses pure-Rust `libm`, which
  differs from glibc by up to 1 ULP and shifts the overflow threshold and is
  not the NumPy-matched branch. Measured against the glibc/NumPy path, last-ULP
  flips and overflow-threshold shifts occur in both directions for f64
  (`(MAX, 1)` and `(MAX, 1e300)` give `+inf` on device vs `f64::MAX` on
  glibc/NumPy; `(MAX, 2e300)` gives `f64::MAX` on device vs `+inf` on
  glibc/NumPy) and at the f32 threshold (for `FLT_MAX`, first overflowing `y` is
  `0x799cc471` on device vs `0x79800000` on glibc/NumPy, so the device stays
  `FLT_MAX` where the glibc/NumPy path returns `+inf`). Complex `abs` and the
  helpers built on `rstsr_rhypot` use the same vendor functions, so those
  differences carry over; NumPy complex `abs` on contiguous arrays instead uses
  a SIMD scaled formula and can differ from both. Complex `sign` matches the
  authoritative CPU `ExtNum::ext_sign` (componentwise `z/|z|`, zero magnitude
  -> `(+0,+0)`, no special infinity branches), tested by
  `regression_csign_componentwise_and_zero` for c64/c32 independently of hypot;
  NumPy `sign` adds special infinity branches and canonical NaN payloads, so
  NumPy is not the complex-sign oracle.
- Elementwise `maximum`/`minimum`/`clip` return the second operand on equal
  values (including `+0.0`/`-0.0`), matching the CPU `ExtReal` house rule;
  `minimum`/`maximum` reductions stay order-independent on the device.
- `TensorAny::as_ptr` on CUDA returns a device address. Tests compare it with
  other pointers from the same storage; they do not dereference it.
- Indexing uses the shared `adv_index_ops` module, and `searchsorted` uses
  `search_ops`: `test_array_index`, `test_array_index_assign`,
  `test_indexing`, `test_index_put_mask_assign`, `test_mask_select`,
  `test_nonzero`, `test_put_along_axis`, `test_searchsorted` and
  `test_take_along_axis` are enabled. `test_take_along_axis_sort` stays
  CPU/Faer-only because its tests use host `mapv`; GPU enablement is deferred
  even though `sort`/`argsort` are implemented; `test_nonzero_custom` is
  excluded because custom `ExtZero` predicates (and `i128`/`u128`) are outside
  the CUDA dtype set; the host-closure custom sort overloads remain
  unimplemented, while `unique` uses `unique_ops` and `isin` uses `isin_ops`,
  and both are enabled. `nonzero`
  returns coordinates in the device default order;
  `mask_select` follows that order and writes canonical device-order placement.
- `index_put` allows repeated indices and keeps the last occurrence in the host
  `indices` list, independent of the device default order; `array_index_assign`
  and `mask_assign` keep the device-order last-write-wins rule. Array-valued
  assignment and `index_put` require the post-broadcast value shape to equal the
  selection shape; `mask_fill` rejects a broadcasted destination, and
  array-valued `mask_assign` declines a 0-d mask. `test_index_put_mask_assign`
  covers these tensor-level rules and no-write behavior; `test_indexing` covers
  direct calls, capacity canaries, noncanonical indexers, foreign streams,
  alloc-trace witnesses, exact-bit same-dtype stores and in-range mixed casts.
- `take_along_axis` broadcasts non-axis extents of the tensor and indices
  (0-vs-1 -> 0) and is order-independent in shape and values. `put_along_axis`
  requires indices to match the destination exactly outside `axis`. Both resolve
  the device index tensor once (whole-buffer readback, one allocation-stream
  sync), validate range on the host, and upload the resolved indices for a
  nonempty selection; empty selections still validate structure and offsets.
  Duplicate targets in `put_along_axis` keep the last occurrence along the
  indexed axis in both device orders; lower-rank values align trailing under
  `RowMajor` and leading under `ColMajor` (tensor-level notice).
  The readback runs on the index storage's allocation stream and synchronizes it; the original
  index buffer is not ordered to the execution stream, so a raw foreign-stream producer must order
  it before the call. Direct kernels order their supplied input/output buffers and record outputs
  themselves.
- Accepted indexing costs are host staging, not throughput claims: device index
  tensors are resolved through device storage (`take_along_axis`/`put_along_axis`
  read the whole index buffer back once; `array_index` resolves element by
  element); boolean masks run the `nonzero` count/fill path, and a borrowed
  array-valued mask is materialized once. `nonzero` and `mask_select` pay a
  count read-back and count/scan/emit launches (tensor-level `mask_select`
  repeats the count, and
  `nonzero`'s fill reruns the count); `mask_select` emits each selected trailing
  block's elements serially; `array_index_assign` runs base positions in parallel
  but visits broadcast positions serially; `index_put` pays an `O(n log n)` host
  winner plan and pair-table upload per nonempty call; `take_along_axis` runs one
  thread per output element and `put_along_axis` one thread per rest position with
  a serial axis loop, both after a whole-index readback plus resolved upload.
  No indexing kernel uses atomics: compaction uses deterministic count/scan/emit
  launches, duplicate scatter writes are settled by the serial per-base visit
  order or the host winner plan, and `put_along_axis` keeps last-along-axis
  winners by its serial axis loop.
  Half/bfloat16 `nonzero` subnormal and mixed-cast behavior are measured by the
  hardware suite rather than a portable FTZ or cast-parity guarantee;
  complex-to-real casts remain absent.
- `sort`/`argsort` run over the 17 `CudaSortCmp` dtypes (bool, ten integer types
  through 64 bits, `f32`/`f64`, `f16`/`bf16`, `c32`/`c64`) along any axis.
  Lines are ordered as `(value, logical axis position)` pairs: the CPU
  `ExtSortCmp` order, NaN last in both directions, ties (including NaN pairs and
  `-0.0`/`0.0`) in logical input order; the raw value bits are copied with no
  canonicalization, and the local hardware probe preserves qNaN and sNaN
  payload/sign bits (measured, not a portable FTZ guarantee). Sorting is always
  stable (`stable = false` ignored). The public wrappers decline complex with
  `UnImplemented`; direct device-trait calls sort complex with the CPU
  `ExtSortCmp` branches. Outputs use a fresh default-order contiguous layout;
  zero-size inputs allocate one zero-length buffer and launch nothing. Short
  lines (<= 512) use a static-shared bitonic tile; longer lines chunk-sort and
  run bottom-up merge-path passes with run width `w = 512, 1024, ...`, using
  `2*n_total` keys plus `2*n_total` positions of scratch only in the long tier.
  A merge pass at width `w` does `O(n log w)` pair comparisons and `O(n)` moves,
  and there are `ceil(log2(axis_size / 512))` passes, so both tiers total
  `O(axis_size log^2 axis_size)` comparisons per line (short bitonic, long
  chunk plus merge); there are no atomics, CUB/Thrust, PTX or host fallback, and
  no throughput claim. The transient packed rest-layout metadata argument
  buffer is part of the launch and is released before return; `alloc_trace`
  sees one live output buffer after a returned call. The GPU-free `--lib`
  suite renders all 15 C names for sort and argsort, assembles half/bf16/complex
  includes, checks distinct class sources and static invariants, and
  instantiates the trait bounds for all 17 dtypes over `Ix1`/`Ix2`/`IxD`
  (`make_key` needs a `CudaOrdinalObj` GPU context and is covered on hardware,
  not in `--lib`). The shared row enables `test_argsort`/`test_sort` (28 cells);
  `test_sort_custom` stays CPU/Faer-only for host-closure comparators;
  `entry_develop::test_sorting` covers the dtype sweep, special values and sNaN
  probe, tiers/grid-stride, transposed/negative-stride/broadcast layouts
  (short and long), empty/huge-empty shapes, direct validation order and errors
  with pre-call input snapshots, complex parity, foreign streams in both
  directions for direct and wrapper calls with a pending producer, repeated
  pending-drop cycles with `alloc_trace` live-buffer checks, alloc-trace
  witnesses and the public wrapper surface.
- `searchsorted` searches a sorted 1-D `x1` for every element of an arbitrary-shape
  `x2` over the 17 `CudaSortCmp` dtypes (bool, ten integers through 64 bits,
  `f32`/`f64`, `f16`/`bf16`, `c32`/`c64`) and returns a fresh `usize` position
  tensor with `x2`'s shape and default-order contiguous layout (offset 0). No
  input is materialized: `x1` is read through a scalar offset/stride and `x2`
  through a small uploaded `LayoutPack` (`16 * (rank + 1)` bytes for nonempty
  rank > 0), both in the validated address range; 0-D and empty `x2` are
  supported. Comparisons use the CPU `ExtSortCmp` order (real NaN last/equal;
  complex finite before NaN-bearing and part-wise NaN-last; `-0.0 == 0.0`);
  sortedness of `x1` is a precondition and is not validated, and `x2` need not
  be sorted. Complex is supported by public and direct `searchsorted` (the
  public `sort`/`argsort` wrappers still decline complex; a complex sorter must
  be caller-supplied). A host `sorter` (length/range validated only; no
  permutation or sortedness check) is uploaded (blocking sync on the execution
  stream that still waits for prior work enqueued there) and positions index
  `x1[sorter[j]]`. Direct CUDA/HIP calls validate rank,
  structure, offsets, sorter, overlap/extents/bounds on the host before any
  allocation/upload/launch, and empty outputs skip nonempty-input bounds; the
  public wrapper is unchanged and the CPU direct traits stay lenient. One
  `BLOCK = 256` launch with `grid = min(ceil(n2/256), 4096)` and a grid-stride
  loop performs `O(n2 log n1)` comparisons with no shared memory, atomics,
  CUB/Thrust, PTX or host fallback; no performance claim is made. Foreign-stream
  inputs are ordered and outputs recorded; sorter/metadata transients and the
  output follow the shared guard rules, with one live output buffer under
  `alloc_trace` after a returned call and zero after validation errors. The
  shared row enables `test_searchsorted` (20 cells: the six NumPy-derived cells
  are unchanged and the two sorter cells rely on `argsort`; the 14 custom
  cells add complex ordering/NaN, real specials with qNaN sign/payload and
  negative-subnormal values, 0-D `x2`/scalar offset, default-order output
  layout under both `RowMajor` and `ColMajor`, sorter ties/NaN, strided/offset
  `x1` including a negative-stride view with sorter, nonempty 3-D `x2`,
  empties, invalid side/sorter, rank and argument forms);
  `entry_develop::test_searching` covers the 17-dtype CPU-oracle sweep
  (integers, bool, ±inf/±0/±subnormals, qNaN sign/payload variants and genuine
  sNaN for f32/f64/f16/bf16, c32/c64 signed zeros and ExtSortCmp-sorted NaN
  tails), direct `Ix0`/`Ix1`/`Ix2`/`IxD` calls, arbitrary raw layouts and both
  orders, nonempty 3-D `x2`, strided/offset `x1` with sorter, aliasing, sorter
  semantics, validation order/errors/canaries, huge-empty (including
  `[1usize << 63, 0]`)/0-D/bounds cells, grid-stride `1,048,577`, foreign
  streams with pending producers (both directions, with/without sorter, async
  metadata, 3 rounds, watchdog) and alloc-trace witnesses; the GPU-free suite
  includes grid 1024/1025 plan rows and static no-fallback/readback/sort-call/
  divergence source invariants.
- `unique_*` implement the shared unique pipeline (`kernels/unique.rs` through the symlinked
  `kernels` directory and `unique_ops.rs`) for the 17 `CudaSortCmp` dtypes. CUDA/HIP orderable
  dtypes (`bool`, ten integer types through 64 bits, `f32`/`f64`, `f16`/`bf16`) return ascending
  values with stable first-seen ties; half/bf16 coverage is device-only (`entry_develop`; no
  shared-row half cells). NaNs are distinct entries at the tail preserving raw bits, and signed
  zeros merge keeping the first-seen encoding. Complex values (`c32`/`c64`) follow the CPU
  first-occurrence order over the default-order visit sequence (NaN-bearing entries distinct,
  componentwise signed zeros merge first-seen). `indices` are flat first-occurrence visit
  positions, `counts` align with values and `inverse_indices` keeps the input shape. Inputs may
  have any valid rank/layout (0-D, empty, huge-empty, transposed, negative, offset, stepped and
  stride-0 broadcast views); outputs are fresh default-order contiguous tensors. The route is
  gather (`copy_same_dtype`) → F25 stable argsort (`(value, visit_position)` pair order) → flags/
  totals and fixed-grid compaction scan → one bounded count readback of `grid + 1` offsets words
  (`8 * (grid + 1)` bytes, at most 2056 bytes, independent of `u`) with one blocking sync on the
  execution stream → validate `1 <= u <= n` → orderable preloads the emit kernel and writes
  outputs directly; complex runs a prepass for `O(u)` first positions, a second F25 argsort,
  records `rank[old] = new` by reusing the `first_pos` buffer, releases the second-argsort order,
  preloads the final emit, records output guards, and writes values/indices/counts at final slots
  plus the inverse directly once (no reorder/remap pass). `n == 0` returns without readback, sync,
  launch or guard; `n == 1` follows the same route. The final direct-emit tail is asynchronous on
  return (sync before reading). Scratch is `O(n)` keys/flags plus the shared F25 argsort scratch
  (long tier for `n > 512` uses one block per line and `2n` keys + `2n` `u64` positions); complex
  adds only `O(u)` prepass/second-argsort scratch (`first_pos` reused as `rank` plus the released
  second-argsort order; no `values_sorted`/`counts_sorted`) and writes the `O(n)` inverse output
  directly (no complex `O(n)` scratch); all device buffer allocations, kernel loads, prepass, second
  argsort and rank build occur before output guards, and pre-guard-allocated final-source scratch
  is released stream-ordered after the final emit. There is no host fallback and no
  throughput claim. Orderable inputs use 5 device launches and complex inputs use 8 for both
  `unique_values` and `unique_all` (complex `unique_values` adds one launch over the former
  7-launch route; complex `unique_all` keeps its former 8-launch count), with the same single
  readback. Direct calls validate structure/size, nonempty stride
  overlap, input offset (also empty), `n == 0` truncation, output capacities `>= n` in fixed
  values/indices/inverse/counts order and address bounds before any write; backend messages are
  prefixed `"cuda unique: ..."` and shared negative-minimum/stride messages keep their shapes.
  Host validation errors, readback failures, invalid readback `u`, and any allocation, kernel-load,
  complex prepass/second-argsort/rank or other failure before output guards are recorded leave
  outputs unwritten, truncate nothing, and record no guards; once an output guard is recorded
  (after readback/`u` validation and all precomputation/kernel loading, immediately before first
  write), later failures — including the final emit launch, output-guard recording or output
  ordering — may leave outputs unwritten or partially written, may already have recorded guards,
  and do not truncate; direct callers must treat outputs as unspecified on any error after
  readback. Wrapper callers receive an error and no returned outputs. Input ordering delays the
  count readback; foreign output streams do not block the call. With `alloc_trace`,
  returned calls keep 1/2/2/4 output buffers live for
  `unique_values`/`unique_counts`/`unique_inverse`/`unique_all` and errors leave
  the baseline count. The shared row enables `test_unique` (27 cells; the 43 tests of the core set
  module are the 16 `test_isin` cells plus these 27); `entry_develop::test_unique` (18 tests, 19
  with `alloc_trace`) covers the public and
  associated forms, the 17-dtype sweep against the CPU serial oracle, orderable special bits,
  cross-order NaN/±0 slots, complex first-occurrence, arbitrary layouts, 0-D/empty/huge-empty,
  direct validation/canaries/truncation, compaction and long-sort tiers, roundtrip consistency,
  foreign/pending streams (including complex values/all for both visit orders) and alloc-trace
  witnesses; `--lib` adds 17 `unique` unit tests (11
  `unique_ops` + 6 kernel rendering/plan tests) in the 447-test run.
- `isin` returns a fresh `bool` tensor with `x1`'s shape (offset 0, contiguous in
  the device default order) and treats `x2` as a flat set: `x2`'s shape is
  ignored and there is no broadcasting. It supports the 17 `CudaSortCmp` dtypes
  (including complex through the public wrapper); `i128`/`u128` and custom types
  are compile-time absent. Membership is exact equality: real NaN is unequal to
  everything, `-0.0 == 0.0`, and complex values compare componentwise so
  NaN-bearing values never match; `invert` flips the final verdict. `x2` is
  gathered in device default order through `copy_same_dtype`, sorted with
  `sort_axes` when `m > 1`, then probed by one `BLOCK = 256` grid-stride binary
  search using the shared lower-bound helper and comparator equality (0/1/2/3
  launches for `n1 == 0`, `m == 0`, `m == 1`, `m > 1`). Direct calls validate
  shape/stride structure, offsets, overlap/extents/bounds and output layout on
  the host; empty `x1` skips nonempty-input overlap/bounds, and empty `x2` skips
  `x2` bounds while `x1` is still checked. Huge-empty shapes are accepted by
  CUDA direct calls; a valid huge broadcast view fails at allocation, with
  checked byte-size overflow and CUDA out-of-memory mapped to `MemoryError`
  (other driver allocation failures may surface as `DeviceError`). Nonempty `x2`
  is ordered before the gather and nonempty `x1`
  before membership; metadata (`16 * (rank + 1)` bytes) is uploaded
  asynchronously and unread operands are not guarded. No host fallback, readback,
  atomics, shared memory, CUB/Thrust or PTX is used. The shared row enables
  `test_isin` (16 cells); `entry_develop::test_isin` (10 tests, 11 with
  `alloc_trace`) covers the dtype/layout/route/validation/stream matrix;
  `--lib` adds 15 `isin` unit tests in the 447-test run.
- Plain `cumulative_sum`/`cumulative_prod` support integer, `f32`/`f64`, and
  `c32`/`c64` inputs, including `include_initial`. Complex parity is claimed for
  ordinary finite, in-range values with explicit component tolerances for
  reassociated arithmetic; overflowed products, IEEE specials/payloads, signed
  zero, and overflowed complex products are not exact CPU/GPU parity claims.
  Explicit-dtype scans cast each input to `TOut` before arithmetic; integer
  outputs are exact modulo their width. Floating scans keep the grouped
  Hillis–Steele/warp/chunk implementation and use tolerance-based parity, not a
  fixed CPU left-to-right ordering.
- Run with one test thread (the core body and the device share one GPU):

  ```bash
  CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_row_cuda -- --test-threads=1
  CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1
  CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1
  CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_kernels -- --test-threads=1
  ```

  Set `CUDARC_CUDA_VERSION` to the installed toolkit's pin when it differs;
  CI compiles the targets with its pinned CUDA versions but has no GPU runner.
  The `test_kernels` tensordot cases run on the tensor-contraction engine and
  fail hard when `libcutensor` cannot load (the baseline-probe skip is HIP-only).
  cuTENSOR is a separate download, not part of the
  CUDA toolkit: point `LD_LIBRARY_PATH` at a directory with the unversioned
  `libcutensor.so` (cudarc probes that name and CUDA-major variants, not the
  library's own `.so.2` soname).
