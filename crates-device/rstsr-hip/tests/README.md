# rstsr-hip tests

> **Run every test in this crate with `--test-threads=1`, on every host.**
> Device tests in every crate (CPU BLAS included) are single-threaded: parallel
> test threads oversubscribe/race a CPU BLAS thread pool and can deadlock
> CUDA/HIP device initialization. Pass the flag to `--lib`, `--doc`, filtered
> tests, release builds and CI commands alike; a GPU-less parallel run can
> appear green and hide the race.

The authoritative support statement (versions, policies, refusals) is
[`../support.md`](../support.md).

This crate has two shared conformance entries, one HIP development entry, and one
issue-regression entry:

| Target | Body | Notes |
|---|---|---|
| `entry_row_hip` | `core_func/` + `test_utils/` (whole-directory symlinks from `rstsr-core/tests/`) | row-major `TESTCFG`; the selected shared files are declared in `entry_row_hip.rs`, including `test_assignment`, `test_cumulative`, `test_tri`, the indexing files, `test_isin`, `test_unique` and `test_searchsorted` |
| `entry_linalg_hip` | `linalg_func/` (per-file symlinks from `rstsr-blas-traits/src/blas_tests_impl/linalg_func/`) | the shared `rt::linalg` body for the entries HIP implements |
| `entry_develop` | `entry_develop/` (HIP-owned files + a shared backend-neutral subset symlinked from `rstsr-cuda/tests/entry_develop/`) | HIP-specific expected refusals, the non-finite SYTRF/SYSV/LDL guard, the c32 manifest complex-eigh regression, standard-eig, integer-reduction and complex-scan hardware contracts, `lstsq` policy coverage, GEMM workspace selection, the hipTensor baseline-plan probe, the two-GPU ordinal/copy tests, and the shared development modules |
| `tests_issues` | `issues/` | backend regressions; currently `issue_189` (native generated-kernel artifacts, using `RSTSR_HIP_*`) and `issue_wave64_isclose` (the fixed 32-lane allclose reduction) |

The enabled `entry_row_hip` subset is 594 tests, including the shared
`test_assignment` row and `test_reduce_dtype` (5), `test_reduce_args` (9) and
`test_unraveled_arg` (6) bodies, plus `test_vecdot_layout` (4),
`test_reduce_stride0` (4), `test_unraveled_arg_cpu` (6), and the shared
indexing/searching files (`test_array_index`, `test_array_index_assign`,
`test_indexing`, `test_index_put_mask_assign`, `test_mask_select`,
`test_nonzero`, `test_put_along_axis`, `test_searchsorted` and
`test_take_along_axis` and `test_take_along_axis_sort`), the sorting files
(`test_argsort`, `test_sort`), `test_diff` (9 cells), `test_isin` (16 cells)
and `test_unique` (27 cells). The CPU-only `i128` unraveled-arg case is split
into `test_unraveled_arg_i128`, which is selected only by the core row;
compile-time exclusions are described below.

The HIP entries mirror the `rstsr-cuda` topology, except that `tests/issues/mod.rs` is a HIP-owned
file (the dedicated-file exception) so it can declare the HIP-only `issue_wave64_isclose`; CUDA's
module lists only `issue_189`. Shared `core_func` and `test_issues` bodies are only compiled
through the explicit selection in the entry; a missing trait implementation is a compile error and
runtime `TESTCFG` skips cannot hide it.

**Run every entry with `--test-threads=1`** and the ROCm loader path:

```bash
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test entry_row_hip -- --test-threads=1
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test entry_linalg_hip -- --test-threads=1
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test tests_issues -- --test-threads=1
```

`entry_develop` needs the same invocation:

```bash
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test entry_develop -- --test-threads=1
```

hipTensor coverage (`test_hiptensor` and the shared `test_kernels` tensordot cells) is compiled
only with the optional feature:

```bash
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test entry_develop --features hiptensor -- --test-threads=1
```

Host-side `--lib` and doctest runs need the same flag:

```bash
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --lib -- --test-threads=1
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --doc -- --test-threads=1
```

### Shared development modules

Twenty-one backend-neutral development modules are symlinked one file at a time
from `rstsr-cuda/tests/entry_develop/` (ADR-0012's per-file rule): `test_allclose`,
`test_device_basic`, `test_host_read`, `test_indexing`, `test_isin`, `test_kernels`,
`test_linalg_builders`, `test_linalg_entries`, `test_linalg_eig`,
`test_linalg_lstsq`, `test_matmul_forms`, `test_matmul_naive`,
`test_matmul_tiled`, `test_ops_wave`, `test_pinned`, `test_reduce_complex`,
`test_reduce_integer`, `test_searching`, `test_sorting`, `test_tri` and `test_unique`. They reference
their own crate only through the seams each entry's `main.rs` provides
(`crate::backend`, `crate::rt_backend`, `require_device!`, `require_geev!`,
`crate::DEVICE_LABEL`, `crate::host_nd`, `crate::witness_live`,
`crate::ABI_FAMILY`, and `crate::F64_SYSV_SOLVE_SUPPORTED`, see the refusals
section). The three
`test_kernels` tensordot cells genuinely need hipTensor on this base (there is no view-GEMM or
pack tier): they are compiled only with `--features hiptensor`. When compiled, under `rstsr_hip`
they skip behind the real baseline probe (`cutensor_wrap::handle::is_available()`); on `gfx1201`
the probe fails, those cells skip, and they are not counted as executed.

The shared `test_ops_wave` module covers CPU-compatible mixed promotion for
`maximum`, `minimum`, and `floor_divide`: tensor/tensor and both scalar roles,
bool tensor × numeric tensor, NaN payloads and signed zeros, all signed integer
widths and the `MIN/-1` guard, mixed-integer float IEEE results, sequential
type/role cache separation, both device orders, strided/broadcast/empty layouts,
and a non-singleton rank-five Generic layout with a planner unit-test assertion.
It also pins ordinary division sentinels across every public signed width and
route, unsigned zero/`MAX` controls, converted-width scalars, `ext_div` integer
and mixed-to-float IEEE cases, direct mixed computation-width cases, and the
existing integer remainder zero/`MIN % -1` guard. Signed narrowing outputs are
measured CUDA and HIP values, not portable C++17 sentinels; unsigned
destinations use modulo and float destinations use floating conversion rules.
On DTK, two small-integer division operands use a non-inlined wide helper in
the kernel prelude because hipRTC miscompiles the narrowed form.
Half, complex, and bool-only outputs remain excluded where the promoted families
exclude them; float/complex division is unchanged.

The real special functions `atan2`, `copysign`, `hypot`, and `nextafter` promote
bool/integer tensor operands to the float type of the promoted result
(`logaddexp` remains same-dtype). Shared arithmetic rows (`custom_atan2`,
`custom_copysign`, `custom_hypot`, `custom_nextafter`) pin promoted output dtypes,
special values and zero signs, exact `copysign` bits including NaN payload/sign at
the same width and for an f64 NaN magnitude with an f32 sign (widened f32 NaN
magnitudes are class/sign only), and exact `nextafter` non-NaN IEEE bits
(zero/subnormal/min-normal/MAX/infinity/
equal, both scalar roles, NaN class only). The shared `test_ops_wave` device test
keeps compile-time promoted output dtypes and direct trait launches,
tensor/tensor and both scalar roles across widths (`usize`/`isize`, >32-bit
payloads), sequential planned/Generic cache roles, layouts, finite ULP grids
with the agreed caps (f32/f64: atan2 4/2, hypot 2/4; agreed finite domain
excluding ±`f64::MAX`), a compact FTZ-sensitive `nextafter` f32/f64 exact-bit
block, and the backend-specific `hypot` boundary: for small finite nonzero
partners (`±1`, `±2`), `hypot(±f64::MAX, y)` is `+inf` on CUDA libdevice while
CPU and measured HIP return `f64::MAX` (the measured CUDA divergence at larger
partners is recorded in the CUDA tests README).

CUDA development files that stay CUDA-only, with the reason: `test_cutensor_wrap`
(cuTENSOR API surface; this crate covers its wrapper in `test_hiptensor`),
`test_einsum` (entirely behind the failing baseline probe on this device: every
cell would skip, adding no executed coverage), `test_kernel_public_api` (raw
driver launch API), `test_linalg_lstsq_cuda` (large-`m` resource/toolkit cell),
`test_linalg_policy`, `test_matmul_policy`, `test_matmul_capabilities` (their
expected compute-policy gates, capability text and emulation machinery are
CUDA-specific: HIP refuses Reduced/Emulated/Performant/Pedantic on hipSOLVER),
`test_matmul_workspace` (route-specific workspace sizing; this crate has
`test_gemm_workspace`), and `test_path_parity` / `test_statement_parity`
(CUDA-only CPU path/statement parity). For `lstsq`, the deterministic
second-family no-rollback partial failure and policy allocation witnesses stay
CUDA-only in `test_linalg_policy` (f64 `Emulated` + workspace trigger; hipSOLVER
has no f64 `Emulated` trigger), while this crate owns
`test_linalg_lstsq_policy` for default/refusal/`Effective`-rescue coverage.

HIP-owned development files: `test_eigh_manifest`, `test_gemm_workspace`,
`test_hiptensor`, `test_multi_device`, `test_linalg_nonfinite`,
`test_linalg_refusals`, `test_linalg_lstsq_policy`,
`test_linalg_symmetric_coverage` and `test_symmetric_solve_f32_c32`.

## Runtime skips

The standard `eig`/`eigvals` shared conformance bodies and the shared
`test_linalg_eig`/builder cells skip when the loaded hipSOLVER does not export
`hipsolverDnXgeev` (`cusolver_wrap::geev_available` is false); this includes a
`dynamic-linking` HIP build, though that configuration currently fails at final
link for unrelated shared-symbol reasons (see `support.md`).

`entry_row_hip` has no `TESTCFG` skips: the former strided-arg and gapped-sum
skips now run through the common-run + outer-map plan.

## Expected HIP refusals

- `Emulated` and `Reduced` compute policies are refused on the affected families: hipBLAS,
  hipBLASLt and hipSOLVER expose no matching math-mode/emulation controls, and hipTensor has no
  FP32/FP64 emulation path. For hipSOLVER, `Effective` is the only accepted policy; `Pedantic`
  and `Performant` are refused as well.
- Complex Hermitian factorizations needing `Xhetrf` are refused (`UnImplemented`); they are never
  routed through the symmetric `?sytrf` entry.
- A non-finite value anywhere in the factorization operand `A` (both triangles, so the
  unreferenced one too) is refused with `InvalidValue` before packing or calling hipSOLVER:
  the direct `SYTRF`/`HETRF` builders, `SYSV` factor-only and supported `f32` solve, and `ldl`
  all reach the HIP-only guard at the `driver_sytrf`/`driver_sysv` seams. Inputs stay
  unchanged, no NaN is sanitized into a different result, and the `isfinite`/`all` scalar
  read-back synchronizes the device stream. `test_linalg_nonfinite` covers f64 and c64
  (plus the f32 solve arm), NaN in both triangles, both orders and `uplo`s, finite-garbage
  factorization/reconstruction, input preservation, and a small operation after each
  refusal proving the context remains usable. The driver's `sytrf` unit test exercises the
  guard helper directly with NaN/Inf for f64, c64 and c32. The shared f64 LDL
  unreferenced-triangle conformance test accepts this refusal through the per-device
  `NONFINITE_FACTORIZATION_REFUSED` hook instead of expecting the NaN to be ignored.
- `c64` `ldl`/`solve_symmetric` are omitted from the shared `func_c64` body because the Hermitian
  path needs `Xhetrf`; the complex-symmetric control remains in `entry_develop`.
- The whole-file exclusions hide valid arms alongside the refused ones. Equivalent
  `entry_develop` coverage: `c64` `ldl` zero-size and ndim-error cells, and robust
  complex-symmetric (`hermitian = false`) `ldl` coverage with full reconstruction
  (`lu[perm, :]` unit triangular, symmetric block-diagonal `d` with 2x2 blocks counted,
  `A = lu @ d @ luᵀ` at 1e-12) over both triangles, sizes 1/2/3/5/6, batch and
  f-contig/padded/strided layouts — in `test_linalg_symmetric_coverage`. The `c64`
  `solve_symmetric` arms are refused (above), so no valid-arm equivalent exists. The
  `f64` `solve_symmetric_nd_col_major` equivalent runs on the same column-major fixtures
  through the factor-only arm plus per-slot and stacked (`(n, n, 2)` f-order) `ldl`
  reconstruction in the same file.
- `solve_symmetric` with a right-hand side is refused with `UnImplemented` for `f64`,
  `c64` and `c32`: hipSOLVER's `sytrs` solve returns NaN for `f64`, and for the complex
  dtypes it returns *silent* NaN results (info == 0, no failure record) once `nrhs >= 3`
  runs through the lower triangle. The driver refuses all three before the operands are
  touched (`driver_impl/cusolver/solve/sysv.rs`, HIP-only gate). `f32` solves correctly
  and is covered with residual + `solve_general`-oracle regression coverage
  (`entry_develop::test_symmetric_solve_f32_c32`, worst residual 7.2e-6 across `nrhs`
  1..=4, both triangles and both device orders). The shared `func_f64`/`func_c64` bodies
  omit `solve_symmetric`; `entry_develop` covers the refusals with input preservation and
  the `f64` factor-only (`nrhs == 0`) control.
- **left/both-sided and generalized `eig`/`eigvals`**: only standard right
  eigenvectors and the standard spectrum are implemented; these requests are
  refused with `UnImplemented` before any vendor call.
- **Compile-time absences**: the host-closure `sort_custom`/`argsort_custom`
  overloads have no HIP trait implementation; their shared files are unselected
  rather than rejected at runtime. Custom
  `ExtZero` `nonzero` predicates and `i128`/`u128` are outside the HIP dtype
  set. `searchsorted`, `isin` and the unique family are implemented over the shared CUDA/HIP
  sources; see *Indexing and searching*, *Sorting*, *Searching* and *Set
  operations* below.
- hipTensor is optional (off by default). The ordinal slot performs one cached baseline probe:
  real descriptors for a minimal f32 1x1 contraction, a plan preference and a workspace-free plan,
  with no device buffer or launch. A descriptor, preference or plan failure (`ARCH_MISMATCH`,
  `NOT_SUPPORTED`, ...) makes `cutensor_wrap::handle::is_available()` false, so `einsum` and
  `tensordot` decline with `UnImplemented` before any work, leave a supplied output untouched and
  allocate no stream workspace. On `gfx1201` the probe fails at contraction-descriptor creation
  (`ARCH_MISMATCH`). Per-call library errors remain for every dtype and operation after a passing
  probe; no CPU fallback exists. `compute_capabilities()` uses the same cached ordinal probe: on
  HIP `cutensor_version` is set only when the baseline plan probe passes, and every
  `ComputeOpFamily::Cutensor` row is non-resolvable when it fails. `entry_develop::test_hiptensor`
  asserts the actual probe result, the capability report, and, if the probe unexpectedly passes,
  runs an exact small contraction instead of hiding it.

## Least squares on HIP

`entry_linalg_hip` enables the shared `lstsq` modules for `f64` and `c64`;
`entry_develop::test_linalg_entries` carries the backend-neutral `f32`/`c32`
normal-range, ownership, zero-size and NaN-`rcond` cells. `lstsq` is the shared
CUDA linalg source (thin `GESVD` + device matmul, no vendor `GELSD` builder or
driver) under the normal-range contract documented in `support.md`; the HIP
`GESVD` seam uses hipSOLVER's typed `?gesvd` entries, and hipSOLVER accepts
`Effective` compute rules only.

`entry_develop::test_linalg_lstsq` is the shared backend-neutral development
module (12 default cells plus the `alloc_trace` witness): f32/c32/f64/c64
normal-range matrix and vector forms in both orders, max-finite and scaled
inputs, near-consistent residuals, graded and discriminating default-`rcond`/
truncated-`x`, nonfinite `A`/`B` and `S`-guard/slice attribution, zero-size/k=0
and empty batches, ownership/in-place routes, and NaN-`rcond` refusal before
GESVD. `entry_develop::test_linalg_lstsq_policy` is HIP-owned: default policy
on f32/f64, GESVD rule-gate refusals for `Reduced(Tf32)`, `Emulated`,
`Performant` and `Pedantic`, `Effective` rescue of each refused head, f32
`Emulated` and `verify_compute` first-family refusals, with ownership/padding
and no-poison assertions. Refusals are named `UnImplemented` errors before any
vendor call. At this head `entry_develop` lists 433 tests by default (437 with
`hiptensor`, 447 with `alloc_trace`, 451 with both), covering the shared cells
and the HIP-owned policy test; `--lib` lists 397 tests by default (440 with
`hiptensor`) and `--doc` runs 14 doctests.

Measured HIP nonfinite-`A` behavior on the tested gfx1201 / HIP 7.17.26434
configuration: all 20 cases of the shared nonfinite-`A` cell take the GESVD
`info > 0` path (`guard=0`, `info=20`), including the eight 2x2 matrix and
vector cases that measured CUDA toolkits route through the invalid-`S` guard
(`guard=8`, `info=12`); default HIP calls record `Lapack GESVD` poison and
`linalg_check_info` raises the info-style error for all 20. Exact per-case HIP
`info` values are toolkit-dependent and not pinned; nonfinite-`B` behavior is
unchanged.

Measured DTK nonfinite-`A` behavior on the tested DTK 26.04-rc4 / HCU `gfx936`
configuration: all 20 cases took the guard path (`guard=20`, `info=0`). Default
calls record no poison, and `linalg_check_info` raises the guard-style
`InvalidValue` (`info = 0`), not the GESVD info-style error. The shared cell
selects the expected split from `crate::ABI_FAMILY`.

`test_linalg_lstsq_cuda` (the `2^23 + 1`-row default-clamp cell) and
`test_linalg_policy` (the deterministic second-family no-rollback partial
failure and policy allocation witnesses) remain CUDA-only. hipSOLVER has no
f64 `Emulated` trigger, so HIP makes no execution claim for those cells and no
expected-skip line stands in for them. The CUDA 13.4 measurements in the CUDA
linalg docs are not a HIP accuracy claim; the measured HIP nonfinite-`A` path
is recorded above.

## Complex eigh on HIP

hipSOLVER's complex eigensolvers do not ignore the imaginary part of the diagonal of `A` the
way LAPACK does. On the shared manifest fixtures, whose diagonal entries have nonzero imaginary
parts, that produced wrong `c32`/`c64` eigenvalues even when the referenced triangle was
Hermitian. HIP zeroes the imaginary part of the packed `A` diagonal on the device before
standard `Xsyevd` and typed generalized `sygvd` calls. The canonicalization is HIP-only (CUDA is
unchanged), does not touch `B`, and does not mirror the unreferenced triangle. It runs after the
workspace/query and pack steps and just before the eigensolver call, so refusal and allocation
errors do not alter the caller first.

The shared `func_c64` `eigh`, `eigvalsh`, and `generalized_eigh` modules are enabled.
`entry_develop` adds the same manifest fixtures for `c32` standard and generalized cells (the
1024 standard matrix, the 128-leading-block generalized pencils, both triangles, all `itype`s,
and both row- and column-major storage). No complex-eigh capability guard remains; `ldl` and
`solve_symmetric` remain the c64 linalg exclusions above. The compute-policy gate above still
applies; this section adds no eigh capability guard.

## Standard eig on HIP

`entry_linalg_hip` enables the shared `eig`/`eigvals` modules for `f64` and
`c64`, and `entry_develop::test_linalg_eig` covers all four dtypes, both
storage orders, residuals, homogeneous output, empty inputs, ownership and
named refusals. hipSOLVER leaves an in-order mutable `A` intact where CPU and
cuSOLVER overwrite it, so the HIP roots report
`eig_mutable_input_destroyed() == false`; the shared bodies still treat the
input as scratch and assert overwrite only on backends that provide it.
hipSOLVER `Xgeev` availability is runtime-probed, so the eig bodies skip on a
library without the symbol instead of failing.

## Integer reductions

`entry_row_hip` enables the shared `test_trace`, `test_max`, `test_min`,
`test_prod`, `test_sum`, `test_count_nonzero` and `test_reduce_dtype` bodies, and
`entry_develop::test_reduce_integer` covers the ten integer dtypes through
64 bits: wrapping sum/product, both split-combine shapes, exact min/max
identities, empty inputs/outputs, trace offsets and stacks, explicit-dtype
narrowing/wrapping oracles, mixed-size split combines, finite float-to-integer
casts, and the half `count_nonzero` predicate. Complex and tiny-component
`count_nonzero` cases are in the same file and the shared body. Integer
`sum`/`prod` (including `trace`) and integer scans wrap modulo their output
width on HIP, where the CPU reference devices panic in debug builds. The other
shared reduction files remain unselected as on CUDA: host-closure custom
reductions (`test_associated_methods`, `test_reduce_custom`). Unraveled-arg
tuple output is selected through `test_unraveled_arg` / `test_reduce_args`, and
the general layouts through `test_unraveled_arg_cpu` / `test_reduce_stride0`.

`test_reduce_args` and `test_unraveled_arg` cover `ReduceArgs`/keepdims across
the reduction families and the common unraveled-arg matrix (k = 1 and k > 1,
ties/plain NaN, dtype matrix, 0-D/k = 0/empty outputs, layout parity with the
raveled rows). `entry_develop::test_kernels` adds the HIP hardware contract for
unraveled argmin/argmax: unsorted/gapped/F-order/negative-stride layouts,
empty-contraction `InvalidLayout` parity and the multi-axis
coordinate-decomposition foreign-stream guard.

## Cumulative scans

`entry_row_hip` enables the shared `test_cumulative` body (10 tests) and
`test_cumulative_dtype` body (1 test):
NumPy `cumsum`/`cumprod`, `include_initial`, broadcast and strided inputs,
zero-size axes, and the reversed/stepped `include_initial` layout cases fixed
for both devices. `entry_develop::test_kernels` adds `c32`/`c64` complex scan
suites, explicit-dtype pair/layout/empty-identity coverage, independent integer
wrapping oracles across chunk boundaries, a condition-scaled floating
cancellation fixture, foreign-stream pending-producer controls, and a
real+complex same-process smoke. The shared scan kernel moves complex
components through the HIP 64-bit `RSTSR_WARP_MASK`.
Complex parity is claimed for finite, in-range values with component
tolerances, not for overflowed products, IEEE specials/payloads, signed zero
or overflowed complex products. Integer scans are exact modulo their output
width; floating scans retain grouped Hillis–Steele/warp/chunk arithmetic and
use tolerance-based parity rather than a fixed left-to-right order.

## Indexing and searching

`entry_row_hip` enables the shared `test_array_index`, `test_array_index_assign`,
`test_indexing`, `test_index_put_mask_assign`, `test_mask_select` and
`test_nonzero` files, plus `test_put_along_axis`, `test_take_along_axis` and
`test_searchsorted` (covered under *Searching* below);
`entry_develop::test_indexing` is the same shared source
as CUDA. Together they cover `index_select`, `index_put`, `array_index` (integer
and boolean-mask indexers), `array_index_assign` (with `mask_assign`),
`take_along_axis`, `put_along_axis`, `mask_select`, `mask_fill` and `nonzero` on
the shared CUDA/HIP kernels, including
both device orders, noncanonical indexer layouts, foreign streams, alloc-trace
witnesses (with the `alloc_trace` feature), arbitrary injective direct layouts
and exact-bit same-dtype copies.

`test_take_along_axis_sort` is enabled now that `sort`/`argsort` are
implemented; its inputs are assembled from host vectors and the argsort
indices are cast through `i64` to `isize`. `test_nonzero_custom` is unselected because custom `ExtZero`
predicates (and `i128`/`u128`) are outside the HIP dtype set; the host-closure
custom sort overloads remain unimplemented and their files are unselected.
`test_searchsorted` is enabled; see *Searching* below. `test_isin` and
`test_unique` are enabled; see *Set operations* below.

Ordering and shape rules match CUDA (one shared implementation): `nonzero`
coordinates follow the device default order; `mask_select` follows that order
and writes canonical device-order placement; `index_put` allows repeated indices
and keeps the last occurrence in the host `indices` list, independent of the
device default order, while `array_index_assign`/`mask_assign` keep the
device-order last-write-wins rule. Array-valued assignment and `index_put`
require the post-broadcast value shape to equal the selection shape; `mask_fill`
rejects a broadcasted destination, and array-valued `mask_assign` declines a 0-d
mask. `take_along_axis` broadcasts non-axis extents (0-vs-1 -> 0) and is
order-independent in shape and values. `put_along_axis` requires indices to
match the destination exactly outside `axis`; duplicate targets keep the last
occurrence along the indexed axis in both device orders; lower-rank values align
trailing under `RowMajor` and leading under `ColMajor`. `test_index_put_mask_assign`
covers these tensor-level rules and no-write behavior; `test_kernels` pins
`index_select`/`index_put` duplicate last-wins against CPU; `test_indexing`
covers direct calls (including both along-axis ops) and error/canary paths.

Dtypes and casts: `nonzero` covers `CudaDType + CudaEqCmp` (bool, integer, float,
half/bfloat16 and complex); mask, gather and scatter cover `CudaDType`, with
`DTypeCastAPI` for the value on `index_put`/`array_index_assign`. Same-dtype
stores preserve exact bits (NaN payloads, signed zero, subnormals); mixed-dtype
stores use C conversion, tested on in-range finite values only (complex-to-real
casts remain absent). Half/bfloat16 `nonzero` subnormal probes are measured
hardware evidence, not a portable FTZ guarantee; mixed-cast parity beyond the
tested finite in-range set is not claimed.

Accepted costs (no performance claims): device index tensors are resolved
through device storage (`take_along_axis`/`put_along_axis` read the whole index
buffer back once; `array_index` resolves element by element); boolean masks run
the `nonzero` count/fill path and a borrowed array-valued mask is materialized
once. `nonzero`/`mask_select` pay a count read-back plus count/scan/emit launches
(tensor-level `mask_select` repeats the count, and `nonzero`'s fill reruns the
count); `mask_select` emits each selected trailing block's elements serially;
`array_index_assign` runs base positions in parallel but visits broadcast
positions serially; `index_put` pays an `O(n log n)` host winner plan and
pair-table upload per nonempty call; `index_select` uploads its host index
vector; `take_along_axis` runs one thread per output element and `put_along_axis`
one thread per rest position with a serial axis loop, both after a whole-index
readback plus resolved upload. No indexing kernel uses atomics: compaction uses deterministic
count/scan/emit launches, and duplicate scatter writes are settled by the serial per-base
visit order or the host winner plan; `put_along_axis` keeps last-along-axis
winners by its serial axis loop. The along-axis readback runs on the index
storage's allocation stream and synchronizes it; the original index buffer is
not ordered to the execution stream, so a raw foreign-stream producer must order
it before the call (direct kernels order their supplied buffers and record
outputs themselves). Stream ordering uses the shared guards:
foreign-stream inputs
are ordered before launch, output ownership is recorded, and scratch/pair tables
remain alive through enqueue. The shared `test_indexing` hardware run covers
foreign-stream execution in both directions.

## Sorting

`entry_row_hip` enables the shared `test_argsort` and `test_sort` files (28
cells), and `entry_develop::test_sorting` is the same shared source as CUDA.
`entry_develop::test_searching` is the analogous shared searching probe (see
*Searching*).
`sort`/`argsort` run over the 17 `CudaSortCmp` dtypes (bool, ten integer types
through 64 bits, `f32`/`f64`, `f16`/`bf16`, `c32`/`c64`) along any axis; the
public wrappers still decline complex with `UnImplemented`, while direct
device-trait calls sort complex with the CPU `ExtSortCmp` branches. Ordering
is the CPU pair order `(value, logical axis position)`: NaN last in both
directions, ties (including NaN pairs and `-0.0`/`0.0`) in logical input order,
raw bits copied without canonicalization, and always stable (`stable = false`
ignored). On the tested CUDA 13.4 and gfx1201 / HIP 7.17 hosts the hardware
probe preserves qNaN and sNaN payload/sign bits; that is measured behavior, not
a portable FTZ guarantee. Outputs use a fresh
default-order contiguous layout; zero-size inputs allocate one zero-length
buffer and launch nothing. Short lines (<= 512) use a static-shared bitonic
tile; longer lines chunk-sort and run bottom-up merge-path passes with run width
`w = 512, 1024, ...`, using `2*n_total` keys plus `2*n_total` positions of
scratch only in the long tier. A merge pass at width `w` does `O(n log w)` pair
comparisons and `O(n)` moves; with `ceil(log2(axis_size / 512))` passes both
tiers total `O(axis_size log^2 axis_size)` comparisons per line (short bitonic,
long chunk plus merge). There are no atomics, CUB/Thrust, PTX or host fallback,
and no throughput claim. The transient packed rest-layout metadata argument
buffer and long-tier scratch are returned to the execution stream's temporary
cache after enqueue; `alloc_trace` sees one logical output buffer after a
returned call. The shared GPU-free `--lib` suite
renders all 15 C names for both ops, assembles half/bf16/complex includes, and
instantiates the trait bounds for all 17 dtypes over `Ix1`/`Ix2`/`IxD`
(`make_key` requires a `CudaOrdinalObj` GPU context and is covered on hardware,
not in `--lib`). `test_sort_custom` stays CPU/Faer-only because custom
comparators are host closures. The shared develop source covers the dtype
sweep, special values and sNaN probe, both tiers and grid-stride, short and long
transposed/negative-stride/broadcast layouts, empty/huge-empty shapes, direct
validation order and errors with pre-call input snapshots, complex parity,
foreign streams in both directions for direct and wrapper calls with a pending
producer, repeated pending-drop cycles with `alloc_trace` live-buffer checks,
alloc-trace witnesses and the public wrapper surface. Stream ordering uses the
shared guards: foreign-stream inputs are ordered before launch, output ownership
is recorded, and long-tier scratch plus the packed metadata argument buffer are
returned to the execution stream's temporary cache after enqueue.

## Searching

`entry_row_hip` enables the shared `test_searchsorted` file (20 cells: six
NumPy-derived and 14 custom cells), and `entry_develop::test_searching` is the
same shared source as CUDA. `searchsorted` uses the shared CUDA/HIP
implementation (`kernels/search.rs` and `search_ops.rs`) with no HIP exception,
so ordering, layouts, validation, streams and costs match the CUDA contract
above (see also [`../support.md`](../support.md)).

The supported dtypes are the 17 `CudaSortCmp` types (bool, ten integers through
64 bits, `f32`/`f64`, `f16`/`bf16`, `c32`/`c64`); `i128`/`u128` and custom
types are compile-time absent. There is no mixed-dtype or promotion impl, no
custom comparator, and `sorter` is host data; public `searchsorted` admits
complex, while the public `sort`/`argsort` wrappers still decline complex, so a
complex sorter must be caller-supplied. `sorter` must be a length-`n1`
permutation sorting `x1` ascending, with only length and entry range validated
(no uniqueness/permutation/sortedness check), and positions index
`x1[sorter[j]]`. Upstream of the kernel, `x1` must be sorted ascending under
`ExtSortCmp`; sortedness is a precondition and is not validated, while `x2` need
not be sorted. Real NaN values compare equal and last, complex values order
finite before NaN-bearing with part-wise NaN-last, and `-0.0`/`0.0` compare
equal. `x1` is rank 1 with arbitrary valid strides (including negative,
stepped, broadcast and offset); `x2` may have any rank and any valid layout and
is read directly with no materialization. The fresh `usize` output has `x2`'s
shape, offset 0 and default-order contiguous layout; 0-D and empty `x2` are
supported, and an empty output performs no launch/upload/guards. Host `sorter`
upload is a blocking sync on the execution stream; the nonempty rank > 0 `x2`
metadata pack (`16 * (rank + 1)` bytes) is uploaded asynchronously. Direct
HIP calls perform the full structural/offset/sorter/overlap/extent/bounds
validation on the host (same order and error messages as CUDA, with backend
label `hip`); empty outputs skip nonempty-input bounds; the CPU direct traits
stay lenient. One `BLOCK = 256` grid-stride launch does `O(n2 log n1)`
comparisons with no shared memory, atomics, CUB/Thrust, PTX or host fallback;
no performance claim is made. The shared `test_searching` develop source covers
the wrapper surface (including nonempty 3-D `x2`), the 17-dtype CPU-oracle
matrix (integers, bool, ±inf/±0/±subnormals, qNaN sign/payload variants and
genuine sNaN for f32/f64/f16/bf16, complex signed zeros and ExtSortCmp-sorted
NaN tails), direct `Ix0`/`Ix1`/`Ix2`/`IxD` calls, arbitrary raw layouts and
both orders, strided/offset `x1` with sorter, aliasing, sorter
ties/NaN/complex/empty/duplicates, validation order/errors/canaries, huge-empty
(including `[1usize << 63, 0]`)/0-D/bounds cells, grid-stride `1,048,577`,
foreign streams in both directions with pending producers (with/without sorter,
async metadata, 3 rounds, watchdog) and alloc-trace witnesses (one live output
buffer after success/empty, zero after errors). The GPU-free suite shares the
19 searching unit tests with CUDA, including static source invariants.

## Set operations

`entry_row_hip` enables the shared `test_unique` file (27 cells: six NumPy-derived,
15 custom, five device-order and one associated-method cell; the 43 tests of the core
set module are the 16 `test_isin` cells plus these 27), and
`entry_develop::test_unique` is the same shared source as CUDA (18 tests, 19 with
`alloc_trace`). `unique_values` and `unique_all` use the
shared CUDA/HIP implementation (`kernels/unique.rs` through the symlinked
`kernels` directory and `unique_ops.rs` through a file symlink from
`rstsr-cuda`), so ordering, layouts, validation, streams and costs match the CUDA
contract above and in [`../support.md`](../support.md); HIP has no separate
unique route.

The supported dtypes are the 17 `CudaSortCmp` types; `i128`/`u128`, custom `PartialEq`
types, mixed dtypes and promotion are compile-time absent, with no runtime fallback.
Public `unique_*` admit complex and half/bf16. CUDA/HIP orderable dtypes (`bool`, ten integer
types through 64 bits, `f32`/`f64`, `f16`/`bf16`) return ascending values with stable
first-seen ties; NaNs are distinct tail entries preserving raw bits, and signed zeros
merge keeping first-seen bits. Half/bf16 match `DeviceCpuSerial` (ascending); the
CPU `DeviceFaer`/`DeviceOpenBLAS` first-occurrence half behavior is a pre-existing CPU
divergence, and half/bf16 coverage is device-only (`entry_develop`; no shared-row half
cells). Complex pairs (`c32`/`c64`) return the CPU first-occurrence sequence over the
device default-order visit
sequence (componentwise signed zeros merge first-seen; NaN-bearing entries stay
distinct). `indices` are flat first-occurrence visit positions, `counts` align with
values, and `inverse_indices` keeps the input shape. Inputs may have any valid
rank/layout (0-D, empty, huge-empty, transposed, negative, offset, stepped and
stride-0 broadcast views); outputs are fresh default-order contiguous tensors with
offset 0. The route is gather (`copy_same_dtype`) → F25 stable argsort with
`(value, visit_position)` pair order → flags/totals and fixed-grid compaction scan →
one bounded readback of `grid + 1` offsets words (`8 * (grid + 1)` bytes, at most
2056 bytes, independent of `u`) with one blocking sync on the execution stream →
validate `1 <= u <= n` → orderable preloads the emit kernel and writes outputs
directly; complex runs a prepass for `O(u)` first positions, a second F25 argsort,
records `rank[old] = new` by reusing the `first_pos` buffer, releases the
second-argsort order, preloads the final emit, records output guards, and writes
values/indices/counts at final slots plus the inverse directly once (no
reorder/remap pass). `n == 0` returns without readback, sync, launch or guard;
`n == 1` follows the same route. The final direct-emit tail is asynchronous on
return (synchronize the output stream before reading). Scratch is `O(n)` keys/flags
plus shared F25 argsort scratch (long tier `n > 512`: one block per line with `2n`
keys and `2n` `u64` positions); complex adds only `O(u)` prepass/second-argsort
scratch (`first_pos` reused as `rank` plus the released second-argsort order; no
`values_sorted`/`counts_sorted`) and writes the `O(n)` inverse output directly (no
complex `O(n)` scratch); all device buffer allocations, kernel loads, prepass, second
argsort and rank build occur before output guards, and pre-guard-allocated
final-source scratch is released stream-ordered after the final emit. There is no
host fallback and no throughput claim. Orderable inputs use 5 device launches and
complex inputs use 8 for both `unique_values` and `unique_all` (complex
`unique_values` adds one launch over the former 7-launch route; complex `unique_all`
keeps its former 8-launch count), with the same single readback.
Direct HIP calls validate structure/size, nonempty stride
overlap, input offset (also empty), `n == 0` truncation, output capacities `>= n` in
fixed values/indices/inverse/counts order and address bounds before any write;
backend messages are prefixed `"hip unique: ..."` and shared negative-minimum/stride
messages keep their shapes. Host validation errors, readback failures, invalid
readback `u`, and any allocation, kernel-load, complex prepass/second-argsort/rank or
other failure before output guards are recorded leave outputs unwritten, truncate
nothing, and record no guards; once an output guard is recorded (after
readback/`u` validation and all precomputation/kernel loading, immediately before
first write), later failures — including the final emit launch, output-guard
recording or output ordering — may leave outputs unwritten or partially written, may
already have recorded guards, and do not truncate; direct callers must treat outputs
as unspecified on any error after readback. Wrapper callers receive an error and no
returned outputs. Input ordering delays the count readback; foreign output streams
do not block the call. With `alloc_trace`, returned calls keep 1/2/2/4 output buffers live
for `unique_values`/`unique_counts`/`unique_inverse`/`unique_all` and errors leave
the baseline count. The GPU-free suite shares the 17 unique unit tests with CUDA
(11 `unique_ops` + 6 kernel rendering/plan tests) in the measured 397-test
default HIP `--lib` run (440 with `hiptensor`); `test_set_custom` remains
CPU-only (`i128`/`u128` and custom
`PartialEq`).

`entry_row_hip` enables the shared `test_isin` file (16 cells: four
NumPy-derived, nine custom, two device-order and one associated-method cell),
and `entry_develop::test_isin` is the same shared source as CUDA (11 tests, 12
with `alloc_trace`). `isin` uses the shared CUDA/HIP implementation
(`kernels/isin.rs` through the symlinked `kernels` directory and `isin_ops.rs`
through a file symlink from `rstsr-cuda`), so values, layouts, validation,
streams and costs match the CUDA contract above (see also
[`../support.md`](../support.md)); HIP has no separate isin route.

The supported dtypes are the 17 `CudaSortCmp` types; `i128`/`u128`, custom
types, mixed dtypes and promotion are compile-time absent. Public
`isin`/`isin_f` admit complex as on CUDA. `x1` may have any rank and valid
layout; `x2` is a flat set with any shape, rank and valid layout, and its shape
is ignored (no broadcasting). The fresh `bool` output has `x1`'s shape, offset 0
and default-order contiguous layout. Membership is exact equality: real NaN
never matches, `-0.0 == 0.0`, and complex values compare componentwise so
NaN-bearing values never match; `invert` flips the final verdict; an empty `x2`
gives all `false` (all `true` with `invert`). `x2` is gathered in device
default order, sorted when `m > 1`, and probed by one `BLOCK = 256` grid-stride
binary search using the shared lower-bound helper and comparator equality (0,
1, 2 or 3 launches as described for CUDA); `x1` is addressed through an
asynchronous `LayoutPack` (`16 * (rank + 1)` bytes) for nonempty rank > 0 calls.
No host fallback, readback, atomics, shared memory, CUB/Thrust or PTX is used,
and no throughput claim is made. Direct HIP calls perform the full
structural/offset/overlap/extent/bounds/output-layout validation on the host in
the same order and with the same messages as CUDA (backend label `hip`);
empty `x1` skips nonempty-input overlap/bounds, and empty `x2` skips `x2` bounds
while `x1` is still checked. Direct HIP calls accept huge-empty shapes; a huge
broadcast allocation fails at allocation with checked byte-size overflow and HIP
out-of-memory mapped to `MemoryError` (other driver allocation failures may
surface as `DeviceError`); the CPU direct traits stay lenient. Nonempty `x2` is
ordered before the gather and nonempty `x1` before
membership, with `alloc_trace` seeing one live output buffer after a returned
call and zero after validation errors. The shared `test_isin` develop source
covers the public/associated forms, the 17-dtype sweep against the CPU serial
oracle, special real and half/bf16/complex values, public and raw layouts with
aliasing and both default orders, size routes and sort-tier boundaries,
validation order/errors/canaries, huge-empty/huge-broadcast allocation errors,
foreign streams with pending producers (including the long sort tier) and
alloc-trace witnesses. The GPU-free suite shares the 15 `isin` unit tests with
CUDA in the measured 397-test default HIP `--lib` run (440 with `hiptensor`).
The DTK host-blocking regression is kept in the shared
`entry_develop::test_isin` G-family rather than `tests_issues` because it
asserts the cross-backend pending-producer contract; it passes on ROCm/CUDA and
fails on DTK before the temporary cache.

## GEMM workspace selection

On HIP, the classic typed GEMM and `cublasGemmEx` routes request and use zero user workspace; the
`hipBLASLt` route keeps its workspace. A user workspace supplied to hipBLAS can corrupt a later
`GemmEx` result (the last K term is dropped after an earlier 1D call), so the driver resolution
reports the zero workspace for classic/`GemmEx`. `entry_develop` checks the reported requirement
and the original `cho_factor` / fingerprint / upper-residual sequence.
On DTK, hipBLASLt rejects the f64 batched probe; the runtime f64 route falls
back to hipBLAS, and the shared layout-attribute test uses its f32 path.

## Two-GPU tests

`entry_develop::test_multi_device` tests HIP's two visible logical ordinals (respecting
`HIP_VISIBLE_DEVICES`, with no PCI-order assumption). With fewer than two visible devices it skips
with a message; `RSTSR_HIP_REQUIRE_TWO_GPUS=1` makes that a hard failure. On success it prints both
ordinals, device names and `gfx` architectures, runs every assertion, and prints
`RSTSR_HIP_TWO_GPU_PASS` only after all assertions.

The test covers distinct canonical contexts/default streams and allocation-stream ordinals,
independent different matmul and generated-kernel work (distinct kernel functions/resources) with
host checks, source/sentinel isolation, mixed-ordinal arithmetic `DeviceMismatch`, same-ordinal
zero-copy `change_device`/`to_device` and cross-ordinal `change_device` refusal, exact `to_device`
and `into_device` copies in both directions (borrowed sources unchanged), pending source work on a
fresh stream, per-stream linalg poison isolation, same-ordinal events and cross-ordinal event
record/wait refusal, and no `alloc_trace` leak.

HIP contexts are per ordinal. Cross-ordinal `to_device`/`into_device` copy through the raw peer D2D
path after synchronizing the source stream; the destination's stream is synchronized when the copy
returns. Peer access is queried/enabled only if the driver reports it as not enabled, and an
unavailable/failed peer copy is a named `DeviceError` (the fresh destination is dropped, no partial
output escapes, and there is no host staging). Same-ordinal transfers keep event ordering. Public
cross-ordinal event `record_f`/`wait_f` fail early with `DeviceMismatch`.

## Hardware notes

Known device/library limitations are reported as declines, not hidden with retries or host
fallbacks. The generated-kernel entry test uses `RSTSR_HIP_ARCH` and `RSTSR_HIP_CACHE_DIR`; the
cache is separate from CUDA (`rstsr/hip`).

**rocSOLVER `sytrf` non-finite input (guarded)**: direct
`hipsolverDnDsytrf` reproduces a GPU fault for a NaN in the referenced triangle
(f64, column-major `Upper`, the 5x5 fixture, `hipErrorIllegalAddress` inside
`rocsolver::sytrf_kernel_upper<double>`); a NaN only in the unreferenced triangle
did not reproduce. The HIP guard nevertheless refuses any non-finite value in
the full factorization operand, including the unreferenced triangle, before the
layout pack or vendor call (see the refusal bullet above). `test_linalg_nonfinite`
uses 2x2 operands so that removing the guard fails the assertions cleanly rather
than wedging the suite; a bounded subprocess can still reproduce the 5x5 vendor
fault. The separate silent c64/c32 solve failures and the f64/c32/c64
solve-with-right-hand-side refusal above are unchanged.
