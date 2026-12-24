# RSTSR HIP support (`rstsr-hip`)

This file is the authoritative support statement for the HIP/ROCm backend. It
states what is implemented, what is tested on real hardware, what is only
theoretically supported, and what the backend explicitly refuses. It is
maintained with the code; where this file and the code disagree, the code is
right — please report the mismatch.

> **Run every test in this crate with `--test-threads=1`, on every host.**
> Device tests in every crate (CPU BLAS included) are single-threaded: parallel
> test threads oversubscribe/race CPU BLAS pools and can deadlock HIP device
> initialization. This applies to `--lib`, `--doc`, filtered tests, release
> builds and the shared/hardware entries; CI and GPU hosts alike run it.

## Versions and MSRV

| Component | Requirement |
|---|---|
| Rust (this crate) | **1.88**. `hiprc 0.3.0` requires it; the rest of the RSTSR workspace stays at 1.82. Using the `rstsr` facade `hip` / `hiptensor` features therefore raises the effective MSRV of that build to 1.88. |
| `hiprc` | **`=0.3.0`** exactly (exact pin; its `import_as_cuda` compatibility layer targets the cudarc **0.19.10** ABI, which is what the shared sources compile against). |
| ROCm/HIP runtime | A ROCm release mapping onto an ABI node supported by hiprc `0.3.0` (ROCm 6.4 and newer, or its supported DTK nodes). The build never requires the toolkit to be present (see *ABI selection* below), but running needs the HIP runtime libraries on the loader path (typically `/opt/rocm/lib`). Only the tested configuration below is validated. |

**Tested environment.** The validated ROCm hardware run for this backend used two
AMD Radeon RX 9070 GPUs (`gfx1201`, HIP ordinals 0 and 1) on ROCm core 10.2 /
HIP 7.17.26434. A separate validation used one Hygon DCU (HCU `gfx936`, BW1000)
with DTK 26.04-rc4. All three DTK ABI node features compile through both
`rstsr-hip` and the `rstsr` facade; the DTK 25.04 and 26.10 nodes and two-device
operation on DTK remain hardware-unvalidated. This is the *tested* configuration,
not a capability boundary: other GPUs and releases are covered only by hiprc's
ABI compatibility. No performance claims are made on any hardware.

On the single BW1000 DCU (HCU `gfx936`), the default `--lib`, `tests_issues`,
`entry_develop`, `entry_row_hip` and `entry_linalg_hip` suites passed.

**Windows/other OS:** not validated; Linux is the tested platform.

## ABI selection and builds without a toolkit

No ABI node is selected by default. With none, `hiprc` resolves the HIP ABI
from the environment (`HIPRC_ROCM_VERSION` / `HIP_VERSION` /
`ROCM_VERSION`, `HIPRC_DTK_VERSION` / `HIPRC_DTK_ROOT`, or `hipconfig`).
This crate exposes one forwarding feature per hiprc ABI node, and the `rstsr`
facade exposes the same names, each implying `hip`:

| ABI family | Node features |
|---|---|
| ROCm | `rocm-06040`, `rocm-07000`, `rocm-07020`, `rocm-07140`, `rocm-10000`, `rocm-10010`, `rocm-10020` |
| DTK | `dtk-25040`, `dtk-26040`, `dtk-26100` |

Enable at most one node across the build graph. Cargo unifies features
globally, so a transitive dependency can make the choice; two nodes make
`hiprc` fail at build time, and `--all-features` is invalid. There is no
family-only feature: the selected node determines the generated bindings.
The node is compile-time, and a binary cannot switch families at runtime.

The node selects the bindings, not the libraries the loader opens. ROCm and DTK
share HIP sonames, so a DTK build must run with the DTK toolkit's environment
or `HIPRC_DTK_LIB_PATH`; otherwise the bare-soname fallback can load the other
family's libraries. Source the toolkit's `env.sh` before running a DTK build.

The `docs` feature pins a ROCm node deterministically:

```toml
[features]
docs = ["hiprc/rocm-07140"]   # docs.rs builds; no HIP toolkit on the machine
```

Use `--features docs` for compilation-only work (CI, docs.rs, packaging
checks) on machines without ROCm. `hiptensor` is unavailable on DTK and cannot
be combined with a DTK node. `docs` is itself a node pin, so it cannot be
combined with another node feature.

## Cargo features of `rstsr-hip`

| Feature | Default | Effect |
|---|---|---|
| (none) | — | fallback (dlopen) loading of the HIP libraries at runtime |
| `rocm-*`, `dtk-*` | off | pin one hiprc ABI node; see *ABI selection* |
| `docs` | off | pins the hiprc ABI node (`rocm-07140`); deterministic no-toolkit build |
| `hiptensor` | **off** | optional hipTensor contraction entries (cuTENSOR-shaped API); unavailable on DTK |
| `faer` | off | `DeviceFaer` ↔ `DeviceHip` transfers (`rstsr-core/faer`) |
| `alloc_trace` | off | logical live-buffer witness (`AllocationTraceAPI`) |
| `launch_trace` | off | eprintln the planned entry/plan choice per launch (debug only) |
| `dynamic-linking` | off | link against the installed toolkit instead of dlopen |

Facade (`rstsr`) features: `hip` (the device, `rt::hip`), `rocm-*` / `dtk-*`
(the same ABI-node pins as this crate; each implies `hip`), `hiptensor`
(forwards to `rstsr-hip/hiptensor`; implies `hip`), and `faer` (forwards
DeviceFaer interop). The other device-local features remain on `rstsr-hip`.
`hip` and `cuda` may be enabled **together**: the device types are distinct
nominal types in distinct namespaces (`rt::hip::*` vs `rt::cuda::*`). Moving
tensors between the two backends uses an explicit host intermediate.

`dynamic-linking` is inherited from the shared sources: `cargo check
--all-targets` succeeds, but final linking currently fails on HIP because the
shared wrapper layers declare CUDA symbol names directly (cuBLAS/cuSOLVER/
cuTENSOR). It is not part of the validated matrix; use the default
runtime-loading build.

## Environment and cache

| Variable | Effect |
|---|---|
| `RSTSR_HIP_ARCH` | generated-kernel target `auto` or `gfxNNNN`; CUDA architecture spellings are rejected |
| `RSTSR_HIP_INCLUDE=<path>` | hipRTC header search root tried before detected roots |
| `HIPRC_ROCM_ROOT` / `HIPRC_DTK_ROOT` | active ABI family's toolkit root; its `include/` directory participates in the hipRTC header search |
| `HIP_PATH` / `ROCM_PATH` | toolkit-root fallback for the same hipRTC header search |
| `RSTSR_HIP_STRICT_FP=1` | disable floating-point contraction in generated kernels |
| `RSTSR_HIP_LOG=1` | per-launch log lines to stderr |
| `RSTSR_HIP_GATE` | pin a solver route (`auto`/`legacy`/`generic`); a forced generic never silently substitutes a legacy route |
| `RSTSR_HIP_CACHE=off` | disable the compiled-kernel cache |
| `RSTSR_HIP_CACHE_DIR=<path>` | override the cache directory |
| `HIP_VISIBLE_DEVICES` | respected: the HIP-visible devices become logical ordinals 0..n |

For HIP, the include candidates are `RSTSR_HIP_INCLUDE`, the active family's
`HIPRC_ROCM_ROOT` or `HIPRC_DTK_ROOT`, hiprc's build-time detected root
(`hiprc::DETECTED_ROOT`), `HIP_PATH`/`ROCM_PATH`, the family default
(`/opt/rocm/include` or `/opt/dtk/include`), and `/usr/include`. Every candidate
that contains `hip/hip_fp16.h` is passed to hipRTC; if none does, runtime kernel
compilation makes one last-resort query to `hipcc -x hip -E -v /dev/null`. Set
`RSTSR_HIP_INCLUDE` or source the active toolkit environment to avoid that
subprocess; the query must resolve the active toolkit's `hipcc`.

The compiled-kernel cache lives under `<XDG cache>/rstsr/hip/` (default
`~/.cache/rstsr/hip/`), keyed by the ABI node, HIP target, kernel options and
the hipRTC version, so entries cannot collide with a CUDA cache or with the
other ABI family. `RSTSR_HIP_REQUIRE_TWO_GPUS=1` exists **for the hardware test
suite only**: it makes fewer than two visible devices a hard failure. It is not
a runtime knob.

## Temporary device scratch cache

Internal HIP temporaries in the converted sites (ISIN gather/sorted storage,
long-tier sort scratch, and `KernelScratch` layout metadata) are returned to
their execution stream's cache instead of issuing `hipFreeAsync` in the hot
path. Reuse is best-fit by physical byte size on that same stream and preserves
the logical buffer length. The cache has a 64 MiB soft budget per stream: when
an allocation observes cached bytes above the budget, the cache is drained
through a pre-check generation snapshot only if a nonblocking stream query
reports the stream idle. A busy or gated stream is left untouched, so the cache
may temporarily exceed the budget until a later allocation while idle. On an
allocation failure, the stream is synchronized, cached temporaries are drained,
and the allocation is retried once; this exceptional path may block.
`synchronize`/`synchronize_f` and direct raw-stream readbacks do not trim this
cache.

Not every internal HIP temporary is pooled: for example, unique's own key/flag/
compaction buffers, nonzero compaction buffers, split-reduction partials,
transpose/gather scratch and linalg/cuSOLVER workspaces still use the
stream-ordered immediate-free path. With `alloc_trace`, the live-buffer witness
counts the logical buffers; cached physical blocks are outside it until they are
reclaimed.

## Supported surface

The HIP backend ports the current CUDA-supported surface one-to-one (the two
crates share one physical implementation; see ADR-0018):

DTK's hipRTC omits the preview `__shfl_*_sync`/`__activemask` builtins; on DTK
the generated kernels use the non-sync wave intrinsics and the compile-time warp
mask for those spellings.

- **Core**: device tensors on HIP buffers, creation/conversion/indexing
  (immutable host-slice `asarray` copies into owned device storage; mutable
  host-slice forms remain CPU-only), asynchronous transfers, host↔device and
  pinned host memory, streams and events; elementwise/accumulation/advanced-indexing kernels compiled at
  runtime through hipRTC into `gfx<N>` `.hsaco` code objects (never PTX; CUDA
  architecture spellings are rejected). `maximum`, `minimum`, `floor_divide`, and
  the real special functions `atan2`/`copysign`/`hypot`/`nextafter` follow CPU
  mixed promotion, including bool tensor × numeric tensor; `logaddexp` remains
  same-dtype. Real special functions evaluate in the float type of the promoted
  result (`f32 x i16 -> f32`, `f32 x i32/isize/usize -> f64`, integer-only and
  bool/integer -> `f64`), excluding bool-only, half/bf16, complex, `i128`/`u128`,
  `isize`/`usize` pairs, and bool public scalars (tensor-tier `Num` bound).
  `copysign` preserves exact bits including NaN payload/sign at the same width and
  for an f64 NaN magnitude with an f32 sign; widened f32 NaN magnitudes are
  class/sign only. `atan2`/`hypot` match CPU finite values within small ULP caps on the agreed
  finite domain excluding ±`f64::MAX` operands, and reproduce zero signs,
  infinity domination, and NaN class; `nextafter` matches non-NaN IEEE bits
  exactly (zero/subnormal/min-normal/MAX/infinity/equal and FTZ boundaries) with
  NaN class only. For small finite nonzero partners (`±1`, `±2`),
  `hypot(±f64::MAX, y)` is `+inf` on CUDA libdevice, while the CPU and measured
  HIP return `f64::MAX`; the shared `test_ops_wave` device test pins those rows
  and the per-backend expectation.
  Half/complex and bool-only outputs remain excluded for
  `maximum`/`minimum`/`floor_divide`. Integer
  `floor_divide` returns zero for a zero divisor and the dividend for signed
  `MIN/-1` at the promoted output width; float outputs use `floor(x/y)`, including
  mixed integers promoted to `f64`. Ordinary integer `/` truncates toward zero
  and integer `%` takes the dividend's sign; zero division/remainder yields `0`,
  and `MIN % -1` yields `0`. The ordinary signed `MIN/-1` guard yields the
  dividend at the operands' common computation width: `i32::MIN / -1i64` widens
  to `2^31`, while uniform `i32` `MIN/-1` yields `i32::MIN`. The CPU reference
  devices panic on zero and signed `MIN/-1` for `/` and `%` in debug and release.
  `ext_div` evaluates after casting to its promoted output,
  preserving IEEE zero/inf/NaN for mixed `i64`/`u64` to `f64`. Direct mixed
  division uses the operands' common C computation width; signed narrowing
  output casts are C++17 implementation-defined, not portable output-`MIN`
  sentinels. Unsigned destinations use modulo and float destinations use floating conversion rules.
  On the `dtk` ABI, hipRTC miscompiles narrow integer division even with explicit casts;
  two small-integer operands route through a non-inlined `long long` helper in the DTK
  kernel prelude. Other ABIs use explicit `(int)` promotion.
  Consuming and in-place float remainder keeps the device's sign-of-divisor rule;
  integer consuming/in-place remainder agrees with CPU only for ordinary finite
  values.
- **Reductions**: `sum`/`prod`/`min`/`max`/`trace` for the ten integer dtypes
  through 64 bits and `f32`/`f64`; integer `sum`/`prod` (including `trace`)
  and integer `cumsum`/`cumprod` scans, including explicit-dtype forms, wrap
  modulo their output width, and integer `min`/`max` use exact extrema. The CPU
  reference devices instead panic on overflow in debug builds and wrap only in
  release builds.
  `count_nonzero` accepts real, integer, half and complex operands; complex
  `sum`/`prod`/`mean`/`l2_norm`/`var`/`std`, `all`/`any`, arg/nanarg and
  unraveled `unraveled_argmin`/`unraveled_argmax` (all + axes, one `usize`
  coordinate tensor per reduced caller axis),
  CPU-compatible explicit-dtype `sum`/`prod` output accumulators,
  real-float-output `mean`/`var`/`std` `*_with_dtype`, and plain plus
  explicit-dtype `cumsum`/`cumprod` for integer, `f32`/`f64` and `c32`/`c64`
  operands (including `include_initial` and reversed/stepped/broadcast layouts)
  follow the shared device surface.
  Complex scan parity is claimed only for finite, in-range inputs with
  component tolerances; overflowed products, IEEE specials/payloads, signed
  zero and overflowed complex products are not exact CPU/GPU parity claims.
  Floating scans retain grouped Hillis–Steele/warp/chunk arithmetic and use
  tolerance-based parity; integer scans are exact modulo their output width.
  An empty reduced axis raises `InvalidValue` for `min`/`max` and
  `InvalidLayout` (with the CPU reason phrase) for the arg rows; an empty output
  with nonempty reduced axes returns an empty tensor.
  The arg rows preserve the CPU caller-order contract on arbitrary valid
  layouts: the planner folds the longest caller-order arithmetic-progression
  suffix into the inner run and maps the remaining axes, so single-axis,
  unsorted multi-axis, gapped, transposed/F-order and negative-stride operands
  compute in caller order rather than being refused or sorted internally;
  `to_contig` is optional. Ties and plain NaN handling follow the CPU
  caller-order convention; there is no unraveled `nanarg*` row.
  `k = 0` returns an empty `Vec` before any device call, a 0-D `_all` returns
  the empty coordinate, and `keepdims` follows the raveled output layout.
  `_all` keeps one scalar read-back; `k = 1` reuses the raveled index buffer,
  while `k > 1` launches a coordinate-decomposition kernel with a tiny
  pointer-table/shape upload and no output-sized D2H read-back. Foreign-stream
  inputs are ordered before the launch and scratch tables stay alive through
  enqueue (the shared source is the CUDA implementation).
- **Matmul**: all current routes (naive/tiled kernels, typed hipBLAS,
  `GemmEx`, hipBLASLt, and the special SYRK form) with the
  shared compute-policy vocabulary, route resolution and capability report
  (`Display` of `ComputeCapabilities` names HIP libraries and `gfx` arch). A
  mixed-dtype product that actually completes on the naive kernel prints a
  per-backend one-time backend-only stderr notice (label `rstsr-hip`, at most
  once per `rstsr-hip` per process; other backends linked in the same process
  carry their own gates, and it is independent of `RSTSR_HIP_LOG` and
  `RSTSR_HIP_GATE`); resolution queries, empty outputs and errors stay silent.
  On DTK, hipBLASLt rejects the f64 batched probe; the runtime f64 route falls
  back to hipBLAS, and the shared layout-attribute test uses the f32 path.
- **Indexing and searching**: `index_select`, `index_put` (duplicate
  destinations keep the last occurrence in the host `indices` list),
  `take_along_axis`, `put_along_axis`, `array_index` (integer and boolean-mask
  indexers), `array_index_assign` (with `mask_assign`), `mask_select`,
  `mask_fill` and `nonzero` over the
  shared CUDA/HIP kernels; ordering, dtype, cost and exclusion details are in
  *Indexing and searching* below.
- **Sorting**: `sort`/`argsort` over the 17 `CudaSortCmp` dtypes along any
  axis; ordering, layouts, validation, streams and accepted costs are in
  *Sorting* below.
- **Searching**: `searchsorted` with host `sorter` over the same 17
  `CudaSortCmp` dtypes and any `x2` shape/layout; ordering, layouts,
  validation, streams and accepted costs are in *Searching* below.
- **Set operations**: `unique_*` and `isin` over the same 17 `CudaSortCmp` dtypes
  and any valid layouts (isin treats `x2` as a flat set with no operand broadcast);
  ordering, value/NaN semantics, layouts, validation, streams, accepted costs and
  counts are in *Set operations* below.
- **Linalg**: the 26 current linalg entries and their solver routes, with the
  HIP-specific policies and refusals below; `pack_tri`/`unpack_tri` over the
  shared kernels (every supported dtype; unpack is the CPU `ComplexFloat` set).
- **Facade**: `rstsr` `hip` / `hiptensor` features, `rt::hip` prelude, and the
  canonical HIP aliases (`DeviceHip`, `HipBuffer`, `HipStreamObj`, `HipEvent`,
  `Hip*` traits, ...) alongside the shared `Cuda*` spellings (compatibility).
- **Optional hipTensor** (`hiptensor`): einsum/tensordot through hipTensor.

## Indexing and searching

These families use the shared CUDA/HIP implementation (`adv_index_ops`), so the
semantics and costs below are identical on both backends; there is no separate
HIP kernel route. Implemented operations are `index_select`, `index_put`,
`take_along_axis`, `put_along_axis`, `array_index` (integer and boolean-mask
indexers), `array_index_assign` (including array-valued `mask_assign`),
`mask_select`, `mask_fill` and `nonzero`.

**Ordering and shape rules.** `nonzero` returns one coordinate tensor per
dimension in the device default order; `mask_select` visits the mask in that
order and writes the canonical device-order layout (`out[j, ...]` for selected
block `j`). `array_index` reads indexers and visits broadcast dimensions in the
device default order; when its integer index arrays stay together, the values
are order-independent and only the arrangement follows the default order.
`array_index_assign` keeps the device-order last-write-wins rule for duplicate
destinations (parallel over base positions, serial over broadcast positions per
base), and `mask_assign` inherits the mask's `nonzero` visit order. `index_put`
allows repeated indices and keeps the **last occurrence in the host `indices`
list**, independent of the device default order. `take_along_axis` broadcasts
non-axis extents (0-vs-1 -> 0) and is order-independent in shape and values.
`put_along_axis` requires indices to match the destination exactly outside
`axis`; duplicate targets keep the **last occurrence along the indexed axis** in
both device orders, while lower-rank `values` align trailing under `RowMajor`
and leading under `ColMajor`. Array-valued assignment and
`index_put` require the post-broadcast value shape to equal the selection shape;
`mask_fill` rejects a broadcasted destination, and array-valued `mask_assign`
declines a 0-d mask (`UnImplemented`).

**Dtypes and copies.** `nonzero` covers `CudaDType + CudaEqCmp` (bool, integer,
float, half/bfloat16 and complex); `index_select`, the mask family and fancy
gather cover `CudaDType`, and `index_put`/`put_along_axis`/`array_index_assign` additionally
require `DTypeCastAPI<TC>` for the value. Same-dtype stores are raw and preserve
exact bits (NaN payloads, signed zero, subnormals). Mixed-dtype stores use the C
conversion path, which differs from Rust's saturating `as` for NaN and
out-of-range inputs; the shared tests cover in-range finite casts only and claim
no cast parity outside that set, and complex-to-real casts remain absent.
Half/bfloat16 `nonzero` compares through float and includes subnormal probes in
the hardware suites as measured evidence, not a portable FTZ guarantee; cast
parity beyond the tested finite in-range set is not claimed.

**Accepted costs (no performance claims).** Device index tensors are resolved
through device storage before the launch (`take_along_axis`/`put_along_axis` read
the whole index buffer back once, then upload the resolved vector for a nonempty
selection; `array_index` resolves element by element); host index lists
skip that read-back. Boolean index masks run the `nonzero` count/fill path, and a
borrowed mask passed to array-valued assignment is materialized once. `nonzero`
pays one count read-back and count/scan/emit launches (its fill reruns the
count); tensor-level `mask_select` repeats the count before its own
count/scan/emit launch. `mask_fill` is one elementwise launch. `array_index` runs one thread per output
element; `array_index_assign` runs one thread per base position and visits
broadcast positions serially; `mask_select` emits each selected trailing block's
elements serially (`dm < da`, `B > 1`). `index_put` pays an `O(n log n)` host
winner plan and pair-table upload per nonempty call; `index_select` uploads its
host index vector; `take_along_axis` runs one thread per output element and
`put_along_axis` one thread per rest position with a serial axis loop, both after
a whole-index readback plus resolved upload. These are correctness-first
choices, not throughput claims.
No indexing kernel uses atomics: compaction uses deterministic count/scan/emit launches,
`array_index_assign` resolves duplicate destinations by serial per-base visit
order, `index_put` resolves them in the host winner table before launch, and
`put_along_axis` keeps last-along-axis winners by its serial axis loop.

**Streams and allocation.** The shared execution guards order foreign-stream
inputs before the launch, record output ownership, and keep scratch and pair
tables alive through enqueue; empty-broadcast paths return before indexer tables,
guards or launches. The along-axis tensor readback runs on the index storage's
allocation stream and synchronizes it; the original index buffer is not ordered
to the execution stream, so a raw foreign-stream producer must order it before
the call, while direct kernels order their supplied buffers and record outputs
themselves. On DTK, generated-kernel metadata uploads are staged through
reusable pinned host memory so they do not block the host behind a pending
foreign-stream dependency; other HIP ABIs use the pageable upload path. If a
pinned allocation fails on DTK, the upload falls back to pageable memory, which
can block behind a gated stream. Completed pinned slots are trimmed to a soft
1 MiB per-stream budget. The shared `test_indexing` hardware suite exercises both
foreign-stream directions on each ordinal, and its alloc-trace witnesses (with
the `alloc_trace` feature) cover device-allocation ownership of the tensor-level
entries, including take/put along-axis (whole-buffer readback, transient resolved
upload, zero-length empty output, and direct-call scratch release).

**Absences.** The host-closure `sort_custom`/`argsort_custom` overloads are not
implemented, and custom `ExtZero` `nonzero` predicates plus `i128`/`u128` are
outside the HIP dtype set. Their shared tests are compile-time unselected rather
than rejected at runtime. `searchsorted`, `isin` and the unique family are
implemented over the shared CUDA/HIP sources; see *Searching* and *Set
operations* below.

## Sorting

`sort`/`argsort` use the shared CUDA/HIP implementation (`kernels/sort.rs` and
`sort_ops.rs`, the latter symlinked from `rstsr-cuda`), so the ordering,
geometry, costs and errors below are identical on both backends; HIP has no
separate sort kernel route.

The supported dtypes are the 17 `CudaSortCmp` types (`CudaSortCmp` is also
exported as the HIP alias `HipSortCmp`): `bool`, the ten signed and unsigned
integer types through 64 bits (`i8`/`i16`/`i32`/`i64`/`isize`,
`u8`/`u16`/`u32`/`u64`/`usize`), `f32`/`f64`, `f16`/`bf16`, and
`Complex<f32>`/`Complex<f64>`. `i128`/`u128`, custom types and the host-closure
`sort_custom`/`argsort_custom` overloads are compile-time absent. The public
wrappers decline complex with `UnImplemented`, as on CPU; direct device-trait
calls (`OpSortAPI`/`OpArgSortAPI`) sort complex with the exact CPU `ExtSortCmp`
branches (part-wise lexicographic, every NaN-bearing value after every finite
value).

**Ordering and output.** A line is sorted as `(value, logical axis position)`
pairs: the CPU `ExtSortCmp` order, NaN last in both directions, ties (including
NaN pairs and `-0.0`/`0.0`) in logical input order, and raw input bits copied
with no canonicalization; half/bfloat16 compare through exact float promotion.
`argsort` returns `usize` axis-local positions and gathering with them
reproduces `sort`. Sorting is always stable (`stable = false` is ignored). The
output is a fresh buffer with layout `shape.new_contig(None,
device.default_order())` and offset 0, independent of input strides. Any valid
rank >= 1 layout is accepted (C/F order, transposed, negative stride,
nonzero offset, gapped, and stride-0 broadcast including along the sorted
axis). A zero-size shape allocates one zero-length output buffer (all-zero
strides) and launches nothing: no scratch, guards or kernel.

**Validation and errors.** Direct calls validate in this order: unsigned `axis`
(no signed wrapping; an axis above `isize::MAX` is reported as `isize::MAX` in
the `AxisError` payload); shape/stride length and checked shape size (any zero
dimension means empty; otherwise the product must fit `isize::MAX`); for
nonempty inputs `check_strides(true)`; input offset against buffer length
(always, including empty); empty return; nonempty `i128` bounds; then geometry,
scratch and allocations. The zero-dim/checked-product checks precede
`check_strides` so direct calls accept huge empty shapes such as
`[usize::MAX, 2, 0]` without panic. Backend-originated messages are prefixed `"{backend} {op}: ..."`;
`AxisError`, shared `ValueOutOfRange` and `check_strides` keep their shared
shapes.

**Kernel and accepted costs.** One block of 256 threads handles one line, with
`grid = min(n_lines, 65535)` and grid-stride over lines. Lines of length <= 512
use a static-shared bitonic tile with sentinel padding; longer lines sort
<= 512-element chunks in shared memory and run bottom-up merge-path passes with
run width `w = 512, 1024, ...`, using device scratch of `2 * n_total` keys plus
`2 * n_total` `u64` positions only for the long tier. A merge pass at width `w`
does `O(n_total log w)` pair comparisons and `O(n_total)` key/position moves;
with `ceil(log2(axis_size / 512))` passes the long tier totals
`O(axis_size log^2 axis_size)` comparisons per line, matching the short bitonic
tier. Both tiers write each output once; this is correctness-first, not a
throughput claim. No kernel uses atomics, CUB/Thrust, dynamic shared memory,
PTX or a host fallback; no operand data is copied and no host synchronization
is issued (only packed rest-layout metadata is uploaded as kernel arguments).
Allocations and the launch are issued on the execution stream; foreign-stream
inputs are ordered through the shared guard and outputs are recorded. Scratch
and the packed metadata argument buffer are returned to the execution stream's
temporary cache after enqueue (see *Temporary device scratch cache*). With
`alloc_trace`, the live-buffer delta is 1 after a short, long or empty call
returns and 0 after a validation error; while the launch is in flight, a short
call holds output
plus metadata and a long call additionally holds the two scratch buffers. The
shared `test_sorting` hardware probe preserves qNaN and sNaN payload/sign bits
on the tested CUDA 13.4 and gfx1201 / HIP 7.17 hosts; that is measured evidence,
not a portable FTZ/canonicalization guarantee.

**Tests.** `entry_row_hip` enables the shared `test_argsort` and `test_sort`
files (28 cells) and `entry_develop::test_sorting` (the same shared source as
CUDA, including both foreign-stream directions for direct and wrapper calls,
repeated pending-drop cycles with `alloc_trace` live-buffer checks, and short/
long transposed layouts). `--lib` shares the GPU-free sort matrix (all 15 C
names for both ops, assembled half/bf16/complex includes, distinct class
sources, static invariants, 17-dtype trait instantiation over `Ix1`/`Ix2`/`IxD`);
`make_key` needs a `CudaOrdinalObj` context and is not run GPU-free.
`test_sort_custom` stays CPU/Faer-only because custom comparators are host
closures; `test_take_along_axis_sort` is enabled with host-built inputs and an
`i64`/`isize` index cast.

## Searching

`searchsorted` uses the shared CUDA/HIP implementation (`kernels/search.rs`
through the symlinked `kernels` directory and `search_ops.rs` through a file
symlink from `rstsr-cuda`) and the shared kernel and host-validation modules, so
ordering, layouts, validation, streams and costs below are identical on both
backends; HIP has no separate search route and no `cfg(rstsr_hip)` exception in
the search source.

The supported dtypes are the 17 `CudaSortCmp` types (`HipSortCmp` alias):
`bool`, the ten signed and unsigned integer types through 64 bits
(`i8`/`i16`/`i32`/`i64`/`isize`, `u8`/`u16`/`u32`/`u64`/`usize`),
`f32`/`f64`, `f16`/`bf16`, and `Complex<f32>`/`Complex<f64>`. `i128`/`u128` and
custom types are compile-time absent (no `OpSearchSortedAPI` impl; not a runtime
refusal); the CPU devices retain `i128`/`u128`. There is no mixed-dtype or
promotion impl, no custom comparator, and no device-sorter form: `sorter` is
host data. Public `searchsorted` admits complex on HIP (and CUDA/CPU), unlike
the public `sort`/`argsort` wrappers, which still decline complex; sort
complex `x1` through the direct traits or prepare the sorted order yourself,
and build a complex `sorter` as a host permutation. `i64`/`isize` and
`u64`/`usize` share their C names and render identical kernels.

**Ordering and side.** Comparisons use the exact CPU `ExtSortCmp` order: real
NaN values compare equal and order after every non-NaN value including
infinities, `-0.0` and `0.0` compare equal, and subnormals are ordinary values;
complex values order every finite value before every NaN-bearing value and
compare NaN-bearing values part-wise lexicographically with a NaN component
after a finite component (NumPy-compatible). `x1` must be sorted ascending under
this order; sortedness is **not** validated, and unsorted `x1` yields
unspecified positions. `x2` need not be sorted. `'left'` returns the first index
`i` with `x1[i] >= v`, `'right'` the first index with `x1[i] > v`. With `sorter`
the searched sequence is `x1[sorter[j]]` and positions index that permuted
sequence (NumPy-parity); a nonempty host sorter is uploaded to a device buffer on
the execution stream (a blocking upload/sync that still waits for prior work
already enqueued on that stream) before guards are recorded and is released
before return. Only sorter length (`== n1`) and entry range (`< n1`)
are validated, never uniqueness, permutation or sortedness; in-range duplicates
are accepted but lie outside the permutation precondition and give unspecified
results. The output is positions only; no value-bit preservation is claimed or
required (inputs are never modified).

**Inputs, output and empty.** `x1` must be rank 1 with positive, negative,
stepped or zero (broadcast) strides and any in-range offset. `x2` may have any
rank (`D2 = Ix0`, fixed `Ix1`/`Ix2` or `IxD`), any valid strides (transposed,
negative, stepped, offset, stride-0 broadcast) and any shape; it is read directly
through its layout, with no materialization or copy. Inputs may alias each other
and are read-only. The output is a fresh buffer with `x2`'s shape, dtype `usize`,
offset 0 and layout `shape.new_contig(None, device.default_order())`,
independent of `x2`'s strides/offset. A 0-D `x2` gives a 0-D output; an empty
`x2` (including huge-empty shapes such as `[usize::MAX, 2, 0]` or
`[1usize << 63, 0]`, accepted structurally without multiplying dimensions or
running an output bounds check) returns one zero-length output storage and that
layout with no sorter upload, metadata pack, guards or launch.
Empty `x1` with nonempty `x2` launches the same kernel with `n1 = 0` and writes
zeros. Direct callers with empty output still get structural/offset/sorter
validation but no nonempty-input overlap/extent/bounds checks.

**Validation and errors.** The public wrappers are unchanged: args conversion,
same device, sorter length/range and x1 rank. HIP direct calls validate on the
host before allocation, upload or launch: `x1` rank 1 and shape/stride length
equality; checked shape size (zero dims make it empty; otherwise product must fit
`isize::MAX`); `x2` shape/stride length equality and checked shape size; `x1`
then `x2` offsets against buffer lengths (always, including empty); sorter
length/range; empty-output early return; then for nonempty output `x1`
overlap/extent/bounds when `n1 > 0`, then `x2` overlap/extent/bounds.
`check_strides(true)` rejects overlapping nonzero strides and non-representable
extents (stride-0 broadcast accepted); checked `i128` address ranges reject a
negative minimum (`ValueOutOfRange`), an extent outside `isize` and
`upper > buffer.len()` (`InvalidLayout`). A 0-D `x2` at `offset == len` is
rejected by its `[offset, offset + 1)` range; `offset == len - 1` is valid. The
zero-dim/checked-product checks precede `check_strides` so huge empty shapes
are accepted without panic. Backend messages are prefixed `"{backend}
searchsorted: ..."`; the rank message, sorter messages, shared `check_strides`
message and `ValueOutOfRange` pattern keep their unprefixed shapes. The CPU
direct traits keep the shared kernel's lenient direct-call behavior; public
wrappers are uniform, and safe buffers/layouts remain the caller's precondition.

**Kernel and accepted costs.** One launch of 256-thread blocks
(`BLOCK = 256`), `grid = min(ceil(n2 / 256), 4096)` with a grid-stride loop; one
thread per output does a binary search with `O(log n1)` pure-comparator calls,
so `O(n2 log n1)` comparisons total. `n1 == 0` uses the same kernel and writes 0
without reading `x1`. No shared memory, atomics, CUB/Thrust, PTX or host
fallback; no operand data is copied and no sortedness check exists. The kernel
reads `x1` through a scalar offset/stride and `x2` through a `LayoutPack`; for
nonempty `x2` with `rank > 0` the pack is `16 * (rank + 1)` bytes uploaded
asynchronously on the execution stream (rank-0 `x2` needs no metadata), and a
nonempty host sorter is uploaded (blocking sync on that stream) when present;
the sorter upload is released stream-ordered, while the metadata pack is
returned to the execution stream's temporary cache after enqueue. One fresh
output buffer (`n2` elements) is allocated on the execution stream. Foreign-stream
inputs are ordered before the launch and output ownership
is recorded; the call returns after enqueue with no host readback, and the
sorter upload/guards do not wait for foreign producers. No performance claim is
made. With `alloc_trace`, the live-buffer delta is 1 after a successful or empty
call returns and 0 after a validation error.

**Tests.** The shared row enables `test_searchsorted` (20 cells: the six
NumPy-derived cells plus 14 custom cells for complex ordering/NaN, real
specials, 0-D x2/scalar offset, default-order output layout, sorter ties/NaN,
strided/offset x1 with sorter, nonempty 3-D x2, empties, invalid side/sorter,
rank and argument forms).
`entry_develop::test_searching` is the same shared source as CUDA (8 tests, 9
with `alloc_trace`) and covers the wrapper surface including nonempty 3-D `x2`,
the 17-dtype matrix against the CPU serial oracle (integers, bool, ±inf/±0/
±subnormals, qNaN sign/payload variants and genuine sNaN for f32/f64/f16/bf16,
c32/c64 signed zeros and ExtSortCmp-sorted NaN tails, half/bf16), direct
`Ix0`/`Ix1`/`Ix2`/`IxD` calls, arbitrary raw layouts and both default orders,
strided/offset `x1` with sorter, aliasing, sorter semantics, validation
order/errors/canaries, huge-empty (including `[1usize << 63, 0]`)/0-D/bounds
cells, grid-stride `n2 = 1,048,577`, foreign streams in both directions with
pending producers (with/without sorter, 2-D metadata async, 3 rounds, watchdog)
and alloc-trace witnesses. The GPU-free `--lib` suite shares the 19 searching
unit tests with CUDA, including the static source invariants.

## Set operations

`unique_values` and `unique_all` use the shared CUDA/HIP implementation
(`kernels/unique.rs` through the symlinked `kernels` directory and `unique_ops.rs`
through a file symlink from `rstsr-cuda`), so ordering, layouts, validation,
streams and costs match the shared CUDA/HIP contract; HIP has no separate unique
route and no `cfg(rstsr_hip)` exception in the unique source.

The supported dtypes are the 17 `CudaSortCmp` types (`HipSortCmp` alias):
`bool`, the ten signed and unsigned integer types through 64 bits, `f32`/`f64`,
`f16`/`bf16`, and `Complex<f32>`/`Complex<f64>`. `i128`/`u128`, custom
`PartialEq` types, mixed dtypes and promotion are compile-time absent (no
`OpUniqueAPI` impl; not a runtime refusal); the CPU devices retain `i128`/`u128`
and custom `PartialEq` types. Public `unique_*` admit complex and half/bf16.

**Ordering and special values.** CUDA/HIP orderable dtypes return ascending `ExtSortCmp`
values with stable first-seen ties. NaNs are distinct entries appended after all
non-NaN values (including `+inf`) in first-occurrence visit order, preserving raw
bits; signed zeros merge keeping the first-seen raw encoding. `f16`/`bf16` are
promoted exactly to `f32` for comparison; matching `DeviceCpuSerial`, values are
ascending, while `DeviceFaer`/`DeviceOpenBLAS` currently return first-occurrence
order for half/bf16 (a pre-existing CPU divergence; half/bf16 coverage is
device-only in `entry_develop`, with no shared-row half cells). Complex pairs
(`c32`/`c64`) have no ascending order and return the CPU
first-occurrence sequence over the device default-order visit sequence:
componentwise signed zeros merge first-seen, and NaN-bearing values are unequal to
every value including themselves, so each occurrence is distinct. `indices[j]` is
the flat visit position of the first occurrence of unique entry `j`; `counts[j]` is
its multiplicity; `inverse_indices` maps every input visit position to its unique
slot and keeps the input shape. For orderable dtypes the finite ascending sequence
is value-defined and order-independent; kept ±0 encoding, NaN tail order, `indices`
and NaN/complex inverse slots follow the visit sequence, and complex
first-occurrence outputs follow it throughout.

**Shapes, layouts and outputs.** Inputs may have any valid rank/layout, including
0-D, empty shapes, transposed, negative-stride, nonzero-offset, stepped and
stride-0 broadcast views; inputs are read through their layouts via a gather into
flat keys, never copied wholesale to the host. Outputs are fresh default-order
contiguous tensors with offset 0: `values`, `indices` and `counts` are 1-D of
length `u`, and `inverse_indices` has the input shape. Empty inputs return length-0
outputs and an empty inverse with the input shape. Huge-empty shapes such as
`[usize::MAX, 2, 0]` are accepted by direct HIP calls without multiplying
dimensions. No kernel uses a host fallback or a host-computed unique result.

**Route and costs.** For `n > 0`: (1) gather the visit order into a flat `[n]` key
buffer with `copy_same_dtype`; (2) stable argsort the keys with F25's public
`OpArgSortAPI::argsort_axes` (`(value, visit_position)` pair order); (3) run the
dedicated flags/totals kernel and the shared fixed-grid compaction scan
(`grid <= 256`), then read back only the `grid + 1` offsets words
(`8 * (grid + 1)` bytes, at most 2056 bytes, independent of `u`) with **one
blocking sync** on the execution stream; (4) validate `1 <= u <= n`. Orderable
inputs preload the emit kernel and write outputs directly. Complex inputs run a
prepass writing only the `O(u)` first-occurrence visit positions, run a second F25
argsort on those positions, record `rank[old] = new` by reusing the `first_pos`
buffer, release the second-argsort order, preload the final emit, and only then
record output guards; the direct final emit writes values/indices/counts at their
final first-occurrence slots and writes the `O(n)` inverse directly in final slots
(no pre-guard inverse write or remap pass). `n == 0` returns after layout/offset
validation with no scratch, readback, sync, guard or launch; `n == 1` follows the
same pipeline as larger inputs. The readback is one bounded D2H transfer, **not**
zero-sync or zero-transfer and not output-sized. The blocking sync covers only the
gather/argsort/flag/scan prefix: the final direct-emit tail may still be in flight
on return, so callers must synchronize the output allocation stream (or execution
stream) before reading wrapper outputs or direct outputs. Scratch is `O(n)` for keys
and flags plus F25's argsort permutation and long-tier scratch (`2n` keys and `2n`
`u64` positions for `n > 512`, whose one-block-per-line long tier is
correctness-first), `O(grid)` offset words. Complex adds only `O(u)`
prepass/second-argsort scratch (`first_pos` reused as `rank` plus the released
second-argsort order; no `values_sorted`/`counts_sorted`) and writes the `O(n)`
inverse output directly once; there is no complex `O(n)` scratch. All device buffer
allocations, kernel loads, the complex prepass, second argsort and rank build occur
before output guards; the scan scratch and `rank` are allocated before guards and
released stream-ordered after the final emit. Orderable inputs use 5 device launches and
complex inputs use 8 for both `unique_values` and `unique_all` (complex `unique_values`
adds one launch over the former 7-launch route; complex `unique_all` keeps its former
8-launch count), with the same single readback and no added host sync. Outputs are
`O(u)` for values/indices/counts and `O(n)` for inverse; the derived
`unique_counts`/`unique_inverse` wrappers allocate all four output buffers
transiently. No zero-allocation claim is made, and these are correctness-first
costs, not a throughput claim. No kernel uses atomics, CUB/Thrust/hipCUB, dynamic
shared memory, PTX, cooperative groups or a host fallback; the fixed-grid
compaction/prefix helper uses static shared memory and warp shuffles.

**Validation, ownership and streams.** Direct HIP calls validate on the host before
any scratch allocation, launch or output write, in the same order and with the same
messages as CUDA (backend label `hip`): (1) shape/stride structure and checked size
(`n = 0` on any zero dim; otherwise product `<= isize::MAX`); (2) for `n > 0`, stride
overlap/non-representable extents (stride-0 broadcasts accepted); (3) input offset
`> buffer length`, also for empty inputs; (4) `n == 0` truncates outputs to zero and
returns `0`; (5) for `n > 0`, output capacities in the fixed values, indices,
inverse, counts order must each be `>= n`; (6) input address bounds (negative
minimum is `ValueOutOfRange`; extent outside `isize` or upper bound beyond the buffer
is `InvalidLayout`). Backend-originated messages are prefixed `"hip unique: ..."`;
shared negative-minimum and stride-overlap messages keep their unprefixed shapes.
Error kinds: host validation failures are `InvalidLayout` (or `ValueOutOfRange` for
a nonempty negative minimum); buffer/allocation failures are `MemoryError`; a
readback count outside `1..=n` is `DeviceError` (`hip unique: device returned unique
count {u} for nonempty input of size {n}`), and a readback word-count mismatch is
`DeviceError` (`hip unique: readback returned {got} offsets, expected {expected}`);
driver/launch/readback failures map through the existing device error mapping, and
no unique validation path panics or returns `UnImplemented`/`AxisError`/`InvalidValue`.
Offset errors take precedence over capacity shortfalls, capacities over input address
bounds; for `n == 0` only structural/offset checks apply, so zero-length outputs
never fail a capacity check; a huge-empty shape within the buffer and offset passes.
Direct callers must supply non-aliasing buffers (no output overlaps the input or
another output). Host validation errors, readback failures, an invalid readback `u`,
and any allocation, kernel-load, complex prepass/second-argsort/rank or other failure
before output guards are recorded leave outputs unwritten, truncate nothing, and
record no guards. Once an output guard has been recorded (for `n > 0`, after the
readback/`u` validation and all precomputation/kernel loading, immediately before the
first output write), a later failure — including the final emit launch, output-guard
recording or output ordering — may leave outputs unwritten or partially written, may
already have recorded guards, and does not truncate outputs; direct callers must
treat output contents as unspecified on any error after readback. Wrapper callers
receive an error and no returned outputs. Input ordering is helper-owned (the gather
records it); output guards are recorded only for `n > 0`, after the readback/`u`
validation and complex precompute/kernel preload, and immediately before the final
write. A pending producer on an input stream delays the count readback; a pending
producer on a foreign output stream never blocks the call and only delays that
output stream when the caller later reads or synchronizes it. Wrapper outputs and
scratch are allocated on the execution stream; direct outputs are caller-owned and
may live on another stream. Unique's own scratch is released stream-ordered, while
shared argsort long-tier scratch and metadata invoked by the sort route are
returned to the execution stream's temporary cache after enqueue; the
pre-guard-allocated final-source scratch is released only after the final emit is
enqueued. With `alloc_trace`, a returned
wrapper call keeps 1/2/2/4 output buffers live for
`unique_values`/`unique_counts`/`unique_inverse`/`unique_all` (including empty
inputs), and an error leaves the baseline live count.

**Tests.** The shared row enables `test_unique` (27 cells: six NumPy-derived, 15
custom, five device-order and one associated-method cell; the 43 tests of the core
set module are the 16 `test_isin` cells plus these 27). `entry_develop::test_unique`
is the same shared source as CUDA (18 tests, 19 with `alloc_trace`) and covers the
public/associated/tuple forms, the 17-dtype sweep
against the CPU serial oracle, orderable special bits, cross-order NaN/±0 slots,
complex first-occurrence and specials, arbitrary layouts, 0-D/empty/huge-empty,
direct validation/canaries/truncation, compaction and long-sort tier boundaries,
roundtrip consistency, foreign/pending streams and alloc-trace witnesses. The
GPU-free `--lib` suite shares the 17 unique unit tests with CUDA (11 `unique_ops` +
6 kernel rendering/plan tests) in the measured 397-test default HIP `--lib` run
(440 with `hiptensor`);
`test_set_custom` remains CPU-only (`i128`/`u128` and custom `PartialEq`).
`cargo package` dereferences the shared source and test symlinks: the published crate
carries regular files for `unique_ops.rs`, `kernels/unique.rs`, `test_unique` and the
HIP row entry, and the extracted package compiles standalone.

`isin` uses the shared CUDA/HIP implementation (`kernels/isin.rs` through the
symlinked `kernels` directory and `isin_ops.rs` through a file symlink from
`rstsr-cuda`), so values, layouts, validation, streams and costs are identical
on both backends; HIP has no separate isin route and no `cfg(rstsr_hip)`
exception in the isin source.

The supported dtypes are the 17 `CudaSortCmp` types (`HipSortCmp` alias):
`bool`, the ten signed and unsigned integer types through 64 bits
(`i8`/`i16`/`i32`/`i64`/`isize`, `u8`/`u16`/`u32`/`u64`/`usize`),
`f32`/`f64`, `f16`/`bf16`, and `Complex<f32>`/`Complex<f64>`. `i128`/`u128`,
custom types, mixed dtypes and promotion are compile-time absent (no
`OpIsinAPI` impl; not a runtime refusal); the CPU devices retain `i128`/`u128`
and custom `PartialEq` types. Public `isin`/`isin_f` admit complex on HIP (and
CUDA/CPU), unlike the public `sort`/`argsort` wrappers. `i64`/`isize` and
`u64`/`usize` share their C names and render identical kernels.

**Values.** Membership is exact value equality (`==`); there is no tolerance or
hash/dedupe step. Integers and `bool` compare exactly. Real values follow IEEE
`==`: `-0.0 == 0.0`, subnormals are ordinary values, and NaN is unequal to every
value including itself, so a NaN key is never a member and a NaN in `x2` matches
nothing. Complex values compare componentwise: signed zeros are equal and every
NaN-bearing value is unequal to everything, including another NaN-bearing value.
`invert` flips the final verdict once; an empty `x2` gives all `false`, or all
`true` under `invert`. Half/bf16 behavior is measured hardware evidence, not a
portable FTZ guarantee.

**Inputs, output and empty.** `x1` may have any rank (`D1 = Ix0`, fixed ranks or
`IxD`) and any valid layout. `x2` is treated as a flat set: any shape, rank and
valid layout, and its shape is ignored (there is **no broadcasting** between
the operands; the output shape always comes from `x1`). Both operands are
read-only and may alias each other. The output is a fresh `bool` buffer with
`x1`'s shape, offset 0 and layout `x1.shape().new_contig(None, device.default_order())`;
logical values are identical under `RowMajor` and `ColMajor` defaults, and the
default order changes only the physical arrangement. A 0-D `x1` gives a 0-D
output; a 0-D `x2` is a one-value set. Direct HIP calls accept empty `x1` shapes
including huge-empty shapes such as `[usize::MAX, 2, 0]` or `[1usize << 63, 0]`
structurally without multiplying dimensions; an empty `x1` returns one
zero-length output buffer and that layout with no gather, guards, metadata or
launch. An empty `x2` with nonempty `x1` launches one membership kernel that
reads no input and writes `invert` for every output element.

**Route and costs.** `x2` is gathered into a fresh flat `[m]` buffer in device
default order through the shared copy helper (`m > 0`), sorted with the shared
`sort_axes` when `m > 1`, then probed by one membership launch: a grid-stride
binary search using the shared lower-bound helper (`SEARCH_BOUND_FN`) and
comparator equality. The route and launch count are: `n1 == 0` → no launch and
no reads; `n1 > 0, m == 0` → one launch, no gather/sort/guards/metadata;
`n1 > 0, m == 1` → gather plus membership (two launches); `n1 > 0, m > 1` →
gather, sort and membership (three launches). `x1` is never materialized: the
membership kernel addresses it through `rstsr_iter_offset` with a `LayoutPack`
(`16 * (rank + 1)` bytes, uploaded asynchronously on the execution stream) when
`n1 > 0`, `m > 0` and `rank > 0`; 0-D `x1` uses the offset shortcut and no
metadata. `x2` duplicates are sorted, not deduplicated. The single membership
launch uses `BLOCK = 256`, at most 4096 blocks and a grid-stride loop, with
`O(log m)` comparator calls per output (`O(n1 log m)` total); the gather is
`O(m)`, and the sort adds the shared short/long-tier costs (`O(m log^2 m)`
comparisons; long tier also holds `2m` keys and `2m` `u64` positions). No
kernel uses atomics, CUB/Thrust, shared memory, PTX, cooperative groups or a
host fallback; there is no blocking transfer, host readback or host
synchronization. These are correctness-first costs, not a performance claim.

**Validation and streams.** The public wrappers keep their unchanged contract
(argument conversion and same-device check, then the device trait). Direct HIP
calls validate on the host before allocation, gather, upload or launch in the
same order and with the same messages as CUDA (backend label `hip`): `x1`
structural shape/stride length and checked size, `x2` structural checks, `x1`
offset then `x2` offset; for empty `x1` they return after structural and offset
checks, skipping overlap, extent and bounds for both operands; otherwise `x1`
overlap/extent/bounds are always checked (even for empty `x2`), and `x2` checks
run only when `x2` is nonempty. Backend messages are prefixed
`"hip isin x1: ..."` / `"hip isin x2: ..."`; shared overlap and negative-minimum
messages keep their unprefixed shapes. A valid layout whose allocation cannot
succeed (for example a huge broadcast view) fails in the allocator rather than
as `InvalidLayout`: checked buffer byte-size overflow and HIP out-of-memory map
to `MemoryError`, while other driver allocation failures may surface as
`DeviceError`; the CPU direct traits keep their lenient behavior. A nonempty
`x2` is ordered on the execution stream before the gather,
and nonempty `x1` before the membership launch; unread operands (`m == 0` or
`n1 == 0`) are not guarded. The `x1` metadata upload precedes the `x1` guard;
gather, sorted storage and metadata scratch stay alive through their enqueue
and are returned to the execution stream's temporary cache on HIP (see
*Temporary device scratch cache* for reuse, budget and reclamation). Same-stream
reuse is ordered by HIP, so no per-temporary `hipFreeAsync` or retirement event
is issued for those converted buffers.
Guard events stay alive through their enqueue and are released when dropped.
With `alloc_trace`, the live-buffer delta is 1 after a successful or empty call
returns and 0 after a validation error.

**Tests.** The shared row enables `test_isin` (16 cells: four NumPy-derived
basic/invert/boolean/errors cells, nine custom cells covering basic/invert,
`x1` shape, NaN membership, duplicates in `x2`, special floats, complex
membership, layouts and feasible empties, and the dtype sweep; two device-order
cells covering default-order arrangement and output layout; and one
associated-method cell). `entry_develop::test_isin` is the same shared source as
CUDA (11 tests, 12 with `alloc_trace`) and covers the public and associated
forms in both default orders, the 17-dtype sweep against the CPU serial oracle,
special real values and half/bf16/complex membership, public and raw layouts
with aliasing and both orders, size routes and sort-tier boundaries, direct
validation order/errors/canaries, 0-D/huge-empty/huge-broadcast allocation
errors, foreign streams with pending producers (including the long sort tier)
and alloc-trace witnesses. The GPU-free `--lib` suite shares the 15 `isin` unit
tests with CUDA in the measured 397-test default HIP `--lib` run (440 with
`hiptensor`).

## Compute policies on HIP

The default policy is **Effective** everywhere. What the policy vocabulary
means on HIP, as implemented:

- `Emulated` and `Reduced` are **refused** on the affected families: hipBLAS,
  hipBLASLt and hipSOLVER expose no matching math-mode/emulation controls and
  hipTensor has no FP32/FP64 emulation path. A refusal is a named
  `UnImplemented` error; plain arithmetic is never silently run in place of
  the requested policy, and `Effective` is never silently appended.
- `Pedantic` and `Performant` are accepted only where explicit HIP semantics
  support them; hipSOLVER currently accepts **`Effective` only** and refuses
  the others.
- The workspace/OOM vocabulary (`WorkspacePolicy`, `WorkspaceSizing`,
  `WorkspaceOom`) is shared with CUDA unchanged, with one HIP-specific fact:
  classic typed hipBLAS GEMM and `GemmEx` report and use **zero user
  workspace** (a user workspace supplied to hipBLAS can corrupt a later
  `GemmEx` result); the hipBLASLt route keeps its workspace.

## Complex eigensolvers: Hermitian diagonal canonicalization

hipSOLVER's complex eigensolvers do not ignore the imaginary part of the
diagonal of `A` the way LAPACK does, which produced wrong eigenvalues on
fixtures with complex diagonal entries. On HIP, the packed complex `A` (and
for generalized pencils, `A` only — never `B`) has its diagonal's imaginary
part zeroed **on the device** before standard and typed generalized
eigensolver calls. With that fix, **c32 and c64 standard and generalized
`eigh` / `eigvalsh` are supported and tested**; no complex-eigh capability
guard remains. The canonicalization is HIP-only; CUDA is unchanged.

## Standard non-symmetric eigensolvers (`eig`, `eigvals`)

Standard `eig` and `eigvals` use hipSOLVER's `hipsolverDnXgeev` for `f32`,
`f64`, `c32` and `c64`, in both storage orders, including padded, strided and
batched inputs. The default build probes the loaded hipSOLVER for the symbol
at run time (`cusolver_wrap::geev_available`), so a runtime without it declines
with `UnImplemented`. A HIP `dynamic-linking` build would not link the generic
`Xgeev` declarations (they are CUDA-gated), so standard `eig`/`eigvals` are
refused in that configuration (see the feature note above for the current link
limitation).

The supported forms are standard right eigenvectors and eigenvalues, or the
standard homogeneous spectrum (`beta = 1`). Left/both-sided and generalized
requests are refused with `UnImplemented` before any vendor call, as on CUDA.
Unlike CPU and cuSOLVER, hipSOLVER leaves an in-order mutable `A` intact; the
input is still scratch and must be treated as destroyed, and no result is
written back. The driver adds no host finite check, host `info` read-back or
extra synchronization by default; `linalg_check_info` opts into the shared
poison/raise protocol. The CUDA nonfinite measurements are not a HIP claim.

## Least squares (`lstsq`)

`lstsq` is included from the shared CUDA linalg source through the `src/linalg`
symlink. It is a **composite** route (there is no hipSOLVER/rocsolver `gelsd`
builder or driver): each non-zero slice runs the thin `GESVD` seam and then the
device matmul (`z = Uᴴ b`, `x = V_r (z_r / s_r)`, residual `b - U_n z_n`), under
the normal-range contract documented for the CUDA linalg tier. The default
cutoff `eps · max(M, N)` is clamped to `eps` when it reaches 1, `rcond <= 0` or
`rcond >= 1` is clamped to `eps`, `rcond = NaN` is refused with
`InvalidValue` before any vendor call, and the rank is the strict descending
prefix of `s` above the effective cutoff. A tall matching-order mutable `a` is
consumed in place by the `GESVD` call through the shared CUDA source path; a
wide or mismatched-order `a`, an immutable operand and a broadcast input are
copied and left untouched; `b` is only read. `compute_fallback` is resolved per
driver call; hipSOLVER accepts `Effective` only, so a `Reduced`, `Emulated`,
`Performant` or `Pedantic` head is refused at the GESVD rule gate unless
rescued by `Effective`. `WorkspacePolicy` applies only to the matmul. The
shared entry has no rollback path, so a failure after GESVD has written a tall
`a` in place would not roll it back; the deterministic partial-failure cell
requires f64 `Emulated` and is CUDA-only (hipSOLVER has no f64 `Emulated`
trigger), so HIP makes no runtime no-rollback claim. Zero-size slices and empty
batches perform no GESVD, matmul or host copy; each non-zero slice reads `S` to
the host once (four host reads under `linalg_check_info`, including the GESVD
`info` read-backs).

The composite logic and its normal-range band, ownership cells, policy and
nonfinite behavior are shared with the CUDA linalg source through the
`src/linalg` symlink. `entry_develop::test_linalg_lstsq` wires the shared
backend-neutral cells (12 default plus the `alloc_trace` witness: normal-range,
scaled/near-consistent, graded and discriminating default-`rcond`/truncated-`x`,
nonfinite `A`/`B` and `S`-guard/slice attribution, zero-size/k=0, ownership and
NaN-`rcond`) into HIP; `entry_develop::test_linalg_lstsq_policy` is HIP-owned
and covers default f32/f64, all four GESVD policy refusals, `Effective` rescue,
f32 `Emulated` and `verify_compute` first-family behavior with ownership/padding
and no-poison assertions.

Measured HIP nonfinite-`A` behavior on the tested gfx1201 / HIP 7.17.26434
configuration: all 20 cases of the shared nonfinite-`A` cell take the GESVD
`info > 0` path (`guard=0`, `info=20`), including the eight 2x2 matrix and
vector cases that measured CUDA toolkits route through the invalid-`S` guard
(`guard=8`, `info=12`). Every default HIP case records a `Lapack GESVD` poison
entry (`slice = 0`, nonzero `info`), and every `linalg_check_info` call raises
the info-style `InvalidValue`; exact per-case HIP `info` values are
toolkit-dependent and not pinned.

Measured DTK nonfinite-`A` behavior on the tested DTK 26.04-rc4 / HCU `gfx936`
configuration: all 20 cases took the guard path (`guard=20`, `info=0`).
Default calls record no poison, and `linalg_check_info` raises the guard-style
`InvalidValue` (`info = 0`), not the GESVD info-style error. The shared test
selects the expected split from `crate::ABI_FAMILY`.

The CUDA-only `test_linalg_lstsq_cuda` large-`m` cell and `test_linalg_policy`
deterministic no-rollback/policy allocation witnesses are not HIP measurements.
The CUDA 13.4 measurements documented there are not a HIP accuracy or
performance claim; the measured HIP nonfinite-`A` path is recorded above.

## Current refusals

The backend refuses unsupported operations with named `UnImplemented` errors,
and non-finite factorization operands with `InvalidValue`, before touching the
inputs (the refusal tests also assert input preservation):

- **Non-finite `sytrf`/`hetrf` operands (all dtypes)**: every HIP route that
  can reach the symmetric-indefinite factorization (`SYTRF`/`HETRF` builders,
  `SYSV` factor-only and the supported `f32` solve, and `ldl`) runs an
  HIP-only pre-call guard on the factorization operand `A` and refuses any NaN
  or Inf with `InvalidValue` before packing or calling hipSOLVER. The check
  covers both triangles, so a non-finite value even in the triangle the
  factorization does not reference is refused. Inputs are left unchanged. The
  guard evaluates `isfinite` over the full operand and reads the boolean
  `all` result back to the host, which synchronizes the device stream; this
  HIP-only safety cost is intentional and CUDA behavior is unchanged. No NaN
  is sanitized into a different result. The directly reproduced vendor fault
  was a NaN in the referenced triangle (f64 `Upper`, `sytrf_kernel_upper`),
  so the guard is deliberately broader than that trigger. The check is seated
  at the two shared driver seams (`driver_sytrf` and `driver_sysv`) before
  route selection, so typed and generic routes and the direct builder,
  `SYSV`/`solve_symmetric` and `LDL` entry families are all covered.
- **f64 `solve_symmetric` with a right-hand side** (`nrhs > 0`): hipSOLVER's
  `Xsytrs` solve returns NaNs with success status on the affected cases, so
  the solve half is refused. The factorization half stays: f64 `ldl` and
  `nrhs == 0` SYSV factor-only calls work.
- **c64 `solve_symmetric` with a right-hand side**: the vendor solve can
  return NaNs with success status for complex-symmetric inputs. Both symmetric
  and Hermitian c64 solves are refused before input modification; c64
  complex-symmetric factor-only/LDL remains supported. Direct `Zsytrf`/`Xsytrs`
  reproduced the failure on the 6x6 lower-triangle manifest case at `nrhs = 3`
  and 4; smaller RHS counts and synthetic controls passed, so the all-RHS
  refusal is deliberately conservative.
- **c32 `solve_symmetric` with a right-hand side**: the same silent vendor
  solve failure affects c32: direct `Csytrf`/`Xsytrs` returned success/info 0
  with 15/18 NaNs at `nrhs = 3` and 20/24 at `nrhs = 4` on that manifest case.
  All c32 solves with a right-hand side are conservatively refused before input
  modification; c32 complex-symmetric factor-only/LDL remains supported.
- **complex Hermitian `ldl` (c64/c32)**: hipSOLVER lacks
  `Xhetrf`/`Xhetrs`, and the legacy complex `?sytrf` is symmetric, not
  Hermitian. Complex-symmetric LDL remains supported.
- **left/both-sided and generalized `eig`/`eigvals`**: only standard right
  eigenvectors and the standard spectrum are implemented; these requests are
  refused before any vendor call. Under `dynamic-linking`, standard
  `eig`/`eigvals` are also refused because the generic `Xgeev` symbol is not
  linked (see the feature note above).

These are library limitations of the tested hipSOLVER/rocSOLVER versions, not
permanent API decisions; they are re-examined when the vendor ships the
missing or corrected routines.

The compile-time absences (host-closure
`sort_custom`/`argsort_custom`, and custom `ExtZero`/`i128`/`u128` `nonzero`)
have no HIP trait implementation, so no runtime refusal is reached; they are not
vendor-library limitations. `searchsorted`, `isin` and the unique family are
implemented over the shared CUDA/HIP sources (see *Searching* and *Set
operations*).

## hipTensor availability

`hiptensor` is optional and off by default. Availability is decided per
ordinal by a **cached minimal contraction-plan probe** (the same mechanism the
cuTENSOR wrapper uses): if the installed library or the device cannot serve a
baseline contraction (for example the baseline f32 plan on `gfx1201`, which fails
with `ARCH_MISMATCH`), the capability report shows the family unavailable and
the entries return `UnImplemented` **before any real work or allocation** —
there is no CPU fallback. The probe proves the baseline plan only; a
per-operation or per-dtype failure beyond it still surfaces as a per-call
error. Which hardware serves which contraction therefore depends on the
installed library; this document makes no universal hardware claim, and the
per-call paths retain their own errors.

## Two-GPU behavior

HIP-visible devices map to logical ordinals (`HIP_VISIBLE_DEVICES`
respected). Work on distinct ordinals executes independently with isolated
resources; cross-ordinal tensor moves (`to_device` / `into_device`) are
supported and ordered, same-ordinal relabeling stays zero-copy, mixed-ordinal
operations refuse, and a cross-ordinal `change_device` refuses. If a peer
copy is unavailable, the operation returns a named error with no partial
output. All of this is covered by the hardware test suite on the two-GPU host
(`RSTSR_HIP_REQUIRE_TWO_GPUS=1`), not in CI.

## Test surface

Real entries: `entry_row_hip` (594 tests, including the shared `test_assignment`
row, the shared sorting files' 28 cells, the shared indexing files, `test_isin`
(16 cells), `test_unique` (27 cells), and the searching files' 20
`test_searchsorted` cells, plus plain and
explicit-dtype cumulative scans and dtype reductions), `entry_linalg_hip` (shared linalg conformance, including
standard `eig`/`eigvals`), `entry_develop` (433 tests by default, 437 with `hiptensor`,
447 with `alloc_trace`, 451 with both; HIP contracts:
expected refusals
including the non-finite factorization-operand guard, complex-eigh manifest
regression, standard-eig, integer/complex dtype-reduction and scan hardware
contracts, direct indexing/searching and sorting hardware coverage
(`entry_develop::test_sorting`, 13 shared tests; 14 with `alloc_trace`;
`entry_develop::test_searching`, 8 shared tests; 9 with `alloc_trace`;
`entry_develop::test_isin`, 11 shared tests; 12 with `alloc_trace`;
`entry_develop::test_unique`, 18 shared tests; 19 with `alloc_trace`), GEMM workspace
selection,
the shared `lstsq` development cells and HIP-owned `lstsq` policy coverage,
hipTensor capability probing, and
mandatory two-GPU coverage),
`tests_issues` (backend regressions). Commands, exclusions and expected
refusals are listed in [`tests/README.md`](tests/README.md). CI
(`tier3-hip.yml`) compiles and host-tests only; the hardware runs happen on an
AMD GPU host.
