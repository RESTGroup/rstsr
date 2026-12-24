//! RSTSR CUDA device backend.
//!
//! - [`buffer::CudaBuffer`]: the raw storage handle (deep-copy `Clone`, logical length for
//!   `unique*` truncation, byte-erased device pointer).
//! - [`device::DeviceCuda`]: registry-canonical per-ordinal state, an execution-stream selector, a
//!   flags override, `default_order`.
//! - [`flags`]: `Option<CudaRuntimeFlags>` per device + a process-global default; compared as
//!   stored by `same_device`. No flag is read from the environment.
//! - [`matmul`]: the matmul driver chain, its compute policies and the driver enable set.
//! - [`stream::CudaStreamObj`]: user-visible, strictly compared.
//! - [`pinned::DeviceCudaPinned`] / [`pinned::PinnedBuffer<T>`]: page-locked *host* tensors (`Raw =
//!   PinnedBuffer<T>`), a transfer endpoint for non-blocking H2D/D2H and a zero-copy source of
//!   `DeviceCpuSerial` views ([`pinned::TensorPinnedHostViewAPI`]).
//! - [`event::CudaEvent`] / [`sync::CudaSyncAPI`]: user-side cross-stream ordering and an explicit
//!   "data is ready" wait.
//! - [`kernel`]: NVRTC compilation to CUBIN/PTX with a per-ordinal memory and disk cache; a crate
//!   that depends on this crate can load its own generated kernels through [`kernel::make_key`] and
//!   [`registry::CudaOrdinalObj::kernel_function`].
//!
//! Execution model: every op is issued on the device value's stream and
//! returns immediately; host reads (`to_vec`, `to_scalar`, `Display`, ...)
//! synchronize explicitly. Buffer frees are stream-ordered on the buffer's
//! allocation stream; transient scratch may be retained in a stream-local cache.
//!
//! # Divergences from the CPU reference devices
//!
//! - Host-slice `asarray` forms (`&[T]` and `&Vec<T>`, bare or with shape/layout) copy the caller's
//!   buffer into an owned device tensor; the CPU devices return a zero-copy view, and mutable
//!   host-slice forms are CPU-only.
//! - `where`, `clip`, `pow`, `maximum`, `minimum`, `floor_divide`, and the real special functions
//!   `atan2`/`copysign`/`hypot`/`nextafter` promote their operands through `DTypePromoteAPI`;
//!   `clip` promotes the input and bounds left-associated. `clip`, `maximum`, `minimum`, and
//!   `floor_divide` exclude half/complex and bool-only outputs; `pow` excludes half and bool-only
//!   outputs, while `where` retains its bool and half arms. Real special functions promote bool and
//!   integer tensor operands to the float type of the promoted result (`f32 x i16 -> f32`, `f32 x
//!   i32/isize/usize -> f64`, integer-only and bool/integer -> `f64`), excluding bool-only,
//!   half/bf16, complex, `i128`/`u128`, and `isize`/`usize` pairs; public scalar operands keep the
//!   tensor tier's `Num` bound, so bool scalars are unavailable. `logaddexp` remains same-dtype.
//!   `ext_add`/`ext_sub`/`ext_mul`/`ext_div` do follow the CPU promotion table (`integer`/`float`,
//!   `real`/`complex` pairs). `ext_bitand`/`ext_bitor`/`ext_bitxor` also follow that table (results
//!   stay bool/integer), and `ext_shl`/`ext_shr` follow the CPU array-API shift rules (out-of-range
//!   left counts give 0, right counts saturate), unlike the ordinary `shl`/`shr` operators, whose
//!   shift count is masked to the element width.
//! - Real special-function numerics: `copysign` preserves exact bits, including NaN payload and
//!   sign at the same width and for an f64 NaN magnitude with an f32 sign; a widened f32 NaN
//!   magnitude is checked for class/sign only. `atan2` matches CPU finite results within the small
//!   ULP caps on the agreed finite domain (which excludes ±`f64::MAX` operands), and reproduces
//!   zero signs, infinity domination, and NaN class. `hypot`/`hypotf` are evaluated by the vendor
//!   libdevice functions, not by a custom algorithm, so the vendor's last-ULP and
//!   overflow-threshold behavior is what the device returns (CUDA documents `hypot` at up to 2 ULP
//!   (f64) and `hypotf` at up to 3 ULP (f32) over the full range). On this host NumPy 2.4.6
//!   delegates real `hypot` to the system C library: NumPy, Rust `std` and glibc 2.43 matched
//!   bit-for-bit on the probe set, while a `num-traits/libm`-only CPU build uses pure-Rust `libm`,
//!   which differs from glibc by up to 1 ULP and shifts the overflow threshold. Measured on CUDA
//!   13.4 / RTX 5070 Laptop against that glibc/NumPy path, the vendor `hypot` differs at the top
//!   binade in both directions: `hypot(MAX, 1)` and `hypot(MAX, 1e300)` return `+inf` on device
//!   where glibc/NumPy return `f64::MAX`, while `hypot(MAX, 2e300)` returns `f64::MAX` on device
//!   where glibc/NumPy return `+inf`. The vendor `hypotf` overflows later than glibc/NumPy: for `x
//!   = FLT_MAX`, the first overflowing `y` is `0x799cc471` on device versus `0x79800000` on
//!   glibc/NumPy (`0x79ef7750` versus `0x79ddb3d7` for `FLT_MAX - 1`, `0x7a1617e3` versus
//!   `0x7a0f1bbd` for `FLT_MAX - 2`), so device rows that the glibc/NumPy path classifies as
//!   infinite stay `FLT_MAX`. These are vendor behaviors, not parity claims; the pure-Rust `libm`
//!   CPU branch also differs from glibc and is not the NumPy-matched branch. Complex magnitudes
//!   (`rstsr_cabs`, `rstsr_rhypot`) and the complex helpers built on them call the same vendor
//!   functions, so those differences apply there too; NumPy complex `abs` on contiguous arrays
//!   instead uses its own SIMD scaled formula and can differ from both the CPU `hypot` path and the
//!   device. Complex `sign` follows the authoritative CPU `ExtNum::ext_sign` semantics
//!   (componentwise `z / |z|`, zero magnitude -> `(+0, +0)`, finite component over infinite
//!   magnitude -> signed zero, infinite component -> NaN), matching the CPU for whatever magnitude
//!   `abs` returns; it does not imitate NumPy's special infinity branches or canonical NaN
//!   payloads. `nextafter` matches non-NaN IEEE bits exactly, including
//!   zero/subnormal/min-normal/MAX/infinity/equal and FTZ boundaries, in tensor and both scalar
//!   roles; NaN inputs are class-only.
//! - Integer `pow` outputs truncate the exponent to `u32` and wrap on overflow, matching the CPU
//!   `ext_pow` truncation (CPU debug builds panic on overflow). A signed integer tensor exponent
//!   costs one gathered D2H scan and one synchronization, O(broadcast-exponent numel), before the
//!   launch; empty outputs return before validation or launch.
//! - Signed-zero ties in elementwise `maximum`/`minimum`/`clip` follow the second-operand house
//!   rule shared with the CPU `ExtReal`: equal operands (including `+0.0` and `-0.0`) return the
//!   second operand, so the sign is deterministic for a fixed operand order. Reductions remain
//!   order-independent on the device.
//! - Transcendental unaries accept `f32`/`f64`/complex only; the CPU devices widen integer inputs
//!   to float. The binary real special functions above are the exception and promote integer/bool
//!   tensor operands.
//! - Float-to-integer casts use the C conversion rather than Rust's saturating `as` (`NaN -> 0` and
//!   out-of-range clamping differ); integer-to-float and width changes follow the CPU.
//! - Ordinary integer division truncates toward zero, and integer remainder takes the dividend's
//!   sign. Division and remainder by zero yield `0`, and `MIN % -1` yields `0`. The ordinary signed
//!   `MIN/-1` guard yields the dividend at the operands' common computation width: `i32::MIN /
//!   -1i64` widens to `2^31`, while uniform `i32` `MIN/-1` yields `i32::MIN`. The CPU reference
//!   devices panic on zero and on signed `MIN/-1` for both `/` and `%` in debug and release builds.
//!   `ext_div` casts both operands to its promoted output before evaluation, so mixed `i64`/`u64`
//!   to `f64` keeps IEEE zero/inf/NaN results. Direct mixed-dtype device division computes in the
//!   operands' common C type: its minimum arm converts the computation dividend to the output.
//!   Signed narrowing output casts are C++17 implementation-defined rather than portable
//!   output-`MIN` sentinels; unsigned destinations use modulo and float destinations use floating
//!   conversion rules.
//! - `floor_divide` alone floors: float outputs use `floor(x/y)` (including mixed integers promoted
//!   to `f64`), integer zero yields `0`, and signed `MIN/-1` at the promoted output width returns
//!   the dividend before any signed division or remainder. Arithmetic negation (`-a`, `ext_neg`) is
//!   likewise defined at the signed-integer minimum (wrap).
//! - Consuming and in-place floating-point remainder (`rt::rem(a, b)` owned forms and
//!   `rem_assign`/`%=`) takes the sign of the divisor (NumPy, through the shared remainder kernel),
//!   while the CPU routes keep Rust `%` and take the dividend's sign. Integer consuming and
//!   in-place remainders agree only for ordinary finite values; zero and `MIN % -1` use the device
//!   sentinels above while the CPU panics.
//! - The `OpRem` family (`OpRemAPI`, assign, left/right-consume) refuses, with `InvalidValue`
//!   before any launch and even on an empty output, a complex operand with a non-complex output
//!   ("complex-to-real cast has no kernel") and mixed integer/float operands for every output
//!   ("mixed integer/float operands have no kernel"). A complex output accepts mixed complex widths
//!   and real/integer operands through component/widening casts. The error precedes the empty
//!   short-circuit, and an error leaves the output untouched.
//! - `vecdot`/`vecdot_from` (same dtype) run on a planned contraction kernel that accepts arbitrary
//!   valid operand and output layouts: the contracted axes become a common constant-step inner run
//!   plus per-operand outer maps (so gapped blocks, mixed memory orders and broadcast inputs are
//!   planned), and the output axes are mapped in the output buffer's storage order (dense `c[j]`
//!   fast path, otherwise a write map). A broadcast destination (stride 0 on a shape>1 axis) is
//!   refused with `InvalidLayout`; a layout whose contracted-outer or output axes exceed the
//!   32-axis by-value map limit is refused with `UnImplemented`, as is a launch grid above `u32`.
//!   An empty contraction fills zero and an empty output is a no-op.
//! - Only same-dtype `vecdot`/`vecdot_from` are implemented; the dtype-promoting `ext_vecdot` is
//!   not.
//! - `argmin`/`argmax` (raveled and unraveled) keep the CPU's caller-order logical contract: the
//!   index is raveled over the caller-order C-order of the reduced axes. The planner takes the
//!   logical decomposition for these rows, folding the longest caller-order arithmetic-progression
//!   suffix into the inner run and mapping the remaining axes, so unsorted axes, gapped blocks,
//!   transposed/F-order operands and negative strides all compute in caller order rather than being
//!   refused or silently re-sorted. Empty contractions raise `InvalidLayout` with the CPU reason
//!   phrase ("empty sequence is not allowed for reduce_arg."); an empty output with nonempty
//!   reduced axes is legal. See *Unraveled arg reductions* below.
//! - `cross`/`cross_f` accept operands of any rank and arbitrary layouts (including transposed,
//!   offset, broadcast and negative-stride views) and allocate a fresh dense output. When an
//!   operand's collapsed layout needs more than four planned walk levels (the fifth unsquashable
//!   axis, or an all-unit operand with `n != 1`), the launch takes a dedicated rank-generic
//!   fallback kernel; the planned path for four levels is unchanged. The direct-device
//!   `DeviceCrossAPI::cross` entry assumes a non-aliasing output with a nonzero stride on the
//!   size-3 `axis`.
//! - `tensordot`/`einsum` serve non-negative operand and output strides, offsets, transposed and
//!   strided views, and extent-1 broadcast views as is. Rust layouts can carry negative strides
//!   (flipped or stepped views, and a diagonal's summed stride may be negative); the entries add no
//!   dedicated materialization for them. When a step runs, the descriptor's `InvalidValue` (`tensor
//!   descriptor: negative stride ...`) is recorded as a rule decline, so the entries normally
//!   return `UnImplemented` (`no serving compute rule`, with that refusal among the reasons); only
//!   the low-level `cutensor_wrap` API returns the descriptor's `InvalidValue` directly. Incidental
//!   copies: the stride-0 broadcast retry can copy all operands on a decline and accept a negative
//!   operand (the output is never copied), and mixed-dtype `ext_tensordot` can copy a
//!   differing-dtype operand through its cast; zero-extent short-circuits run before descriptors.
//!   The alias rule is unchanged (operands may not be the output; overlap is not checked).
//! - Half and bfloat16 are served by `neg` and by `vecdot` (which accumulates in the output type),
//!   but `ext_neg` and the remainder family (`rem`, consuming forms) keep the `CudaArith` bound,
//!   which excludes half; half `ext_neg`/remainder support is deferred.
//! - Integer `matmul` wraps on overflow (C semantics, as NumPy does); the CPU reference devices
//!   panic in debug builds.
//! - Integer `sum`/`prod` reductions (including `trace`) and integer `cumsum`/`cumprod` scans,
//!   including explicit-dtype forms, always wrap modulo their output width. The CPU reference
//!   devices panic on overflow in debug builds and wrap in release builds.
//! - `fill`/`ones`/`zeros` take the kernel path for every supported dtype (complex included).
//! - `matmul` of operands with different dtypes (`matmul_from`/`matmul_with_output`, which have no
//!   `Mul` bound) casts each operand to the output type in the naive kernel: no copy, and no cuBLAS
//!   driver. Mixed complex widths (`c32 @ c64 -> c64`, `c64 @ c64 -> c32`) and real/int/half
//!   operands into a complex or half output are likewise valid and cast in the naive kernel;
//!   same-dtype `f32`, `f64`, complex and half products run on cuBLAS. A complex operand with a
//!   non-complex output is refused at run time (`InvalidValue`, "cuda matmul: no kernel for triple
//!   ...") before the empty short-circuit and before rule validation; resolution returns the same
//!   `Err(InvalidValue)`. bool triples are absent from execution at compile time and refused by
//!   resolution. Direct `matmul` and `matmul_uninit` share the guard, and an error leaves the
//!   output untouched. A mixed-dtype product (`TypeId` full-triple inequality, so `i64 @ isize ->
//!   isize` counts even though both share one C type name) that actually completes on the naive
//!   kernel prints one backend-only stderr notice per backend per process; resolution, empty
//!   outputs and error paths stay silent, same-dtype naive routes do not warn, and the notice is
//!   independent of `trace_matmul`. The gate is private to each backend crate: CUDA and HIP share
//!   the matmul source but compile their own copy of the gate, and each BLAS device crate compiles
//!   its own inline gate, so a process linking several backends can print one line from each while
//!   later calls on one backend stay silent.
//! - The naive matmul driver has no batch-rank cap. When naive is selected (forced, or after the
//!   earlier drivers decline), raw batch rank over 16, a batch extent over `i32::MAX`, or a flat
//!   grid above the shared block-count cap (`u32::MAX / BLOCK`, 16,777,215 blocks at `BLOCK = 256`,
//!   valid on CUDA and HIP) runs on the runtime-rank grid-stride fallback with `u64` shape/stride
//!   arrays and a capped grid; the templated fast path covers raw batch rank at most 16 within that
//!   cap. Under the default chain cuBLAS may serve an affine or all-singleton rank-17 batch first;
//!   non-affine rank-17 batches, forced naive and rank-17 stacked `matrix_power` use the fallback.
//!   `resolve` accepts every rank and reports naive `Ran` with zero workspace for the fallback;
//!   only batch-shape or element-count overflow is an `InvalidLayout` error.
//!
//! # What is implemented
//!
//! | family | coverage |
//! |---|---|
//! | storage / transfer | creation (host-slice `asarray` copies into owned storage), fill, strided copy with cast, `to_device` both ways, streams |
//! | pinned host memory | `PinnedBuffer<T>` on `DeviceCudaPinned` (alloc/zeros/full/from_vec), non-blocking `to_device` both ways against `DeviceCuda`, copies against the CPU devices, zero-copy `host_view`/`host_view_mut`, one ordering event per buffer |
//! | elementwise | arithmetic, comparison, transcendentals, unary float families, arithmetic negation, promoting `where`/`clip`/`pow`/`maximum`/`minimum`/`floor_divide` with family-specific dtype bounds (`maximum`/`minimum`/`floor_divide` have real outputs and exclude half/complex/bool-only), promoting `atan2`/`copysign`/`hypot`/`nextafter` with real float outputs and bool/integer tensor widening (same-dtype `logaddexp` unchanged), `ext_add`/`ext_sub`/`ext_mul`/`ext_div` and promoting `ext_bit*`/`ext_shl`/`ext_shr` following the CPU promotion and shift rules; consuming (`rt::rem` owned forms, scalar `%`) and right-consuming (`&a << owned`, `1 << a`) binaries |
//! | reductions | `sum`/`prod`/`min`/`max`/`trace` for ten integer dtypes through 64 bits and `f32`/`f64`; `sum`/`prod`/`mean`/`l2_norm`/`var`/`std` take a complex operand; `count_nonzero` takes real, integer, half and complex operands; explicit-dtype `sum`/`prod` accept CPU-compatible integer/float/complex output accumulators, while `mean`/`var`/`std` keep real-float outputs; `all`/`any`, `argmin`/`argmax`/`nanarg*` (raveled, all + axes), unraveled `unraveled_argmin`/`unraveled_argmax` (all + axes; one `usize` tensor per reduced caller axis), and plain plus explicit-dtype `cumsum`/`cumprod` |
//! | linalg | `outer`, `cross`, `vecdot` (same-dtype; layout rules under Divergences), `matmul`/`matmul_uninit` (driver chain: cuBLASLt, `cublasGemmEx`, classic cuBLAS, tiled kernel, naive kernel with a runtime-rank fallback for arbitrary batch rank; `f32`/`f64`/`c32`/`c64`/`f16`/`bf16` on the cuBLAS drivers, everything else on the naive kernel; compute policies as per-output rules in the flags or per call through `TensorCudaMatMulAPI`), `tensordot` (view-only tier), `tril`/`triu`, `pack_tri`/`unpack_tri` (every supported dtype; unpack is the CPU `ComplexFloat` set), and the `rt::linalg` entries `solve_triangular`, `cholesky`, `cho_factor`, `cho_solve`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `lu`, `lu_factor`, `lu_solve`, `solve_general`, `solve_symmetric`, `ldl`, `matrix_power`, `det`, `slogdet`, `inv`, `qr`, `svd`, `svdvals`, `pinv`, `matrix_rank`, `lstsq`, `vector_norm`, `matrix_norm` (`f32`/`f64`/`c32`/`c64`; cuBLAS `trsm`, cuSOLVER `potrf`/`syevd`/`sygvd`/`geev`/`getrf`/`getri`/`gesv`/`sytrf`/`sysv`/`geqrf`/`orgqr`/`gesvd`, every driver call resolving the same `compute_fallback` rules as matmul; failure policy below; the norms take a real part; `lstsq` is a normal-range composite of thin `gesvd` + matmul, not a vendor `gelsd`: see the linalg docs for its contract and exclusions) |
//! | compute policy | `compute_mode`: the `OutputType` / `ComputePolicy` / `ComputeMode` / `ComputeRule` vocabulary and `compute_fallback`, read by the GEMM routes, `trsm`, the cuSOLVER drivers and the cuTENSOR contractions alike; `WorkspacePolicy` / `WorkspaceOom`; `DeviceCuda::compute_capabilities()` reports what each family's gate admits on this device before anything runs |
//! | indexing | `index_select`, `index_put` (the last occurrence in a host `indices` list wins on duplicates), `take_along_axis`, `put_along_axis`, `array_index` (integer and boolean-mask indexers), `array_index_assign` (including `mask_assign`), `mask_select`, `mask_fill` and `nonzero`; see *Indexing and searching* for order, dtype and accepted-cost details |
//! | sorting | `sort`/`argsort` along any axis for the 17 `CudaSortCmp` dtypes (bool, ten integer types through 64 bits, `f32`/`f64`, `f16`/`bf16`, `c32`/`c64`); see *Sorting* for ordering, layouts, validation, streams and accepted costs |
//! | searching | `searchsorted` with host `sorter` over the same 17 `CudaSortCmp` dtypes and any `x2` shape/layout; see *Searching* for ordering, layouts, validation, streams and accepted costs |
//! | set | `unique_*` and `isin` over the same 17 `CudaSortCmp` dtypes and any valid layouts (isin treats `x2` as a flat set with no operand broadcasting); see *Set operations* for ordering, value/NaN semantics, layouts, validation, streams, accepted costs and counts |
//! | cuTENSOR | `cutensor_wrap` (CUDA >= 12.0 pins): contraction (incl. trinary), reduction, permutation, elementwise binary/trinary — RAII descriptors and plans plus one-shot entries over raw `cudarc` enums; the machine layer under the einsum/tensordot entries, no device traits; `libcutensor` is dlopened at first use |
//! | cuTENSOR einsum | `einsum` (CUDA >= 12.0 pins): `einsum[_f]` / `einsum_with_output[_f]` / `einsum_from` and `tensordot[_f]` / `tensordot_with_output[_f]` over the cuTENSOR engine — `opt-einsum-path` contraction paths, diagonal / broadcast operand views, a per-ordinal plan cache, compute policies from the `compute_fallback` rules, and the `trace_einsum` flag; no fallback engine, so both entries decline by name without `libcutensor` |
//!
//! Standard `eig`/`eigvals` require CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer:
//! the generic `Xgeev` route is resolved from the loaded library at run time and
//! declines by name when its symbol is absent. The default build probes the
//! loaded library; a `dynamic-linking` build links the declarations only under a
//! CUDA 12.8+ cudarc pin (12.6 GA predates `Xgeev`). Their declared
//! mixed-representation exception keeps real A real, accepts the vendor's complex
//! W and real pair-packed VR, and expands VR into complex columns on the device
//! with info-guarded write-back.
//!
//! `eig`/`eigvals` add no host finite check, no host `info` read-back and no host
//! synchronization by default (CuPy-style). Measured on CUDA 13.4, Xgeev returned
//! normally with `info = 0` for NaN/Inf inputs and passed them through to the
//! outputs, so the poison/raise contract is not a nonfinite guarantee;
//! `linalg_check_info` opts into the read-back.
//!
//! **Absent, and why** — these are deliberate, not pending:
//!
//! - `sort_custom`/`argsort_custom` (`OpSortCustomAPI`): a host closure cannot cross into a kernel,
//!   so the custom-comparator overloads are compile-time absent on CUDA/HIP (the CPU devices keep
//!   them as the complex/user-defined escape hatch). The built-in `sort`/`argsort` device traits
//!   sort complex directly with the CPU `ExtSortCmp` rules, while the public wrappers keep
//!   declining complex dtypes.
//! - `nonzero` with custom `ExtZero` predicates, and `i128`/`u128` indexing: outside the CUDA dtype
//!   set; `nonzero` covers `CudaDType + CudaEqCmp`.
//! - the `rt::linalg` surface beyond the twenty-six entries above (`schur`, the matrix functions):
//!   not translated yet. Most have a cuSOLVER routine (generalized `ggev` remains absent); cuSOLVER
//!   has no Schur form. `lstsq` is served as a normal-range composite of thin `gesvd` + matmul
//!   rather than a vendor `gelsd` driver; its contract, exclusions and failure behavior are in the
//!   linalg docs.
//! - the norms serve complex input (their L2 fold and their `abs` reduce into the operand's real
//!   part), and the complex folds themselves are `sum`/`prod`/`mean`/`l2_norm`/`var`/`std` — the
//!   pair fold accumulates `|x|²` in the same pair as `Σx`, so its output is the operand's real
//!   part; `min`/`max` cover real and integer operands, `all`/`any` cover bool, and `count_nonzero`
//!   also covers half and complex operands.
//! - `allclose`: `allclose_axes` is `unimplemented!()` on the CPU devices too.
//! - `mapv` and the `Op_Mut*_Ref*` closure traits: a host closure cannot cross into a kernel, so
//!   these are unimplementable on any accelerator rather than missing here.
//!
//! # Numerics: what is guaranteed, and what is not
//!
//! A GPU backend owes the reader an answer to "will this match the CPU device?", and the honest
//! answer has three tiers rather than one.
//!
//! **Bit-identical: elementwise arithmetic and comparisons.** One IEEE operation per element, in
//! the same order, so `a * b` produces the same bits on every element whatever the device.
//!
//! **Deterministic, differently ordered: reductions.** A shuffle tree adds in a different order
//! than a left-to-right loop, and float addition is not associative. Two things follow, and the
//! second is the one worth stating:
//!
//! - The difference is *bounded*, not random. No kernel here uses an atomic, and the plan
//!   (`kernels::reduce_plan`) is a deterministic function of shape, strides, the device's default
//!   order and the per-ordinal tuning attributes (SM count, resident threads per SM and L2 size),
//!   all cached once per ordinal. Two devices running the same plan produce **the same bits** — a
//!   stronger promise than "reproducible on this machine". Devices in different wave classes may
//!   choose different split targets, and hence different summation trees.
//! - Bit-identity with the CPU is *not worth buying*. It would mean one lane per output and a
//!   serial walk over the contraction: the kernel's entire reason to exist, surrendered for a
//!   discrepancy at the level of ordinary summation error. The trade is deliberate. What a caller
//!   gets instead is a result that is stable across runs and across devices of the same capability.
//!   Integer `sum`/`prod` are the exception to tolerance comparisons: unsigned modular arithmetic
//!   makes every tree order exact, and overflow wraps on CUDA in every build profile.
//!
//! Cumulative scans keep the existing grouped Hillis–Steele/warp/chunk arithmetic. Floating scan
//! parity is therefore tolerance-based rather than a fixed CPU left-to-right order; integer scans
//! are exact modulo their output width in every build profile.
//!
//! Half and bfloat16 `vecdot` accumulates in the output type itself (`f16`/`bf16`), as the CPU
//! devices do, with the shuffle-tree order above; the CPU serial device uses an eight-way unrolled
//! fold on contiguous contractions (sequentially on strided paths), so the results can differ by
//! half-precision rounding. The half `matmul` and cuTENSOR `einsum` paths apply `f32` opmath
//! instead (accumulate in `f32` and round at the store).
//!
//! FMA contraction belongs to this tier too. `-fmad=true` is NVRTC's **default**, so `l2_norm`,
//! `var` and `vecdot` may compute `fma(x, x, a)` where the CPU computes `fl(a + fl(x * x))` — one
//! rounding instead of two. `RSTSR_CUDA_STRICT_FP=1` disables it at a throughput cost; the tree
//! order stays different either way, so it narrows the gap rather than closing it.
//!
//! **Different implementation: transcendentals.** `sinf`/`expf`/`pow` are NVIDIA's implementations
//! of the same mathematical function — accurate to the last ulp, by a different route than Rust's
//! libm. No flag makes them bit-identical, and nothing here pretends otherwise.
//!
//! The practical rule: compare floating-point results against the CPU with a **tolerance**, not a
//! bitwise `==`. Most tests use `assert_close` (`ATOL 1e-9`); a few integer/bit-pattern tests are
//! exact by construction. Reproducibility *across runs* is guaranteed; identity *with the CPU* is
//! not, and buying it would cost the kernel.
//!
//! # Unraveled arg reductions
//!
//! `unraveled_argmin`/`unraveled_argmax` return coordinates instead of a flat index. Their
//! `_all`/all-element forms return the host coordinate `D` in ascending input-axis order (one
//! scalar read-back). Their `_axes`/`_with_args` forms return `Vec<Tensor<usize, B, IxD>>` — one
//! dense `usize` coordinate tensor per normalized reduced axis in **caller order**, all sharing
//! the raveled `arg*_axes` output layout (shape/stride/offset, with `keepdims` applied by the
//! wrapper). No axis sorting is performed, so ties and NaN handling stay in the CPU's caller-order
//! convention.
//!
//! - **Accepted layouts.** Any valid rank layout is accepted: one or several reduced axes, C/F
//!   order, transposed, gapped, negative-stride, nonzero-offset and stride-0 broadcast. The planner
//!   preserves the caller-order C-order ravel index by folding only an arithmetic-progression
//!   suffix into the inner run and mapping the prefix, so `to_contig` is no longer required for
//!   F-order full reductions or unsorted axes. A shape whose reduced-outer or kept axes exceed the
//!   32-axis by-value map limit is refused (`UnImplemented`).
//! - **Ties and NaN.** Ties resolve to the first occurrence in caller-order row-major traversal;
//!   NaN handling is the plain policy (a leading NaN wins, a later NaN is ignored, all-NaN yields
//!   0). There is no unraveled `nanargmin`/`nanargmax` row.
//! - **Edges.** `None` and `_with_args(())` reduce all axes; explicit empty axes (`_axes([])`,
//!   `_axes(())`, `_with_args(([], _))`) reduce nothing and return an empty `Vec` (the result shape
//!   is not represented). A 0-D input returns the empty coordinate `D` from `_all` and an empty
//!   `Vec` from all-axes tensor forms; an explicit axis on 0-D is `AxisError`. Empty kept axes with
//!   nonempty reduced axes return one empty tensor per reduced axis; an empty reduced axis raises
//!   `InvalidLayout` with the CPU reason phrase.
//! - **Accepted costs (no performance claims).** `k = 1` reuses the raveled index buffer directly
//!   (no extra kernel). `k > 1` allocates the `k` output buffers and launches one
//!   coordinate-decomposition kernel (one thread per output, with a tiny pointer-table and shape
//!   upload); there is no output-sized D2H read-back and no host synchronization on the result.
//!   `_all` keeps one scalar read-back. Scratch tables stay alive through enqueue and
//!   foreign-stream inputs are ordered before the launch.
//!
//! # Indexing and searching
//!
//! `index_select`, `index_put`, `take_along_axis`, `put_along_axis`, `array_index` (integer and
//! boolean-mask indexers), `array_index_assign` (with tensor-level `mask_assign`), `mask_select`,
//! `mask_fill` and `nonzero` run over the shared `adv_index_ops` module; `searchsorted` is
//! covered in *Searching* below, and `isin` in *Set operations* below.
//!
//! **Ordering and shape rules.**
//!
//! - `nonzero` returns one coordinate tensor per dimension in the device default order;
//!   `mask_select` visits the mask in that order and writes the canonical device-order layout
//!   (`out[j, ...]` for selected block `j`). `array_index` reads indexers and visits broadcast
//!   dimensions in the device default order: when its integer index arrays stay together, the
//!   values are order-independent and only the result arrangement follows the default order.
//! - `array_index_assign` keeps the device-order last-write-wins rule for duplicate destinations
//!   (parallel over base positions, serial over broadcast positions per base); `mask_assign`
//!   inherits the mask's `nonzero` visit order.
//! - `index_put` allows repeated indices and keeps the **last occurrence in the host `indices`
//!   list**, independent of the device default order.
//! - `take_along_axis` broadcasts the non-axis extents of the tensor and indices (0-vs-1 -> 0) and
//!   is order-independent in shape and values; its output is allocated contiguously in the device
//!   default order. `put_along_axis` requires indices to match the destination exactly outside
//!   `axis`; duplicate targets visit the axis in ascending order, so the **last occurrence along
//!   the axis** wins in either device order. Lower-rank `values` align trailing under `RowMajor`
//!   and leading under `ColMajor` (see the tensor-level notice).
//! - `take_along_axis`/`put_along_axis` resolve the host index tensor once (whole-buffer readback,
//!   one allocation-stream sync) and validate range before uploading resolved indices; direct trait
//!   callers pass already-resolved indices (range is a documented precondition) and may use
//!   arbitrary injective output/destination layouts. Both skip device work for empty selections
//!   after structural/offset checks; direct take skips source/index bounds when empty.
//! - Array-valued assignment and `index_put` require the post-broadcast value shape to equal the
//!   selection shape; `mask_fill` rejects a broadcasted destination, and array-valued `mask_assign`
//!   declines a 0-d mask (`UnImplemented`).
//!
//! **Dtypes and copies.** `nonzero` covers `CudaDType + CudaEqCmp` (bool, integer, float,
//! half/bfloat16 and complex). `index_select`, the mask family and fancy gather cover
//! `CudaDType`; `index_put`, `put_along_axis` and fancy scatter additionally require
//! `DTypeCastAPI<TC>` for the value. Same-dtype stores are raw and keep exact bits (NaN payloads,
//! signed zero, subnormals); mixed-dtype stores use the C conversion noted under *Divergences* and
//! the shared tests cover in-range finite casts only (complex-to-real casts remain absent).
//! Half/bfloat16 `nonzero` compares through float and includes subnormal probes in the hardware
//! suites as measured evidence, not a portable FTZ guarantee. Custom `ExtZero` predicates and
//! `i128`/`u128` are outside the CUDA dtype set.
//!
//! **Accepted costs (no performance claims).** Device index tensors are resolved through device
//! storage before the launch (`take_along_axis`/`put_along_axis` read the whole index buffer back
//! once, then upload the resolved vector for a nonempty selection; `array_index` path resolves
//! element by element); host index lists skip that read-back.
//! Boolean index masks run the `nonzero` count/fill path, and a borrowed mask passed to
//! array-valued assignment is materialized once. `nonzero` pays one count read-back and
//! count/scan/emit launches (its fill reruns the count); tensor-level `mask_select` repeats the
//! count before its own count/scan/emit launch. `mask_fill` is one elementwise launch.
//! `array_index` runs one thread per output element; `array_index_assign` runs one thread per base
//! position and visits broadcast positions serially; `mask_select` emits each selected trailing
//! block's elements serially (`dm < da`, `B > 1`). `index_put` pays an `O(n log n)` host winner
//! plan and pair-table upload per nonempty call; `index_select` uploads its host index vector.
//! `take_along_axis` runs one thread per output element and `put_along_axis` one thread per rest
//! position with the indexed axis visited serially; both pay a whole-index readback plus a resolved
//! upload per nonempty call.
//! These are correctness-first choices, not throughput claims.
//!
//! No indexing kernel uses atomics: compaction uses deterministic count/scan/emit launches,
//! `array_index_assign` resolves duplicate destinations by serial per-base visit order,
//! `index_put` resolves them in the host winner table before launch, and `put_along_axis` keeps
//! last-along-axis winners by its serial axis loop.
//!
//! Stream guards and ordering for these kernels follow the shared execution model: foreign-stream
//! inputs are ordered before the launch, output ownership is recorded, and scratch/pair tables stay
//! alive through enqueue; the shared `test_indexing` hardware suite exercises both foreign
//! directions. The along-axis index readback runs on the index storage's allocation stream and
//! synchronizes it; the original index buffer is not ordered to the execution stream, so a raw
//! foreign-stream producer must order it before the call.
//!
//! # Sorting
//!
//! `sort` and `argsort` run along any axis for the 17 `CudaSortCmp` dtypes: `bool`, the ten signed
//! and unsigned integer types through 64 bits (`i8`/`i16`/`i32`/`i64`/`isize`,
//! `u8`/`u16`/`u32`/`u64`/`usize`), `f32`/`f64`, `f16`/`bf16`, and `Complex<f32>`/`Complex<f64>`.
//! `i128`/`u128` and user types are compile-time absent (not a runtime refusal); `i64`/`isize` and
//! `u64`/`usize` share their C names and produce identical keys and values.
//!
//! **Ordering.** A line is sorted as `(value, logical_axis_position)` pairs in the CPU pair order.
//! Ascending compares values by the exact CPU `ExtSortCmp::ext_total_cmp` order and breaks ties by
//! logical axis position ascending; descending treats `ext_is_nan` values as a class after every
//! non-NaN value (NaN-vs-NaN ties by position) and flips the value comparator only for non-NaN
//! pairs. Compared with NumPy, the whole order is the CPU `ExtSortCmp` order (NaN last in both
//! directions), and equal values (`-0.0`/`0.0`, duplicate integers, NaN pairs) keep the input
//! (logical) order and raw bits, independent of input strides. Infinities and subnormals are
//! ordinary values. Half/bfloat16 compare via exact float promotion and the raw input bits are
//! copied; no canonicalization or flush is applied. `argsort` returns `usize` axis-local positions
//! (a permutation of `0..axis_size`); gathering the input along `axis` with them reproduces
//! `sort`. The sort is always stable; `stable = false` is accepted and ignored.
//!
//! The public `sort`/`argsort` wrappers keep declining complex dtypes with `UnImplemented`, as on
//! the CPU. Direct device-trait calls (`OpSortAPI`/`OpArgSortAPI`) do sort complex values, using
//! the exact CPU `ExtSortCmp` branches (part-wise lexicographic, NaN components after finite ones,
//! every NaN-bearing value after every finite value) and the same descending/pair rules; ties keep
//! input order. On the measured hardware, both qNaN and signaling-NaN payloads and signs survive
//! the sort bit-for-bit (`entry_develop::test_sorting` probes them); that is measured behavior,
//! not a portable guarantee against a future toolkit's FTZ/canonicalization.
//!
//! **Input, output and empty.** Any valid rank >= 1 layout is accepted: C/F order, transposed,
//! negative-stride, nonzero-offset, gapped, and stride-0 broadcast (including along the sorted
//! axis), with no host copy or contiguity precondition. The output is a fresh buffer of the input
//! shape with layout `shape.new_contig(None, device.default_order())` and offset 0, for both
//! `sort` and `argsort`, independent of input strides; every output element is written exactly
//! once. A zero-size shape allocates one zero-length output buffer in that layout (all-zero
//! strides) and launches nothing: no scratch, no guards, no kernel. `argsort` on an empty input
//! returns a zero-length `usize` buffer.
//!
//! **Validation (direct calls).** The order is:
//!
//! 1. `axis` as an unsigned index without signed wrapping (`AxisError`; an `axis` above
//!    `isize::MAX` is reported as `isize::MAX` in the error payload rather than folded to the last
//!    axis).
//! 2. shape/stride length equality and shape size: any zero dimension gives size 0; otherwise the
//!    checked product must fit `isize::MAX` (`InvalidLayout`). Only for nonempty inputs,
//!    `check_strides(true)` then rejects overlapping strides and non-representable extents
//!    (`InvalidLayout`; broadcast strides are accepted).
//! 3. input offset: `offset > buffer.len()` is `InvalidLayout`, always (including empty inputs).
//! 4. empty inputs return after allocating the zero-length output.
//! 5. nonempty bounds: a checked `i128` address range rejects a negative minimum
//!    (`ValueOutOfRange`), an extent outside `isize`, and `upper > buffer.len()` (`InvalidLayout`).
//! 6. geometry and long-tier scratch size; 7. output and scratch allocation; 8. input ordering and
//!    launch.
//!
//! The zero-dim/checked-product checks precede `check_strides` because `Layout::size()` is an
//! unchecked product and would wrap for shapes such as `[usize::MAX, 2, 0]`; a direct call accepts
//! such a shape as empty without panic and skips `check_strides` and bounds checks.
//! Backend-originated messages are prefixed `"{backend} {op}: ..."`; `AxisError`, the shared
//! `ValueOutOfRange` pattern and `check_strides` keep their shared shapes. The wrapper additionally
//! validates the signed axis and declines complex before the device call.
//!
//! **Kernel and accepted costs.** One block handles one line; `grid = min(n_lines, 65535)` and
//! lines beyond the grid stride by `gridDim.x`; the block is 256 threads. The short tier
//! (`axis_size <= 512`) pads to the next power of two in a static shared-memory tile (<= 512
//! `(key, position)` pairs; zero keys and sentinel position `axis_size` for padding) and runs a
//! bitonic sort with no warp-shuffle or 32-lane assumptions. The long tier (axis size > 512)
//! bitonic-sorts <= 512-element chunks, writes them to device scratch, and runs bottom-up
//! merge-path passes with run width `w = 512, 1024, ...`; its scratch is `2 * n_total` keys
//! (input dtype) plus `2 * n_total` `u64` positions, `2 * n_total * (size_of::<T>() + 8)` bytes,
//! allocated only for the long tier. A merge pass at width `w` performs `O(n_total log w)` pair
//! comparisons and `O(n_total)` key/position moves; with `ceil(log2(axis_size / 512))` passes the
//! long tier totals `O(axis_size log^2 axis_size)` comparisons per line, matching the short
//! bitonic tier. Both tiers write each output element once. The long tier is correctness-first,
//! not a throughput claim. No kernel uses atomics, CUB/Thrust, dynamic shared memory, PTX or a
//! host fallback; no operand data is copied and no host synchronization is issued (only the packed
//! rest-layout metadata — shape, strides and offsets — is uploaded as kernel arguments).
//! Output/scratch allocations and the launch are issued on the execution stream; a foreign-stream
//! input is ordered through the shared input guard and the output is recorded. Scratch and the
//! packed metadata argument buffer live through enqueue; their logical lifetime ends after the
//! launch, while physical release is backend-defined. With `alloc_trace`, the
//! live-buffer delta is 1 after a short, long or empty call returns and 0 after a validation error;
//! while the launch is in flight, the short tier holds the output plus the packed metadata argument
//! buffer (`24 * (r + 1)` bytes for `r` rest dimensions), and the long tier additionally holds the
//! two scratch buffers.
//!
//! **Tests.** The shared row enables `test_sort`, `test_argsort` (28 cells) and
//! `test_take_along_axis_sort`; `test_sort_custom` stays CPU/Faer-only because custom comparators
//! are host closures. `--lib` has 15 sort unit tests (all 15 C names for sort/argsort rendering,
//! assembled includes/complex/half sources, comparator/is_nan classes, static invariants, dtype
//! aliases, 17-dtype trait instantiation, geometry thresholds and validation helpers) in the
//! measured 444-test lib run (`make_key` takes a `CudaOrdinalObj` GPU context and is covered on
//! hardware; aliases render identical source and entry so they key identically);
//! `entry_develop::test_sorting` covers the 17-dtype matrix, NaN payloads/signs/
//! sNaN, signed zeros, infinities, subnormals, integer extremes, both tiers and grid-stride,
//! arbitrary raw layouts and empty shapes, host validation order/error kinds, direct complex
//! parity, foreign streams with a pending producer, alloc-trace witnesses and the public wrapper
//! surface.
//!
//! # Searching
//!
//! `searchsorted` searches a sorted 1-D `x1` for every element of an arbitrary-shape `x2` and
//! returns `usize` insertion positions with `x2`'s shape. It uses the shared CUDA/HIP
//! implementation (`kernels/search.rs` through the symlinked `kernels` directory and
//! `search_ops.rs` through a file symlink in `rstsr-hip`), over the same 17 `CudaSortCmp` dtypes as
//! sorting: `bool`, the ten signed and unsigned integer types through 64 bits
//! (`i8`/`i16`/`i32`/`i64`/`isize`, `u8`/`u16`/`u32`/`u64`/`usize`), `f32`/`f64`, `f16`/`bf16`, and
//! `Complex<f32>`/`Complex<f64>`. `i128`/`u128` and user types are compile-time absent (no
//! `OpSearchSortedAPI` impl; not a runtime refusal); the CPU devices retain them. `i64`/`isize` and
//! `u64`/`usize` share their C names and render identical kernels. There is no mixed-dtype or
//! promotion impl (`x2` has the same dtype as `x1`), no custom comparator, and no device-sorter
//! form: `sorter` is always host data. Public `searchsorted` admits complex on CUDA/HIP (and the
//! CPU devices), unlike the public `sort`/`argsort` wrappers, which still decline complex; sort
//! complex `x1` through the direct traits or prepare the sorted order yourself, and build a
//! complex `sorter` as a host permutation.
//!
//! **Ordering, sortedness and side.** Comparisons use the exact CPU `ExtSortCmp` order (the same
//! helper the sorting kernels use; there is no separate NaN branch in the bound helper): for real
//! floats all NaN values compare equal and order after every non-NaN value including infinities,
//! `-0.0` and `0.0` compare equal, and subnormals are ordinary values; for complex values every
//! finite value orders before every NaN-bearing value and NaN-bearing values compare part-wise
//! lexicographically with a NaN component after a finite component (NumPy-compatible). `x1` must
//! already be sorted ascending under that order; sortedness is **not** validated, and unsorted
//! `x1` yields unspecified positions (the kernel still reads only the validated address range).
//! `x2` need not be sorted. `'left'` returns the first index `i` with `x1[i] >= v` and `'right'`
//! the first index with `x1[i] > v` (comparisons in the same order; equal values including NaN
//! pairs compare equal). With `sorter`, the searched sequence is `x1[sorter[j]]` and positions
//! index that permuted sequence (NumPy-parity); the host sorter is copied to a device buffer on
//! the execution stream (a blocking upload/sync that still waits for prior work already enqueued
//! on that stream) before the guards are recorded and is released before the call returns. Only
//! the sorter's length (`== n1`) and entry range (`< n1`) are
//! validated, never uniqueness, permutation or sortedness; in-range duplicates are accepted but
//! lie outside the permutation precondition and give unspecified results. The output is positions
//! only, so no value-bit preservation is claimed or required (input bits are never modified).
//!
//! **Inputs, output and empty.** `x1` must be rank 1 but may have positive, negative, stepped or
//! zero (broadcast) strides and any in-range offset. `x2` may have any rank (`D2 = Ix0`, fixed
//! `Ix1`/`Ix2` or `IxD`), any valid strides (transposed, negative, stepped, offset, stride-0
//! broadcast) and any shape; it is read directly through its layout, with no materialization or
//! copy. Inputs are read-only and may alias each other. The output is a fresh buffer with `x2`'s
//! shape, dtype `usize`, offset 0 and layout `shape.new_contig(None, device.default_order())`,
//! independent of `x2`'s strides/offset; every output element is written exactly once. A 0-D `x2`
//! produces a 0-D output with empty stride. An empty `x2` (including huge-empty shapes such as
//! `[usize::MAX, 2, 0]` or `[1usize << 63, 0]`, accepted structurally without multiplying
//! dimensions or running an output bounds check) returns one zero-length output storage and that
//! layout, with no sorter upload, metadata pack, guards or launch; direct callers with empty
//! output still get structural/offset/sorter validation but no nonempty-input overlap/extent/
//! bounds checks (so e.g. a malformed direct `x1` with negative minimum returns `Ok` when nothing
//! is read). An empty `x1` with nonempty `x2` launches the same
//! kernel with `n1 = 0` (no sorter upload is needed for `Some(&[])`) and writes zeros.
//!
//! **Validation (direct calls).** The public wrappers are unchanged: args conversion, same device,
//! sorter length/range, x1 rank. CUDA/HIP direct calls validate on the host, before allocation,
//! upload or launch, in this order:
//!
//! 1. `x1` rank 1 and shape/stride length equality; checked shape size (zero dimensions make the
//!    input empty; otherwise the product must fit `isize::MAX`; `InvalidLayout`, never an unchecked
//!    product).
//! 2. `x2` shape/stride length equality; checked shape size (zero-dim scan).
//! 3. `x1` offset, then `x2` offset, against their buffer lengths (`offset > len` is
//!    `InvalidLayout`, always, including empty layouts).
//! 4. Sorter length and range (`InvalidValue` with the wrapper texts), before the empty-output
//!    early return (so empty `x1`/`x2` still validate a malformed sorter).
//! 5. Empty output: allocate the zero-length output and return (skips nonempty-input
//!    overlap/extent/bounds).
//! 6. Nonempty output: `x1` overlap/extent/bounds when `n1 > 0` (skipped for empty `x1`), then `x2`
//!    overlap/extent/bounds. `check_strides(true)` rejects overlapping nonzero strides and
//!    non-representable extents (stride-0 broadcast is accepted); a checked `i128` address range
//!    rejects a negative minimum (`ValueOutOfRange`, shared pattern), an extent outside `isize` and
//!    `upper > buffer.len()` (`InvalidLayout`). A 0-D `x2` at `offset == len` is rejected by its
//!    `[offset, offset + 1)` range; `offset == len - 1` is valid. The zero-dim/checked-product
//!    checks precede `check_strides` because `Layout::size()` is unchecked and would wrap.
//! 7. Output layout/grid plan and allocation; metadata pack and sorter upload; input ordering and
//!    launch.
//!
//! Backend-originated messages are prefixed `"{backend} searchsorted: ..."` (shape/stride mismatch,
//! shape size overflows, offset, address extent overflow, upper bound); the rank message, sorter
//! messages, shared `check_strides` message and shared `ValueOutOfRange` pattern keep their
//! unprefixed shapes. The CPU direct traits keep the shared kernel's lenient direct-call behavior;
//! public wrappers are uniform. Safe layouts/buffers remain the caller's precondition.
//!
//! **Kernel and accepted costs.** One launch of 256-thread blocks (`BLOCK = 256`),
//! `grid = min(ceil(n2 / 256), 4096)` with a grid-stride loop; one thread per output element does a
//! binary search with `O(log n1)` pure-comparator calls, so `O(n2 log n1)` comparisons total. The
//! bound helper is a pure `rstsr_sort_cmp3` comparator mapping (`left`: `c == -1`; `right`:
//! `c != 1`); `n1 == 0` uses the same kernel (writes 0 without reading `x1`). No shared memory,
//! atomics, CUB/Thrust, PTX or host fallback; no operand data is copied and no sortedness check
//! exists. The kernel reads `x1` through a scalar offset/stride and `x2` through an uploaded
//! `LayoutPack`; for nonempty `x2` with `rank > 0` the pack is `16 * (rank + 1)` bytes uploaded
//! asynchronously on the execution stream (rank-0 `x2` needs no metadata), and a nonempty host
//! `sorter` is uploaded (blocking sync on that stream) when present; both are transient and no
//! longer held after enqueue, while physical release is backend-defined. One fresh output
//! buffer (`n2` elements) is allocated on the execution stream. Foreign-stream inputs are ordered
//! before the launch and output ownership is recorded; the call returns after enqueue with no host
//! readback, and the sorter upload/guards do not wait for foreign producers. No performance claim
//! is made. With `alloc_trace`, the live-buffer delta is 1 after a successful or empty call
//! returns and 0 after a validation error; sorter and metadata transients are no longer held
//! after enqueue.
//!
//! **Tests.** The shared row enables `test_searchsorted` (20 cells: the six NumPy-derived cells —
//! basic, floats/NaN, sorter, return type, n_elements and resetting — plus 14 custom cells
//! covering complex ordering/NaN, real specials, 0-D x2 and scalar offset, default-order output
//! layout, sorter ties/NaN, strided x1, empties, invalid side/sorter, rank and argument forms).
//! `--lib` has 19 searching unit tests (rendered bound helper/comparator/side mapping, complete
//! sources and CNAME classes, aliases, assembled include splicing, fixed entry symbol, grid
//! constants; search_ops shape/offset/bounds matrices, overlap, sorter, plan/grid, output layout,
//! validation order/precedence, the 17-type × dimension trait matrix and static source invariants)
//! in the measured 444-test
//! lib run. `make_key` needs a `CudaOrdinalObj` GPU context; the renderer itself enforces the fixed
//! entry symbol and the keyed load is exercised by every hardware call.
//! `entry_develop::test_searching` (shared with HIP; 8 tests, 9 with `alloc_trace`) covers the
//! public wrapper and argument forms (including nonempty 3-D `x2`), the 17-dtype matrix against the
//! CPU serial oracle (integers, bool, ±inf, ±0, ±subnormals, qNaN sign/payload variants and genuine
//! sNaN for f32/f64/f16/bf16, complex signed zeros and NaN tails), direct
//! `Ix0`/`Ix1`/`Ix2`/`IxD` calls, arbitrary raw x1/x2 layouts (including strided/offset `x1` with a
//! sorter) and both default orders, aliasing, sorter
//! ties/NaN/complex/empty/duplicates, validation order/error kinds/messages and input canaries,
//! huge-empty (including `[1usize << 63, 0]`)/0-D/bounds cells, grid-stride with `n2 = 1,048,577`,
//! foreign streams in both directions with pending producers (with/without sorter, 2-D metadata
//! async, 3 rounds, watchdog) and alloc-trace witnesses.
//!
//! # Set operations
//!
//! `isin` returns a fresh `bool` tensor with `x1`'s shape (offset 0, contiguous in
//! `device.default_order()`): `true` where the corresponding `x1` value equals some value in `x2`,
//! flipped once when `invert` is true. `x1` may have any rank; `x2` may have any shape, rank and
//! layout. There is **no broadcasting** between the operands: `x2`'s shape is ignored and the
//! output shape always comes from `x1`. Both operands are read-only, may alias each other, and
//! are not materialized except for `x2`.
//!
//! **Values and dtypes.** The supported dtypes are the 17 `CudaSortCmp` types (`bool`, the ten
//! signed and unsigned integer types through 64 bits, `f32`/`f64`, `f16`/`bf16`, `c32`/`c64`);
//! `i128`/`u128`, custom types, mixed dtypes and promotion are compile-time absent (no
//! `OpIsinAPI` impl; not a runtime refusal). Membership is exact value equality: integers and
//! `bool` compare exactly; real values follow IEEE `==` (`-0.0 == 0.0`, subnormals are ordinary
//! values, NaN is unequal to every value including itself, so a NaN key is never a member and a
//! NaN in `x2` matches nothing); complex values compare componentwise, so signed zeros are equal
//! and every NaN-bearing value is unequal to everything, including another NaN-bearing value.
//! `invert` flips the final verdict once (`invert = true` returns the complement); an empty `x2`
//! gives all `false`, or all `true` under `invert`. Half/bf16 behavior is covered by measured
//! hardware tests, not a portable FTZ guarantee. Public `isin`/`isin_f` admit complex (unlike the
//! public `sort`/`argsort` wrappers).
//!
//! **Shapes, empties and layouts.** `x1` and `x2` may have any valid strides (transposed,
//! negative, stepped, offset, stride-0 broadcast) and any in-range offset; 0-D `x1` is one key and
//! 0-D `x2` is a one-value set. An empty `x1` returns one zero-length output buffer with its
//! shape and layout and launches nothing; an empty `x2` with nonempty `x1` returns all `false`
//! (all `true` with `invert`) from one membership launch that reads no input. Huge-empty shapes
//! such as `[usize::MAX, 2, 0]` and `[1usize << 63, 0]` are accepted by CUDA direct calls without
//! multiplying dimensions; the empty-output layout check is skipped because a zero dimension
//! proves the size is zero, while nonempty outputs check the fresh layout against the planned
//! element count.
//!
//! **Route and costs.** `x2` is gathered into a fresh flat `[m]` buffer in device default order
//! through the shared copy helper (`m > 0`), sorted with the shared `sort_axes` when `m > 1`, and
//! probed by one membership launch: a grid-stride binary search using the shared lower-bound
//! helper and comparator equality. The read set and launch count are: `n1 == 0` → no launch and no
//! reads; `n1 > 0, m == 0` → one launch, no gather/sort/guards/metadata; `n1 > 0, m == 1` → gather
//! plus membership (two launches); `n1 > 0, m > 1` → gather, sort and membership (three launches).
//! `x1` is never materialized: it is addressed through `LayoutPack` metadata (`16 * (rank + 1)`
//! bytes, uploaded asynchronously when `n1 > 0`, `m > 0` and `rank > 0`; 0-D uses the offset
//! shortcut). `x2` duplicates are sorted, not deduplicated. The single membership launch uses
//! `BLOCK = 256`, at most 4096 blocks and a grid-stride loop, with `O(log m)` comparator calls per
//! output (`O(n1 log m)` total); the gather is `O(m)`, and the sort adds the shared short/long-tier
//! costs (`O(m log^2 m)` comparisons; long tier also holds `2m` keys and `2m` `u64` positions).
//! No kernel uses atomics, CUB/Thrust, shared memory, PTX, cooperative groups or a host fallback;
//! there is no host readback, blocking transfer or host synchronization. These are
//! correctness-first costs, not a throughput claim.
//!
//! **Validation and streams.** The public wrappers keep their unchanged contract (argument
//! conversion and same-device check, then the device trait). CUDA/HIP direct calls validate on
//! the host before any allocation, gather, upload or launch: `x1` structural shape/stride length
//! and checked size, `x2` structural checks, `x1` offset then `x2` offset; for empty `x1` they
//! return after structural and offset checks, skipping overlap, extent and bounds for both
//! operands; otherwise `x1` overlap/extent/bounds are always checked (even for empty `x2`), and
//! `x2` checks run only when `x2` is nonempty. Backend messages are prefixed
//! `"{backend} isin x1: ..."` / `"... isin x2: ..."`; shared overlap and negative-minimum messages
//! keep their unprefixed shapes. A valid layout whose allocation cannot succeed (for example a
//! huge broadcast view) fails in the allocator rather than as `InvalidLayout`: checked buffer
//! byte-size overflow and CUDA out-of-memory map to `MemoryError`, while other driver allocation
//! failures may surface as `DeviceError`; the CPU direct traits keep their lenient behavior. On
//! the execution stream, a nonempty `x2` is ordered
//! before the gather, and nonempty `x1` is ordered before the membership launch; unread operands
//! (`m == 0` or `n1 == 0`) are not guarded. Transient gather, sorted storage, metadata and guard
//! events stay alive through their enqueue; their logical lifetime ends when the call returns,
//! while physical release is backend-defined. `alloc_trace` reports one live output buffer after
//! a returned call (zero after validation errors).
//!
//! **Tests.** The shared row enables `test_isin` (16 cells: the four NumPy-derived basic, invert,
//! boolean and errors cells; nine custom cells covering basic/invert, `x1` shape, NaN membership,
//! duplicates in `x2`, special floats, complex membership, layouts and feasible empties, and the
//! dtype sweep; two device-order cells covering the default-order arrangement and output layout
//! under both defaults; and one associated-method cell). `--lib` has 15 `isin` unit tests (kernel
//! rendering and assembled source, aliases, static no-fallback/readback invariants, planner
//! launch counts and guards, output layout/empty handling, validation order/precedence, the
//! 17-dtype × rank trait matrix and decision-model parity) in the measured 444-test lib run.
//! `entry_develop::test_isin` (shared with HIP; 11 tests, 12 with `alloc_trace`) covers the public
//! and associated forms in both default orders, the 17-dtype sweep against the CPU serial oracle,
//! special real values and half/bf16/complex membership, public and raw layouts with aliasing and
//! both orders, size routes and tier boundaries (`m = 0, 1, 2, 511, 512, 513, 1024, 1025, 4097`;
//! `n1 = 1, 255, 256, 257, 512, 4096, 1_048_577`; broadcast `x1`/`x2` at tier boundaries), direct
//! validation errors and precedence with canaries, 0-D/huge-empty/huge-broadcast allocation
//! errors, foreign streams with pending producers (both directions, async metadata, 3 rounds,
//! watchdog) and alloc-trace witnesses/churn.
//!
//! **Unique-family operations (`unique_*`).** `unique_values` and `unique_all` use the shared
//! CUDA/HIP source (`kernels/unique.rs` and `unique_ops.rs`); the tensor wrappers `unique_counts`
//! and `unique_inverse` derive from `unique_all`, so only those two kernels exist. The supported
//! dtypes are the 17 `CudaSortCmp` types (`bool`, the ten signed and unsigned integer types through
//! 64 bits, `f32`/`f64`, `f16`/`bf16`, `c32`/`c64`); `i128`/`u128` and custom `PartialEq` types
//! have no `OpUniqueAPI` impl and are compile-time absent (no runtime fallback). Public
//! `unique_*` admit complex and half/bf16.
//!
//! *Ordering and special values.* For CUDA/HIP, orderable dtypes return ascending `ExtSortCmp`
//! values with stable first-seen ties. NaNs are distinct entries appended after all non-NaN values
//! (including `+inf`) in first-occurrence visit order, preserving raw bits; signed zeros merge
//! keeping the first-seen raw encoding. `f16`/`bf16` are promoted exactly to `f32` for comparison;
//! matching `DeviceCpuSerial`, values are ascending, while `DeviceFaer`/`DeviceOpenBLAS` currently
//! return first-occurrence order for half/bf16 (a pre-existing CPU divergence; half/bf16 coverage
//! is device-only in `entry_develop`, with no shared-row half cells). Complex pairs (`c32`/`c64`)
//! have no ascending order and return the CPU
//! first-occurrence sequence over the device default-order visit sequence: componentwise signed
//! zeros merge first-seen, and NaN-bearing values are unequal to every value including themselves,
//! so each occurrence is distinct. `indices[j]` is the flat visit position of the first occurrence
//! of unique entry `j`; `counts[j]` is its multiplicity; `inverse_indices` maps every input visit
//! position to its unique slot and keeps the input shape. For orderable dtypes the finite
//! ascending sequence is value-defined and order-independent; kept ±0 encoding, NaN tail order,
//! `indices` and NaN/complex inverse slots follow the visit sequence, and complex
//! first-occurrence outputs follow it throughout.
//!
//! *Shapes, layouts and outputs.* Inputs may have any valid rank/layout, including 0-D, empty
//! shapes, transposed, negative-stride, nonzero-offset, stepped and stride-0 broadcast views;
//! inputs are read through their layouts via a gather into flat keys, never copied wholesale to
//! the host. Outputs are fresh default-order contiguous tensors with offset 0: `values`,
//! `indices` and `counts` are 1-D of length `u`, and `inverse_indices` has the input shape.
//! Empty inputs return length-0 outputs and an empty inverse with the input shape. Huge-empty
//! shapes such as `[usize::MAX, 2, 0]` are accepted by direct calls without multiplying
//! dimensions. No kernel uses a host fallback or a host-computed unique result.
//!
//! *Route and accepted costs.* For `n > 0`: (1) gather the visit order into a flat `[n]` key
//! buffer with `copy_same_dtype`; (2) stable argsort the keys with F25's public
//! `OpArgSortAPI::argsort_axes`, whose pair order is `(value, visit_position)`; (3) run the
//! dedicated flags/totals kernel and the shared fixed-grid compaction scan (`grid <= 256`), then
//! read back only the `grid + 1` offsets words (`8 * (grid + 1)` bytes, at most 2056 bytes,
//! independent of `u`) with **one blocking sync** on the execution stream; (4) validate
//! `1 <= u <= n`. Orderable inputs preload the emit kernel and write outputs directly. Complex
//! inputs run a prepass writing only the `O(u)` first-occurrence visit positions, run a second F25
//! argsort on those positions, record `rank[old] = new` by reusing the `first_pos` buffer, release
//! the second-argsort order, preload the final emit, and only then record output guards; the
//! direct final emit writes values/indices/counts at their final first-occurrence slots and writes
//! the `O(n)` inverse directly in final slots (no pre-guard inverse write or remap pass). `n == 0`
//! returns after layout/offset validation with no scratch, readback, sync, guard or launch; `n ==
//! 1` follows the same pipeline as larger inputs. The readback is one bounded D2H transfer, **not**
//! zero-sync or zero-transfer and not output-sized. The blocking sync covers only the
//! gather/argsort/flag/scan prefix: the final direct-emit tail may still be in flight on return, so
//! callers must synchronize the output allocation stream (or execution stream) before reading
//! wrapper outputs or direct outputs. Scratch is `O(n)` for keys and flags plus F25's argsort
//! permutation and long-tier scratch (`2n` keys and `2n` `u64` positions for `n > 512`, whose
//! one-block-per-line long tier is correctness-first), `O(grid)` offset words. Complex adds only
//! `O(u)` prepass/second-argsort scratch (`first_pos` reused as `rank` plus the released
//! second-argsort order; no `values_sorted`/`counts_sorted`) and writes the `O(n)` inverse output
//! directly once; there is no complex `O(n)` scratch. All device buffer allocations, kernel loads,
//! the complex prepass, second argsort and rank build occur before output guards; the scan scratch
//! and `rank` are allocated before guards and released stream-ordered after the final emit.
//! Orderable inputs use 5 device launches and complex inputs use 8 for both `unique_values` and
//! `unique_all` (complex `unique_values` adds one launch over the former 7-launch route; complex
//! `unique_all` keeps its former 8-launch count), with the same single readback and no added host
//! sync. Outputs are `O(u)` for values/indices/counts and `O(n)` for inverse; the derived
//! `unique_counts`/`unique_inverse` wrappers allocate all four output buffers transiently. No
//! zero-allocation claim is made, and these are correctness-first costs, not a throughput claim.
//! No kernel uses atomics,
//! CUB/Thrust/hipCUB, dynamic shared memory, PTX, cooperative groups or a host fallback; the
//! fixed-grid compaction/prefix helper uses static shared memory and warp shuffles.
//!
//! *Validation, ownership and streams.* Direct calls validate on the host before any scratch
//! allocation, launch or output write: (1) shape/stride structure and checked size (`n = 0` on any
//! zero dim; otherwise product `<= isize::MAX`); (2) for `n > 0`, stride overlap/non-representable
//! extents (stride-0 broadcasts accepted); (3) input offset `> buffer length`, also for empty
//! inputs; (4) `n == 0` truncates outputs to zero and returns `0`; (5) for `n > 0`, output
//! capacities in the fixed values, indices, inverse, counts order must each be `>= n`; (6) input
//! address bounds (negative minimum is `ValueOutOfRange`; extent outside `isize` or upper bound
//! beyond the buffer is `InvalidLayout`). Backend-originated messages are prefixed
//! `"cuda unique: ..."`; shared negative-minimum and stride-overlap messages keep their unprefixed
//! shapes. Error kinds: host validation failures are `InvalidLayout` (or `ValueOutOfRange` for a
//! nonempty negative minimum); buffer/allocation failures are `MemoryError`; a readback count
//! outside `1..=n` is `DeviceError` (`cuda unique: device returned unique count {u} for nonempty
//! input of size {n}`), and a readback word-count mismatch is `DeviceError` (`cuda unique: readback
//! returned {got} offsets, expected {expected}`); driver/launch/readback failures map through the
//! existing device error mapping, and no unique validation path panics or returns
//! `UnImplemented`/`AxisError`/`InvalidValue`. Offset errors take precedence over capacity
//! shortfalls, capacities over input address bounds; for `n == 0` only structural/offset checks
//! apply, so zero-length outputs never fail a capacity check; a huge-empty shape within the buffer
//! and offset passes. Direct callers must supply non-aliasing buffers (no output overlaps the input
//! or another output). Host validation errors, readback failures, an invalid readback `u`, and any
//! allocation, kernel-load, complex prepass/second-argsort/rank or other failure before output
//! guards are recorded leave outputs unwritten, truncate nothing, and record no guards. Once an
//! output guard has been recorded (for `n > 0`, after the readback/`u` validation and all
//! precomputation/kernel loading, immediately before the first output write), a later failure —
//! including the final emit launch, output-guard recording or output ordering — may leave outputs
//! unwritten or partially written, may already have recorded guards, and does not truncate outputs;
//! direct callers must treat output contents as unspecified on any error after readback. Wrapper
//! callers receive an error and no returned outputs. Input ordering is helper-owned (the gather
//! records it); output guards are recorded only for `n > 0`, after the readback/`u` validation and
//! complex precompute/kernel preload, and immediately before the final write. A pending producer on
//! an input stream delays the count readback; a pending producer on a foreign output stream never
//! blocks the call and only delays that output stream when the caller later reads or synchronizes
//! it. Wrapper outputs and scratch are allocated on the execution stream; direct outputs are
//! caller-owned and may live on another stream; the call no longer holds scratch after enqueue,
//! and physical release is backend-defined, with the pre-guard-allocated final-source scratch
//! released only after the final emit is enqueued. With
//! `alloc_trace`, a returned wrapper call
//! keeps 1/2/2/4 output buffers live for
//! `unique_values`/`unique_counts`/`unique_inverse`/`unique_all` (including empty inputs), and an
//! error leaves the baseline live count.
//!
//! *Tests.* The shared row enables `test_unique` (27 cells; the 43 tests of the core set module are
//! the 16 `test_isin` cells plus these 27). `entry_develop::test_unique` (shared with HIP; 18
//! tests, 19 with `alloc_trace`) covers the public/associated/tuple forms, the 17-dtype sweep
//! against the CPU serial oracle, orderable special bits, cross-order NaN/±0 slots, complex
//! first-occurrence and specials, arbitrary layouts, 0-D/empty/huge-empty, direct
//! validation/canaries/truncation, compaction and long-sort tier boundaries, roundtrip consistency,
//! foreign/pending streams and alloc-trace witnesses. `--lib` adds 17 unique unit tests (11
//! `unique_ops` + 6 kernel rendering/plan tests) in the measured 444-test lib run.
//! `test_set_custom` remains CPU-only (`i128`/`u128` and custom `PartialEq`).
//!
//! # Linalg: failure reporting
//!
//! Linalg entries normally return after enqueueing their work. The cuSOLVER eigensolver calls
//! block the host themselves (their workspace query does not; see `cusolver_wrap/doc.md`), and
//! the driver adds no host `info` read-back or extra synchronization by default.
//!
//! On CUDA, a `sysv`/`hesv` solve with a right-hand side also drains its execution stream before
//! `Xsytrs`/`Xhetrs` and the legacy stream afterward on either outcome. The first orders the pivot
//! producer; the second is an explicit sanitizer-ordering barrier. Neither CUDA drain reads
//! `info`.
//! A matrix that fails (a Cholesky factorization of a matrix that is not
//! positive definite) is NaN-filled by a kernel that runs right after the library call, and the
//! first failure since the previous query is recorded in that stream's poison slot. Numerical
//! failures do not raise by default: read the record with `linalg::poisoned_f(&device)` (a
//! synchronizing failure-query read; it
//! clears the record), or set the `linalg_check_info` flag for the CPU behaviour instead — the
//! `info` value is read back and the call raises `InvalidValue`, at the price of one read-back per
//! output. For the eigensolver calls that block the host, that read-back adds no wait.
//!
//! # Running the tests
//!
//! ```text
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --lib            # no device needed
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_linalg_cuda  # the shared linalg conformance files of the entries, on CUDA
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_linalg  # builders and entries on hardware: failure contract, ownership
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_kernels
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_isin
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_unique
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_matmul_tiled
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_matmul_naive
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_matmul_policy
//! CUDARC_CUDA_VERSION=12060 cargo bench -p rstsr-cuda --bench bench_matmul   # timing per triple, shape, driver
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_pinned
//! CUDARC_CUDA_VERSION=12060 cargo test -p rstsr-cuda --test entry_develop test_cutensor_wrap  # needs a libcutensor.so on LD_LIBRARY_PATH; prints the cuTENSOR version it ran against
//! CUDARC_CUDA_VERSION=12060 cargo bench -p rstsr-cuda --bench bench_cutensor   # one-shot vs held plan vs cuBLAS chain; CSV + markdown
//! ```
//!
//! `entry_develop` groups the former per-file development targets; a positional filter selects one
//! module (for example `test_kernels`).
//!
//! Without a visible driver every hardware test prints `skipping: no CUDA device visible` and
//! passes, so a green run on a machine without a GPU means *nothing ran*. `--lib` is the half that
//! runs anywhere: the reduction plan, the kernel-token checks, the cuBLAS argument derivation, the
//! matmul driver table and the addressing rules are all pure functions and are tested there.
//!
//! `CUDARC_CUDA_VERSION` (else an explicit `cuda-XXXXX` feature, else `nvcc`) picks the cuBLAS
//! bindings `cudarc` compiles. The matmul drivers ask the **loaded** libraries what they can do:
//! the classic entries take a math mode whenever `libcublas` exports one, and the emulation
//! controls whenever it exports them, so a library older than 12.9 (no math mode) or than 13.0
//! (no fixed-point emulation) makes those policies decline and the chain falls through. Only the
//! `dynamic-linking` feature makes the build's pin the gate, since there the symbols are linked
//! instead of probed. Left unset, the version comes from `nvcc` (13.0 or newer carries
//! everything); `entry_develop::test_matmul_policy` expects whichever was built.
//!
//! `entry_develop::test_matmul_policy` also runs the type-triple layout matrix: every accelerated
//! triple, eight argument shapes (plain, inner dot, the syrk look-alike, batched, transposed,
//! broadcast, stepped), both default orders, on each serving driver alone, on the naive kernel and
//! on the chain.
//!
//! Environment knobs, all read once per process and all kernel-build inputs (op behaviour,
//! including which matmul drivers run, is set through [`flags::CudaRuntimeFlags`] instead):
//!
//! - `RSTSR_CUDA_STRICT_FP=1` compiles with `--fmad=false`, removing FMA contraction from the
//!   kernels that can use it (`l2_norm`, `var`, `vecdot`). See the numerics section above for what
//!   this does and does not recover.
//! - `RSTSR_CUDA_ARCH` selects the generated-kernel target and artifact: unset/`auto` uses the
//!   native `sm_<major><minor>` CUBIN when NVRTC supports it, else compiles `compute_` PTX for
//!   NVRTC's highest supported arch and warns; `cubin` forces the native CUBIN and fails when NVRTC
//!   cannot target the device; `ptx` uses the native `compute_<major><minor>` and lets the driver
//!   JIT it; `sm_XY`/`compute_XY` force an explicit target. A malformed value warns once and falls
//!   back to `auto`. CUBIN is the default because it needs no driver PTX-ISA negotiation; `ptx`
//!   remains the forward-compatible/diagnostic path and still fails on a driver older than the
//!   toolkit's PTX ISA.
//! - `RSTSR_CUDA_LOG=1` (or `true`) prints one diagnostic line at the first generated kernel of
//!   each ordinal: device, raw value, resolved target/artifact, cache directory and NVRTC version.
//!   It is off by default.
//! - `RSTSR_CUDA_CACHE=off` disables the disk cache; `RSTSR_CUDA_CACHE_DIR` relocates it. Entries
//!   are keyed by source, resolved target, options and NVRTC version; artifacts from an older
//!   format or toolkit are left in place, so remove the directory to reclaim that space. Cold
//!   compiles of the same key are not locked: concurrent threads or MPI ranks may compile it twice,
//!   but each writes a temporary file and renames atomically, so the entry stays correct.
//!
//! # The PTX path has a second accept/reject gate
//!
//! NVRTC compiles the generated source to CUBIN for an `sm_` target or to PTX
//! for a `compute_` target; CUBIN is loaded directly, while the **driver**
//! loads PTX and JITs it for the actual device. PTX therefore has a second gate
//! that can refuse code NVRTC accepted; CUBIN has none. Reference case:
//! `max.NaN.f64` is accepted by NVRTC and rejected by one driver's JIT with
//! `CUDA_ERROR_INVALID_PTX`.
//!
//! So "it compiled here" says nothing about the PTX gate, and the failure
//! surfaces at first use, on the user's machine, as a launch error. CUBIN
//! removes that gate for the native device; PTX remains available for
//! forward-compatible targets and for the arch matrix below. A driver older
//! than the toolkit's PTX ISA rejects the PTX with
//! `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`; use the default CUBIN path there.
//!
//! The mitigation is to move the arch flag rather than the code:
//! `RSTSR_CUDA_ARCH=compute_NN cargo test -p rstsr-cuda` exercises the whole
//! suite — hence every kernel it touches — compiled for a different PTX arch,
//! with the disk cache keyed on that arch so the runs do not collide. Four
//! runs on one card cover the four arches that card can host.
//!
//! What this does **not** cover: different driver versions (the PTX JIT is
//! host-side, so that needs a second host), and arches above the card's own
//! (`compute_89`/`compute_90` need those cards). The default run exercises
//! native CUBIN instead of PTX.
//!
//! `scripts/arch-matrix.sh` runs that loop: it derives the arch list from the card, gives each run
//! its own cache directory, and **refuses to report a pass that compiled nothing** — a run served
//! from a stale cache would otherwise look exactly like a successful one.

#![allow(clippy::needless_return)]
// Allow `a % b == 0` instead of `is_multiple_of`, which is only stabilized after rustc 1.89.
#![allow(clippy::manual_is_multiple_of)]

pub mod adv_index_ops;
pub mod arg_ops;
pub mod assignment;
pub(crate) mod backend;
pub mod buffer;
pub mod compute_mode;
pub mod conversion;
pub mod cpu;
pub mod creation;
pub mod cublas_wrap;
pub mod cusolver_wrap;
#[cfg(cutensor_bindings)]
pub mod cutensor_wrap;
pub mod device;
pub mod driver_impl;
pub mod dtype;
#[cfg(cutensor_bindings)]
pub mod einsum;
pub mod error;
pub mod event;
pub mod flags;
pub mod format;
pub mod isin_ops;
pub mod kernel;
pub(crate) mod kernels;
pub mod linalg;
pub mod matmul;
pub mod pinned;
pub mod prelude;
pub mod prelude_dev;

pub(crate) mod kernels_ops;
pub mod operators;
pub mod reduce_ops;
pub mod registry;
pub mod scan_ops;
pub mod search_ops;
pub mod sort_ops;
pub mod stream;
pub mod sync;
pub mod transfer;
pub mod unique_ops;

/// Re-exported driver and NVRTC types, so a crate that depends on this crate
/// can name `cudarc::driver::CudaFunction` at the matching version.
pub use cudarc;

// the build script's own tests run here: `cargo test` does not execute `build.rs` as a target
#[cfg(test)]
#[allow(dead_code)] // `main` and the env/nvcc resolution are the build's, not the tests'
#[path = "../build.rs"]
mod build_script;
