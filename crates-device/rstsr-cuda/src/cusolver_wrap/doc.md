# cusolver_wrap

The cuSOLVER machine layer, the `pub(crate)` twin of `cublas_wrap`: every item
of the module is crate-visible but the scalar trait, a supertrait of the
public routine traits.

## API map

| item | what it is |
|---|---|
| `handle::CusolverHandle` | cudarc's `cusolver::safe::DnHandle` plus a mutex, one per `CudaStreamObj`, created lazily on first use (`stream.rs`'s `cusolver_slot`, the creation wrapped in `catch_unwind` because cudarc's dynamic loader panics on a missing library); `cusolverDnSetStream` at creation, destroyed on drop |
| `handle::CusolverHandle::cu()` | the raw handle for one library call; no lock for an ordinary call — the library documents the handle as thread-safe (unlike cuBLAS) |
| `handle::CusolverHandle::lock()` | the mutex over the handle's arithmetic controls (math mode, emulation strategy, mantissa): held across the buffer-size query, the workspace allocation, the compute call and the restore, since two threads setting a mode on one handle would race |
| `math` | `with_compute_scope`: one call's compute scope (`CusolverHandleScope`: math mode, emulation strategy, fixed-point mantissa), applied under the lock and restored before it is released; a missing symbol or a rejected control returns before the call runs |
| `gate` | `cusolver_controls`, the capability gate of one `(output, policy)` pair on the loaded library and the device, and `run_cusolver_with_rules`, the walk over `compute_fallback` every driver call goes through (see the [linalg compute policy](crate::linalg#compute-policy)) |
| `error::{status_error, check}` | `cusolverStatus_t → Error` (the table in `error.rs`); a failed launch-time validation enqueued nothing |
| `flags::uplo` | `FlagUpLo` → `cublasFillMode_t`, a free function (both types are foreign to the crate) |
| `flags::jobz` | `'N'`/`'V'` → `cusolverEigMode_t` (any other char is `InvalidValue`) |
| `flags::itype` | `1`/`2`/`3` → `cusolverEigType_t` (any other integer is `InvalidValue`) |
| `scalar::CusolverScalar` | `type Atom`: the FFI atom of the four scalars, cudarc's complex pair being declared once per library (another type than cuBLAS's). A supertrait of every cuSOLVER routine trait, so a routine file names no cudarc complex type |
| `x_symbol` | `*_available`: the run-time probe of the generic 64-bit (`X`) entries, a `OnceLock<bool>` per routine. In the default mode it asks the loaded library whether the symbol resolves — the build's CUDA feature chooses only which bindings cudarc compiles, so it is neither a ceiling nor a floor; under `dynamic-linking` the symbols are direct-linked and the build feature decides |
| `x_symbol::sygvd_available` | the probe of `cusolverDnXsygvd` (CUDA 13.2): the `Gate` of `route::gate` applies, and the legacy typed `?sygvd` is the fallback arm |
| `x_symbol::geev_available` | the probe of `cusolverDnXgeev` (CUDA 12.6 Update 2, cuSOLVER 11.7, or newer) or `hipsolverDnXgeev` (HIP): the `Gate` applies and there is no legacy fallback |
| `route::gate` | `RSTSR_CUDA_GATE=x`, `generic` or `legacy` pins an arm for tests; unset or `auto` asks the loaded library, an unrecognized value warns and means `auto` |

Re-exported at the module root: `check` and `CusolverHandle`
(crate-visible) and `CusolverScalar` (public).

## Facts this layer rests on

- The runtime library inside CUDA 13.2 reports product version 12.2
  (`cusolverGetVersion = 12200`); the soname is `libcusolver.so.12`, and
  cudarc resolves it with `fallback-dynamic-loading` — a missing library fails
  at run time, which the per-stream probe turns into a cached `None`.
- `cublasFillMode_t` conventions: `UPPER ⇒ A = Uᴴ·U`, `LOWER ⇒ A = L·Lᴴ`
  (the complex factorizations are Hermitian; verified by reconstruction).
- `Dpotrf_bufferSize` is a pure host call (0.02–0.15 µs): the workspace size
  is queried on every call and the buffer allocated from the stream pool (48
  f64 elements for the legacy `potrf` at n = 4096). No cache: a cached key
  once omitted the triangle, and the query takes `uplo` itself.
- Every driver call resolves the device's `compute_fallback` rules (the
  vocabulary and the ordering are the matmul's; the per-family behaviour is
  in the [linalg compute policy](crate::linalg#compute-policy)) and runs the
  call under `with_compute_scope`: the math mode
  (`CUSOLVER_DEFAULT_MATH`, `CUSOLVER_FP32_EMULATED_BF16X9_MATH`,
  `CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH`) and the emulation strategy are
  set under the handle lock and restored after the call. `Effective` touches
  neither. The math-mode entries exist from CUDA 13.1 on and the fixed-point
  mantissa control from 13.2 on; the `cusolver_emulation_math` and
  `cusolver_fixedpoint_mantissa` cfgs the build script sets from the toolkit
  version gate their declarations, and the symbol probes turn a missing entry
  into "this rule does not fit", never into a native call.
- cuSOLVER exposes no mantissa readback, so `Emulated` is declined under
  `verify_compute`; the gate's capability checks are the vendor-documented
  ones (BF16x9: compute capability 10.0/10.3 and libcusolver 12.0.7; fixed
  point: compute capability 8.0 and libcusolver 12.2), and a fitted rule
  promises the control was set, not that every routine computed with it.
- A failed factorization may leave the buffer **unchanged** (the
  exactly-singular case) — the linalg layer's poison kernel is the
  guarantee that a failed slice is NaN (see `linalg::info`).
- The eigensolver calls (`Xsyevd`/`Xsygvd`, and `Xgeev` on the probed runtime) block the host (the
  workspace query does not), and the workspace they need is independent of
  `jobz`, `uplo` and `itype`
  (~4.2 n² elements; `sygvd` has a 2²¹ floor at small n), so the builders
  query it per call and hand the buffer straight to the call — the query
  itself is host-only and accepts null pointers, but a call with a null
  workspace segfaults rather than returning an error.
- The generic non-symmetric eigensolver `Xgeev` arrived in CUDA 12.6 Update 2
  (cuSOLVER 11.7), not in 12.6 GA. The default build probes the loaded library
  for its symbol, so any runtime that exports it is accepted. On HIP the
  probe asks for `hipsolverDnXgeev`; `dynamic-linking` does not link the
  generic entry there (the `cusolver_xgeev` cfg is CUDA-only), so the route
  is unavailable in that build. On CUDA, a
  `dynamic-linking` build supplies the direct-link declarations only from the
  `cusolver_xgeev` cfg, set for a CUDA 12.8+ pin (the first cudarc pin that
  guarantees it). `Xgeev` adds no host finite check, `info` read-back or extra
  synchronization by default; on CUDA 13.4 measured NaN/Inf inputs returned
  with `info = 0` and passed through (see [`crate::linalg`]).
- `syevj`/`sygvj` are bound by cudarc but unused: the entries follow the
  CPU's `evd`/`gvd` drivers. Their `params = NULL` segfaults as well (the
  query accepts it), so a later Jacobi arm needs an RAII `SyevjInfo` per
  call, at the library defaults.
- The generic entries cudarc gates on a CUDA version — the indefinite
  `Xsytrf`/`Xhetrf`/`Xhetrs` family — are declared locally in `x_symbol.rs`;
  their symbols are resolved by name from the loaded library (`OnceLock<bool>`
  per routine, one resolution per process). Without `dynamic-linking` the
  symbol is looked up in the loaded library (`cudarc::cusolver::sys::culib`);
  with it, the `cusolver_x_symbols` cfg set by the build script for a toolkit
  version >= 13.4 supplies the direct-link declarations, and a build below
  13.4 has none. A missing symbol makes the probe false — the caller takes
  its legacy arm, or reports `UnImplemented` where there is none. The other
  generic entries (`Xgetrf`, `Xgesvd`, `Xgeqrf`) use cudarc's own
  declarations, which are not version-gated. The host workspace of an `X`
  call, when the query asks for one, is the page-locked, word-aligned buffer
  in `XWorkspace`; a zero-byte host workspace is a null pointer, so the pin is
  skipped (of the measured routines only `Xgesvd` asks for one). The library
  uses the host workspace during the host phase before the call returns, so it
  may be freed after the return on the tested paths — `Xgesvd` returns with its
  device work still pending (`cudaStreamQuery` reports `cudaErrorNotReady`), so
  a nonzero queried host size is not a host wait. The `*_bufferSize`
  output does not depend on the operand address (the unit test exercises the
  caller pointer, an odd offset and null, and null-vs-live U/VT for the
  `'S'`/`'A'` gesvd jobs), so a row-major arm queries with null where the call
  uses a packed scratch.
