# cusolver_wrap

The cuSOLVER machine layer, the `pub(crate)` twin of `cublas_wrap`: every item
of the module is crate-visible but the scalar trait, a supertrait of the
public routine traits.

## API map

| item | what it is |
|---|---|
| `handle::CusolverHandle` | cudarc's `cusolver::safe::DnHandle`, one per `CudaStreamObj`, created lazily on first use (`stream.rs`'s `cusolver_slot`, the creation wrapped in `catch_unwind` because cudarc's dynamic loader panics on a missing library); `cusolverDnSetStream` at creation, destroyed on drop |
| `handle::CusolverHandle::cu()` | the raw handle for one library call; no lock — the library documents the handle as thread-safe (unlike cuBLAS) |
| `error::{status_error, check}` | `cusolverStatus_t → Error` (the table in `error.rs`); a failed launch-time validation enqueued nothing |
| `flags::uplo` | `FlagUpLo` → `cublasFillMode_t`, a free function (both types are foreign to the crate) |
| `flags::jobz` | `'N'`/`'V'` → `cusolverEigMode_t` (any other char is `InvalidValue`) |
| `flags::itype` | `1`/`2`/`3` → `cusolverEigType_t` (any other integer is `InvalidValue`) |
| `scalar::CusolverScalar` | `type Atom`: the FFI atom of the four scalars, cudarc's complex pair being declared once per library (another type than cuBLAS's). A supertrait of every cuSOLVER routine trait, so a routine file names no cudarc complex type |
| `x_symbol::*_available` | the run-time probe of the generic 64-bit (`X`) entries: a `OnceLock<bool>` per routine. In the default mode it asks the loaded library whether the symbol resolves — the build's CUDA feature chooses only which bindings cudarc compiles, so it is neither a ceiling nor a floor; under `dynamic-linking` the symbols are direct-linked and the build feature decides |
| `route::gate` | `RSTSR_CUDA_GATE=x|generic|legacy` pins an arm for tests; unset or `auto` asks the loaded library, an unrecognized value warns and means `auto` |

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
- The handle stays at `CUSOLVER_DEFAULT_MATH`; no code of the crate sets a
  cuSOLVER math mode. (The emulated modes of CUDA 13 need the `X` API with an
  emulation strategy, which this tier does not use.)
- A failed factorization may leave the buffer **unchanged** (the
  exactly-singular case) — the linalg layer's poison kernel is the
  guarantee that a failed slice is NaN (see `linalg::info`).
- The eigensolver calls block the host (the workspace query does not), and
  the workspace they need is independent of `jobz`, `uplo` and `itype`
  (~4.2 n² elements; `sygvd` has a 2²¹ floor at small n), so the builders
  query it per call and hand the buffer straight to the call — the query
  itself is host-only and accepts null pointers, but a call with a null
  workspace segfaults rather than returning an error.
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
