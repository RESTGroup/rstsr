# cusolver_wrap

The cuSOLVER machine layer, one public module shaped like `cutensor_wrap`.

## API map

| item | what it is |
|---|---|
| `handle::CusolverHandle` | one `cusolverDnHandle_t` per `CudaStreamObj`, created lazily on first use (`stream.rs`'s `cusolver_slot`, the creation wrapped in `catch_unwind` because cudarc's dynamic loader panics on a missing library), `cusolverDnSetStream` at creation, destroyed on drop |
| `handle::CusolverHandle::handle()` | the raw handle for one library call; no lock — the library documents the handle as thread-safe (unlike cuBLAS) |
| `handle::CusolverHandle::workspace()` | the per-handle `WorkspaceCache` |
| `workspace::{WorkspaceCache, WorkspaceKey}` | `(routine, dtype_size, n, lower, math_mode) → bytes`; the sizes are cached per handle, the buffers allocated per call from the driver pool |
| `error::{status_error, check}` | `cusolverStatus_t → Error` (the table in `error.rs`); a failed launch-time validation enqueued nothing |
| `math::{MathMode, set_math_mode, get_math_mode}` | `CUSOLVER_DEFAULT_MATH` only; the emulated modes of CUDA 13 (the `X` API with an emulation strategy) are not carried. The two functions are bound from CUDA 12.9 on (the cfg `cublas_math_mode`) and are no-ops below it; no code of the crate calls them — the builder keys its workspace queries by `MathMode::discriminant()` and leaves the handle at its default |
| `flags::uplo` | `FlagUpLo` → `cublasFillMode_t`, a free function (both types are foreign to the crate) |
| `scalar::CusolverScalar` | `type Atom`: the FFI atom of the four scalars, cudarc's complex pair being declared once per library (another type than cuBLAS's). A supertrait of every cuSOLVER routine trait, so a routine file names no cudarc complex type |

Re-exported at the module root: `check`, `status_error`,
`CusolverHandle`, `CusolverScalar`, `MathMode`, `WorkspaceKey`.

## Facts this layer rests on

- The runtime library inside CUDA 13.2 reports product version 12.2
  (`cusolverGetVersion = 12200`); the soname is `libcusolver.so.12`, and
  cudarc resolves it with `fallback-dynamic-loading` — a missing library fails
  at run time, which the per-stream probe turns into a cached `None`.
- `cublasFillMode_t` conventions: `UPPER ⇒ A = Uᴴ·U`, `LOWER ⇒ A = L·Lᴴ`
  (verified by reconstruction; the complex factorizations are Hermitian).
- `Dpotrf_bufferSize` is a pure host call (0.02–0.15 µs); the legacy `potrf`
  workspace for n = 4096 is 48 f64 elements, the `X` API asks 384 B device +
  0 B host — the cache matters for the general class, not for `potrf`.
- A failed factorization may leave the buffer **unchanged** (the
  exactly-singular case) — the linalg layer's poison kernel is the
  guarantee that a failed slice is NaN (see `linalg::info`).
