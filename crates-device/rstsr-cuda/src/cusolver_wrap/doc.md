# cusolver_wrap

The cuSOLVER machine layer, one public module shaped like `cutensor_wrap`.

## API map

| item | what it is |
|---|---|
| `handle::CusolverHandle` | one `cusolverDnHandle_t` per `CudaStreamObj`, created lazily on first use (`cusolver_slot`, probing wrapped in `catch_unwind` because cudarc's dynamic loader panics on a missing library), `cusolverDnSetStream` at creation, destroyed on drop |
| `handle::CusolverHandle::handle()` | the raw handle for one library call; no lock — the header documents the handle as thread-safe, and the stream object serializes its users |
| `handle::CusolverHandle::workspace()` | the per-handle `WorkspaceCache` |
| `workspace::{WorkspaceCache, WorkspaceKey}` | `(routine, dtype_size, n, math_mode) → bytes`; sizes cached, buffers allocated per call from the driver pool and reused across the slices of one stack on the same stream |
| `error::{status_error, check}` | `cusolverStatus_t → Error` (see the table in `error.rs`); a failed launch-time validation enqueued nothing |
| `math::{MathMode, set_math_mode, get_math_mode}` | `CUSOLVER_DEFAULT_MATH` in wave 1; the CUDA-13 emulated modes are a wave-2 opt-in behind probe P8 |

## Facts this layer rests on

- The runtime library inside CUDA 13.2 reports product version 12.2
  (`cusolverGetVersion = 12200`); the soname is `libcusolver.so.12`, and
  cudarc resolves it with `dynamic-loading` — a missing library fails at run
  time, which the per-stream probe turns into a cached `None`.
- `cublasFillMode_t` conventions: `UPPER ⇒ A = Uᵀ·U`, `LOWER ⇒ A = L·Lᵀ`
  (verified by reconstruction in probe P1).
- `Dpotrf_bufferSize` is a pure host call (0.016–0.15 µs); the legacy
  `potrf` workspace for n = 4096 is 48 f64 elements, the `X` API asks 384 B
  device + 0 B host (probe P8) — the cache matters for the general class,
  not for `potrf`.
- A failed factorization may leave the buffer **unchanged** (the
  exactly-singular case) — the linalg layer's poison kernel is the
  guarantee that a failed slice is NaN (see `linalg::info`).
