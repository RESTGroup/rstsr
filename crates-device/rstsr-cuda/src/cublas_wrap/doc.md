# cublas_wrap

The cuBLAS machine layer, split out of `stream` (the handle) and `matmul`
(the rest) so that non-GEMM BLAS routines (the linalg `trsm`) share the
per-stream handle without the GEMM driver chain. Every item of the module
is `pub(crate)`, except the scalar trait (a supertrait of the public routine
traits).

## API map

| item | what it is |
|---|---|
| `handle::CublasHandle` | one `cublasHandle_t` per `CudaStreamObj`, created lazily on first use (`CudaStreamObj::cublas`; cudarc's panicking loader wrapped in `catch_unwind`, a missing `libcublas` cached as `None`); `cublasSetStream` is called by cudarc's `CudaBlas::new` at creation; destroyed by cudarc's `Drop` |
| `handle::CublasHandle::{lock, blas, stream}` | the guard held around one library call, the raw `cudarc::cublas::CudaBlas` and the stream the handle was created on — visible inside `cublas_wrap` only: the handle is not thread-safe (whatever cudarc's `Sync` says), and the registry shares one stream, hence one handle, per ordinal |
| `math::{MathMode, with_math_mode}` | `Pedantic`, `TensorOp`, `Tf32TensorOp`, `Fp32EmulatedBf16x9`, `Fp64EmulatedFixedPoint` → `cublasMath_t`; `with_math_mode` locks, saves the handle's mode, sets the asked one, runs the call, restores the saved one |
| `math::{with_compute_scope, reset_workspace}` | one call's compute scope: the mode, emulation strategy, fixed-point controls, mantissa readback pointer and workspace, restored afterwards; `reset_workspace` returns the workspace to the library's default pool with a stream reset |
| `symbols` | the cuBLAS and cuBLASLt entries `cudarc` gates on a CUDA version, probed from the loaded library and cached per symbol, plus the ABI-stable compute types, math modes, strategies, descriptor attributes and version thresholds as raw `u32` / `i32` |
| `scalar::CublasScalar` | `type Atom`: the FFI atom of `f32`, `f64`, `Complex<f32>` (`cuFloatComplex`) and `Complex<f64>` (`cuDoubleComplex`), by pointer casts only. A supertrait of every cuBLAS routine trait, so a routine file names no cudarc complex type |
| `flags::{side, uplo, diag, trans}` | `FlagSide` / `FlagUpLo` / `FlagDiag` / `FlagTrans` → `cublasSideMode_t` / `cublasFillMode_t` / `cublasDiagType_t` / `Result<cublasOperation_t>`; `ConjNoTrans` is `InvalidValue` |
| `error::{status_error, check}` | every status but `CUBLAS_STATUS_SUCCESS` → `DeviceError`, naming the stage; a failure enqueued nothing |

The typed `gemm`, `gemmStridedBatched` and `syrk` entries are the trait
methods of `matmul::drivers::cublas::CublasGemmScalar`, a subtrait of
`CublasScalar`; the Lt/Ex drivers and the compute policies stay in
`matmul`.

## Facts this layer rests on

- The mode and emulation entries are **probed** from the loaded `libcublas` and `libcublasLt`
  (`symbols`): the default build asks the library, so a build pinned to an older CUDA still gets
  the math mode of a 12.9-or-newer library. A missing entry comes back as
  `CUBLAS_STATUS_NOT_SUPPORTED` from `with_math_mode` and as a refusal from `matmul`, before any
  launch. Under the `dynamic-linking` feature the symbols are linked instead of probed, and there
  `build.rs`'s cfgs decide what exists: `cublas_math_mode` from 12.9 on, `cublas_fixedpoint_math`
  from 13.0 on.
- A failed mode get/set comes back as `Ok(status)`: nothing is enqueued, a
  plain refusal. The only `Err` is a `RuntimeError` for a mode, or a call-scoped
  workspace, that could not be put back after the call, which would otherwise
  leak into later calls.
- Every call on the cuBLAS handle goes through `with_compute_scope` (the
  mode-only `with_math_mode` is its twin): the classic `gemm` and `?syrk` with
  a mode and an optional workspace, `cublasGemmEx` with the emulation controls
  and its workspace, and `trsm` with the controls its compute rule names (the
  `gate::blas3_controls` of the linalg compute policy: a math mode for
  `Reduced(Tf32)` and `Pedantic`, the emulation controls and a call-scoped
  workspace for `Emulated`/`Performant`, none for `Effective`). No call leaves
  a mode, a control or an attached workspace behind.
- Measured on this library (`matmul/drivers/syrk.rs`): a `?syrk` under
  `CUBLAS_TF32_TENSOR_OP_MATH` is plain `f32` arithmetic;
  `CUBLAS_TENSOR_OP_MATH` is deprecated.
- The handle mode reaches `?trsm` unevenly, and the vendor decides: on one
  Blackwell card and CUDA 13.4, `Dtrsm`/`Ztrsm` return the fixed-point
  emulated result under `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` while
  `Strsm`/`Ctrsm` honour `CUBLAS_TF32_TENSOR_OP_MATH` only from `N = 1024`
  on. The gate admits an arithmetic policy on the vendor's documented
  capability, and the fit promises the control was set, not the engagement of
  every routine (the linalg compute policy, "Engagement is the vendor's").
- A workspace attached with `cublasSetWorkspace` is call-scoped, not persistent:
  the vendor contract keeps it on every later call of the handle, and only a
  `cublasSetStream` returns the library to its default pool. `with_compute_scope`
  therefore resets the stream after the call (and on every early exit), and
  `reset_workspace` does the same before a cached buffer is freed or replaced.
  Attaching `(NULL, 0)` is never done: it disables the default pool, so the
  routines that need scratch fail to allocate it.
