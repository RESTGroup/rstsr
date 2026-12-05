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
| `handle::CublasHandle::{lock, blas}` | the guard held around one library call and the raw `cudarc::cublas::CudaBlas` — visible inside `cublas_wrap` only: the handle is not thread-safe (whatever cudarc's `Sync` says), and the registry shares one stream, hence one handle, per ordinal |
| `math::{MathMode, with_math_mode}` | `Pedantic`, `TensorOp`, `Tf32TensorOp`, `Fp64EmulatedFixedPoint` → `cublasMath_t`; `with_math_mode` locks, saves the handle's mode, sets the asked one, runs the call, restores the saved one |
| `scalar::CublasScalar` | `type Atom`: the FFI atom of `f32`, `f64`, `Complex<f32>` (`cuFloatComplex`) and `Complex<f64>` (`cuDoubleComplex`), by pointer casts only. A supertrait of every cuBLAS routine trait, so a routine file names no cudarc complex type |
| `flags::{side, uplo, diag, trans}` | `FlagSide` / `FlagUpLo` / `FlagDiag` / `FlagTrans` → `cublasSideMode_t` / `cublasFillMode_t` / `cublasDiagType_t` / `Result<cublasOperation_t>`; `ConjNoTrans` is `InvalidValue` |
| `error::{status_error, check}` | every status but `CUBLAS_STATUS_SUCCESS` → `DeviceError`, naming the stage; a failure enqueued nothing |

The typed `gemm`, `gemmStridedBatched` and `syrk` entries are the trait
methods of `matmul::drivers::cublas::CublasGemmScalar`, a subtrait of
`CublasScalar`; the Lt/Ex drivers and the `ComputeType*` modes stay in
`matmul`.

## Facts this layer rests on

- The mode functions are bound from the CUDA 12.9 bindings and
  `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` from 13.0 on (`build.rs` → the cfgs
  `cublas_math_mode`, `cublas_fixedpoint_math`). Without `cublas_math_mode`
  `with_math_mode` ignores its mode argument; `matmul` refuses a mode that
  needs the missing binding before any launch.
- A failed mode get/set comes back as `Ok(status)`: nothing is enqueued, a
  plain refusal. The only `Err` is a `RuntimeError` for a mode that could not
  be restored after the call, which would otherwise leak into later calls.
- Every cuBLAS call of the crate goes through `with_math_mode`: the classic
  `gemm`, `?syrk` and `trsm` with a mode, `cublasGemmEx` with none (its
  compute type is an argument; it takes the lock only). `trsm` pins
  `Pedantic`, so that it cannot inherit a TF32 mode left on the handle.
- Measured on this library (`matmul/drivers/syrk.rs`): a `?syrk` under
  `CUBLAS_TF32_TENSOR_OP_MATH` is plain `f32` arithmetic;
  `CUBLAS_TENSOR_OP_MATH` is deprecated.
- `cublasSetWorkspace` is never called: the 32 MiB scratch buffer is the
  `cublasLtMatmul` workspace of the cuBLASLt driver (per stream), not a
  handle workspace.
