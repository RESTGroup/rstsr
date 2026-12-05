# linalg

The linalg drivers, laid out like `rstsr-blas-traits`:

| path | content |
|---|---|
| `blas3/trsm.rs` | the `trsm` builder (cuBLAS) |
| `lapack_solve/potrf.rs` | the `potrf` builder (cuSOLVER) |
| `info.rs`, `poison.rs`, `kernels/poison.rs` | the info contract |
| `util.rs` | shared helpers: the NaN fill pattern |
| `outer.rs`, `cross.rs` | the device-generic expression impls |

A routine is one file at the same path as in `rstsr-blas-traits`, and the
file is a line-for-line twin of the CPU builder: same fields, same `run()`
/ `internal_run()` body, the same flag types and the same device-generic
helpers (`get_output_order`, `overwritable_convert`, `flip_trans` — all
three in `rstsr-core`). Only the driver line differs.

## Why twins

`BlasDriverBaseAPI<T>` pins `Raw = Vec<T>` for every dtype, so
`DeviceCuda` cannot implement the CPU driver traits. A twin duplicates the
builder body only; nothing is shared below the `LinalgAPI` traits and no
bound is narrowed.

## The substitutions

| CPU | CUDA |
|---|---|
| `B::driver_trsm(ColMajor, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)` | `T::trsm(&blas, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)?`: enqueued on the handle's stream, pedantic math pinned |
| `B::driver_potrf(ColMajor, uplo_call, n, a, lda) -> info` | the workspace-size query (size cached per routine, dtype, n, triangle and math mode), then `T::potrf(&handle, uplo_call, n, a, lda, workspace, lwork, info)?`: enqueued, `info` written to device memory |
| `map_lapack_info(info, "Lapack POTRF")` | the info contract below |
| `T: BlasFloat`, `B: XDriverAPI<T>` | `T: CudaBlasFloat`, `T: XScalar`: a scalar trait per routine — the dtype selects the library routine and its FFI atom |
| `blas_int` | `usize` in the builder, `i32::try_from(..)?` at the FFI boundary |

The driver traits are bound on the scalar, not on the device: one vendor
library behind one device type, and the dtype is what varies. The flag →
enum conversions live with the machine layer (`cublas_wrap::flags`,
`cusolver_wrap::flags`), the twin of `cblas_flags.rs`.

## Layout

The CPU builders' own logic, unchanged: a row-major slice is the
column-major reading of the same bytes (`Aᵀ`), served by views and flag
flips, never by a copy.

- `potrf`: `uplo.flip()` for a row-major `a`.
- `trsm`: `get_output_order` follows `b`. The column-major branch applies
  `flip_trans` and flips `uplo` when that changed `trans`; the row-major
  branch does the same, then presents `aᵀ` (`a.t()`), reverses `b`, and
  flips `side` and `uplo` for the presentation (the result is reversed
  back).
- `ConjTrans` on a factor outside the preferred order materializes
  `conj(Aᵀ)`, as the CPU does.

## Memory contract

As on the CPU: nothing extra for a mutable input already in the branch
order (either storage order); one contiguous copy when the input is
immutable or its layout disagrees with the branch order, written back by
`clone_to_mut`. `potrf` adds its workspace and one `i32` info slot per
call. The builders are per matrix as on the CPU; the stack loop belongs to
the entry. The `alloc_trace` feature counts the buffers
(`rstsr_cuda::buffer::alloc_trace_delta`).

## Info and poison (`info.rs`, `poison.rs`)

`potrf` passes its rule and its name — `InfoRule::AnyNonzero`,
`"Lapack POTRF"` — with one `i32` per call. By default the fused poison
kernel runs right after the driver: a failed matrix is NaN-filled and the
first failure is atomically recorded into the per-stream `PoisonSlot`
(4 × `i32`: `{poisoned, routine, slice, info}`), fully async.
`poisoned_f(&device)` is the only sync point: one read, then an async
clear. `LinalgPoison.routine` is the name the builder passed; the slot
stores a small integer assigned on first use, so there is no closed list of
routines to maintain. Under the opt-in `linalg_check_info` flag the info
value is read back instead, and the call raises what the CPU raises.
