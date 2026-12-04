//! The cuBLAS machine layer: the per-stream handle, the scalar type facts, the
//! handle math mode, and the status mapping.
//!
//! Split from [`crate::matmul`] so non-GEMM BLAS routines (the linalg `trsm`)
//! can share the per-stream handle without going through the GEMM driver chain
//! (Lt/Ex/legacy drivers and compute modes stay GEMM-only, in `matmul`). The
//! GEMM-specific scalar entries remain in
//! [`crate::matmul::drivers::cublas::CublasGemmScalar`], extending
//! [`CublasScalar`] with the typed `gemm`/`syrk` pointers.

mod error;
mod handle;
mod math;
mod scalar;

// consumed by the linalg drivers (`trsm`) alongside the matmul chain
#[allow(unused_imports)]
pub(crate) use error::{check, is_available, status_error};
pub(crate) use handle::CublasHandle;
pub(crate) use math::{with_math_mode, MathMode};
pub(crate) use scalar::CublasScalar;
