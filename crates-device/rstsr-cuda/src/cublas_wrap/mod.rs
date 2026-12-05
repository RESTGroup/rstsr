//! The cuBLAS machine layer: the per-stream handle, the scalar type facts, the
//! handle math mode, the flag conversion, and the status mapping.
//!
//! Split out of [`crate::stream`] (the handle; its lazy slot stays there) and
//! [`crate::matmul`] (the rest) so non-GEMM BLAS routines (the linalg `trsm`)
//! can share the per-stream handle without going through the GEMM driver
//! chain. The Lt/Ex drivers, the compute modes and the GEMM-specific scalar
//! entries stay in `matmul`: `CublasGemmScalar`, a subtrait of `CublasScalar`
//! carrying the typed `gemm`, `gemmStridedBatched` and `syrk` entries. Every
//! item here is `pub(crate)` but the scalar trait, a supertrait of the public
//! routine traits; every status but success maps to `DeviceError`.

mod error;
pub(crate) mod flags;
mod handle;
mod math;
mod scalar;

pub(crate) use error::check;
pub(crate) use handle::CublasHandle;
pub(crate) use math::{with_math_mode, MathMode};
pub use scalar::CublasScalar;
