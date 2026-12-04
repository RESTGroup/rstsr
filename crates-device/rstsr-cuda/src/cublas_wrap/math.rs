//! The handle math mode: how the classic (non-`Ex`, non-Lt) entries take a
//! compute type.

use cudarc::cublas::sys;

use super::handle::CublasHandle;
use crate::prelude_dev::*;

/// A compute mode as the classic entries take it: a math mode of the handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MathMode {
    /// `CUBLAS_PEDANTIC_MATH`: the effect of the matching `_PEDANTIC` compute type.
    Pedantic,
    /// `CUBLAS_TENSOR_OP_MATH` (deprecated): the effect of `CUBLAS_COMPUTE_32F_FAST_16F`.
    TensorOp,
    /// `CUBLAS_TF32_TENSOR_OP_MATH`.
    Tf32TensorOp,
    /// `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`.
    Fp64EmulatedFixedPoint,
}

impl MathMode {
    #[cfg(cublas_math_mode)]
    fn cublas(self) -> sys::cublasMath_t {
        use sys::cublasMath_t as M;
        match self {
            Self::Pedantic => M::CUBLAS_PEDANTIC_MATH,
            Self::TensorOp => M::CUBLAS_TENSOR_OP_MATH,
            Self::Tf32TensorOp => M::CUBLAS_TF32_TENSOR_OP_MATH,
            #[cfg(cublas_fixedpoint_math)]
            Self::Fp64EmulatedFixedPoint => M::CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH,
            #[cfg(not(cublas_fixedpoint_math))]
            Self::Fp64EmulatedFixedPoint => unreachable!("refused by `bound` before any launch"),
        }
    }
}

/// Set the handle's math mode and return the mode it had before.
///
/// # Safety
/// The handle must be live and its lock held.
#[cfg(cublas_math_mode)]
unsafe fn replace_math_mode(
    handle: sys::cublasHandle_t,
    mode: MathMode,
) -> core::result::Result<sys::cublasMath_t, sys::cublasStatus_t> {
    let mut previous = sys::cublasMath_t::CUBLAS_DEFAULT_MATH;
    let status = unsafe { sys::cublasGetMathMode(handle, &mut previous) };
    if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return Err(status);
    }
    let status = unsafe { sys::cublasSetMathMode(handle, mode.cublas()) };
    if status == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(previous)
    } else {
        Err(status)
    }
}

/// Run `call` on the handle with `math` set, the previous mode restored afterwards.
///
/// The handle's lock is taken here and held for the whole call: a `cublasHandle_t` is not
/// thread-safe, and this stream's handle is shared by every thread that uses the ordinal (see
/// [`CublasHandle`]). A failure to set the mode comes back as the status — nothing was enqueued;
/// the only [`Err`] is a handle that could not be put back after the product was enqueued, which
/// would leak the mode into later calls of this crate.
pub(crate) fn with_math_mode(
    blas: &CublasHandle,
    math: Option<MathMode>,
    call: impl FnOnce(sys::cublasHandle_t) -> sys::cublasStatus_t,
) -> Result<sys::cublasStatus_t> {
    let _api = blas.lock();
    let handle = *blas.blas().handle();
    // Nothing is enqueued yet, so a failure to set the mode is a plain refusal.
    #[cfg(not(cublas_math_mode))]
    let _ = math;
    #[cfg(cublas_math_mode)]
    let previous = match math {
        None => None,
        Some(mode) => match unsafe { replace_math_mode(handle, mode) } {
            Ok(previous) => Some(previous),
            Err(status) => return Ok(status),
        },
    };
    let status = call(handle);
    // The product is enqueued by now: a handle left in the asked mode would leak the mode into
    // later calls, which is an error rather than a fall-through.
    #[cfg(cublas_math_mode)]
    if let Some(previous) = previous {
        let restored = unsafe { sys::cublasSetMathMode(handle, previous) };
        if restored != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            rstsr_raise!(
                RuntimeError,
                "cuda cublas: cuBLAS status {restored:?} while restoring the handle math mode after the call"
            )?;
        }
    }
    Ok(status)
}
