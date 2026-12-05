//! The handle math mode: `CUSOLVER_DEFAULT_MATH` (the library has no TF32
//! knob in CUDA 13; the emulated modes engage only through the `X` API, with
//! an emulation strategy).
//!
//! The mode API is bound from CUDA 12.9 on (the crate cfg `cublas_math_mode`,
//! shared with cuBLAS); the earlier pins only know [`MathMode::Default`].

use cudarc::cusolver::sys;
use rstsr_core::prelude_dev::*;

/// The handle math mode. The handle is constructed at
/// [`MathMode::Default`] and never changed; the emulated modes of CUDA 13
/// are not carried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathMode {
    /// `CUSOLVER_DEFAULT_MATH` ("tensor cores whenever possible"; measured as
    /// plain FP32 for the f32 factorizations on this toolkit).
    Default,
}

impl MathMode {
    /// The raw discriminant, also the workspace-cache key component
    /// (`CUSOLVER_DEFAULT_MATH` is 0).
    pub fn discriminant(self) -> u32 {
        match self {
            Self::Default => 0,
        }
    }
}

/// Set the handle's math mode; nothing to set before CUDA 12.9.
///
/// # Safety
/// The handle must be live and used from one stream's serializing context.
#[cfg(cublas_math_mode)]
pub unsafe fn set_math_mode(handle: sys::cusolverDnHandle_t, mode: MathMode) -> Result<()> {
    let raw = match mode {
        MathMode::Default => sys::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH,
    };
    crate::cusolver_wrap::check("set math mode", unsafe { sys::cusolverDnSetMathMode(handle, raw) })
}

/// Set the handle's math mode; nothing to set before CUDA 12.9.
///
/// # Safety
/// The handle must be live and used from one stream's serializing context.
#[cfg(not(cublas_math_mode))]
pub unsafe fn set_math_mode(handle: sys::cusolverDnHandle_t, mode: MathMode) -> Result<()> {
    let _ = (handle, mode);
    Ok(())
}

/// Read the handle's math mode back.
///
/// # Safety
/// The handle must be live and used from one stream's serializing context.
#[cfg(cublas_math_mode)]
pub unsafe fn get_math_mode(handle: sys::cusolverDnHandle_t) -> Result<MathMode> {
    let mut raw = sys::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH;
    crate::cusolver_wrap::check("get math mode", unsafe { sys::cusolverDnGetMathMode(handle, &mut raw) })?;
    if raw == sys::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH {
        Ok(MathMode::Default)
    } else {
        rstsr_raise!(UnImplemented, "cusolver: unexpected math mode {raw:?} (the emulated modes are not carried)")
    }
}

/// Read the handle's math mode back; only the default exists before CUDA 12.9.
///
/// # Safety
/// The handle must be live and used from one stream's serializing context.
#[cfg(not(cublas_math_mode))]
pub unsafe fn get_math_mode(handle: sys::cusolverDnHandle_t) -> Result<MathMode> {
    let _ = handle;
    Ok(MathMode::Default)
}
