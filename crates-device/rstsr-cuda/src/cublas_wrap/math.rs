//! The handle compute scope: the workspace and the arithmetic controls of one cuBLAS call, set
//! under the handle's lock and restored before it is released.

use core::ffi::c_int;
use cudarc::cublas::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

use super::handle::CublasHandle;
use super::symbols;
use crate::prelude_dev::*;

/// A compute mode as the classic entries take it: a math mode of the handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) enum MathMode {
    /// `CUBLAS_PEDANTIC_MATH`: the effect of the matching `_PEDANTIC` compute type.
    Pedantic,
    /// `CUBLAS_TENSOR_OP_MATH` (deprecated): the effect of `CUBLAS_COMPUTE_32F_FAST_16F`.
    TensorOp,
    /// `CUBLAS_TF32_TENSOR_OP_MATH`.
    Tf32TensorOp,
    /// `CUBLAS_FP32_EMULATED_BF16X9_MATH`.
    Fp32EmulatedBf16x9,
    /// `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`.
    Fp64EmulatedFixedPoint,
}

impl MathMode {
    /// The `cublasMath_t` value, as the ABI-stable header number the loaded library expects.
    pub(crate) const fn raw(self) -> u32 {
        match self {
            Self::Pedantic => symbols::CUBLAS_PEDANTIC_MATH,
            Self::TensorOp => symbols::CUBLAS_TENSOR_OP_MATH,
            Self::Tf32TensorOp => symbols::CUBLAS_TF32_TENSOR_OP_MATH,
            Self::Fp32EmulatedBf16x9 => symbols::CUBLAS_FP32_EMULATED_BF16X9_MATH,
            Self::Fp64EmulatedFixedPoint => symbols::CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH,
        }
    }
}

/// The handle state one call asks for.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HandleComputeScope {
    /// Handle math mode (`None` leaves it alone).
    pub math: Option<u32>,
    /// Emulation strategy (`None` leaves it alone).
    pub emulation_strategy: Option<u32>,
    /// Fixed-point mantissa control: `Some(Some(bits))` is `FIXED` with `bits`, `Some(None)` is
    /// `DYNAMIC` with a zero bit count, `None` touches neither.
    pub fixedpoint_mantissa: Option<Option<u32>>,
    /// Device pointer the retained mantissa bit count is written into (`None` leaves it alone).
    pub mantissa_count_ptr: Option<*mut c_int>,
    /// Workspace attached to the handle for the call. `None` leaves the handle's workspace
    /// untouched: the typed `trsm` entries need whatever the library set up. A `Some(..)` buffer is
    /// call-scoped — the stream is reset afterwards, so the library returns to its default pool.
    pub workspace: Option<(*mut core::ffi::c_void, usize)>,
}

/// The outcome of one [`with_compute_scope`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScopeOutcome {
    /// The call ran, and the handle state was restored afterwards.
    Called(sys::cublasStatus_t),
    /// The loaded library does not export the entry the scope needs; nothing was enqueued.
    MissingSymbol(&'static str),
    /// The library rejected a control; nothing was enqueued.
    CublasStatus(sys::cublasStatus_t),
}

/// The previously applied values, restored in reverse order when the scope ends.
#[derive(Clone, Copy, Debug, Default)]
struct Applied {
    math: Option<u32>,
    emulation: Option<u32>,
    mantissa_control: Option<u32>,
    mantissa_bits: Option<c_int>,
    mantissa_ptr: Option<*mut c_int>,
}

/// Run `call` on the handle with `scope` applied, restoring every modified control afterwards.
///
/// The handle's lock is taken here and held for the whole call: a `cublasHandle_t` is not
/// thread-safe, and this stream's handle is shared by every thread that uses the ordinal (see
/// [`CublasHandle`]). A control that cannot be applied comes back as [`ScopeOutcome`] — nothing was
/// enqueued. The only [`Err`] is a control, or the call-scoped workspace, that could not be put
/// back after the call, which would leak it into later calls of this crate.
pub(crate) fn with_compute_scope(
    blas: &CublasHandle,
    scope: HandleComputeScope,
    call: impl FnOnce(sys::cublasHandle_t) -> sys::cublasStatus_t,
) -> Result<ScopeOutcome> {
    let _api = blas.lock();
    let handle = *blas.blas().handle();
    let attached = scope.workspace.is_some();
    let mut applied = Applied::default();
    let outcome = apply_scope(handle, scope, &mut applied, call);

    // A handle left in the asked state would leak it into later calls, which is an error rather
    // than a fall-through. An attached workspace is call-scoped as well: only a stream reset
    // returns the library to its default pool, and the slot may free or replace the buffer later,
    // so the workspace is detached on every exit path.
    let workspace_reset = if attached { reset_workspace_locked(blas) } else { Ok(()) };
    restore(handle, applied)?;
    workspace_reset?;
    Ok(outcome)
}

/// Apply `scope` to the handle and make the call; the caller restores the controls.
fn apply_scope(
    handle: sys::cublasHandle_t,
    scope: HandleComputeScope,
    applied: &mut Applied,
    call: impl FnOnce(sys::cublasHandle_t) -> sys::cublasStatus_t,
) -> ScopeOutcome {
    // Only a scope that carries a workspace touches the attachment; see the field's doc for why
    // `None` must not clear it.
    if let Some((workspace, bytes)) = scope.workspace {
        let Some(set_workspace) = symbols::set_workspace() else {
            return ScopeOutcome::MissingSymbol("cublasSetWorkspace_v2");
        };
        let status = unsafe { set_workspace(handle, workspace, bytes) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
    }

    if let Some(math) = scope.math {
        let (Some(get), Some(set)) = (symbols::get_math_mode(), symbols::set_math_mode()) else {
            return ScopeOutcome::MissingSymbol("cublasSetMathMode");
        };
        let mut previous = 0u32;
        let status = unsafe { get(handle, &mut previous) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        let status = unsafe { set(handle, math) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        applied.math = Some(previous);
    }

    if let Some(strategy) = scope.emulation_strategy {
        let (Some(get), Some(set)) = (symbols::get_emulation_strategy(), symbols::set_emulation_strategy()) else {
            return ScopeOutcome::MissingSymbol("cublasSetEmulationStrategy");
        };
        let mut previous = 0u32;
        let status = unsafe { get(handle, &mut previous) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        let status = unsafe { set(handle, strategy) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        applied.emulation = Some(previous);
    }

    if let Some(target) = scope.fixedpoint_mantissa {
        let (Some(get_control), Some(set_control), Some(get_bits), Some(set_bits)) = (
            symbols::get_mantissa_control(),
            symbols::set_mantissa_control(),
            symbols::get_mantissa_bits(),
            symbols::set_mantissa_bits(),
        ) else {
            return ScopeOutcome::MissingSymbol("cublasSetFixedPointEmulationMantissaControl");
        };
        let control =
            if target.is_some() { symbols::MANTISSA_CONTROL_FIXED } else { symbols::MANTISSA_CONTROL_DYNAMIC };
        let mut previous_control = 0u32;
        let status = unsafe { get_control(handle, &mut previous_control) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        let status = unsafe { set_control(handle, control) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        applied.mantissa_control = Some(previous_control);
        let mut previous_bits = 0i32;
        let status = unsafe { get_bits(handle, &mut previous_bits) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        let status = unsafe { set_bits(handle, target.unwrap_or(0) as c_int) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        applied.mantissa_bits = Some(previous_bits);
    }

    if let Some(pointer) = scope.mantissa_count_ptr {
        let (Some(get), Some(set)) = (symbols::get_mantissa_pointer(), symbols::set_mantissa_pointer()) else {
            return ScopeOutcome::MissingSymbol("cublasSetFixedPointEmulationMantissaBitCountPointer");
        };
        let mut previous: *mut c_int = core::ptr::null_mut();
        let status = unsafe { get(handle, &mut previous) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        let status = unsafe { set(handle, pointer) };
        if status != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return ScopeOutcome::CublasStatus(status);
        }
        applied.mantissa_ptr = Some(previous);
    }

    ScopeOutcome::Called(call(handle))
}

/// Put every control back, in the reverse order it was applied.
fn restore(handle: sys::cublasHandle_t, applied: Applied) -> Result<()> {
    // SAFETY: the handle is live and its lock is held by the caller.
    unsafe {
        if let Some(previous) = applied.mantissa_ptr {
            if let Some(set) = symbols::set_mantissa_pointer() {
                check_restore("the mantissa bit count pointer", set(handle, previous))?;
            }
        }
        if let Some(previous) = applied.mantissa_bits {
            if let Some(set) = symbols::set_mantissa_bits() {
                check_restore("the fixed-point max mantissa bit count", set(handle, previous))?;
            }
        }
        if let Some(previous) = applied.mantissa_control {
            if let Some(set) = symbols::set_mantissa_control() {
                check_restore("the fixed-point mantissa control", set(handle, previous))?;
            }
        }
        if let Some(previous) = applied.emulation {
            if let Some(set) = symbols::set_emulation_strategy() {
                check_restore("the emulation strategy", set(handle, previous))?;
            }
        }
        if let Some(previous) = applied.math {
            if let Some(set) = symbols::set_math_mode() {
                check_restore("the handle math mode", set(handle, previous))?;
            }
        }
    }
    Ok(())
}

fn check_restore(stage: &'static str, status: sys::cublasStatus_t) -> Result<()> {
    if status == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        rstsr_raise!(
            RuntimeError,
            "{} {}: {} status {status:?} while restoring {stage} after the call",
            crate::backend::BACKEND_LOWER,
            crate::backend::BLAS_LOWER,
            crate::backend::BLAS
        )?
    }
}

/// Run `call` on the handle with `math` set, the previous mode restored afterwards.
///
/// A control the loaded library does not export is answered with `CUBLAS_STATUS_NOT_SUPPORTED`;
/// `None` touches no arithmetic control.
pub(crate) fn with_math_mode(
    blas: &CublasHandle,
    math: Option<MathMode>,
    call: impl FnOnce(sys::cublasHandle_t) -> sys::cublasStatus_t,
) -> Result<sys::cublasStatus_t> {
    let scope = HandleComputeScope { math: math.map(MathMode::raw), ..Default::default() };
    match with_compute_scope(blas, scope, call)? {
        ScopeOutcome::Called(status) | ScopeOutcome::CublasStatus(status) => Ok(status),
        ScopeOutcome::MissingSymbol(_) => Ok(sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED),
    }
}

/// [`with_math_mode`] with the problem's workspace attached to the handle for the call.
pub(crate) fn with_math_mode_and_workspace(
    blas: &CublasHandle,
    math: Option<MathMode>,
    workspace: Option<(*mut core::ffi::c_void, usize)>,
    call: impl FnOnce(sys::cublasHandle_t) -> sys::cublasStatus_t,
) -> Result<sys::cublasStatus_t> {
    let scope = HandleComputeScope { math: math.map(MathMode::raw), workspace, ..Default::default() };
    match with_compute_scope(blas, scope, call)? {
        ScopeOutcome::Called(status) | ScopeOutcome::CublasStatus(status) => Ok(status),
        ScopeOutcome::MissingSymbol(_) => Ok(sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED),
    }
}

/// Return the handle's workspace to the library's default pool.
///
/// The attached buffer is call-scoped by the vendor contract: it stays on every later call of the
/// handle until `cublasSetStream` resets it, so a buffer the slot frees or replaces would linger as
/// a dangling pointer. Never attach `(NULL, 0)` instead: that disables the default pool and makes
/// the routines that need scratch fail.
pub(crate) fn reset_workspace(blas: &CublasHandle) -> Result<()> {
    let _api = blas.lock();
    reset_workspace_locked(blas)
}

/// [`reset_workspace`] with the handle's lock already held.
fn reset_workspace_locked(blas: &CublasHandle) -> Result<()> {
    let handle = *blas.blas().handle();
    let Some(set_stream) = symbols::set_stream() else {
        rstsr_raise!(
            RuntimeError,
            "{} {}: the loaded {} exports no {}SetStream_v2, so the handle workspace cannot be returned to its default pool",
            crate::backend::BACKEND_LOWER,
            crate::backend::BLAS_LOWER,
            crate::backend::LIBBLAS,
            crate::backend::BLAS
        )?
    };
    let stream = blas.stream().cu_stream() as sys::cudaStream_t;
    let status = unsafe { set_stream(handle, stream) };
    if status == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        rstsr_raise!(
            RuntimeError,
            "{} {}: {} status {status:?} while resetting the handle workspace to its default pool",
            crate::backend::BACKEND_LOWER,
            crate::backend::BLAS_LOWER,
            crate::backend::BLAS
        )?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every math mode resolves to the ABI-stable header value.
    #[test]
    fn math_modes_are_header_values() {
        assert_eq!(MathMode::Pedantic.raw(), 2);
        #[cfg(rstsr_hip)]
        {
            // hipBLAS's native enum values; the emulation modes have no hipBLAS counterpart.
            assert_eq!(MathMode::TensorOp.raw(), 5);
            assert_eq!(MathMode::Tf32TensorOp.raw(), 3);
            assert_eq!(MathMode::Fp32EmulatedBf16x9.raw(), u32::MAX);
            assert_eq!(MathMode::Fp64EmulatedFixedPoint.raw(), u32::MAX);
        }
        #[cfg(not(rstsr_hip))]
        {
            assert_eq!(MathMode::TensorOp.raw(), 1);
            assert_eq!(MathMode::Tf32TensorOp.raw(), 3);
            assert_eq!(MathMode::Fp32EmulatedBf16x9.raw(), 4);
            assert_eq!(MathMode::Fp64EmulatedFixedPoint.raw(), 8);
        }
    }

    /// An empty scope asks for nothing, the workspace included.
    #[test]
    fn empty_scope_touches_nothing() {
        let scope = HandleComputeScope::default();
        assert_eq!(scope.math, None);
        assert_eq!(scope.emulation_strategy, None);
        assert_eq!(scope.fixedpoint_mantissa, None);
        assert!(scope.mantissa_count_ptr.is_none());
        assert!(scope.workspace.is_none());
    }
}
