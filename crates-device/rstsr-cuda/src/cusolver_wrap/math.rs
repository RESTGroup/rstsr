//! The handle compute scope: the arithmetic controls of one cuSOLVER call, set under the handle's
//! lock and restored before it is released.

use cudarc::cusolver::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

use super::handle::CusolverHandle;
use super::symbols;
use crate::prelude_dev::*;

/// A cuSOLVER math mode as the drivers take it.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CusolverMathMode {
    /// `CUSOLVER_DEFAULT_MATH`: plain IEEE arithmetic.
    Default,
    /// `CUSOLVER_FP32_EMULATED_BF16X9_MATH`.
    Fp32EmulatedBf16x9,
    /// `CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH`.
    Fp64EmulatedFixedPoint,
}

#[cfg(test)]
impl CusolverMathMode {
    /// The `cusolverMathMode_t` value, as the ABI-stable header number the loaded library expects.
    pub(crate) const fn raw(self) -> u32 {
        match self {
            Self::Default => symbols::CUSOLVER_DEFAULT_MATH,
            Self::Fp32EmulatedBf16x9 => symbols::CUSOLVER_FP32_EMULATED_BF16X9_MATH,
            Self::Fp64EmulatedFixedPoint => symbols::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH,
        }
    }
}

/// The handle state one call asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CusolverHandleScope {
    /// Handle math mode (`None` leaves it alone).
    pub math: Option<u32>,
    /// Emulation strategy (`None` leaves it alone).
    pub emulation_strategy: Option<u32>,
    /// Fixed-point mantissa control: `Some(Some(bits))` is `FIXED` with `bits`, `Some(None)` is
    /// `DYNAMIC` with a zero bit count, `None` touches neither.
    pub fixedpoint_mantissa: Option<Option<u32>>,
}

/// The outcome of one [`with_compute_scope`] call.
#[derive(Debug, PartialEq)]
pub(crate) enum CusolverScopeOutcome<T> {
    /// The call ran, and the handle state was restored afterwards.
    Called(T),
    /// The loaded library does not export the entry the scope needs; `call` was not run.
    MissingSymbol(&'static str),
    /// The library rejected a control; `call` was not run.
    CusolverStatus(sys::cusolverStatus_t),
}

/// The previously applied values, restored in reverse order when the scope ends.
#[derive(Default)]
struct Applied {
    math: Option<u32>,
    emulation: Option<u32>,
    mantissa_control: Option<u32>,
    mantissa_bits: Option<i32>,
}

/// Why a scope's control could not be applied; `call` is not run.
enum ApplyFailure {
    MissingSymbol(&'static str),
    CusolverStatus(sys::cusolverStatus_t),
}

/// Run `call` on the handle with `scope` applied, restoring every modified control afterwards.
///
/// The handle's lock is taken here and held for the whole call, serializing the scope against
/// other threads that touch this handle's controls (see [`CusolverHandle`]). A control that cannot
/// be applied — the loaded library does not export it, or it rejects it — comes back as
/// [`CusolverScopeOutcome`], with `call` never run and every already-applied control restored. An
/// empty [`CusolverHandleScope::default`] takes the lock and invokes `call` without touching any
/// control.
///
/// The only [`Err`] is a control that could not be put back after the call, which would leak the
/// modified state into later calls of this crate.
pub(crate) fn with_compute_scope<T>(
    solver: &CusolverHandle,
    scope: CusolverHandleScope,
    call: impl FnOnce(sys::cusolverDnHandle_t) -> Result<T>,
) -> Result<CusolverScopeOutcome<T>> {
    let _api = solver.lock();
    let handle = solver.cu();
    let mut applied = Applied::default();
    if let Err(failure) = apply_scope(handle, scope, &mut applied) {
        restore(handle, applied)?;
        return Ok(match failure {
            ApplyFailure::MissingSymbol(sym) => CusolverScopeOutcome::MissingSymbol(sym),
            ApplyFailure::CusolverStatus(status) => CusolverScopeOutcome::CusolverStatus(status),
        });
    }
    let call_res = call(handle);
    // A handle left in the asked state would leak it into later calls, which is an error rather
    // than a fall-through.
    restore(handle, applied)?;
    call_res.map(CusolverScopeOutcome::Called)
}

/// Apply `scope` to the handle; `applied` records the previous values.
fn apply_scope(
    handle: sys::cusolverDnHandle_t,
    scope: CusolverHandleScope,
    applied: &mut Applied,
) -> core::result::Result<(), ApplyFailure> {
    const SUCCESS: sys::cusolverStatus_t = sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS;
    if let Some(math) = scope.math {
        let (Some(get), Some(set)) = (symbols::get_math_mode(), symbols::set_math_mode()) else {
            return Err(ApplyFailure::MissingSymbol("cusolverDnSetMathMode"));
        };
        let mut previous = 0u32;
        // SAFETY: the handle is live and its lock is held by the caller.
        let status = unsafe { get(handle, &mut previous) };
        if status != SUCCESS {
            return Err(ApplyFailure::CusolverStatus(status));
        }
        // SAFETY: as above.
        let status = unsafe { set(handle, math) };
        if status != SUCCESS {
            return Err(ApplyFailure::CusolverStatus(status));
        }
        applied.math = Some(previous);
    }
    if let Some(strategy) = scope.emulation_strategy {
        let (Some(get), Some(set)) = (symbols::get_emulation_strategy(), symbols::set_emulation_strategy()) else {
            return Err(ApplyFailure::MissingSymbol("cusolverDnSetEmulationStrategy"));
        };
        let mut previous = 0u32;
        // SAFETY: the handle is live and its lock is held by the caller.
        let status = unsafe { get(handle, &mut previous) };
        if status != SUCCESS {
            return Err(ApplyFailure::CusolverStatus(status));
        }
        // SAFETY: as above.
        let status = unsafe { set(handle, strategy) };
        if status != SUCCESS {
            return Err(ApplyFailure::CusolverStatus(status));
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
            return Err(ApplyFailure::MissingSymbol("cusolverDnSetFixedPointEmulationMantissaControl"));
        };
        let control =
            if target.is_some() { symbols::MANTISSA_CONTROL_FIXED } else { symbols::MANTISSA_CONTROL_DYNAMIC };
        let mut previous_control = 0u32;
        // SAFETY: the handle is live and its lock is held by the caller.
        let status = unsafe { get_control(handle, &mut previous_control) };
        if status != SUCCESS {
            return Err(ApplyFailure::CusolverStatus(status));
        }
        // SAFETY: as above.
        let status = unsafe { set_control(handle, control) };
        if status != SUCCESS {
            return Err(ApplyFailure::CusolverStatus(status));
        }
        applied.mantissa_control = Some(previous_control);
        let mut previous_bits = 0i32;
        // SAFETY: as above.
        let status = unsafe { get_bits(handle, &mut previous_bits) };
        if status != SUCCESS {
            return Err(ApplyFailure::CusolverStatus(status));
        }
        // SAFETY: as above.
        let status = unsafe { set_bits(handle, target.unwrap_or(0) as i32) };
        if status != SUCCESS {
            return Err(ApplyFailure::CusolverStatus(status));
        }
        applied.mantissa_bits = Some(previous_bits);
    }
    Ok(())
}

/// Put every control back, in the reverse order it was applied.
fn restore(handle: sys::cusolverDnHandle_t, applied: Applied) -> Result<()> {
    // SAFETY: the handle is live and its lock is held by the caller.
    unsafe {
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

fn check_restore(stage: &'static str, status: sys::cusolverStatus_t) -> Result<()> {
    if status == sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
        Ok(())
    } else {
        rstsr_raise!(
            RuntimeError,
            "{} {}: {} status {status:?} while restoring {stage} after the call",
            crate::backend::BACKEND_LOWER,
            crate::backend::SOLVER_LOWER,
            crate::backend::SOLVER
        )?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every math mode resolves to the ABI-stable header value.
    #[test]
    fn math_modes_are_header_values() {
        assert_eq!(CusolverMathMode::Default.raw(), 1);
        assert_eq!(CusolverMathMode::Fp32EmulatedBf16x9.raw(), 2);
        assert_eq!(CusolverMathMode::Fp64EmulatedFixedPoint.raw(), 4);
    }

    /// An empty scope asks for nothing.
    #[test]
    fn empty_scope_touches_nothing() {
        let scope = CusolverHandleScope::default();
        assert_eq!(scope.math, None);
        assert_eq!(scope.emulation_strategy, None);
        assert_eq!(scope.fixedpoint_mantissa, None);
    }

    /// A hardware run of `with_compute_scope`: the asked controls hold inside the closure and the
    /// handle's original state is back after, on both closure outcomes.
    #[test]
    fn compute_scope_applies_and_restores() {
        if !crate::registry::is_available() {
            eprintln!("skipping: no {} device visible", crate::backend::BACKEND);
            return;
        }
        let dev = crate::device::DeviceCuda::default();
        let solver = dev
            .stream()
            .cusolver()
            .unwrap_or_else(|| {
                panic!("{} should load on a {} machine", crate::backend::LIBSOLVER, crate::backend::BACKEND)
            })
            .clone();
        if !symbols::has_math_mode() {
            eprintln!("skipping: the loaded libcusolver has no math mode entries");
            return;
        }
        let fixedpoint = symbols::has_emulation_strategy()
            && symbols::at_least(symbols::cusolver_version(), symbols::CUSOLVER_VERSION_FIXEDPOINT);
        let target_math =
            if fixedpoint { symbols::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH } else { symbols::CUSOLVER_DEFAULT_MATH };
        let scope = CusolverHandleScope {
            math: Some(target_math),
            emulation_strategy: fixedpoint.then_some(symbols::STRATEGY_EAGER),
            fixedpoint_mantissa: None,
        };
        for failing in [false, true] {
            // the original state, before anything was asked
            let mut original_math = 0u32;
            let mut original_strategy = 0u32;
            unsafe {
                symbols::get_math_mode().unwrap()(solver.cu(), &mut original_math);
                if fixedpoint {
                    symbols::get_emulation_strategy().unwrap()(solver.cu(), &mut original_strategy);
                }
            }
            let outcome = with_compute_scope(&solver, scope, |handle| {
                let mut math = 0u32;
                let mut strategy = 0u32;
                unsafe {
                    symbols::get_math_mode().unwrap()(handle, &mut math);
                    if fixedpoint {
                        symbols::get_emulation_strategy().unwrap()(handle, &mut strategy);
                    }
                }
                assert_eq!(math, target_math);
                if fixedpoint {
                    assert_eq!(strategy, symbols::STRATEGY_EAGER);
                }
                if failing {
                    Err(rstsr_error!(RuntimeError, "test: deliberate closure failure"))
                } else {
                    Ok(())
                }
            });
            // the closure's own error propagates as `Err`, after the controls were restored
            assert_eq!(!failing, outcome.is_ok());
            // the original state is back after the scope ended, both ways
            let mut math = 0u32;
            let mut strategy = 0u32;
            unsafe {
                symbols::get_math_mode().unwrap()(solver.cu(), &mut math);
                if fixedpoint {
                    symbols::get_emulation_strategy().unwrap()(solver.cu(), &mut strategy);
                }
            }
            assert_eq!(math, original_math);
            if fixedpoint {
                assert_eq!(strategy, original_strategy);
            }
        }
    }
}
