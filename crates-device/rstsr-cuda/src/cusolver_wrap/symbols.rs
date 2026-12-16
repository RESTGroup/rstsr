//! The cuSOLVER entries whose *declarations* `cudarc` gates on a CUDA version, and the loaded
//! library's version number.
//!
//! `cudarc` declares an entry only when its own build resolved a toolkit new enough, and its
//! dynamic loader **panics** when a symbol is missing. rstsr asks the loaded library instead: the
//! question the caller has is whether *this* machine can run an emulated factorization, and that
//! is not the build-time pin. The prototypes below are the ABI-stable headers'; math modes,
//! emulation strategies and mantissa controls are passed as raw `u32`, because the Rust enums of
//! the bindings may not carry a variant that the loaded library knows.
//!
//! `dynamic-linking` links the symbols instead of probing them, so there the toolkit the crate was
//! built for decides; entries newer than the pin are then unavailable.

#![cfg_attr(rstsr_hip, allow(dead_code))]

use core::ffi::c_int;
use cudarc::cusolver::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::OnceLock;

/// Math modes (`cusolverMathMode_t`).
pub(crate) const CUSOLVER_DEFAULT_MATH: u32 = 1;
pub(crate) const CUSOLVER_FP32_EMULATED_BF16X9_MATH: u32 = 2;
pub(crate) const CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH: u32 = 4;
#[allow(dead_code)]
pub(crate) const CUSOLVER_FP32_FP64_EMULATED_MATH: u32 = 6;

/// Emulation strategies (`cudaEmulationStrategy_t`).
#[allow(dead_code)]
pub(crate) const STRATEGY_DEFAULT: u32 = 0;
pub(crate) const STRATEGY_PERFORMANT: u32 = 1;
pub(crate) const STRATEGY_EAGER: u32 = 2;

/// Fixed-point mantissa control (`cudaEmulationMantissaControl_t`).
pub(crate) const MANTISSA_CONTROL_DYNAMIC: u32 = 0;
pub(crate) const MANTISSA_CONTROL_FIXED: u32 = 1;

/// First cuSOLVER version whose BF16x9 emulation the loaded library provides (the product version
/// `cusolverGetVersion` reports; 12.0.7 ships with CUDA 13.1).
pub(crate) const CUSOLVER_VERSION_BF16X9: i32 = 12_007;
/// First cuSOLVER version whose fixed-point mantissa control the loaded library provides (the
/// product version `cusolverGetVersion` reports; 12.2.0 ships with CUDA 13.2).
pub(crate) const CUSOLVER_VERSION_FIXEDPOINT: i32 = 12_200;

pub(crate) type GetVersion = unsafe extern "C" fn(*mut c_int) -> sys::cusolverStatus_t;
pub(crate) type GetMathMode = unsafe extern "C" fn(sys::cusolverDnHandle_t, *mut u32) -> sys::cusolverStatus_t;
pub(crate) type SetMathMode = unsafe extern "C" fn(sys::cusolverDnHandle_t, u32) -> sys::cusolverStatus_t;
pub(crate) type GetEmulationStrategy = unsafe extern "C" fn(sys::cusolverDnHandle_t, *mut u32) -> sys::cusolverStatus_t;
pub(crate) type SetEmulationStrategy = unsafe extern "C" fn(sys::cusolverDnHandle_t, u32) -> sys::cusolverStatus_t;
pub(crate) type GetMantissaControl = unsafe extern "C" fn(sys::cusolverDnHandle_t, *mut u32) -> sys::cusolverStatus_t;
pub(crate) type SetMantissaControl = unsafe extern "C" fn(sys::cusolverDnHandle_t, u32) -> sys::cusolverStatus_t;
pub(crate) type GetMantissaBits = unsafe extern "C" fn(sys::cusolverDnHandle_t, *mut c_int) -> sys::cusolverStatus_t;
pub(crate) type SetMantissaBits = unsafe extern "C" fn(sys::cusolverDnHandle_t, c_int) -> sys::cusolverStatus_t;

const GET_VERSION: &[u8] = b"cusolverGetVersion\0";
const GET_MATH_MODE: &[u8] = b"cusolverDnGetMathMode\0";
const SET_MATH_MODE: &[u8] = b"cusolverDnSetMathMode\0";
const GET_EMULATION_STRATEGY: &[u8] = b"cusolverDnGetEmulationStrategy\0";
const SET_EMULATION_STRATEGY: &[u8] = b"cusolverDnSetEmulationStrategy\0";
const GET_MANTISSA_CONTROL: &[u8] = b"cusolverDnGetFixedPointEmulationMantissaControl\0";
const SET_MANTISSA_CONTROL: &[u8] = b"cusolverDnSetFixedPointEmulationMantissaControl\0";
const GET_MANTISSA_BITS: &[u8] = b"cusolverDnGetFixedPointEmulationMaxMantissaBitCount\0";
const SET_MANTISSA_BITS: &[u8] = b"cusolverDnSetFixedPointEmulationMaxMantissaBitCount\0";

/// One cached probe per symbol: `None` means the loaded library does not export it.
macro_rules! probed {
    ($name:ident, $ty:ident, $symbol:ident) => {
        #[allow(dead_code)]
        pub(crate) fn $name() -> Option<$ty> {
            static CACHE: OnceLock<Option<$ty>> = OnceLock::new();
            *CACHE.get_or_init(|| lookup::<$ty>($symbol))
        }
    };
}

probed!(get_version, GetVersion, GET_VERSION);
probed!(get_math_mode, GetMathMode, GET_MATH_MODE);
probed!(set_math_mode, SetMathMode, SET_MATH_MODE);
probed!(get_emulation_strategy, GetEmulationStrategy, GET_EMULATION_STRATEGY);
probed!(set_emulation_strategy, SetEmulationStrategy, SET_EMULATION_STRATEGY);
probed!(get_mantissa_control, GetMantissaControl, GET_MANTISSA_CONTROL);
probed!(set_mantissa_control, SetMantissaControl, SET_MANTISSA_CONTROL);
probed!(get_mantissa_bits, GetMantissaBits, GET_MANTISSA_BITS);
probed!(set_mantissa_bits, SetMantissaBits, SET_MANTISSA_BITS);

/// Whether the loaded `libcusolver` carries the handle math mode.
pub(crate) fn has_math_mode() -> bool {
    get_math_mode().is_some() && set_math_mode().is_some()
}

/// Whether the loaded `libcusolver` carries the handle emulation strategy.
pub(crate) fn has_emulation_strategy() -> bool {
    get_emulation_strategy().is_some() && set_emulation_strategy().is_some()
}

/// Whether the loaded `libcusolver` carries the fixed-point mantissa control and bit count.
pub(crate) fn has_fixedpoint_mantissa_control() -> bool {
    get_mantissa_control().is_some()
        && set_mantissa_control().is_some()
        && get_mantissa_bits().is_some()
        && set_mantissa_bits().is_some()
}

/// `cusolverGetVersion` of the loaded library, cached after its first success.
pub(crate) fn cusolver_version() -> Option<i32> {
    static CACHE: OnceLock<i32> = OnceLock::new();
    if let Some(&version) = CACHE.get() {
        return Some(version);
    }
    let get = get_version()?;
    let mut version = 0i32;
    // SAFETY: no handle arguments, and the symbol was probed.
    let status = unsafe { get(&mut version) };
    if status != sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS || version == 0 {
        return None;
    }
    let _ = CACHE.set(version);
    Some(version)
}

/// Whether `libcusolver`/`libhipsolver` is loadable, independent of whether a version query exists.
pub(crate) fn cusolver_available() -> bool {
    #[cfg(feature = "dynamic-linking")]
    {
        true
    }
    #[cfg(not(feature = "dynamic-linking"))]
    // SAFETY: `is_culib_present` only opens the library.
    unsafe {
        sys::is_culib_present()
    }
}

/// Whether `version` reaches `threshold` (`None` never does).
pub(crate) fn at_least<T: PartialOrd>(version: Option<T>, threshold: T) -> bool {
    version.is_some_and(|v| v >= threshold)
}

#[cfg(not(feature = "dynamic-linking"))]
fn lookup<T: Copy>(symbol: &'static [u8]) -> Option<T> {
    // SAFETY: `is_culib_present` only opens the library, and `get` resolves one symbol whose
    // signature `T` is.
    unsafe {
        if !sys::is_culib_present() {
            return None;
        }
        sys::culib().get::<T>(symbol).ok().map(|resolved| *resolved)
    }
}

#[cfg(feature = "dynamic-linking")]
fn lookup<T: Copy>(symbol: &'static [u8]) -> Option<T> {
    linked::address(symbol).map(|address| {
        // SAFETY: the address is one of the declarations below, and `T` is that routine's
        // signature.
        unsafe { core::mem::transmute_copy::<*const core::ffi::c_void, T>(&address) }
    })
}

#[cfg(feature = "dynamic-linking")]
mod linked {
    use super::*;

    extern "C" {
        fn cusolverGetVersion(version: *mut c_int) -> sys::cusolverStatus_t;
        #[cfg(cusolver_emulation_math)]
        fn cusolverDnGetMathMode(handle: sys::cusolverDnHandle_t, mode: *mut u32) -> sys::cusolverStatus_t;
        #[cfg(cusolver_emulation_math)]
        fn cusolverDnSetMathMode(handle: sys::cusolverDnHandle_t, mode: u32) -> sys::cusolverStatus_t;
        #[cfg(cusolver_emulation_math)]
        fn cusolverDnGetEmulationStrategy(handle: sys::cusolverDnHandle_t, strategy: *mut u32)
            -> sys::cusolverStatus_t;
        #[cfg(cusolver_emulation_math)]
        fn cusolverDnSetEmulationStrategy(handle: sys::cusolverDnHandle_t, strategy: u32) -> sys::cusolverStatus_t;
        #[cfg(cusolver_fixedpoint_mantissa)]
        fn cusolverDnGetFixedPointEmulationMantissaControl(
            handle: sys::cusolverDnHandle_t,
            control: *mut u32,
        ) -> sys::cusolverStatus_t;
        #[cfg(cusolver_fixedpoint_mantissa)]
        fn cusolverDnSetFixedPointEmulationMantissaControl(
            handle: sys::cusolverDnHandle_t,
            control: u32,
        ) -> sys::cusolverStatus_t;
        #[cfg(cusolver_fixedpoint_mantissa)]
        fn cusolverDnGetFixedPointEmulationMaxMantissaBitCount(
            handle: sys::cusolverDnHandle_t,
            bits: *mut c_int,
        ) -> sys::cusolverStatus_t;
        #[cfg(cusolver_fixedpoint_mantissa)]
        fn cusolverDnSetFixedPointEmulationMaxMantissaBitCount(
            handle: sys::cusolverDnHandle_t,
            bits: c_int,
        ) -> sys::cusolverStatus_t;
    }

    /// The address of `symbol` in the build: `None` when the entry is not one this module
    /// declares (its toolkit pin is older than the routine).
    pub(super) fn address(symbol: &'static [u8]) -> Option<*const core::ffi::c_void> {
        let address: *const core::ffi::c_void = match symbol {
            GET_VERSION => cusolverGetVersion as *const core::ffi::c_void,
            #[cfg(cusolver_emulation_math)]
            GET_MATH_MODE => cusolverDnGetMathMode as *const core::ffi::c_void,
            #[cfg(cusolver_emulation_math)]
            SET_MATH_MODE => cusolverDnSetMathMode as *const core::ffi::c_void,
            #[cfg(cusolver_emulation_math)]
            GET_EMULATION_STRATEGY => cusolverDnGetEmulationStrategy as *const core::ffi::c_void,
            #[cfg(cusolver_emulation_math)]
            SET_EMULATION_STRATEGY => cusolverDnSetEmulationStrategy as *const core::ffi::c_void,
            #[cfg(cusolver_fixedpoint_mantissa)]
            GET_MANTISSA_CONTROL => cusolverDnGetFixedPointEmulationMantissaControl as *const core::ffi::c_void,
            #[cfg(cusolver_fixedpoint_mantissa)]
            SET_MANTISSA_CONTROL => cusolverDnSetFixedPointEmulationMantissaControl as *const core::ffi::c_void,
            #[cfg(cusolver_fixedpoint_mantissa)]
            GET_MANTISSA_BITS => cusolverDnGetFixedPointEmulationMaxMantissaBitCount as *const core::ffi::c_void,
            #[cfg(cusolver_fixedpoint_mantissa)]
            SET_MANTISSA_BITS => cusolverDnSetFixedPointEmulationMaxMantissaBitCount as *const core::ffi::c_void,
            _ => return None,
        };
        Some(address)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The math modes, strategies and mantissa controls are pinned to the header numbers the
    /// drivers pass as raw `u32`; the bindings' enums may lack a variant under an older pin, so
    /// this pins the values rather than cross-checking them against those enums.
    #[test]
    fn header_constant_values() {
        assert_eq!(CUSOLVER_DEFAULT_MATH, 1);
        assert_eq!(CUSOLVER_FP32_EMULATED_BF16X9_MATH, 2);
        assert_eq!(CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH, 4);
        assert_eq!(CUSOLVER_FP32_FP64_EMULATED_MATH, 6);
        assert_eq!((STRATEGY_DEFAULT, STRATEGY_PERFORMANT, STRATEGY_EAGER), (0, 1, 2));
        assert_eq!((MANTISSA_CONTROL_DYNAMIC, MANTISSA_CONTROL_FIXED), (0, 1));
    }

    /// The version thresholds are 12.0.7 (BF16x9) and 12.2.0 (fixed-point mantissa control), in
    /// the `major*1000 + minor*100 + patch` spelling `cusolverGetVersion` reports.
    #[test]
    fn version_thresholds() {
        assert_eq!(CUSOLVER_VERSION_BF16X9, 12_007);
        assert_eq!(CUSOLVER_VERSION_FIXEDPOINT, 12_200);
        assert!(at_least(Some(12_007i32), CUSOLVER_VERSION_BF16X9));
        assert!(!at_least(Some(12_006i32), CUSOLVER_VERSION_BF16X9));
        assert!(at_least(Some(12_200i32), CUSOLVER_VERSION_FIXEDPOINT));
        assert!(!at_least(Some(12_007i32), CUSOLVER_VERSION_FIXEDPOINT));
        assert!(!at_least::<i32>(None, CUSOLVER_VERSION_FIXEDPOINT));
    }

    /// A capability predicate is the conjunction of the entries it names; none of them may be
    /// assumed present.
    #[test]
    fn capability_predicates_are_probe_conjunctions() {
        assert_eq!(has_math_mode(), get_math_mode().is_some() && set_math_mode().is_some());
        assert_eq!(has_emulation_strategy(), get_emulation_strategy().is_some() && set_emulation_strategy().is_some());
        assert_eq!(
            has_fixedpoint_mantissa_control(),
            get_mantissa_control().is_some()
                && set_mantissa_control().is_some()
                && get_mantissa_bits().is_some()
                && set_mantissa_bits().is_some()
        );
    }

    /// The probes are stable: a symbol either resolves on every call or on none.
    #[test]
    fn probes_are_cached() {
        assert_eq!(get_version().is_some(), get_version().is_some());
        assert_eq!(get_math_mode().is_some(), get_math_mode().is_some());
        assert_eq!(get_mantissa_bits().is_some(), get_mantissa_bits().is_some());
    }
}
