//! The generic entries whose *declarations* cudarc gates on a CUDA version.
//!
//! cudarc declares a generic entry only when its own build resolved a toolkit
//! new enough (`#[cfg(any(feature = "cuda-13040"))]` around `cusolverDnXsytrf`
//! and its neighbours), so a crate that calls one cannot compile against an
//! older pin — even though the library may export it, and even though a binary
//! built for an older toolkit can call it (measured: a 13.2 build called
//! `cusolverDnXhetrf` and got the right answer).
//!
//! rstsr asks the loaded library for the symbol instead, which is the question
//! the caller has and the only one that survives both mismatches: in the
//! default mode the build's CUDA feature chooses only which bindings are
//! compiled, and the loaded library decides availability. The prototypes are
//! copied from the current headers: these families are ABI-stable, and the
//! declaration is what cudarc's own would be without its `cfg`.
//! `dynamic-linking` links them instead, so there the toolkit the crate was
//! built for decides — a build without the feature is unavailable.

use crate::cusolver_wrap::route::{gate, Gate};
use crate::prelude_dev::*;
use core::ffi::{c_int, c_void};
use cudarc::cusolver::sys::{cublasFillMode_t, cudaDataType, cusolverDnHandle_t, cusolverDnParams_t, cusolverStatus_t};
use std::sync::OnceLock;

/// `cusolverDnXsytrf_bufferSize` and `cusolverDnXhetrf_bufferSize`.
pub(crate) type IndefiniteBufferSize = unsafe extern "C" fn(
    cusolverDnHandle_t,
    cusolverDnParams_t,
    cublasFillMode_t,
    i64,
    cudaDataType,
    *const c_void,
    i64,
    *const i64,
    cudaDataType,
    *mut usize,
    *mut usize,
) -> cusolverStatus_t;

/// `cusolverDnXsytrf` and `cusolverDnXhetrf`.
#[allow(clippy::too_many_arguments)]
pub(crate) type IndefiniteFactorize = unsafe extern "C" fn(
    cusolverDnHandle_t,
    cusolverDnParams_t,
    cublasFillMode_t,
    i64,
    cudaDataType,
    *mut c_void,
    i64,
    *mut i64,
    cudaDataType,
    *mut c_void,
    usize,
    *mut c_void,
    usize,
    *mut c_int,
) -> cusolverStatus_t;

/// `cusolverDnXhetrs_bufferSize`.
#[allow(clippy::too_many_arguments)]
pub(crate) type HermitianSolveBufferSize = unsafe extern "C" fn(
    cusolverDnHandle_t,
    cusolverDnParams_t,
    cublasFillMode_t,
    i64,
    i64,
    cudaDataType,
    *const c_void,
    i64,
    *const i64,
    cudaDataType,
    *mut c_void,
    i64,
    *mut usize,
    *mut usize,
) -> cusolverStatus_t;

/// `cusolverDnXhetrs`.
#[allow(clippy::too_many_arguments)]
pub(crate) type HermitianSolve = unsafe extern "C" fn(
    cusolverDnHandle_t,
    cusolverDnParams_t,
    cublasFillMode_t,
    i64,
    i64,
    cudaDataType,
    *const c_void,
    i64,
    *const i64,
    cudaDataType,
    *mut c_void,
    i64,
    *mut c_void,
    usize,
    *mut c_void,
    usize,
    *mut c_int,
) -> cusolverStatus_t;

/// A factorization entry and its workspace query.
#[derive(Clone, Copy)]
pub(crate) struct IndefiniteEntry {
    pub(crate) buffer_size: IndefiniteBufferSize,
    pub(crate) factorize: IndefiniteFactorize,
}

/// The Hermitian solve and its workspace query.
#[derive(Clone, Copy)]
pub(crate) struct HermitianSolveEntry {
    pub(crate) buffer_size: HermitianSolveBufferSize,
    pub(crate) solve: HermitianSolve,
}

const XSYTRF: &[u8] = b"cusolverDnXsytrf\0";
const XSYTRF_BUFFER_SIZE: &[u8] = b"cusolverDnXsytrf_bufferSize\0";
const XHETRF: &[u8] = b"cusolverDnXhetrf\0";
const XHETRF_BUFFER_SIZE: &[u8] = b"cusolverDnXhetrf_bufferSize\0";
const XHETRS: &[u8] = b"cusolverDnXhetrs\0";
const XHETRS_BUFFER_SIZE: &[u8] = b"cusolverDnXhetrs_bufferSize\0";

/// Whether the generic factorization of the symmetric (`hermitian == false`)
/// or Hermitian form is reachable: the pin first, then the loaded library.
pub(crate) fn indefinite_available(hermitian: bool) -> bool {
    if gate() == Gate::Legacy {
        return false;
    }
    static SYMMETRIC: OnceLock<bool> = OnceLock::new();
    static HERMITIAN: OnceLock<bool> = OnceLock::new();
    let (symbol, cache) = if hermitian { (XHETRF_BUFFER_SIZE, &HERMITIAN) } else { (XSYTRF_BUFFER_SIZE, &SYMMETRIC) };
    *cache.get_or_init(|| resolve::<IndefiniteBufferSize>(symbol).is_ok())
}

/// Whether the generic Hermitian solve is reachable.
pub(crate) fn hermitian_solve_available() -> bool {
    if gate() == Gate::Legacy {
        return false;
    }
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| resolve::<HermitianSolveBufferSize>(XHETRS_BUFFER_SIZE).is_ok())
}

/// The factorization entry of the symmetric or the Hermitian form, resolved
/// once per process.
pub(crate) fn indefinite_entry(hermitian: bool) -> Result<IndefiniteEntry> {
    static SYMMETRIC: OnceLock<IndefiniteEntry> = OnceLock::new();
    static HERMITIAN: OnceLock<IndefiniteEntry> = OnceLock::new();
    let cache = if hermitian { &HERMITIAN } else { &SYMMETRIC };
    if let Some(entry) = cache.get() {
        return Ok(*entry);
    }
    let (factorize, buffer_size) = if hermitian {
        (resolve(XHETRF)?, resolve(XHETRF_BUFFER_SIZE)?)
    } else {
        (resolve(XSYTRF)?, resolve(XSYTRF_BUFFER_SIZE)?)
    };
    let entry = IndefiniteEntry { buffer_size, factorize };
    let _ = cache.set(entry);
    Ok(entry)
}

/// The Hermitian solve entry, resolved once per process.
pub(crate) fn hermitian_solve_entry() -> Result<HermitianSolveEntry> {
    static SOLVE: OnceLock<HermitianSolveEntry> = OnceLock::new();
    if let Some(entry) = SOLVE.get() {
        return Ok(*entry);
    }
    let entry = HermitianSolveEntry { buffer_size: resolve(XHETRS_BUFFER_SIZE)?, solve: resolve(XHETRS)? };
    let _ = SOLVE.set(entry);
    Ok(entry)
}

#[cfg(all(feature = "dynamic-linking", cusolver_x_symbols))]
mod linked {
    use super::*;

    extern "C" {
        fn cusolverDnXsytrf(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            uplo: cublasFillMode_t,
            n: i64,
            data_type_a: cudaDataType,
            a: *mut c_void,
            lda: i64,
            ipiv: *mut i64,
            compute_type: cudaDataType,
            buffer_on_device: *mut c_void,
            device_bytes: usize,
            buffer_on_host: *mut c_void,
            host_bytes: usize,
            info: *mut c_int,
        ) -> cusolverStatus_t;
        fn cusolverDnXsytrf_bufferSize(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            uplo: cublasFillMode_t,
            n: i64,
            data_type_a: cudaDataType,
            a: *const c_void,
            lda: i64,
            ipiv: *const i64,
            compute_type: cudaDataType,
            device_bytes: *mut usize,
            host_bytes: *mut usize,
        ) -> cusolverStatus_t;
        fn cusolverDnXhetrf(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            uplo: cublasFillMode_t,
            n: i64,
            data_type_a: cudaDataType,
            a: *mut c_void,
            lda: i64,
            ipiv: *mut i64,
            compute_type: cudaDataType,
            buffer_on_device: *mut c_void,
            device_bytes: usize,
            buffer_on_host: *mut c_void,
            host_bytes: usize,
            info: *mut c_int,
        ) -> cusolverStatus_t;
        fn cusolverDnXhetrf_bufferSize(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            uplo: cublasFillMode_t,
            n: i64,
            data_type_a: cudaDataType,
            a: *const c_void,
            lda: i64,
            ipiv: *const i64,
            compute_type: cudaDataType,
            device_bytes: *mut usize,
            host_bytes: *mut usize,
        ) -> cusolverStatus_t;
        fn cusolverDnXhetrs(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            uplo: cublasFillMode_t,
            n: i64,
            nrhs: i64,
            data_type_a: cudaDataType,
            a: *const c_void,
            lda: i64,
            ipiv: *const i64,
            data_type_b: cudaDataType,
            b: *mut c_void,
            ldb: i64,
            buffer_on_device: *mut c_void,
            device_bytes: usize,
            buffer_on_host: *mut c_void,
            host_bytes: usize,
            info: *mut c_int,
        ) -> cusolverStatus_t;
        fn cusolverDnXhetrs_bufferSize(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            uplo: cublasFillMode_t,
            n: i64,
            nrhs: i64,
            data_type_a: cudaDataType,
            a: *const c_void,
            lda: i64,
            ipiv: *const i64,
            data_type_b: cudaDataType,
            b: *mut c_void,
            ldb: i64,
            device_bytes: *mut usize,
            host_bytes: *mut usize,
        ) -> cusolverStatus_t;
    }

    /// The address of `symbol` in the build: `None` when the entry is not one
    /// this module declares.
    pub(super) fn address(symbol: &'static [u8]) -> Option<*const c_void> {
        let address: *const c_void = if symbol == XSYTRF {
            cusolverDnXsytrf as *const c_void
        } else if symbol == XSYTRF_BUFFER_SIZE {
            cusolverDnXsytrf_bufferSize as *const c_void
        } else if symbol == XHETRF {
            cusolverDnXhetrf as *const c_void
        } else if symbol == XHETRF_BUFFER_SIZE {
            cusolverDnXhetrf_bufferSize as *const c_void
        } else if symbol == XHETRS {
            cusolverDnXhetrs as *const c_void
        } else if symbol == XHETRS_BUFFER_SIZE {
            cusolverDnXhetrs_bufferSize as *const c_void
        } else {
            return None;
        };
        Some(address)
    }
}

/// The pinned route, then the symbol itself.
fn resolve<T: Copy>(symbol: &'static [u8]) -> Result<T> {
    if gate() == Gate::Legacy {
        return Err(rstsr_error!(
            UnImplemented,
            "cusolver: `RSTSR_CUDA_GATE=legacy` selects the legacy route, so the generic entry is not used"
        ));
    }
    let name = core::str::from_utf8(&symbol[..symbol.len() - 1]).unwrap_or("the generic entry");
    #[cfg(not(feature = "dynamic-linking"))]
    // SAFETY: `is_culib_present` only opens the library handle and `get` only
    // resolves one symbol; the cast is the signature of the same routine
    let resolved = unsafe {
        if !cudarc::cusolver::sys::is_culib_present() {
            return Err(rstsr_error!(
                UnImplemented,
                "cusolver: libcusolver is not loadable, so `{name}` is unavailable"
            ));
        }
        cudarc::cusolver::sys::culib().get::<T>(symbol).map(|symbol| *symbol)
    };
    #[cfg(all(feature = "dynamic-linking", cusolver_x_symbols))]
    let resolved = linked::address(symbol).ok_or(()).map(|address| {
        debug_assert_eq!(core::mem::size_of::<T>(), core::mem::size_of::<*const c_void>());
        // SAFETY: the address is one of the declarations below, and `T` is the
        // signature of that same routine
        unsafe { core::mem::transmute_copy::<*const c_void, T>(&address) }
    });
    #[cfg(all(feature = "dynamic-linking", not(cusolver_x_symbols)))]
    let resolved: core::result::Result<T, ()> = Err(());
    or_missing(resolved, name)
}

/// A symbol the library does not export is the answer, not a crash.
fn or_missing<T, E>(resolved: core::result::Result<T, E>, name: &str) -> Result<T> {
    resolved.map_err(|_| {
        rstsr_error!(
            UnImplemented,
            "cusolver: this cuSOLVER library does not export `{name}` (CUDA 13.4 or newer is required)"
        )
    })
}
