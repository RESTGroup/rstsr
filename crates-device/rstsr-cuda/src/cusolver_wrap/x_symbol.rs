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
use cudarc::cusolver::sys::{
    cublasFillMode_t, cudaDataType, cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cusolverEigType_t,
    cusolverStatus_t,
};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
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

/// `cusolverDnXsygvd_bufferSize`.
#[allow(clippy::too_many_arguments)]
pub(crate) type SygvdBufferSize = unsafe extern "C" fn(
    cusolverDnHandle_t,
    cusolverDnParams_t,
    cusolverEigType_t,
    cusolverEigMode_t,
    cublasFillMode_t,
    i64,
    cudaDataType,
    *const c_void,
    i64,
    cudaDataType,
    *const c_void,
    i64,
    cudaDataType,
    *const c_void,
    cudaDataType,
    *mut usize,
    *mut usize,
) -> cusolverStatus_t;

/// `cusolverDnXsygvd`.
#[allow(clippy::too_many_arguments)]
pub(crate) type Sygvd = unsafe extern "C" fn(
    cusolverDnHandle_t,
    cusolverDnParams_t,
    cusolverEigType_t,
    cusolverEigMode_t,
    cublasFillMode_t,
    i64,
    cudaDataType,
    *mut c_void,
    i64,
    cudaDataType,
    *mut c_void,
    i64,
    cudaDataType,
    *mut c_void,
    cudaDataType,
    *mut c_void,
    usize,
    *mut c_void,
    usize,
    *mut c_int,
) -> cusolverStatus_t;

/// The generalized eigensolver and its workspace query.
#[derive(Clone, Copy)]
pub(crate) struct SygvdEntry {
    pub(crate) buffer_size: SygvdBufferSize,
    pub(crate) sygvd: Sygvd,
}

/// `cusolverDnXgeev_bufferSize`.
#[allow(clippy::too_many_arguments)]
pub(crate) type GeevBufferSize = unsafe extern "C" fn(
    cusolverDnHandle_t,
    cusolverDnParams_t,
    cusolverEigMode_t,
    cusolverEigMode_t,
    i64,
    cudaDataType,
    *const c_void,
    i64,
    cudaDataType,
    *const c_void,
    cudaDataType,
    *const c_void,
    i64,
    cudaDataType,
    *const c_void,
    i64,
    cudaDataType,
    *mut usize,
    *mut usize,
) -> cusolverStatus_t;

/// `cusolverDnXgeev`.
#[allow(clippy::too_many_arguments)]
pub(crate) type Geev = unsafe extern "C" fn(
    cusolverDnHandle_t,
    cusolverDnParams_t,
    cusolverEigMode_t,
    cusolverEigMode_t,
    i64,
    cudaDataType,
    *mut c_void,
    i64,
    cudaDataType,
    *mut c_void,
    cudaDataType,
    *mut c_void,
    i64,
    cudaDataType,
    *mut c_void,
    i64,
    cudaDataType,
    *mut c_void,
    usize,
    *mut c_void,
    usize,
    *mut c_int,
) -> cusolverStatus_t;

/// The standard non-symmetric eigensolver and its workspace query.
#[derive(Clone, Copy)]
pub(crate) struct GeevEntry {
    pub(crate) buffer_size: GeevBufferSize,
    pub(crate) geev: Geev,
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
const XSYGVD: &[u8] = b"cusolverDnXsygvd\0";
const XSYGVD_BUFFER_SIZE: &[u8] = b"cusolverDnXsygvd_bufferSize\0";
const XGEEV: &[u8] = b"cusolverDnXgeev\0";
const XGEEV_BUFFER_SIZE: &[u8] = b"cusolverDnXgeev_bufferSize\0";

#[cfg(not(rstsr_hip))]
const INDEFINITE_REQUIREMENT: &str = "CUDA 13.4 or newer";
#[cfg(rstsr_hip)]
const INDEFINITE_REQUIREMENT: &str = "hipSOLVER generic Xsytrf/Xhetrf support";
#[cfg(not(rstsr_hip))]
const HERMITIAN_SOLVE_REQUIREMENT: &str = "CUDA 13.4 or newer";
#[cfg(rstsr_hip)]
const HERMITIAN_SOLVE_REQUIREMENT: &str = "hipSOLVER generic Xhetrs support";
#[cfg(not(rstsr_hip))]
const SYGVD_REQUIREMENT: &str = "CUDA 13.2 or newer";
#[cfg(rstsr_hip)]
const SYGVD_REQUIREMENT: &str = "hipSOLVER generic Xsygvd support";
#[cfg(not(rstsr_hip))]
pub(crate) const GEEV_REQUIREMENT: &str = "CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer";
#[cfg(rstsr_hip)]
pub(crate) const GEEV_REQUIREMENT: &str = "hipSOLVER generic Xgeev support";

/// Whether the generic factorization of the symmetric (`hermitian == false`)
/// or Hermitian form is reachable: the pin first, then the loaded library. A
/// pinned arm answers without probing, so `Generic` asks for the generic entry
/// and the resolve fails by name where the loaded library does not export it.
pub(crate) fn indefinite_available(hermitian: bool) -> bool {
    match gate() {
        Gate::Legacy => return false,
        Gate::Generic => return true,
        Gate::Auto => {},
    }
    static SYMMETRIC: OnceLock<bool> = OnceLock::new();
    static HERMITIAN: OnceLock<bool> = OnceLock::new();
    let (symbol, cache) = if hermitian { (XHETRF_BUFFER_SIZE, &HERMITIAN) } else { (XSYTRF_BUFFER_SIZE, &SYMMETRIC) };
    *cache.get_or_init(|| resolve::<IndefiniteBufferSize>(symbol, INDEFINITE_REQUIREMENT).is_ok())
}

/// Whether the generic Hermitian solve is reachable: the pin first, then the
/// loaded library.
pub(crate) fn hermitian_solve_available() -> bool {
    match gate() {
        Gate::Legacy => return false,
        Gate::Generic => return true,
        Gate::Auto => {},
    }
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| resolve::<HermitianSolveBufferSize>(XHETRS_BUFFER_SIZE, HERMITIAN_SOLVE_REQUIREMENT).is_ok())
}

/// Whether the generic generalized eigensolver is reachable: the pin first,
/// then the loaded library, as for the other generic routes.
pub(crate) fn sygvd_available() -> bool {
    match gate() {
        Gate::Legacy => return false,
        Gate::Generic => return true,
        Gate::Auto => {},
    }
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| resolve::<SygvdBufferSize>(XSYGVD_BUFFER_SIZE, SYGVD_REQUIREMENT).is_ok())
}

/// Whether the generic non-symmetric eigensolver is reachable: the pin first,
/// then the loaded library. The default mode asks the loaded library for the
/// symbol, so a runtime with `Xgeev` (CUDA 12.6 Update 2, cuSOLVER 11.7, or
/// newer) is accepted whatever cudarc pin the build used. On HIP the same probe
/// asks for `hipsolverDnXgeev`.
pub(crate) fn geev_available() -> bool {
    match gate() {
        Gate::Legacy => return false,
        Gate::Generic => return true,
        Gate::Auto => {},
    }
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| resolve::<GeevBufferSize>(XGEEV_BUFFER_SIZE, GEEV_REQUIREMENT).is_ok())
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
        (resolve(XHETRF, INDEFINITE_REQUIREMENT)?, resolve(XHETRF_BUFFER_SIZE, INDEFINITE_REQUIREMENT)?)
    } else {
        (resolve(XSYTRF, INDEFINITE_REQUIREMENT)?, resolve(XSYTRF_BUFFER_SIZE, INDEFINITE_REQUIREMENT)?)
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
    let entry = HermitianSolveEntry {
        buffer_size: resolve(XHETRS_BUFFER_SIZE, HERMITIAN_SOLVE_REQUIREMENT)?,
        solve: resolve(XHETRS, HERMITIAN_SOLVE_REQUIREMENT)?,
    };
    let _ = SOLVE.set(entry);
    Ok(entry)
}

/// The generalized eigensolver entry, resolved once per process.
pub(crate) fn sygvd_entry() -> Result<SygvdEntry> {
    static SYGVD: OnceLock<SygvdEntry> = OnceLock::new();
    if let Some(entry) = SYGVD.get() {
        return Ok(*entry);
    }
    let entry = SygvdEntry {
        buffer_size: resolve(XSYGVD_BUFFER_SIZE, SYGVD_REQUIREMENT)?,
        sygvd: resolve(XSYGVD, SYGVD_REQUIREMENT)?,
    };
    let _ = SYGVD.set(entry);
    Ok(entry)
}

/// The non-symmetric eigensolver entry, resolved once per process.
pub(crate) fn geev_entry() -> Result<GeevEntry> {
    static GEEV: OnceLock<GeevEntry> = OnceLock::new();
    if let Some(entry) = GEEV.get() {
        return Ok(*entry);
    }
    let entry = GeevEntry {
        buffer_size: resolve(XGEEV_BUFFER_SIZE, GEEV_REQUIREMENT)?,
        geev: resolve(XGEEV, GEEV_REQUIREMENT)?,
    };
    let _ = GEEV.set(entry);
    Ok(entry)
}

#[cfg(feature = "dynamic-linking")]
mod linked {
    use super::*;

    extern "C" {
        #[cfg(cusolver_x_symbols)]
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
        #[cfg(cusolver_x_symbols)]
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
        #[cfg(cusolver_x_symbols)]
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
        #[cfg(cusolver_xsygvd)]
        fn cusolverDnXsygvd(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            itype: cusolverEigType_t,
            jobz: cusolverEigMode_t,
            uplo: cublasFillMode_t,
            n: i64,
            data_type_a: cudaDataType,
            a: *mut c_void,
            lda: i64,
            data_type_b: cudaDataType,
            b: *mut c_void,
            ldb: i64,
            data_type_w: cudaDataType,
            w: *mut c_void,
            compute_type: cudaDataType,
            buffer_on_device: *mut c_void,
            device_bytes: usize,
            buffer_on_host: *mut c_void,
            host_bytes: usize,
            info: *mut c_int,
        ) -> cusolverStatus_t;
        #[cfg(cusolver_xsygvd)]
        fn cusolverDnXsygvd_bufferSize(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            itype: cusolverEigType_t,
            jobz: cusolverEigMode_t,
            uplo: cublasFillMode_t,
            n: i64,
            data_type_a: cudaDataType,
            a: *const c_void,
            lda: i64,
            data_type_b: cudaDataType,
            b: *const c_void,
            ldb: i64,
            data_type_w: cudaDataType,
            w: *const c_void,
            compute_type: cudaDataType,
            device_bytes: *mut usize,
            host_bytes: *mut usize,
        ) -> cusolverStatus_t;
        // `dynamic-linking` links these declarations; Xgeev arrived in CUDA 12.6
        // Update 2 (cuSOLVER 11.7), and 12.8 is cudarc's first pin that guarantees
        // it, so `cusolver_xgeev` is set from 12.8 on. The default build probes the
        // loaded library and does not depend on this pin.
        #[cfg(cusolver_xgeev)]
        fn cusolverDnXgeev(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            jobvl: cusolverEigMode_t,
            jobvr: cusolverEigMode_t,
            n: i64,
            data_type_a: cudaDataType,
            a: *mut c_void,
            lda: i64,
            data_type_w: cudaDataType,
            w: *mut c_void,
            data_type_vl: cudaDataType,
            vl: *mut c_void,
            ldvl: i64,
            data_type_vr: cudaDataType,
            vr: *mut c_void,
            ldvr: i64,
            compute_type: cudaDataType,
            buffer_on_device: *mut c_void,
            device_bytes: usize,
            buffer_on_host: *mut c_void,
            host_bytes: usize,
            info: *mut c_int,
        ) -> cusolverStatus_t;
        #[cfg(cusolver_xgeev)]
        fn cusolverDnXgeev_bufferSize(
            handle: cusolverDnHandle_t,
            params: cusolverDnParams_t,
            jobvl: cusolverEigMode_t,
            jobvr: cusolverEigMode_t,
            n: i64,
            data_type_a: cudaDataType,
            a: *const c_void,
            lda: i64,
            data_type_w: cudaDataType,
            w: *const c_void,
            data_type_vl: cudaDataType,
            vl: *const c_void,
            ldvl: i64,
            data_type_vr: cudaDataType,
            vr: *const c_void,
            ldvr: i64,
            compute_type: cudaDataType,
            device_bytes: *mut usize,
            host_bytes: *mut usize,
        ) -> cusolverStatus_t;
    }

    /// The address of `symbol` in the build: `None` when the entry is not one
    /// this module declares.
    // With no enabled `X` entry for the pin (for example CUDA 12.6, whose
    // `Xgeev` declarations wait for 12.8), every arm is cfg'd out and the
    // final `Some` is unreachable; keep that conservative build warning-free.
    #[allow(unreachable_code)]
    pub(super) fn address(symbol: &'static [u8]) -> Option<*const c_void> {
        let address: *const c_void = match symbol {
            #[cfg(cusolver_x_symbols)]
            sym if sym == XSYTRF => cusolverDnXsytrf as *const c_void,
            #[cfg(cusolver_x_symbols)]
            sym if sym == XSYTRF_BUFFER_SIZE => cusolverDnXsytrf_bufferSize as *const c_void,
            #[cfg(cusolver_x_symbols)]
            sym if sym == XHETRF => cusolverDnXhetrf as *const c_void,
            #[cfg(cusolver_x_symbols)]
            sym if sym == XHETRF_BUFFER_SIZE => cusolverDnXhetrf_bufferSize as *const c_void,
            #[cfg(cusolver_x_symbols)]
            sym if sym == XHETRS => cusolverDnXhetrs as *const c_void,
            #[cfg(cusolver_x_symbols)]
            sym if sym == XHETRS_BUFFER_SIZE => cusolverDnXhetrs_bufferSize as *const c_void,
            #[cfg(cusolver_xsygvd)]
            sym if sym == XSYGVD => cusolverDnXsygvd as *const c_void,
            #[cfg(cusolver_xsygvd)]
            sym if sym == XSYGVD_BUFFER_SIZE => cusolverDnXsygvd_bufferSize as *const c_void,
            #[cfg(cusolver_xgeev)]
            sym if sym == XGEEV => cusolverDnXgeev as *const c_void,
            #[cfg(cusolver_xgeev)]
            sym if sym == XGEEV_BUFFER_SIZE => cusolverDnXgeev_bufferSize as *const c_void,
            _ => return None,
        };
        Some(address)
    }
}

/// The pinned route, then the symbol itself.
fn resolve<T: Copy>(symbol: &'static [u8], required: &'static str) -> Result<T> {
    if gate() == Gate::Legacy {
        return Err(rstsr_error!(
            UnImplemented,
            "{}: `{}={}` selects the legacy route, so the generic entry is not used",
            crate::backend::SOLVER,
            crate::backend::env_name("GATE"),
            "legacy"
        ));
    }
    let name = core::str::from_utf8(&symbol[..symbol.len() - 1]).unwrap_or("the generic entry");
    #[cfg(not(feature = "dynamic-linking"))]
    // SAFETY: `is_culib_present` only opens the library handle and `get` only
    // resolves one symbol; the cast is the signature of the same routine
    let resolved = unsafe {
        if !cudarc::cusolver::sys::is_culib_present() {
            let display_name = display_symbol_name(name);
            return Err(rstsr_error!(
                UnImplemented,
                "{}: {} is not loadable, so `{display_name}` is unavailable",
                crate::backend::SOLVER_LOWER,
                crate::backend::LIBSOLVER
            ));
        }
        let lookup = display_symbol_name(name);
        cudarc::cusolver::sys::culib().get::<T>(lookup.as_bytes()).map(|symbol| *symbol)
    };
    #[cfg(feature = "dynamic-linking")]
    let resolved = linked::address(symbol).ok_or(()).map(|address| {
        debug_assert_eq!(core::mem::size_of::<T>(), core::mem::size_of::<*const c_void>());
        // SAFETY: the address is one of the declarations below, and `T` is the
        // signature of that same routine
        unsafe { core::mem::transmute_copy::<*const c_void, T>(&address) }
    });
    or_missing(resolved, name, required)
}

/// A symbol the library does not export is the answer, not a crash.
fn or_missing<T, E>(resolved: core::result::Result<T, E>, name: &str, required: &'static str) -> Result<T> {
    let name = display_symbol_name(name);
    resolved.map_err(|_| {
        rstsr_error!(
            UnImplemented,
            "{}: this {} library does not export `{name}` ({required} is required)",
            crate::backend::SOLVER_LOWER,
            crate::backend::SOLVER
        )
    })
}

fn display_symbol_name(name: &str) -> String {
    #[cfg(rstsr_hip)]
    if let Some(suffix) = name.strip_prefix("cusolver") {
        return format!("hipsolver{suffix}");
    }
    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cusolver_wrap::route::forced_gate;

    #[test]
    fn missing_symbol_requirements_name_the_backend() {
        let err = or_missing::<(), _>(Err(()), "cusolverDnXsytrf", INDEFINITE_REQUIREMENT).unwrap_err().to_string();
        #[cfg(rstsr_hip)]
        {
            assert!(err.contains("hipSOLVER") && err.contains("generic Xsytrf") && !err.contains("CUDA 13.4"));
            assert!(err.contains("hipsolverDnXsytrf") && !err.contains("cusolverDnXsytrf"), "{err}");
        }
        #[cfg(not(rstsr_hip))]
        assert!(err.contains("cuSOLVER") && err.contains("CUDA 13.4") && err.contains("cusolverDnXsytrf"));
    }

    /// A pinned arm answers without probing: `Generic` asks for the generic entry on every route
    /// (the resolve then fails by name where the library does not export it) and `Legacy` refuses.
    #[test]
    fn a_pinned_arm_answers_without_probing() {
        {
            let _pin = forced_gate(Gate::Generic);
            assert!(indefinite_available(false));
            assert!(indefinite_available(true));
            assert!(hermitian_solve_available());
            assert!(sygvd_available());
            assert!(geev_available());
        }
        {
            let _pin = forced_gate(Gate::Legacy);
            assert!(!indefinite_available(false));
            assert!(!indefinite_available(true));
            assert!(!hermitian_solve_available());
            assert!(!sygvd_available());
            assert!(!geev_available());
        }
    }
}
