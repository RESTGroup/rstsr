//! The CUDA `geqrf` translation: the twin of `driver_impl/lapack/qr/geqrf.rs`
//! (ADR-0009), tier for tier — the FFI entry (`geqrf_ffi`), the `_work` tier
//! with the layout branch (`geqrf_work`) and the driver tier with the
//! workspace query, the workspace and the compute call (the
//! [`CusolverGeqrfDriverAPI`] impl for [`DeviceCuda`]).
//!
//! The route is the 64-bit generic entry `cusolverDnXgeqrf`, per the route
//! order (`X` when the entry is ungated): the typed `cusolverDn<t>geqrf`
//! twins exist and are exported, but the plan's order prefers the generic
//! entry. `tau` is an ordinary output
//! operand of the operand's dtype, and the workspace pair is byte-sized
//! (`XWorkspace`), as for the other generic entries.
//!
//! The file name carries the route: `xgeqrf` calls the generic entry.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{check, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_qr::geqrf::CusolverGeqrfDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{cusolverDnXgeqrf, cusolverDnXgeqrf_bufferSize};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// One column-major `cusolverDnXgeqrf` call, enqueued on the handle's stream;
/// `tau` and `info` are written to device memory.
///
/// # Safety
/// `a`, `tau`, the workspace pair and `info` live on the handle's stream; `a`
/// is an `[m, n]` operand through `lda`; `tau` has `min(m, n)` entries.
#[allow(clippy::too_many_arguments)]
unsafe fn geqrf_ffi<T: CusolverScalar>(
    raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    params: &Params,
    m: usize,
    n: usize,
    a: *mut T,
    lda: usize,
    tau: *mut T,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
    // SAFETY: the caller guarantees live operands
    let status = unsafe {
        cusolverDnXgeqrf(
            raw_handle,
            params.cu(),
            i64::try_from(m)?,
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            a.cast::<core::ffi::c_void>(),
            i64::try_from(lda)?,
            T::CUDA_DATA_TYPE,
            tau.cast::<core::ffi::c_void>(),
            T::CUDA_COMPUTE_TYPE,
            workspace.device_ptr_mut(),
            workspace.device_bytes(),
            workspace.host_ptr_mut(),
            workspace.host_bytes(),
            info.device_ptr(),
        )
    };
    Ok(status)
}

/// The workspace query of `Xgeqrf`, on a caller-supplied raw handle: the byte
/// counts are host outputs, `Ok(Some(status))` declines the call.
///
/// # Safety
/// `a` is null or a live device pointer; `tau` a live pointer or null. The query
/// does not read `a`.
pub(crate) unsafe fn geqrf_query<T: CusolverScalar>(
    raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    params: &Params,
    m: usize,
    n: usize,
    a: *const T,
    lda: usize,
    tau: *const T,
    device_bytes: &mut usize,
    host_bytes: &mut usize,
) -> Result<Option<cudarc::cusolver::sys::cusolverStatus_t>> {
    // SAFETY: the sizes are host outputs (the pointers are read for alignment
    // only)
    let status = unsafe {
        cusolverDnXgeqrf_bufferSize(
            raw_handle,
            params.cu(),
            i64::try_from(m)?,
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            a.cast::<core::ffi::c_void>(),
            i64::try_from(lda)?,
            T::CUDA_DATA_TYPE,
            tau.cast::<core::ffi::c_void>(),
            T::CUDA_COMPUTE_TYPE,
            device_bytes,
            host_bytes,
        )
    };
    check_or_decline("geqrf buffer size", status)
}

/// The layout branch of the CPU `_work` thunk on a caller-supplied raw
/// handle: a declined call returns [`CusolverCallOutcome::Declined`] before
/// the write-back, so the rule list can advance untouched.
///
/// # Safety
/// `a` a live `[m, n]` operand on the device's stream; `tau` `min(m, n)`
/// scalars; `workspace` the pair the driver tier's query sized.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn geqrf_work_on_handle<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    order: FlagOrder,
    m: usize,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    tau: &mut Tensor<T, DeviceCuda, Ix1>,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<CusolverCallOutcome> {
    match order {
        // SAFETY: live operands; the workspace pair is sized by the driver tier
        ColMajor => {
            let status = unsafe {
                geqrf_ffi::<T>(
                    raw_handle,
                    params,
                    m,
                    n,
                    a.view_mut().as_mut_ptr(),
                    lda,
                    tau.as_mut_ptr(),
                    workspace,
                    info,
                )?
            };
            Ok(match check_or_decline("geqrf", status)? {
                None => CusolverCallOutcome::Ran,
                Some(status) => CusolverCallOutcome::Declined(status),
            })
        },
        RowMajor => {
            // Check leading dimension(s): the CPU thunk's `-5` is a host check here
            rstsr_assert!(
                lda >= n,
                InvalidLayout,
                "Lapack GEQRF: illegal leading dimension of A (Fortran argument 5)"
            )?;
            // Allocate memory for temporary array(s) and transpose input matrix
            // SAFETY: `a` is a live operand block
            let mut packed = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
            // Call LAPACK function and adjust info; a declined call returns
            // before the write-back, which only runs on a computed matrix
            // SAFETY: `packed` is the tight scratch of `a`
            let status = unsafe {
                geqrf_ffi::<T>(raw_handle, params, m, n, packed.ptr(), packed.ld(), tau.as_mut_ptr(), workspace, info)?
            };
            let outcome = match check_or_decline("geqrf", status)? {
                None => CusolverCallOutcome::Ran,
                Some(status) => CusolverCallOutcome::Declined(status),
            };
            if matches!(outcome, CusolverCallOutcome::Declined(_)) {
                return Ok(outcome);
            }
            // Transpose output matrix (the CPU thunk: on `info >= 0`)
            // SAFETY: `packed` borrows `a`, which is unchanged in layout
            unsafe { unpack_c2r(device, order, &packed, a.view_mut(), "A", info)? };
            Ok(outcome)
        },
    }
}

/// The LAPACKE `_work` tier of `geqrf`: the layout branch of the CPU thunk on
/// the device's own handle. Column-major: the caller's buffer through the
/// given `lda`. Row-major: an illegal leading dimension is the `-5` of
/// Fortran argument numbering, a host check here; the operand is relaid out
/// into a tight column-major scratch (`lda_t = m.max(1)`), the routine is
/// called on it, and the factor is written back on a non-failing `info`.
///
/// `tau` is one-dimensional and order-free, so the row-major arm passes it
/// through unchanged.
///
/// # Safety
/// `a` a live `[m, n]` operand on the device's stream; `tau` `min(m, n)`
/// scalars; `workspace` the pair the driver tier's query sized.
#[allow(dead_code)] // the tier twin of the CPU `_work`; the drivers run the rules
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn geqrf_work<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    m: usize,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    tau: &mut Tensor<T, DeviceCuda, Ix1>,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<()> {
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "{}", crate::backend::SOLVER_UNAVAILABLE))?;
    // SAFETY: live operands; the workspace pair is sized by the driver tier
    match unsafe { geqrf_work_on_handle(device, handle.cu(), order, m, n, a, lda, tau, params, workspace, info)? } {
        CusolverCallOutcome::Ran => Ok(()),
        CusolverCallOutcome::Declined(status) => check("geqrf", status),
    }
}

impl<T> CusolverGeqrfDriverAPI<T> for DeviceCuda
where
    T: CudaBlasFloat + CusolverScalar,
{
    unsafe fn driver_geqrf(
        device: &DeviceCuda,
        order: FlagOrder,
        m: usize,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        tau: &mut Tensor<T, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()> {
        let params = Params::new_f()?;
        run_cusolver_with_rules::<T>(device, "geqrf", |raw_handle| {
            // the row-major arm factors the tight packed scratch (`lda_t = m`);
            // the query's size is address-independent, so that arm passes null
            let (a_query, lda_query): (*const T, usize) = match order {
                RowMajor => (std::ptr::null(), m.max(1)),
                _ => (a.view().as_ptr(), lda),
            };
            let mut device_bytes = 0;
            let mut host_bytes = 0;
            // SAFETY: the sizes are host outputs; `a_query` is null or the live operand
            if let Some(status) = unsafe {
                geqrf_query::<T>(
                    raw_handle,
                    &params,
                    m,
                    n,
                    a_query,
                    lda_query,
                    tau.as_ptr(),
                    &mut device_bytes,
                    &mut host_bytes,
                )?
            } {
                return Ok(CusolverCallOutcome::Declined(status));
            }
            let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
            // SAFETY: `a` is a live m x n operand, `tau` k scalars
            unsafe { geqrf_work_on_handle(device, raw_handle, order, m, n, a, lda, tau, &params, &mut workspace, info) }
        })
    }
}
