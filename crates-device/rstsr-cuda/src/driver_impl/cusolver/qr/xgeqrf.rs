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

use crate::cusolver_wrap::{check, CusolverHandle, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_qr::geqrf::CusolverGeqrfDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{cusolverDnXgeqrf, cusolverDnXgeqrf_bufferSize};

/// One column-major `cusolverDnXgeqrf` call, enqueued on the handle's stream;
/// `tau` and `info` are written to device memory.
///
/// # Safety
/// `a`, `tau`, the workspace pair and `info` live on the handle's stream; `a`
/// is an `[m, n]` operand through `lda`; `tau` has `min(m, n)` entries.
#[allow(clippy::too_many_arguments)]
unsafe fn geqrf_ffi<T: CusolverScalar>(
    handle: &CusolverHandle,
    params: &Params,
    m: usize,
    n: usize,
    a: *mut T,
    lda: usize,
    tau: *mut T,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<()> {
    // SAFETY: the caller guarantees live operands
    let status = unsafe {
        cusolverDnXgeqrf(
            handle.cu(),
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
    check("geqrf", status)
}

/// The workspace pair `Xgeqrf` asks for, sized by the toolkit's query.
///
/// # Safety
/// `a` is null or a live device pointer; `tau` a live pointer or null. The query
/// does not read `a`.
pub(crate) unsafe fn geqrf_workspace<T: CusolverScalar>(
    device: &DeviceCuda,
    handle: &CusolverHandle,
    params: &Params,
    m: usize,
    n: usize,
    a: *const T,
    lda: usize,
    tau: *const T,
) -> Result<XWorkspace> {
    let mut device_bytes = 0;
    let mut host_bytes = 0;
    // SAFETY: the sizes are host outputs (the pointers are read for alignment
    // only)
    let status = unsafe {
        cusolverDnXgeqrf_bufferSize(
            handle.cu(),
            params.cu(),
            i64::try_from(m)?,
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            a.cast::<core::ffi::c_void>(),
            i64::try_from(lda)?,
            T::CUDA_DATA_TYPE,
            tau.cast::<core::ffi::c_void>(),
            T::CUDA_COMPUTE_TYPE,
            &mut device_bytes,
            &mut host_bytes,
        )
    };
    check("geqrf buffer size", status)?;
    XWorkspace::new_f(device, device_bytes, host_bytes)
}

/// The LAPACKE `_work` tier of `geqrf`: the layout branch of the CPU thunk.
/// Column-major: the caller's buffer through the given `lda`. Row-major: an
/// illegal leading dimension is the `-5` of Fortran argument numbering, a host
/// check here; the operand is relaid out into a tight column-major scratch
/// (`lda_t = m.max(1)`), the routine is called on it, and the factor is written
/// back on a non-failing `info`.
///
/// `tau` is one-dimensional and order-free, so the row-major arm passes it
/// through unchanged.
///
/// # Safety
/// `a` a live `[m, n]` operand on the device's stream; `tau` `min(m, n)`
/// scalars; `workspace` the pair the driver tier's query sized.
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
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    match order {
        // SAFETY: live operands; the workspace pair is sized by the driver tier
        ColMajor => unsafe {
            geqrf_ffi(handle, params, m, n, a.view_mut().as_mut_ptr(), lda, tau.as_mut_ptr(), workspace, info)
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
            // Call LAPACK function and adjust info
            // SAFETY: `packed` is the tight scratch of `a`
            unsafe {
                geqrf_ffi(handle, params, m, n, packed.ptr(), packed.ld(), tau.as_mut_ptr(), workspace, info)?;
            }
            // Transpose output matrix (the CPU thunk: on `info >= 0`)
            // SAFETY: `packed` borrows `a`, which is unchanged in layout
            unsafe { unpack_c2r(device, order, &packed, a.view_mut(), "A", info) }
        },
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
        let handle = device
            .stream()
            .cusolver()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
        let params = Params::new_f()?;
        // the row-major arm factors the tight packed scratch (`lda_t = m`); the
        // query's size is address-independent, so that arm passes null
        let (a_query, lda_query): (*const T, usize) = match order {
            RowMajor => (std::ptr::null(), m.max(1)),
            _ => (a.view().as_ptr(), lda),
        };
        // SAFETY: the sizes are host outputs; `a_query` is null or the live operand
        let mut workspace =
            unsafe { geqrf_workspace(device, handle, &params, m, n, a_query, lda_query, tau.as_ptr())? };
        // SAFETY: `a` is a live m x n operand, `tau` k scalars
        unsafe { geqrf_work(device, order, m, n, a, lda, tau, &params, &mut workspace, info) }
    }
}
