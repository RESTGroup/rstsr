//! The CUDA `orgqr` translation: the twin of `driver_impl/lapack/qr/orgqr.rs`
//! (ADR-0009). The typed FFI entry ([`CusolverOrgqrScalar`]) and the
//! factored-operand tier (`orgqr_factor`: the workspace query, the workspace
//! and the call, which is what the CPU's high tier does) carry the library
//! call; the seam impl ([`CusolverOrgqrDriverAPI`] for [`DeviceCuda`]) adds the
//! layout branch of the CPU `_work` thunk around it.
//!
//! The route is the legacy typed `cusolverDn<t>orgqr`/`?ungqr` pair: cuSOLVER
//! has no `orgqr` in its generic API (the `X` family starts at the
//! factorizations), so there is no 64-bit entry to prefer and no route gate.
//! `tau` is an input operand, one-dimensional and order-free; the row-major arm
//! relais out the matrix only.
//!
//! The file name carries the route: no `x` prefix, the typed entry.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{check, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_qr::orgqr::CusolverOrgqrDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{
    cusolverDnCungqr, cusolverDnCungqr_bufferSize, cusolverDnDorgqr, cusolverDnDorgqr_bufferSize, cusolverDnSorgqr,
    cusolverDnSorgqr_bufferSize, cusolverDnZungqr, cusolverDnZungqr_bufferSize,
};
use duplicate::duplicate_item;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use num::Complex;

/// The scalars the `cusolverDn<t>orgqr`/`?ungqr` pair covers: one routine per
/// dtype. The FFI atom is [`CusolverScalar::Atom`], a fact of the library, not
/// of the routine.
pub trait CusolverOrgqrScalar: CudaBlasFloat + CusolverScalar {
    /// `cusolverDn<t>orgqr_bufferSize`: the workspace in elements.
    ///
    /// # Safety
    /// `a` and `tau` live device pointers (alignment only).
    unsafe fn orgqr_buffer_size(
        handle: &CusolverHandle,
        m: usize,
        n: usize,
        k: usize,
        a: *const Self,
        lda: usize,
        tau: *const Self,
        lwork: &mut usize,
    ) -> Result<()>;

    /// One column-major `cusolverDn<t>orgqr` call, enqueued on the handle's
    /// stream; `info` is written to device memory.
    ///
    /// # Safety
    /// `a`, `tau`, `workspace` and `info` live device pointers on the handle's
    /// stream; `a` is an `[m, n]` operand through `lda`; `tau` has `k`
    /// entries; `workspace` at least `lwork` atoms.
    #[allow(clippy::too_many_arguments)]
    unsafe fn orgqr(
        handle: &CusolverHandle,
        m: usize,
        n: usize,
        k: usize,
        a: *mut Self,
        lda: usize,
        tau: *const Self,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()>;

    /// The workspace query on a raw `cusolverDnHandle_t`, returning the
    /// library status for the compute-policy gate.
    #[doc(hidden)]
    unsafe fn orgqr_buffer_size_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        m: usize,
        n: usize,
        k: usize,
        a: *const Self,
        lda: usize,
        tau: *const Self,
        lwork: &mut usize,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t>;

    /// The call on a raw `cusolverDnHandle_t`, returning the library status
    /// for the compute-policy gate.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn orgqr_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        m: usize,
        n: usize,
        k: usize,
        a: *mut Self,
        lda: usize,
        tau: *const Self,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t>;
}

#[duplicate_item(
    T             orgqr_func        buffer_size_func;
   [f32          ] [cusolverDnSorgqr] [cusolverDnSorgqr_bufferSize];
   [f64          ] [cusolverDnDorgqr] [cusolverDnDorgqr_bufferSize];
   [Complex<f32> ] [cusolverDnCungqr] [cusolverDnCungqr_bufferSize];
   [Complex<f64> ] [cusolverDnZungqr] [cusolverDnZungqr_bufferSize];
)]
impl CusolverOrgqrScalar for T {
    unsafe fn orgqr_buffer_size(
        handle: &CusolverHandle,
        m: usize,
        n: usize,
        k: usize,
        a: *const Self,
        lda: usize,
        tau: *const Self,
        lwork: &mut usize,
    ) -> Result<()> {
        // SAFETY: the caller guarantees live `a` and `tau`
        let status = unsafe { Self::orgqr_buffer_size_on_handle(handle.cu(), m, n, k, a, lda, tau, lwork)? };
        check("orgqr buffer size", status)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn orgqr(
        handle: &CusolverHandle,
        m: usize,
        n: usize,
        k: usize,
        a: *mut Self,
        lda: usize,
        tau: *const Self,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()> {
        // SAFETY: the caller guarantees live `a`, `tau`, `workspace`, `info`
        let status = unsafe { Self::orgqr_on_handle(handle.cu(), m, n, k, a, lda, tau, workspace, lwork, info)? };
        check("orgqr", status)?;
        Ok(())
    }

    unsafe fn orgqr_buffer_size_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        m: usize,
        n: usize,
        k: usize,
        a: *const Self,
        lda: usize,
        tau: *const Self,
        lwork: &mut usize,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
        let mut lwork_i32 = 0i32;
        // SAFETY: the caller guarantees live `a` and `tau`
        let status = unsafe {
            buffer_size_func(
                raw_handle,
                i32::try_from(m)?,
                i32::try_from(n)?,
                i32::try_from(k)?,
                // the library declares `a` mutable; it is used for alignment only
                a.cast::<Self::Atom>().cast_mut(),
                i32::try_from(lda)?,
                tau.cast::<Self::Atom>(),
                &mut lwork_i32,
            )
        };
        if status == cudarc::cusolver::sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
            *lwork = usize::try_from(lwork_i32)?;
        }
        Ok(status)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn orgqr_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        m: usize,
        n: usize,
        k: usize,
        a: *mut Self,
        lda: usize,
        tau: *const Self,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
        // SAFETY: the caller guarantees live `a`, `tau`, `workspace`, `info`
        let status = unsafe {
            orgqr_func(
                raw_handle,
                i32::try_from(m)?,
                i32::try_from(n)?,
                i32::try_from(k)?,
                a.cast::<Self::Atom>(),
                i32::try_from(lda)?,
                tau.cast::<Self::Atom>(),
                workspace,
                i32::try_from(lwork)?,
                info,
            )
        };
        Ok(status)
    }
}

/// The factored-operand tier of `orgqr`, the CPU high tier's two statements (the
/// workspace query, the workspace, then the call) on a column-major operand:
/// what the seam impl calls once the layout branch has relaid the operand out.
///
/// # Safety
/// `a` a live `[m, n]` column-major operand with `m >= n >= k`; `tau` at least
/// `k` scalars; `info` the slot; all on the device's stream.
pub(crate) unsafe fn orgqr_factor<T: CudaBlasFloat + CusolverOrgqrScalar>(
    device: &DeviceCuda,
    m: usize,
    n: usize,
    k: usize,
    a: *mut T,
    lda: usize,
    tau: *const T,
    info: &InfoSlot,
) -> Result<()> {
    run_cusolver_with_rules::<T>(device, "orgqr", |raw_handle| {
        // Query optimal working array(s) size
        let mut lwork = 0;
        // SAFETY: the caller guarantees live operands
        let status = unsafe { T::orgqr_buffer_size_on_handle(raw_handle, m, n, k, a, lda, tau, &mut lwork)? };
        if let Some(status) = check_or_decline("orgqr buffer size", status)? {
            return Ok(CusolverCallOutcome::Declined(status));
        }
        // the queried size, floored at one element (the CPU's `MAX(1, ·)` clamp)
        let lwork = lwork.max(1);
        // allocate memory for work arrays
        // (a failed allocation is the CPU's `-1010`, raised as a `MemoryError`)
        let mut workspace = CudaBuffer::<T::Atom>::new_f(device.stream(), lwork)?;
        // call the routine
        // SAFETY: the caller guarantees live operands
        let status = unsafe {
            T::orgqr_on_handle(raw_handle, m, n, k, a, lda, tau, workspace.device_ptr_mut(), lwork, info.device_ptr())?
        };
        Ok(match check_or_decline("orgqr", status)? {
            None => CusolverCallOutcome::Ran,
            Some(status) => CusolverCallOutcome::Declined(status),
        })
    })
}

/// The layout branch of the CPU `_work` thunk around `orgqr_factor`:
/// column-major passes the caller's buffer through `lda`; row-major raises the
/// `-5` of Fortran argument numbering on an illegal leading dimension (a host
/// check here), relays the operand out into a tight column-major scratch
/// (`lda_t = m.max(1)`), calls the routine and writes the factor back on a
/// non-failing `info`.
impl<T> CusolverOrgqrDriverAPI<T> for DeviceCuda
where
    T: CudaBlasFloat + CusolverOrgqrScalar,
{
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_orgqr(
        device: &DeviceCuda,
        order: FlagOrder,
        m: usize,
        n: usize,
        k: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        tau: &Tensor<T, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()> {
        // Check leading dimension(s): LAPACK's argument 5 is a host check here
        // (the CPU thunk reports `-6`; the message follows the routine)
        if order == RowMajor {
            rstsr_assert!(
                lda >= n,
                InvalidLayout,
                "Lapack ORGQR: illegal leading dimension of A (Fortran argument 5)"
            )?;
        }
        // Allocate memory for temporary array(s) and transpose input matrix
        // SAFETY: `a` is a live operand block
        let mut packed = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
        // Call LAPACK function and adjust info
        // SAFETY: `packed` is the operand as the routine sees it, `tau` is contiguous
        unsafe { orgqr_factor(device, m, n, k, packed.ptr(), packed.ld(), tau.as_ptr(), info)? };
        // Transpose output matrix (the CPU thunk: on `info >= 0`)
        // SAFETY: `packed` borrows `a`, which is unchanged in layout
        unsafe { unpack_c2r(device, order, &packed, a.view_mut(), "A", info) }
    }
}
