//! The CUDA `sygvd` translation: the twin of `driver_impl/lapack/eigh/sygvd.rs`
//! (ADR-0009), tier for tier — the typed FFI entry ([`CusolverSygvdScalar`]),
//! the `_work` tier with the layout branch ([`sygvd_work`]) and the driver
//! tier with the query, the workspace and the compute call as two statements
//! (the [`CusolverSygvdDriverAPI`] impl for [`DeviceCuda`]). The builder above
//! it (`linalg/lapack_eigh/sygvd.rs`) holds the seam trait and maps `info`
//! (the CPU's `map_lapack_info` is the info contract here: a failed matrix is
//! NaN-filled and recorded in the stream's poison slot, or raised under the
//! `linalg_check_info` flag).
//!
//! The substitutions the device forces: `info` is device memory, owned by
//! the builder's [`InfoSlot`] and read by the kernel that writes the
//! row-major result back — the CPU thunk's `if *info != 0 { return }`
//! before the write-back, decided on the device with no host wait; and the
//! operands pass as tensor views rather than pointers, which is what the
//! stream-ordered bridge copies need. The layout branch itself is the
//! CPU's: a row-major pair is relaid out into tight column-major scratches
//! (`lda_t = ldb_t = n.max(1)`), the routine is called with `uplo` as
//! given, and both operands are written back only on `info == 0` (the CPU
//! bridge transposes both back; `b` is destroyed by the routine, so the
//! builder reports `info` on `a` and `w` only).

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_eigh::sygvd::CusolverSygvdDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{
    cusolverDnChegvd, cusolverDnChegvd_bufferSize, cusolverDnDsygvd, cusolverDnDsygvd_bufferSize, cusolverDnSsygvd,
    cusolverDnSsygvd_bufferSize, cusolverDnZhegvd, cusolverDnZhegvd_bufferSize,
};
use duplicate::duplicate_item;
use num::Complex;

/// The scalars the `cusolverDn<t>(sygvd|hegvd)` pair covers: one routine per
/// dtype, the complex stem being `he`. The FFI atom is
/// [`CusolverScalar::Atom`], a fact of the library, not of the routine.
pub trait CusolverSygvdScalar: CudaBlasFloat<Real: CudaDType> + CusolverScalar {
    /// `cusolverDn<t>sygvd_bufferSize`: the workspace in elements.
    ///
    /// # Safety
    /// `a`, `b` and `w` live device pointers (alignment only).
    #[allow(clippy::too_many_arguments)]
    unsafe fn sygvd_buffer_size(
        handle: &CusolverHandle,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        b: *const Self,
        ldb: usize,
        w: *const Self::Real,
        lwork: &mut usize,
    ) -> Result<()>;

    /// One column-major `cusolverDn<t>sygvd` call, enqueued on the handle's
    /// stream; `info` is written to device memory.
    ///
    /// # Safety
    /// `a`, `b`, `w`, `workspace`, `info` live device pointers on the handle's
    /// stream; `workspace` at least `lwork` elements.
    #[allow(clippy::too_many_arguments)]
    unsafe fn sygvd(
        handle: &CusolverHandle,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        b: *mut Self,
        ldb: usize,
        w: *mut Self::Real,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()>;

    /// The workspace query on a raw `cusolverDnHandle_t`, returning the
    /// library status for the compute-policy gate.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sygvd_buffer_size_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        b: *const Self,
        ldb: usize,
        w: *const Self::Real,
        lwork: &mut usize,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t>;

    /// The call on a raw `cusolverDnHandle_t`, returning the library status
    /// for the compute-policy gate.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sygvd_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        b: *mut Self,
        ldb: usize,
        w: *mut Self::Real,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t>;
}

#[duplicate_item(
    T             sygvd_func        buffer_size_func;
   [f32          ] [cusolverDnSsygvd] [cusolverDnSsygvd_bufferSize];
   [f64          ] [cusolverDnDsygvd] [cusolverDnDsygvd_bufferSize];
   [Complex<f32> ] [cusolverDnChegvd] [cusolverDnChegvd_bufferSize];
   [Complex<f64> ] [cusolverDnZhegvd] [cusolverDnZhegvd_bufferSize];
)]
impl CusolverSygvdScalar for T {
    unsafe fn sygvd_buffer_size(
        handle: &CusolverHandle,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        b: *const Self,
        ldb: usize,
        w: *const Self::Real,
        lwork: &mut usize,
    ) -> Result<()> {
        // SAFETY: the caller guarantees live `a`, `b` and `w`
        let status =
            unsafe { Self::sygvd_buffer_size_on_handle(handle.cu(), itype, jobz, uplo, n, a, lda, b, ldb, w, lwork)? };
        crate::cusolver_wrap::check("sygvd buffer size", status)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn sygvd_buffer_size_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        b: *const Self,
        ldb: usize,
        w: *const Self::Real,
        lwork: &mut usize,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
        let mut lwork_i32 = 0i32;
        // SAFETY: the caller guarantees live `a`, `b` and `w`
        let status = unsafe {
            buffer_size_func(
                raw_handle,
                flags::itype(itype)?,
                flags::jobz(jobz)?,
                flags::uplo(uplo),
                i32::try_from(n)?,
                // the library declares `a`/`b` mutable; they are used for alignment only
                a.cast::<Self::Atom>().cast_mut(),
                i32::try_from(lda)?,
                b.cast::<Self::Atom>().cast_mut(),
                i32::try_from(ldb)?,
                w,
                &mut lwork_i32,
            )
        };
        if status == cudarc::cusolver::sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
            *lwork = usize::try_from(lwork_i32)?;
        }
        Ok(status)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn sygvd(
        handle: &CusolverHandle,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        b: *mut Self,
        ldb: usize,
        w: *mut Self::Real,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()> {
        // SAFETY: the caller guarantees live `a`, `b`, `w`, `workspace`, `info`
        let status = unsafe {
            Self::sygvd_on_handle(handle.cu(), itype, jobz, uplo, n, a, lda, b, ldb, w, workspace, lwork, info)?
        };
        crate::cusolver_wrap::check("sygvd", status)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn sygvd_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        b: *mut Self,
        ldb: usize,
        w: *mut Self::Real,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
        // SAFETY: the caller guarantees live `a`, `b`, `w`, `workspace`, `info`
        let status = unsafe {
            sygvd_func(
                raw_handle,
                flags::itype(itype)?,
                flags::jobz(jobz)?,
                flags::uplo(uplo),
                i32::try_from(n)?,
                a.cast::<Self::Atom>(),
                i32::try_from(lda)?,
                b.cast::<Self::Atom>(),
                i32::try_from(ldb)?,
                w,
                workspace,
                i32::try_from(lwork)?,
                info,
            )
        };
        Ok(status)
    }
}

/// The LAPACKE `_work` tier of `sygvd`: the layout branch of the CPU
/// thunk. Column-major: the caller's buffers through their `lda`/`ldb`.
/// Row-major: an illegal leading dimension is the `-6`/`-8` of Fortran
/// argument numbering (a host check here, raised as the builder's
/// `testify_ld` raises it); the pair is relaid out into tight column-major
/// scratches, the routine is called on them with `uplo` as given, and both
/// operands are written back — on `info == 0` only, which the kernels read on
/// the device.
///
/// # Safety
/// `a`, `b` live `[n, n]` operands on the device; `w` `n` reals; `workspace`
/// `lwork` atoms; all on the device's stream.
#[allow(clippy::too_many_arguments)]
unsafe fn sygvd_work_on_handle<T: CusolverSygvdScalar>(
    device: &DeviceCuda,
    raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    order: FlagOrder,
    itype: i32,
    jobz: char,
    uplo: FlagUpLo,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    w: *mut T::Real,
    workspace: *mut T::Atom,
    lwork: usize,
    info: &InfoSlot,
) -> Result<CusolverCallOutcome> {
    // Check leading dimension(s): the CPU thunk's `-6`/`-8` are host checks
    // here, raised as the builder's `testify_ld` raises them (device memory
    // is not written from the host)
    if order == RowMajor {
        rstsr_assert!(
            a.view().ld(RowMajor).is_none_or(|lda| lda >= n),
            InvalidLayout,
            "Lapack SYGVD: illegal leading dimension of A (Fortran argument 6)"
        )?;
        rstsr_assert!(
            b.view().ld(RowMajor).is_none_or(|ldb| ldb >= n),
            InvalidLayout,
            "Lapack SYGVD: illegal leading dimension of B (Fortran argument 8)"
        )?;
    }
    // Allocate memory for temporary array(s) and transpose input matrices
    let mut packed_a = pack_r2c(device, order, a.view_mut(), "A")?;
    let mut packed_b = pack_r2c(device, order, b.view_mut(), "B")?;
    let status = unsafe {
        T::sygvd_on_handle(
            raw_handle,
            itype,
            jobz,
            uplo,
            n,
            packed_a.ptr(),
            packed_a.ld(),
            packed_b.ptr(),
            packed_b.ld(),
            w,
            workspace,
            lwork,
            info.device_ptr(),
        )?
    };
    let outcome = match check_or_decline("sygvd", status)? {
        None => CusolverCallOutcome::Ran,
        Some(status) => CusolverCallOutcome::Declined(status),
    };
    // a declined call returns before the write-backs, which only run on a
    // computed pair (the CPU thunk: only on `info == 0`; both operands)
    if matches!(outcome, CusolverCallOutcome::Declined(_)) {
        return Ok(outcome);
    }
    unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info)?;
    unpack_c2r(device, order, &packed_b, b.view_mut(), "B", info)?;
    Ok(outcome)
}

/// The LAPACKE `_work` tier of `sygvd` on the device's own handle.
/// See [`sygvd_work_on_handle`].
///
/// # Safety
/// See [`sygvd_work_on_handle`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn sygvd_work<T: CusolverSygvdScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    itype: i32,
    jobz: char,
    uplo: FlagUpLo,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    w: *mut T::Real,
    workspace: *mut T::Atom,
    lwork: usize,
    info: &InfoSlot,
) -> Result<()> {
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    // SAFETY: live operands; the workspace is the driver tier's allocation
    match unsafe {
        sygvd_work_on_handle(device, handle.cu(), order, itype, jobz, uplo, n, a, b, w, workspace, lwork, info)?
    } {
        CusolverCallOutcome::Ran => Ok(()),
        CusolverCallOutcome::Declined(status) => crate::cusolver_wrap::check("sygvd", status),
    }
}

/// The LAPACKE high tier of `sygvd`: the workspace query (cuSOLVER's
/// `bufferSize` entry), the workspace, then the compute call through the
/// `_work` tier — two separate statements.
impl<T> CusolverSygvdDriverAPI<T> for DeviceCuda
where
    T: CusolverSygvdScalar,
{
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_sygvd(
        device: &DeviceCuda,
        order: FlagOrder,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        w: *mut T::Real,
        info: &InfoSlot,
    ) -> Result<()> {
        run_cusolver_with_rules::<T>(device, "sygvd", |raw_handle| {
            // Query optimal working array(s) size: no packing needed (the CPU
            // thunk's query short-circuit; a Hermitian buffer read in the other
            // order is its conjugate transpose, of the same workspace)
            let (lda_query, ldb_query) = match order {
                ColMajor => (a.view().testify_ld(ColMajor, "A")?, b.view().testify_ld(ColMajor, "B")?),
                RowMajor => (n.max(1), n.max(1)),
            };
            let mut lwork = 0;
            // SAFETY: the sizes are host outputs; the operands are live
            let status = unsafe {
                T::sygvd_buffer_size_on_handle(
                    raw_handle,
                    itype,
                    jobz,
                    uplo,
                    n,
                    a.view().as_ptr(),
                    lda_query,
                    b.view().as_ptr(),
                    ldb_query,
                    w,
                    &mut lwork,
                )?
            };
            if let Some(status) = check_or_decline("sygvd buffer size", status)? {
                return Ok(CusolverCallOutcome::Declined(status));
            }
            // the queried size, floored at one element (the CPU's `MAX(1, ·)` clamp)
            let lwork = lwork.max(1);
            // allocate memory for work arrays
            // (a failed allocation is the CPU's `-1010`, raised as a `MemoryError`)
            let mut workspace = CudaBuffer::<T::Atom>::new_f(device.stream(), lwork)?;
            // call the routine
            // SAFETY: live operands; the workspace is this rule's allocation
            unsafe {
                sygvd_work_on_handle(
                    device,
                    raw_handle,
                    order,
                    itype,
                    jobz,
                    uplo,
                    n,
                    a,
                    b,
                    w,
                    workspace.device_ptr_mut(),
                    lwork,
                    info,
                )
            }
        })
    }
}
