//! The CUDA `syevd` translation: the twin of `driver_impl/lapack/eigh/syevd.rs`
//! (ADR-0009), tier for tier — the typed FFI entry ([`CusolverSyevdScalar`],
//! the `lapack_ffi::lapack::func_` of the CPU file), the `_work` tier with the
//! layout branch ([`syevd_work`]) and the driver tier with query, workspace
//! and the compute call as two statements (the [`CusolverSyevdDriverAPI`]
//! impl for [`DeviceCuda`]). The builder above it
//! (`linalg/lapack_eigh/syevd.rs`) holds the seam trait and maps `info` (the
//! CPU's `map_lapack_info` is the info contract here: a failed matrix is
//! NaN-filled and recorded in the stream's poison slot, or raised under the
//! `linalg_check_info` flag).
//!
//! The substitutions the device forces: `info` is device memory, owned by
//! the builder's [`InfoSlot`] and read by the kernel that writes the
//! row-major result back — the CPU thunk's `if *info != 0 { return }`
//! before the write-back, decided on the device with no host wait; and the
//! operands pass as tensor views rather than pointers, which is what the
//! stream-ordered bridge copies need. The layout branch itself is the
//! CPU's: a row-major `A` is relaid out into a tight column-major scratch
//! (`lda_t = n.max(1)`), the routine is called with `uplo` as given, and
//! the result is written back only on `info == 0`.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_eigh::syevd::CusolverSyevdDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{
    cusolverDnCheevd, cusolverDnCheevd_bufferSize, cusolverDnDsyevd, cusolverDnDsyevd_bufferSize, cusolverDnSsyevd,
    cusolverDnSsyevd_bufferSize, cusolverDnZheevd, cusolverDnZheevd_bufferSize,
};
use duplicate::duplicate_item;
use num::Complex;

/// The scalars the `cusolverDn<t>(syevd|heevd)` pair covers: one routine per
/// dtype, the complex stem being `he`. The FFI atom is
/// [`CusolverScalar::Atom`], a fact of the library, not of the routine. The
/// real type is a [`CudaDType`]: the eigenvalues are written as `T::Real`.
pub trait CusolverSyevdScalar: CudaBlasFloat<Real: CudaDType> + CusolverScalar {
    /// `cusolverDn<t>syevd_bufferSize`: the workspace in elements.
    ///
    /// # Safety
    /// `a` and `w` live device pointers (alignment only).
    #[allow(clippy::too_many_arguments)]
    unsafe fn syevd_buffer_size(
        handle: &CusolverHandle,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        w: *const Self::Real,
        lwork: &mut usize,
    ) -> Result<()>;

    /// One column-major `cusolverDn<t>syevd` call, enqueued on the handle's
    /// stream; `info` is written to device memory.
    ///
    /// # Safety
    /// `a`, `w`, `workspace`, `info` live device pointers on the handle's
    /// stream; `workspace` at least `lwork` elements.
    #[allow(clippy::too_many_arguments)]
    unsafe fn syevd(
        handle: &CusolverHandle,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        w: *mut Self::Real,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()>;
}

#[duplicate_item(
    T             syevd_func        buffer_size_func;
   [f32          ] [cusolverDnSsyevd] [cusolverDnSsyevd_bufferSize];
   [f64          ] [cusolverDnDsyevd] [cusolverDnDsyevd_bufferSize];
   [Complex<f32> ] [cusolverDnCheevd] [cusolverDnCheevd_bufferSize];
   [Complex<f64> ] [cusolverDnZheevd] [cusolverDnZheevd_bufferSize];
)]
impl CusolverSyevdScalar for T {
    unsafe fn syevd_buffer_size(
        handle: &CusolverHandle,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        w: *const Self::Real,
        lwork: &mut usize,
    ) -> Result<()> {
        let mut lwork_i32 = 0i32;
        // SAFETY: the caller guarantees live `a` and `w`
        let status = unsafe {
            buffer_size_func(
                handle.cu(),
                flags::jobz(jobz)?,
                flags::uplo(uplo),
                i32::try_from(n)?,
                // the library declares `a` mutable; it is used for alignment only
                a.cast::<Self::Atom>().cast_mut(),
                i32::try_from(lda)?,
                w,
                &mut lwork_i32,
            )
        };
        crate::cusolver_wrap::check("syevd buffer size", status)?;
        *lwork = usize::try_from(lwork_i32)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn syevd(
        handle: &CusolverHandle,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        w: *mut Self::Real,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()> {
        // SAFETY: the caller guarantees live `a`, `w`, `workspace`, `info`
        let status = unsafe {
            syevd_func(
                handle.cu(),
                flags::jobz(jobz)?,
                flags::uplo(uplo),
                i32::try_from(n)?,
                a.cast::<Self::Atom>(),
                i32::try_from(lda)?,
                w,
                workspace,
                i32::try_from(lwork)?,
                info,
            )
        };
        crate::cusolver_wrap::check("syevd", status)
    }
}

/// The LAPACKE `_work` tier of `syevd`: the layout branch of the CPU
/// thunk. Column-major: the caller's buffer through its `lda`. Row-major:
/// `lda < n` is the `-5` of Fortran argument numbering (a host check raised
/// as `InvalidLayout`, as the builder's `testify_ld`); the operand is relaid
/// out into a tight
/// column-major scratch (`lda_t = n.max(1)`), the routine is called on it
/// with `uplo` as given, and the eigenvectors are written back — on
/// `info == 0` only, which the kernel reads on the device.
///
/// # Safety
/// `a` a live `[n, n]` operand on the device; `w` `n` reals; `workspace`
/// `lwork` atoms; all on the device's stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn syevd_work<T: CusolverSyevdScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    jobz: char,
    uplo: FlagUpLo,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    w: *mut T::Real,
    workspace: *mut T::Atom,
    lwork: usize,
    info: &InfoSlot,
) -> Result<()> {
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    // Check leading dimension(s): the CPU thunk's `-5` is a host check here,
    // raised as the builder's `testify_ld` raises it (device memory is not
    // written from the host)
    rstsr_assert!(
        order == ColMajor || a.view().ld(RowMajor).is_none_or(|lda| lda >= n),
        InvalidLayout,
        "Lapack SYEVD: illegal leading dimension of A (Fortran argument 5)"
    )?;
    // Allocate memory for temporary array(s) and transpose input matrices
    let mut packed = pack_r2c(device, order, a.view_mut(), "A")?;
    T::syevd(handle, jobz, uplo, n, packed.ptr(), packed.ld(), w, workspace, lwork, info.device_ptr())?;
    // Transpose output matrices (the CPU thunk: only on `info == 0`)
    unpack_c2r(device, order, &packed, a.view_mut(), "A", info)
}

/// The LAPACKE high tier of `syevd`: the workspace query (cuSOLVER's
/// `bufferSize` entry, the routine's own query), the workspace, then the
/// compute call through the `_work` tier — two separate statements.
impl<T> CusolverSyevdDriverAPI<T> for DeviceCuda
where
    T: CusolverSyevdScalar,
{
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_syevd(
        device: &DeviceCuda,
        order: FlagOrder,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        w: *mut T::Real,
        info: &InfoSlot,
    ) -> Result<()> {
        let handle = device
            .stream()
            .cusolver()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
        // Query optimal working array(s) size: no packing needed (a row-major
        // Hermitian buffer read column-major is its conjugate transpose, of the
        // same workspace) — the CPU thunk's query short-circuit
        let lda_query = match order {
            ColMajor => a.view().testify_ld(ColMajor, "A")?,
            RowMajor => n.max(1),
        };
        let mut lwork = 0;
        T::syevd_buffer_size(handle, jobz, uplo, n, a.view().as_ptr(), lda_query, w, &mut lwork)?;
        // the queried size, floored at one element (the CPU's `MAX(1, ·)` clamp)
        let lwork = lwork.max(1);
        // allocate memory for work arrays
        // (a failed allocation is the CPU's `-1010`, raised as a `MemoryError`)
        let mut workspace = CudaBuffer::<T::Atom>::new_f(device.stream(), lwork)?;
        // call the routine
        syevd_work(device, order, jobz, uplo, n, a, w, workspace.device_ptr_mut(), lwork, info)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::info::InfoRule;

    /// The leading-dimension check of the `_work` tier, the CPU thunk's
    /// `-5`: an operand whose row stride is below `n` is refused on the host
    /// before anything is enqueued (the builder path reaches the tier's
    /// check for a row-major operand; the tier keeps the CPU thunk's check).
    #[test]
    fn work_tier_refuses_a_short_leading_dimension() {
        if !crate::registry::is_available() {
            return;
        }
        use rstsr::prelude::*;
        let device = DeviceCuda::new(0);
        // strides [1, 1] for a [2, 2] block: a row-major leading dimension of
        // 1, below n (the layout is built raw: the tensor API refuses overlap)
        let raw = crate::transfer::h2d_full(&device, vec![1.0f64, 2.0, 3.0, 4.0]).rstsr_unwrap();
        let storage = Storage::new(DataOwned::from(raw), device.clone());
        // SAFETY: a [2, 2] block through [1, 1] lies inside the 4-element buffer
        let layout = unsafe { Layout::new_unchecked([2usize, 2], [1isize, 1], 0) };
        let buf: Tensor<f64, DeviceCuda, Ix2> = unsafe { TensorBase::new_unchecked(storage, layout) };
        let mut a = TensorMutable::Owned(buf);
        let mut w = unsafe { empty_f(([2].c(), &device)) }.rstsr_unwrap().into_dim::<Ix1>();
        let mut workspace = CudaBuffer::<f64>::new_f(device.stream(), 1).rstsr_unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack SYEVD", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: live buffers; the call must refuse before enqueuing
        let err = unsafe {
            syevd_work(&device, RowMajor, 'N', Lower, 2, &mut a, w.as_mut_ptr(), workspace.device_ptr_mut(), 1, &info)
        }
        .expect_err("refused");
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");
    }
}
