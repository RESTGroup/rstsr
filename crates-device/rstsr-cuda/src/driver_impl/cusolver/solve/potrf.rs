//! The CUDA `potrf` translation: the twin of `driver_impl/lapack/solve/potrf.rs`
//! (ADR-0009), tier for tier — the typed FFI entry ([`CusolverPotrfScalar`],
//! the `lapack_ffi::lapack::func_` of the CPU file), the `_work` tier with the
//! layout branch ([`potrf_work`]) and the driver tier with the workspace
//! query, the workspace and the compute call as two statements (the
//! [`CusolverPotrfDriverAPI`] impl for [`DeviceCuda`]). The builder above it
//! (`linalg/lapack_solve/potrf.rs`) holds the seam trait and maps `info` (the
//! CPU's `map_lapack_info` is the info contract here: a failed matrix is
//! NaN-filled and recorded in the stream's poison slot, or raised under the
//! `linalg_check_info` flag).

use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_solve::potrf::CusolverPotrfDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{
    cusolverDnCpotrf, cusolverDnCpotrf_bufferSize, cusolverDnDpotrf, cusolverDnDpotrf_bufferSize, cusolverDnSpotrf,
    cusolverDnSpotrf_bufferSize, cusolverDnZpotrf, cusolverDnZpotrf_bufferSize,
};
use duplicate::duplicate_item;
use num::Complex;

/// The scalars `cusolverDn<t>potrf` covers: one routine per dtype. The FFI
/// atom is [`CusolverScalar::Atom`], a fact of the library, not of the routine.
pub trait CusolverPotrfScalar: CudaBlasFloat + CusolverScalar {
    /// `cusolverDn<t>potrf_bufferSize`: the workspace in elements.
    ///
    /// # Safety
    /// `a` a live device pointer (alignment only).
    unsafe fn potrf_buffer_size(
        handle: &CusolverHandle,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        lwork: &mut usize,
    ) -> Result<()>;

    /// One column-major `cusolverDn<t>potrf` call, enqueued on the handle's
    /// stream; `info` is written to device memory.
    ///
    /// # Safety
    /// `a`, `workspace`, `info` live device pointers on the handle's stream;
    /// `workspace` at least `lwork` elements.
    #[allow(clippy::too_many_arguments)]
    unsafe fn potrf(
        handle: &CusolverHandle,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()>;
}

#[duplicate_item(
    T             potrf_func        buffer_size_func;
   [f32          ] [cusolverDnSpotrf] [cusolverDnSpotrf_bufferSize];
   [f64          ] [cusolverDnDpotrf] [cusolverDnDpotrf_bufferSize];
   [Complex<f32> ] [cusolverDnCpotrf] [cusolverDnCpotrf_bufferSize];
   [Complex<f64> ] [cusolverDnZpotrf] [cusolverDnZpotrf_bufferSize];
)]
impl CusolverPotrfScalar for T {
    unsafe fn potrf_buffer_size(
        handle: &CusolverHandle,
        uplo: FlagUpLo,
        n: usize,
        a: *const Self,
        lda: usize,
        lwork: &mut usize,
    ) -> Result<()> {
        let mut lwork_i32 = 0i32;
        // SAFETY: the caller guarantees a live `a`
        let status = unsafe {
            buffer_size_func(
                handle.cu(),
                flags::uplo(uplo),
                i32::try_from(n)?,
                // the library declares `a` mutable; it is used for alignment only
                a.cast::<Self::Atom>().cast_mut(),
                i32::try_from(lda)?,
                &mut lwork_i32,
            )
        };
        crate::cusolver_wrap::check("potrf buffer size", status)?;
        *lwork = usize::try_from(lwork_i32)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn potrf(
        handle: &CusolverHandle,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()> {
        // SAFETY: the caller guarantees live `a`, `workspace`, `info`
        let status = unsafe {
            potrf_func(
                handle.cu(),
                flags::uplo(uplo),
                i32::try_from(n)?,
                a.cast::<Self::Atom>(),
                i32::try_from(lda)?,
                workspace,
                i32::try_from(lwork)?,
                info,
            )
        };
        crate::cusolver_wrap::check("potrf", status)
    }
}

/// The LAPACKE `_work` tier of `potrf`: the layout branch of the CPU thunk.
/// Column-major: the caller's buffer through the given `lda`. Row-major: an
/// illegal leading dimension is the `-4` of Fortran argument numbering, a host
/// check here; the operand is relaid out into a tight column-major scratch
/// (`lda_t = n.max(1)`), the routine is called on it with `uplo` as given, and
/// the factor is written back — on `info == 0` only, which the kernel reads
/// on the device.
///
/// # Safety
/// `a` a live `[n, n]` operand on the device; `workspace` `lwork` atoms; all
/// on the device's stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn potrf_work<T: CusolverPotrfScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    uplo: FlagUpLo,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    workspace: *mut T::Atom,
    lwork: usize,
    info: &InfoSlot,
) -> Result<()> {
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    match order {
        ColMajor => T::potrf(handle, uplo, n, a.view_mut().as_mut_ptr(), lda, workspace, lwork, info.device_ptr()),
        RowMajor => {
            // Check leading dimension(s): the CPU thunk's `-4` is a host check here
            rstsr_assert!(
                lda >= n,
                InvalidLayout,
                "Lapack POTRF: illegal leading dimension of A (Fortran argument 4)"
            )?;
            // Allocate memory for temporary array(s) and transpose input matrices
            let mut packed = pack_r2c(device, order, a.view_mut(), "A")?;
            // Call LAPACK function and adjust info
            T::potrf(handle, uplo, n, packed.ptr(), packed.ld(), workspace, lwork, info.device_ptr())?;
            // Transpose output matrices (the CPU thunk: only on `info == 0`)
            unpack_c2r(device, order, &packed, a.view_mut(), "A", info)
        },
    }
}

/// The LAPACKE high tier of `potrf`: the workspace query (cuSOLVER's
/// `bufferSize` entry), the workspace, then the compute call through the
/// `_work` tier — two separate statements.
impl<T> CusolverPotrfDriverAPI<T> for DeviceCuda
where
    T: CusolverPotrfScalar,
{
    unsafe fn driver_potrf(
        device: &DeviceCuda,
        order: FlagOrder,
        uplo: FlagUpLo,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        info: &InfoSlot,
    ) -> Result<()> {
        let handle = device
            .stream()
            .cusolver()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
        let mut lwork = 0;
        T::potrf_buffer_size(handle, uplo, n, a.view().as_ptr(), lda, &mut lwork)?;
        // the queried size, floored at one element (the CPU's `MAX(1, ·)` clamp)
        let lwork = lwork.max(1);
        // allocate memory for work arrays
        // (a failed allocation is the CPU's `-1010`, raised as a `MemoryError`)
        let mut workspace = CudaBuffer::<T>::new_f(device.stream(), lwork)?;
        // call the routine
        potrf_work(device, order, uplo, n, a, lda, workspace.device_ptr_mut() as *mut T::Atom, lwork, info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::info::InfoRule;

    /// The leading-dimension check of the `_work` tier, the CPU thunk's
    /// `-4`: an operand whose row stride is below `n` is refused on the host
    /// before anything is enqueued (the builder's own `testify_ld` would
    /// refuse it earlier; the tier keeps the CPU thunk's check).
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
        let mut workspace = CudaBuffer::<f64>::new_f(device.stream(), 1).rstsr_unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack POTRF", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: live buffers; the call must refuse before enqueuing
        let err = unsafe { potrf_work(&device, RowMajor, Lower, 2, &mut a, 1, workspace.device_ptr_mut(), 1, &info) }
            .expect_err("refused");
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");
    }

    /// The row-major arm through the pack bridge: the factor lands in the
    /// lower triangle of the caller's buffer (the CPU thunk's c2r write-back).
    #[test]
    fn row_major_operand_is_factored_through_the_bridge() {
        if !crate::registry::is_available() {
            return;
        }
        use rstsr::prelude::*;
        let device = DeviceCuda::new(0);
        // A = [[4, 2], [2, 3]], row-major contiguous
        let a = rt::asarray((vec![4.0f64, 2.0, 2.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let info = InfoSlot::new_f(device.stream(), "Lapack POTRF", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: `a` is a live 2 x 2 operand
        unsafe { DeviceCuda::driver_potrf(&device, RowMajor, Lower, 2, &mut a, 2, &info) }.rstsr_unwrap();
        let view = a.view();
        let contig = view.to_contig(RowMajor);
        let host = DeviceToCpuAPI::<f64>::to_cpu_vec(contig.storage()).rstsr_unwrap();
        assert!((host[0] - 2.0).abs() < 1e-12, "{host:?}");
        assert!((host[2] - 1.0).abs() < 1e-12, "{host:?}");
        assert!((host[3] - 2.0f64.sqrt()).abs() < 1e-12, "{host:?}");
    }
}
