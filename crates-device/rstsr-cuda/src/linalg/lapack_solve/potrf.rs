//! The CUDA `potrf` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_solve::potrf` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`).
//!
//! The substitutions: the driver call enqueues `cusolverDn<t>potrf` on the
//! stream and writes `info` to device memory; `map_lapack_info` becomes the
//! info contract — a failed matrix is NaN-filled and recorded in the stream's
//! poison slot without a host read or, under the `linalg_check_info` flag, read
//! back and raised as on the CPU.

use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{
    cusolverDnCpotrf, cusolverDnCpotrf_bufferSize, cusolverDnDpotrf, cusolverDnDpotrf_bufferSize, cusolverDnSpotrf,
    cusolverDnSpotrf_bufferSize, cusolverDnZpotrf, cusolverDnZpotrf_bufferSize,
};
use derive_builder::Builder;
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

/// The CUDA twin of `POTRF_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct POTRF_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, T> POTRF_<'a, T>
where
    T: CusolverPotrfScalar,
{
    /// Factor the Hermitian matrix `a` in place (the CPU builder's contract):
    /// a mutable input is written through for every layout; an immutable one
    /// is factored from a copy. A c-prefer buffer is factored through its
    /// transposed view (`uplo` flipped). The call is enqueued, never waited
    /// for: by default a failed matrix is NaN-filled and the first failure is
    /// recorded in the stream's poison slot ([`crate::linalg::poisoned`]);
    /// under the `linalg_check_info` flag the call raises instead.
    pub fn internal_run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> {
        let Self { a, uplo } = self;

        let device = a.device().clone();
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let mut a = overwritable_convert(a)?;
        let layout_order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());

        // perform check
        rstsr_assert_eq!(a.view().nrow(), a.view().ncol(), InvalidLayout, "Lapack POTRF: A must be square")?;

        let n = a.view().nrow();

        // empty A: nothing to factor
        if n == 0 {
            return Ok(a.clone_to_mut());
        }

        // a c-prefer buffer is factored through its transposed view (see the docstring)
        let uplo_call = match layout_order {
            ColMajor => uplo,
            RowMajor => uplo.flip(),
        };
        let lda = a.view().testify_ld(layout_order, "A")?;
        let ptr_a = a.view_mut().as_mut_ptr();

        // perform the call: the workspace and the info slot are allocated per call
        let handle = device
            .stream()
            .cusolver()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
        let mut lwork = 0;
        // SAFETY: `a` is a live device pointer (alignment only)
        unsafe { T::potrf_buffer_size(handle, uplo_call, n, ptr_a, lda, &mut lwork)? };
        // the queried size, floored at one element
        let lwork = lwork.max(1);
        let mut workspace = crate::buffer::CudaBuffer::<T>::new_f(device.stream(), lwork)?;
        let info = InfoSlot::new_f(device.stream(), "Lapack POTRF")?;
        // SAFETY: `a` is a live n x n buffer with leading dimension `lda`
        // (checked above); the workspace is sized by the query
        unsafe {
            T::potrf(
                handle,
                uplo_call,
                n,
                ptr_a,
                lda,
                workspace.device_ptr_mut() as *mut T::Atom,
                lwork,
                info.device_ptr(),
            )?
        };

        // the info contract (the CPU's `map_lapack_info`): read back and raise under the flag,
        // NaN-fill and record by default
        info.report(&device, a.view())?;

        Ok(a.clone_to_mut())
    }

    /// Factor the Hermitian matrix `a` in place (the CPU builder's `run`).
    pub fn run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> {
        self.internal_run()
    }
}

pub type POTRF<'a, T> = POTRF_Builder<'a, T>;
pub type SPOTRF<'a> = POTRF<'a, f32>;
pub type DPOTRF<'a> = POTRF<'a, f64>;
pub type CPOTRF<'a> = POTRF<'a, Complex<f32>>;
pub type ZPOTRF<'a> = POTRF<'a, Complex<f64>>;
