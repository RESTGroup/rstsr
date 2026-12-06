//! The CUDA `syevd` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_eigh::syevd` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>` and its driver packs a row-major
//! operand into a column-major scratch).
//!
//! The substitutions: the driver enqueues `cusolverDn<t>syevd` on the stream
//! and writes `info` to device memory; `map_lapack_info` becomes the info
//! contract — a failed matrix is NaN-filled and recorded in the stream's poison
//! slot, or raised under the `linalg_check_info` flag. A row-major buffer is
//! served through the `potrf` `uplo.flip()` instead of the CPU's packing, and
//! the eigenvectors it leaves behind are transposed back in place.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::kernels::transpose::transpose_conj_in_place;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{
    cusolverDnCheevd, cusolverDnCheevd_bufferSize, cusolverDnDsyevd, cusolverDnDsyevd_bufferSize, cusolverDnSsyevd,
    cusolverDnSsyevd_bufferSize, cusolverDnZheevd, cusolverDnZheevd_bufferSize,
};
use derive_builder::Builder;
use duplicate::duplicate_item;
use num::Complex;

/// The scalars the `cusolverDn<t>(syevd|heevd)` pair covers: one routine per
/// dtype, the complex stem being `he`. The FFI atom is
/// [`CusolverScalar::Atom`], a fact of the library, not of the routine.
pub trait CusolverSyevdScalar: CudaBlasFloat + CusolverScalar {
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

/// The CPU builder's output pair: the eigenvalues and the overwritten matrix.
type SyevdOutput<'a, T> =
    (Tensor<<T as num::complex::ComplexFloat>::Real, DeviceCuda, Ix1>, TensorMutable2<'a, T, DeviceCuda>);
/// The CUDA twin of `SYEVD_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct SYEVD_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "'V'")]
    pub jobz: char,
    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, T> SYEVD_<'a, T>
where
    T: CusolverSyevdScalar,
    T::Real: CudaDType,
{
    /// The Hermitian eigenpairs of `a` (the CPU builder's contract): `w`
    /// ascending and `a` overwritten with the eigenvectors, one per column. A
    /// mutable input is written through for every layout; an immutable one is
    /// solved from a copy. A c-prefer buffer is served through its transposed
    /// view (`uplo` flipped) and the eigenvectors are restored in place. The
    /// call is enqueued, never waited for: by default a failed matrix is
    /// NaN-filled (both outputs) and the first failure is recorded in the
    /// stream's poison slot ([`crate::linalg::poisoned`]); under the
    /// `linalg_check_info` flag the call raises instead.
    pub fn internal_run(self) -> Result<SyevdOutput<'a, T>> {
        let Self { a, jobz, uplo } = self;

        let device = a.device().clone();
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let mut a = overwritable_convert(a)?;
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());

        let [n, m] = *a.view().shape();
        rstsr_assert_eq!(n, m, InvalidLayout)?;

        // empty A: no eigenvalues
        if n == 0 {
            let w = zeros_f(([0], &device))?.into_dim::<Ix1>();
            return Ok((w, a.clone_to_mut()));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let mut w = unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() };
        let ptr_a = a.view_mut().as_mut_ptr();
        let ptr_w = w.as_mut_ptr();

        // a c-prefer buffer is served through its transposed view (see the docstring)
        let uplo_call = match order {
            ColMajor => uplo,
            RowMajor => uplo.flip(),
        };
        let handle = device
            .stream()
            .cusolver()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
        let mut lwork = 0;
        // SAFETY: `a` and `w` are live device pointers (alignment only)
        unsafe { T::syevd_buffer_size(handle, jobz, uplo_call, n, ptr_a, lda, ptr_w, &mut lwork)? };
        // the queried size, floored at one element
        let lwork = lwork.max(1);
        let mut workspace = CudaBuffer::<T>::new_f(device.stream(), lwork)?;
        let info = InfoSlot::new_f(device.stream(), "Lapack SYEVD")?;
        // SAFETY: `a` is a live n x n buffer with leading dimension `lda`
        // (checked above); `w` is n long; the workspace is sized by the query
        unsafe {
            T::syevd(
                handle,
                jobz,
                uplo_call,
                n,
                ptr_a,
                lda,
                ptr_w,
                workspace.device_ptr_mut() as *mut T::Atom,
                lwork,
                info.device_ptr(),
            )?
        };

        // the transposed view leaves Vᵀ / Vᴴ behind: restore V in place
        if order == RowMajor && jobz == 'V' {
            transpose_conj_in_place(&device, a.view())?;
        }

        // the info contract (the CPU's `map_lapack_info`), one report per output
        info.report(&device, a.view())?;
        info.report(&device, w.view())?;

        Ok((w, a.clone_to_mut()))
    }

    /// The Hermitian eigenpairs of `a` (the CPU builder's `run`).
    pub fn run(self) -> Result<SyevdOutput<'a, T>> {
        self.internal_run()
    }
}

pub type SYEVD<'a, T> = SYEVD_Builder<'a, T>;
pub type SSYEVD<'a> = SYEVD<'a, f32>;
pub type DSYEVD<'a> = SYEVD<'a, f64>;
pub type CHEEVD<'a> = SYEVD<'a, Complex<f32>>;
pub type ZHEEVD<'a> = SYEVD<'a, Complex<f64>>;
