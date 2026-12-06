//! The CUDA `sygvd` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_eigh::sygvd` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>` and its driver packs a row-major
//! operand into a column-major scratch).
//!
//! The substitutions: the driver enqueues `cusolverDn<t>sygvd` on the stream and
//! writes `info` to device memory; `map_lapack_info` becomes the info contract —
//! a failed matrix is NaN-filled and recorded in the stream's poison slot, or
//! raised under the `linalg_check_info` flag. A row-major buffer is served
//! through the `potrf` `uplo.flip()` instead of the CPU's packing, and the
//! eigenvectors it leaves behind are transposed back in place.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::kernels::transpose::transpose_conj_in_place;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{
    cusolverDnChegvd, cusolverDnChegvd_bufferSize, cusolverDnDsygvd, cusolverDnDsygvd_bufferSize, cusolverDnSsygvd,
    cusolverDnSsygvd_bufferSize, cusolverDnZhegvd, cusolverDnZhegvd_bufferSize,
};
use derive_builder::Builder;
use duplicate::duplicate_item;
use num::Complex;

/// The scalars the `cusolverDn<t>(sygvd|hegvd)` pair covers: one routine per
/// dtype, the complex stem being `he`. The FFI atom is
/// [`CusolverScalar::Atom`], a fact of the library, not of the routine.
pub trait CusolverSygvdScalar: CudaBlasFloat + CusolverScalar {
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
        let mut lwork_i32 = 0i32;
        // SAFETY: the caller guarantees live `a`, `b` and `w`
        let status = unsafe {
            buffer_size_func(
                handle.cu(),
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
        crate::cusolver_wrap::check("sygvd buffer size", status)?;
        *lwork = usize::try_from(lwork_i32)?;
        Ok(())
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
            sygvd_func(
                handle.cu(),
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
        crate::cusolver_wrap::check("sygvd", status)
    }
}

/// The CPU builder's output pair: the eigenvalues and the overwritten matrix.
type SygvdOutput<'a, T> =
    (Tensor<<T as num::complex::ComplexFloat>::Real, DeviceCuda, Ix1>, TensorMutable2<'a, T, DeviceCuda>);
/// The CUDA twin of `SYGVD_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct SYGVD_<'a, 'b, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
    #[builder(setter(into))]
    pub b: TensorReference<'b, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "1")]
    pub itype: i32,
    #[builder(setter(into), default = "'V'")]
    pub jobz: char,
    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, T> SYGVD_<'a, '_, T>
where
    T: CusolverSygvdScalar,
    T::Real: CudaDType,
{
    /// The generalized Hermitian eigenpairs of `(a, b)` (the CPU builder's
    /// contract): `w` ascending and `a` overwritten with the eigenvectors, one
    /// per column; `b` is consumed as scratch and never written back. A mutable
    /// input is written through for every layout; an immutable one is solved
    /// from a copy. A c-prefer buffer is served through its transposed view
    /// (`uplo` flipped) and the eigenvectors are restored in place. The call is
    /// enqueued, never waited for: by default a failed matrix is NaN-filled
    /// (both outputs) and the first failure is recorded in the stream's poison
    /// slot ([`crate::linalg::poisoned`]); under the `linalg_check_info` flag
    /// the call raises instead.
    pub fn internal_run(self) -> Result<SygvdOutput<'a, T>> {
        let Self { a, b, itype, jobz, uplo } = self;

        rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
        let device = a.device().clone();
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;
        let mut b = overwritable_convert_with_order(b, order)?;

        let n = a.view().nrow();
        rstsr_assert_eq!(a.view().shape(), &[n, n], InvalidLayout)?;
        rstsr_assert_eq!(b.view().shape(), &[n, n], InvalidLayout)?;

        // empty A: no eigenvalues
        if n == 0 {
            let w = zeros_f(([0], &device))?.into_dim::<Ix1>();
            return Ok((w, a.clone_to_mut()));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let ldb = b.view().testify_ld(order, "B")?;
        let mut w = unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() };
        let ptr_a = a.view_mut().as_mut_ptr();
        let ptr_b = b.view_mut().as_mut_ptr();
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
        // SAFETY: `a`, `b` and `w` are live device pointers (alignment only)
        unsafe { T::sygvd_buffer_size(handle, itype, jobz, uplo_call, n, ptr_a, lda, ptr_b, ldb, ptr_w, &mut lwork)? };
        // the queried size, floored at one element
        let lwork = lwork.max(1);
        let mut workspace = CudaBuffer::<T>::new_f(device.stream(), lwork)?;
        let info = InfoSlot::new_f(device.stream(), "Lapack SYGVD")?;
        // SAFETY: `a`/`b` are live n x n buffers with leading dimensions `lda`/
        // `ldb` (checked above); `w` is n long; the workspace is sized by the query
        unsafe {
            T::sygvd(
                handle,
                itype,
                jobz,
                uplo_call,
                n,
                ptr_a,
                lda,
                ptr_b,
                ldb,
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

    /// The generalized Hermitian eigenpairs of `(a, b)` (the CPU builder's `run`).
    pub fn run(self) -> Result<SygvdOutput<'a, T>> {
        self.internal_run()
    }
}

pub type SYGVD<'a, 'b, T> = SYGVD_Builder<'a, 'b, T>;
pub type SSYGVD<'a, 'b> = SYGVD<'a, 'b, f32>;
pub type DSYGVD<'a, 'b> = SYGVD<'a, 'b, f64>;
pub type CHEGVD<'a, 'b> = SYGVD<'a, 'b, Complex<f32>>;
pub type ZHEGVD<'a, 'b> = SYGVD<'a, 'b, Complex<f64>>;
