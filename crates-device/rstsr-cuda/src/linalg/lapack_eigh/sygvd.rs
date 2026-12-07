//! The CUDA `sygvd` translation: the twin of `driver_impl/lapack/eigh/sygvd.rs`
//! (ADR-0009) and `lapack_eigh::sygvd` (ADR-0010) of the BLAS devices, tier
//! for tier — the typed FFI entry ([`CusolverSygvdScalar`]), the `_work`
//! tier with the layout branch (`sygvd_work`), the high tier with the
//! query, the workspace and the compute call as two statements
//! (`driver_sygvd`), and the builder calling the driver tier and mapping
//! `info` (the CPU's `map_lapack_info` is the info contract here: a failed
//! matrix is NaN-filled and recorded in the stream's poison slot, or raised
//! under the `linalg_check_info` flag).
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
use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::InfoSlot;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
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

/// The LAPACKE `_work` tier of `sygvd`: the layout branch of the CPU
/// thunk. Column-major: the caller's buffers through their `lda`/`ldb`.
/// Row-major: an illegal leading dimension is the `-5`/`-7` of Fortran
/// argument numbering (written to `info`, as the thunk writes it); the pair
/// is relaid out into tight column-major scratches, the routine is called
/// on them with `uplo` as given, and both operands are written back — on
/// `info == 0` only, which the kernels read on the device.
///
/// # Safety
/// `a`, `b` live `[n, n]` operands on the device; `w` `n` reals; `workspace`
/// `lwork` atoms; all on the device's stream.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sygvd_work<T: CusolverSygvdScalar>(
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
    // Check leading dimension(s): the CPU thunk's `-5`/`-7` are host checks
    // here, raised as the builder's `testify_ld` raises them (device memory
    // is not written from the host)
    if order == RowMajor {
        rstsr_assert!(
            a.view().ld(RowMajor).is_none_or(|lda| lda >= n),
            InvalidLayout,
            "Lapack SYGVD: illegal leading dimension of A (Fortran argument 7)"
        )?;
        rstsr_assert!(
            b.view().ld(RowMajor).is_none_or(|ldb| ldb >= n),
            InvalidLayout,
            "Lapack SYGVD: illegal leading dimension of B (Fortran argument 9)"
        )?;
    }
    // Allocate memory for temporary array(s) and transpose input matrices
    let mut packed_a = pack_r2c(device, order, a.view_mut(), "A")?;
    let mut packed_b = pack_r2c(device, order, b.view_mut(), "B")?;
    T::sygvd(
        handle,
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
    )?;
    // Transpose output matrices (the CPU thunk: only on `info == 0`; both
    // operands, as the CPU bridge does)
    unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info)?;
    unpack_c2r(device, order, &packed_b, b.view_mut(), "B", info)?;
    drop((packed_a, packed_b));
    Ok(())
}

/// The LAPACKE high tier of `sygvd`: the workspace query (cuSOLVER's
/// `bufferSize` entry), the workspace, then the compute call through the
/// `_work` tier — two separate statements.
///
/// # Safety
/// As `sygvd_work`; the query reads `a`, `b` and `w` for alignment only.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn driver_sygvd<T: CusolverSygvdScalar>(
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
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    // Query optimal working array(s) size: no packing needed (the CPU thunk's
    // query short-circuit; a Hermitian buffer read in the other order is its
    // conjugate transpose, of the same workspace)
    let (lda_query, ldb_query) = match order {
        ColMajor => (a.view().testify_ld(ColMajor, "A")?, b.view().testify_ld(ColMajor, "B")?),
        RowMajor => (n.max(1), n.max(1)),
    };
    let mut lwork = 0;
    T::sygvd_buffer_size(
        handle,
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
    )?;
    // the queried size, floored at one element (the CPU's `MAX(1, ·)` clamp)
    let lwork = lwork.max(1);
    // allocate memory for work arrays
    // (a failed allocation is the CPU's `-1010`, raised as a `MemoryError`)
    let mut workspace = CudaBuffer::<T::Atom>::new_f(device.stream(), lwork)?;
    // call the routine
    sygvd_work(device, order, itype, jobz, uplo, n, a, b, w, workspace.device_ptr_mut(), lwork, info)
}

impl<'a, T> SYGVD_<'a, '_, T>
where
    T: CusolverSygvdScalar,
{
    /// The generalized Hermitian eigenpairs of `(a, b)` (the CPU builder's
    /// contract): `w` ascending and `a` overwritten with the eigenvectors,
    /// one per column; `b` is consumed as scratch and never written back. A
    /// mutable input is written through for every layout; an immutable one
    /// is solved from a copy. The call is enqueued, never waited for: by
    /// default a failed matrix is NaN-filled (both outputs) and the first
    /// failure is recorded in the stream's poison slot
    /// ([`crate::linalg::poisoned`]); under the `linalg_check_info` flag the
    /// call raises instead.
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

        let mut w = unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() };
        let ptr_w = w.as_mut_ptr();
        let info = InfoSlot::new_f(device.stream(), "Lapack SYGVD")?;

        // run driver
        // SAFETY: `a` and `b` are live n x n operands, `w` is n long
        unsafe { driver_sygvd(&device, order, itype, jobz, uplo, n, &mut a, &mut b, ptr_w, &info)? };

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
