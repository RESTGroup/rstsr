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
//!
//! On HIP, the imaginary part of the packed A diagonal is zeroed before the
//! compute call (LAPACK ignores it, hipSOLVER does not); B is not canonicalized.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::eigh::xsygvd::{xsygvd_available, xsygvd_driver};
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
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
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
    #[cfg(rstsr_hip)]
    {
        // hipSOLVER reads the diagonal imaginary part; LAPACK ignores it.
        let (a_ptr, lda) = (packed_a.ptr(), packed_a.ld());
        // SAFETY: the packed A is live and sized by the driver tier
        unsafe {
            crate::kernels::eigh::zero_diagonal_imag(device, a_ptr, n, lda)?;
        }
    }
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
/// See `sygvd_work_on_handle`.
///
/// # Safety
/// See `sygvd_work_on_handle`.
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
        .ok_or_else(|| rstsr_error!(UnImplemented, "{}", crate::backend::SOLVER_UNAVAILABLE))?;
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
        // the generic 64-bit route (CUDA >= 13.2) where the loaded library has it
        if xsygvd_available() {
            // SAFETY: the caller's contract is this function's
            return unsafe { xsygvd_driver(device, order, itype, jobz, uplo, n, a, b, w, info) };
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cusolver_wrap::route::{forced_gate, Gate};
    use crate::cusolver_wrap::x_symbol::sygvd_available;
    use crate::linalg::info::InfoRule;
    use num::Complex;
    use rstsr::prelude::*;

    /// A symmetric `A` and symmetric positive definite `B` (symmetric, so
    /// the same flat array reads the same in either order).
    const A_DATA: [f64; 9] = [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
    const B_DATA: [f64; 9] = [3.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 3.0];
    const N: usize = 3;

    /// A genuinely complex Hermitian `A` (non-zero imaginary off-diagonals)
    /// and Hermitian positive definite `B`, in column-major order.
    fn complex_hermitian_ab() -> (Vec<Complex<f64>>, Vec<Complex<f64>>) {
        let a = vec![
            Complex::new(4.0, 0.0),
            Complex::new(1.0, -1.0),
            Complex::new(0.0, 0.5),
            Complex::new(1.0, 1.0),
            Complex::new(3.0, 0.0),
            Complex::new(0.5, -0.5),
            Complex::new(0.0, -0.5),
            Complex::new(0.5, 0.5),
            Complex::new(2.0, 0.0),
        ];
        let b = vec![
            Complex::new(5.0, 0.0),
            Complex::new(0.5, -0.25),
            Complex::new(0.0, 0.0),
            Complex::new(0.5, 0.25),
            Complex::new(4.0, 0.0),
            Complex::new(0.25, -0.5),
            Complex::new(0.0, 0.0),
            Complex::new(0.25, 0.5),
            Complex::new(3.0, 0.0),
        ];
        (a, b)
    }

    fn mat_vec(m: &[Complex<f64>], x: &[Complex<f64>]) -> Vec<Complex<f64>> {
        let n = x.len();
        // `m` is column-major
        (0..n).map(|i| (0..n).map(|j| m[j * n + i] * x[j]).sum()).collect()
    }

    fn norm(x: &[Complex<f64>]) -> f64 {
        x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
    }

    /// The residual of one eigenpair under the defining relation of `itype`,
    /// normalized by the scales of the operands.
    fn residual(itype: i32, a: &[Complex<f64>], b: &[Complex<f64>], lambda: f64, x: &[Complex<f64>]) -> f64 {
        let scale = norm(a) * norm(b) * norm(x) + f64::MIN_POSITIVE;
        let (l, r) = match itype {
            1 => (mat_vec(a, x), mat_vec(b, x)),
            2 => (mat_vec(a, &mat_vec(b, x)), x.to_vec()),
            3 => (mat_vec(b, &mat_vec(a, x)), x.to_vec()),
            _ => unreachable!(),
        };
        let res: Vec<Complex<f64>> = l.into_iter().zip(r).map(|(l, r)| l - lambda * r).collect();
        norm(&res) / scale
    }

    /// One generalized eigensolve through the driver under a pinned gate,
    /// the eigenvalues and eigenvectors read back to the host.
    fn run_sygvd_ab<T>(
        device: &DeviceCuda,
        order: FlagOrder,
        itype: i32,
        gate: Gate,
        a_col: &[T],
        b_col: &[T],
    ) -> (Vec<<T as num::complex::ComplexFloat>::Real>, Vec<Complex<f64>>)
    where
        T: CusolverSygvdScalar + Copy + Into<Complex<f64>>,
        <T as num::complex::ComplexFloat>::Real: Into<f64>,
    {
        let to_order = |col: &[T]| -> Vec<T> {
            match order {
                ColMajor => col.to_vec(),
                RowMajor => (0..N).flat_map(|i| (0..N).map(move |j| col[j * N + i])).collect(),
            }
        };
        let layout = match order {
            ColMajor => [N, N].f(),
            RowMajor => [N, N].c(),
        };
        let a = rt::asarray((to_order(a_col), layout.clone(), device)).into_dim::<Ix2>();
        let b = rt::asarray((to_order(b_col), layout, device)).into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let mut b = TensorMutable::Owned(b);
        let mut w: Tensor<<T as num::complex::ComplexFloat>::Real, DeviceCuda, Ix1> =
            zeros_f(([N], device)).rstsr_unwrap().into_dim::<Ix1>();
        let info = InfoSlot::new_f(device.stream(), "Lapack SYGVD", InfoRule::AnyNonzero).rstsr_unwrap();
        let _pin = forced_gate(gate);
        // SAFETY: live operands of the sizes the driver is called with
        unsafe {
            <DeviceCuda as CusolverSygvdDriverAPI<T>>::driver_sygvd(
                device,
                order,
                itype,
                'V',
                Lower,
                N,
                &mut a,
                &mut b,
                w.as_mut_ptr(),
                &info,
            )
        }
        .rstsr_unwrap();
        info.report(device, a.view()).rstsr_unwrap();
        let w_host: Vec<<T as num::complex::ComplexFloat>::Real> =
            crate::transfer::d2h_full(w.view().raw()).rstsr_unwrap();
        let owned = a.into_owned();
        let contig = owned.to_contig(ColMajor);
        let v_host = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
        (w_host, v_host.into_iter().map(Into::into).collect())
    }

    /// The two routes agree on the eigenvalues, and each route's eigenvectors
    /// satisfy the defining relation of `itype` (the construction oracle).
    fn check_routes_agree<T>(order: FlagOrder, itype: i32, a_col: &[T], b_col: &[T])
    where
        T: CusolverSygvdScalar + Copy + Into<Complex<f64>>,
        <T as num::complex::ComplexFloat>::Real: Into<f64>,
    {
        if !crate::registry::is_available() || !sygvd_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let a_c: Vec<Complex<f64>> = a_col.iter().copied().map(Into::into).collect();
        let b_c: Vec<Complex<f64>> = b_col.iter().copied().map(Into::into).collect();
        let (w_generic, v_generic) = run_sygvd_ab::<T>(&device, order, itype, Gate::Generic, a_col, b_col);
        let (w_legacy, v_legacy) = run_sygvd_ab::<T>(&device, order, itype, Gate::Legacy, a_col, b_col);
        for j in 0..N {
            let (wg, wl): (f64, f64) = (w_generic[j].into(), w_legacy[j].into());
            assert!(
                (wg - wl).abs() <= 1e-10 * (1.0 + wl.abs()),
                "itype {itype}: eigenvalues disagree: {w_generic:?} vs {w_legacy:?}"
            );
            let x_generic = &v_generic[j * N..(j + 1) * N];
            let x_legacy = &v_legacy[j * N..(j + 1) * N];
            let r_generic = residual(itype, &a_c, &b_c, w_generic[j].into(), x_generic);
            let r_legacy = residual(itype, &a_c, &b_c, w_legacy[j].into(), x_legacy);
            assert!(r_generic < 1e-10, "itype {itype}: generic residual {r_generic}");
            assert!(r_legacy < 1e-10, "itype {itype}: legacy residual {r_legacy}");
        }
    }

    #[test]
    fn generic_and_legacy_agree_f64_col_major() {
        for itype in 1..=3 {
            check_routes_agree::<f64>(ColMajor, itype, &A_DATA, &B_DATA);
        }
    }

    #[test]
    fn generic_and_legacy_agree_f64_row_major() {
        for itype in 1..=3 {
            check_routes_agree::<f64>(RowMajor, itype, &A_DATA, &B_DATA);
        }
    }

    #[test]
    fn generic_and_legacy_agree_complex_col_major() {
        let (a, b) = complex_hermitian_ab();
        for itype in 1..=3 {
            check_routes_agree::<Complex<f64>>(ColMajor, itype, &a, &b);
        }
    }

    #[test]
    fn generic_and_legacy_agree_complex_row_major() {
        let (a, b) = complex_hermitian_ab();
        for itype in 1..=3 {
            check_routes_agree::<Complex<f64>>(RowMajor, itype, &a, &b);
        }
    }
}
