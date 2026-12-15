//! The CUDA `sytrf` translation: the twin of `driver_impl/lapack/solve/sytrf.rs`
//! (ADR-0009). The typed FFI entry ([`CusolverSytrfScalar`]) and the
//! factored-operand tier (`sytrf_factor`: the workspace query, the
//! workspace and the call, which is what the CPU's high tier does) carry the
//! library call; the seam impl ([`CusolverSytrfDriverAPI`] for [`DeviceCuda`])
//! adds the layout branch of the CPU `_work` thunk around it — the two tiers
//! are in the opposite order because the pack decides the leading dimension
//! the query is made with. The builder above it
//! (`linalg/lapack_solve/sytrf.rs`) holds the seam trait and the `info`
//! contract: a negative value is an illegal argument (or a failed row-major
//! bridge) and fails the factors; a positive value is `D(info, info)` exactly
//! zero with the factorization complete, which `ldl` needs as data, so the
//! slot's rule is `InfoRule::NegativeOnly` and the write-back runs on
//! `info >= 0`.
//!
//! Routes, in the order the route gate (`cusolver_wrap::x_symbol`) puts them:
//! the generic
//! `cusolverDnXsytrf` (CUDA 13.4, `xsytrf.rs`) where the loadable library
//! exports it, the typed legacy `cusolverDn<t>sytrf` otherwise. The Hermitian
//! complex form has only the generic route — there is no legacy `?hetrf`, and
//! the legacy complex `?sytrf` factors the *symmetric* matrix
//! (`P A P^T = L D L^T`, no conjugation; measured, as the library documents),
//! whose solve is the transpose system's answer, not `A x = b` — so that form
//! is refused on a library without `cusolverDnXhetrf` rather than answered
//! wrong. Real dtypes are unaffected: a real symmetric matrix is Hermitian.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{flags, CusolverHandle, CusolverScalar};
use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::solve::xhetrf::{xhetrf_available, xhetrf_factor};
use crate::driver_impl::cusolver::solve::xsytrf::{xsytrf_available, xsytrf_factor};
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_solve::sytrf::CusolverSytrfDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{
    cusolverDnCsytrf, cusolverDnCsytrf_bufferSize, cusolverDnDsytrf, cusolverDnDsytrf_bufferSize, cusolverDnSsytrf,
    cusolverDnSsytrf_bufferSize, cusolverDnZsytrf, cusolverDnZsytrf_bufferSize,
};
use duplicate::duplicate_item;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use num::Complex;

/// The scalars the `cusolverDn<t>sytrf` pair covers: one routine per dtype.
/// The FFI atom is [`CusolverScalar::Atom`], a fact of the library, not of
/// the routine.
pub trait CusolverSytrfScalar: CudaBlasFloat + CusolverScalar + crate::dtype::CudaQuery {
    /// `cusolverDn<t>sytrf_bufferSize`: the workspace in elements.
    ///
    /// # Safety
    /// `a` a live device pointer (alignment only).
    unsafe fn sytrf_buffer_size(
        handle: &CusolverHandle,
        n: usize,
        a: *const Self,
        lda: usize,
        lwork: &mut usize,
    ) -> Result<()>;

    /// One column-major `cusolverDn<t>sytrf` call, enqueued on the handle's
    /// stream; `ipiv` and `info` are written to device memory.
    ///
    /// # Safety
    /// `a`, `ipiv`, `workspace`, `info` live device pointers on the handle's
    /// stream; `a` is an `[n, n]` operand through `lda`; `workspace` at least
    /// `lwork` atoms.
    #[allow(clippy::too_many_arguments)]
    unsafe fn sytrf(
        handle: &CusolverHandle,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        ipiv: *mut i32,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()>;

    /// The workspace query on a raw `cusolverDnHandle_t`, returning the
    /// library status for the compute-policy gate.
    #[doc(hidden)]
    unsafe fn sytrf_buffer_size_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        n: usize,
        a: *const Self,
        lda: usize,
        lwork: &mut usize,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t>;

    /// The call on a raw `cusolverDnHandle_t`, returning the library status
    /// for the compute-policy gate.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sytrf_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        ipiv: *mut i32,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t>;
}

#[duplicate_item(
    T             sytrf_func        buffer_size_func;
   [f32          ] [cusolverDnSsytrf] [cusolverDnSsytrf_bufferSize];
   [f64          ] [cusolverDnDsytrf] [cusolverDnDsytrf_bufferSize];
   [Complex<f32> ] [cusolverDnCsytrf] [cusolverDnCsytrf_bufferSize];
   [Complex<f64> ] [cusolverDnZsytrf] [cusolverDnZsytrf_bufferSize];
)]
impl CusolverSytrfScalar for T {
    unsafe fn sytrf_buffer_size(
        handle: &CusolverHandle,
        n: usize,
        a: *const Self,
        lda: usize,
        lwork: &mut usize,
    ) -> Result<()> {
        // SAFETY: the caller guarantees a live `a`
        let status = unsafe { Self::sytrf_buffer_size_on_handle(handle.cu(), n, a, lda, lwork)? };
        crate::cusolver_wrap::check("sytrf buffer size", status)?;
        Ok(())
    }

    unsafe fn sytrf_buffer_size_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        n: usize,
        a: *const Self,
        lda: usize,
        lwork: &mut usize,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
        let mut lwork_i32 = 0i32;
        // SAFETY: the caller guarantees a live `a`
        let status = unsafe {
            buffer_size_func(
                raw_handle,
                i32::try_from(n)?,
                // the library declares `a` mutable; it is used for alignment only
                a.cast::<Self::Atom>().cast_mut(),
                i32::try_from(lda)?,
                &mut lwork_i32,
            )
        };
        if status == cudarc::cusolver::sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
            *lwork = usize::try_from(lwork_i32)?;
        }
        Ok(status)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn sytrf(
        handle: &CusolverHandle,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        ipiv: *mut i32,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<()> {
        // SAFETY: the caller guarantees live `a`, `ipiv`, `workspace`, `info`
        let status = unsafe { Self::sytrf_on_handle(handle.cu(), uplo, n, a, lda, ipiv, workspace, lwork, info)? };
        crate::cusolver_wrap::check("sytrf", status)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn sytrf_on_handle(
        raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
        uplo: FlagUpLo,
        n: usize,
        a: *mut Self,
        lda: usize,
        ipiv: *mut i32,
        workspace: *mut Self::Atom,
        lwork: usize,
        info: *mut i32,
    ) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
        // SAFETY: the caller guarantees live `a`, `ipiv`, `workspace`, `info`
        let status = unsafe {
            sytrf_func(
                raw_handle,
                flags::uplo(uplo),
                i32::try_from(n)?,
                a.cast::<Self::Atom>(),
                i32::try_from(lda)?,
                ipiv,
                workspace,
                i32::try_from(lwork)?,
                info,
            )
        };
        Ok(status)
    }
}

/// HIP-only pre-call safety guard for the factorization operand.
///
/// rocSOLVER's typed `sytrf` can fault the GPU on a non-finite `A` (an f64
/// column-major `Upper` operand with NaNs in the referenced triangle faulted
/// `sytrf_kernel_upper<double>` with `hipErrorIllegalAddress`). Refuse any
/// non-finite element of `A` — including the triangle the factorization does
/// not reference — before the layout pack or the hipSOLVER call. The
/// `isfinite` kernel and its `all` reduction run on this device's stream; the
/// scalar read-back synchronizes there, which is the accepted HIP-only safety
/// cost. CUDA has no such check, and no referenced NaN is sanitized into a
/// different result.
#[cfg(rstsr_hip)]
pub(crate) fn reject_nonfinite_sytrf_input<T>(a: TensorView<'_, T, DeviceCuda, Ix2>) -> Result<()>
where
    T: crate::dtype::CudaQuery,
    DeviceCuda: OpIsFiniteAPI<T, Ix2, TOut = bool> + OpAllAPI<bool, Ix2> + DeviceCreationAnyAPI<bool>,
{
    let finite = a.is_finite_f()?;
    if !finite.all_f()? {
        return Err(rstsr_error!(
            InvalidValue,
            "HIP SYTRF/HETRF: refusing non-finite values in the factorization operand A (including the unreferenced triangle) before any pack or hipSOLVER call; rocSOLVER's sytrf can fault the GPU on non-finite input"
        ));
    }
    Ok(())
}

/// The factored-operand tier of `sytrf`, the CPU high tier's two statements
/// (the workspace query, the workspace, then the call) on a column-major
/// operand: what the seam impl calls once the layout branch has relaid the
/// operand out, and what `sysv` calls on its own packed operand.
///
/// # Safety
/// `a` a live `[n, n]` column-major operand, `ipiv` `n` integers, `info` the
/// slot, all on the device's stream.
pub(crate) unsafe fn sytrf_factor<T: CudaBlasFloat + CusolverSytrfScalar>(
    device: &DeviceCuda,
    uplo: FlagUpLo,
    n: usize,
    a: *mut T,
    lda: usize,
    ipiv: *mut i32,
    info: &InfoSlot,
) -> Result<()> {
    run_cusolver_with_rules::<T>(device, "sytrf", |raw_handle| {
        // Query optimal working array(s) size
        let mut lwork = 0;
        // SAFETY: the caller guarantees a live `a`
        let status = unsafe { T::sytrf_buffer_size_on_handle(raw_handle, n, a, lda, &mut lwork)? };
        if let Some(status) = check_or_decline("sytrf buffer size", status)? {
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
            T::sytrf_on_handle(raw_handle, uplo, n, a, lda, ipiv, workspace.device_ptr_mut(), lwork, info.device_ptr())?
        };
        Ok(match check_or_decline("sytrf", status)? {
            None => CusolverCallOutcome::Ran,
            Some(status) => CusolverCallOutcome::Declined(status),
        })
    })
}

/// The layout branch of the CPU `_work` thunk around `sytrf_factor`:
/// column-major passes the caller's buffer through `lda`; row-major raises
/// the `-5` of Fortran argument numbering on an illegal leading dimension (a
/// host check here), relays the operand out into a tight column-major
/// scratch (`lda_t = n.max(1)`), calls the routine with `uplo` as given and
/// writes the factor back — on a non-failing `info` only (the slot's
/// `InfoRule`, read on the device: `?sytrf`'s positive value is a complete
/// factorization).
impl<T, const HERMI: bool> CusolverSytrfDriverAPI<T, HERMI> for DeviceCuda
where
    T: CudaBlasFloat + CusolverSytrfScalar,
{
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_sytrf(
        device: &DeviceCuda,
        order: FlagOrder,
        uplo: FlagUpLo,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()> {
        // Check leading dimension(s): the CPU thunk's `-4` is a host check here
        if order == RowMajor {
            rstsr_assert!(
                lda >= n,
                InvalidLayout,
                "Lapack SYTRF: illegal leading dimension of A (Fortran argument 4)"
            )?;
        }
        #[cfg(rstsr_hip)]
        reject_nonfinite_sytrf_input(a.view())?;
        // Allocate memory for temporary array(s) and transpose input matrix
        // SAFETY: `a` is a live operand block
        let mut packed = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
        // Call LAPACK function and adjust info
        let hermitian = HERMI && T::IS_COMPLEX;
        if hermitian {
            // the Hermitian form has no legacy route
            rstsr_assert!(xhetrf_available(), UnImplemented, "{}", crate::backend::SOLVER_XHETRF_MISSING)?;
        }
        if hermitian || xsytrf_available() {
            let mut pivots: Tensor<i64, DeviceCuda, Ix1> = zeros_f(([n], device))?.into_dim::<Ix1>();
            // SAFETY: `packed` is the operand as the routine sees it
            unsafe {
                if hermitian {
                    xhetrf_factor(device, uplo, n, packed.ptr(), packed.ld(), pivots.as_mut_ptr(), info)?;
                } else {
                    xsytrf_factor(device, uplo, n, packed.ptr(), packed.ld(), pivots.as_mut_ptr(), info)?;
                }
            }
            // the seam carries the legacy pair's i32 pivots: narrowed from the
            // generic entry's 64-bit ones, then copied into the caller's tensor
            let narrowed = pivots.view().astype::<i32>().into_owned();
            ipiv.assign_f(&narrowed)?;
        } else {
            // SAFETY: `packed` is the operand as the routine sees it
            unsafe { sytrf_factor(device, uplo, n, packed.ptr(), packed.ld(), ipiv.as_mut_ptr(), info)? };
        }
        // Transpose output matrix (the CPU thunk: on `info >= 0` only)
        // SAFETY: `packed` borrows `a`, which is unchanged in layout
        unsafe { unpack_c2r(device, order, &packed, a.view_mut(), "A", info) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cusolver_wrap::route::{forced_gate, Gate};
    use crate::linalg::info::InfoRule;
    use num::Complex;
    use rstsr::prelude::*;

    /// The row-major arm through the pack bridge: the factor lands in the
    /// caller's buffer with LAPACK's 1-based `ipiv`, as the CPU thunk's
    /// write-back does.
    #[test]
    fn row_major_operand_is_factored_through_the_bridge() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // A = [[2, 1], [1, 3]], row-major contiguous
        let a = rt::asarray((vec![2.0f64, 1.0, 1.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let mut ipiv = rt::asarray((vec![0i32; 2], [2].c(), &device)).into_dim::<Ix1>();
        let info = InfoSlot::new_f(device.stream(), "Lapack SYTRF", InfoRule::NegativeOnly).rstsr_unwrap();
        // SAFETY: `a` is a live 2 x 2 operand, `ipiv` has n entries
        unsafe {
            <DeviceCuda as CusolverSytrfDriverAPI<f64, true>>::driver_sytrf(
                &device, RowMajor, Lower, 2, &mut a, 2, &mut ipiv, &info,
            )
        }
        .rstsr_unwrap();
        info.report(&device, a.view()).rstsr_unwrap();
        let view = a.view();
        let contig = view.to_contig(RowMajor);
        let host = DeviceToCpuAPI::<f64>::to_cpu_vec(contig.storage()).rstsr_unwrap();
        assert!((host[0] - 2.0).abs() < 1e-14, "{host:?}");
        assert!((host[2] - 0.5).abs() < 1e-14, "{host:?}");
        assert!((host[3] - 2.5).abs() < 1e-14, "{host:?}");
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(pivots, [1, 2]);
    }

    /// The Hermitian complex form factors through `cusolverDnXhetrf` where the
    /// library exports it. `A = [[2, 1+i], [1-i, 3]]` is Hermitian with no
    /// interchange (`|A21| < |A11|`): the factors are `D = diag(2, 2)` and
    /// `L = [[1, 0], [0.5-0.5i, 1]]`, written to the lower triangle.
    #[test]
    fn hermitian_complex_is_factored_through_the_generic_entry() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let a = rt::asarray((
            vec![Complex::new(2.0, 0.0), Complex::new(1.0, 1.0), Complex::new(1.0, -1.0), Complex::new(3.0, 0.0)],
            [2, 2].c(),
            &device,
        ))
        .into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let mut ipiv = rt::asarray((vec![0i32; 2], [2].c(), &device)).into_dim::<Ix1>();
        let info = InfoSlot::new_f(device.stream(), "Lapack HETRF", InfoRule::NegativeOnly).rstsr_unwrap();
        // SAFETY: `a` is a live 2 x 2 operand, `ipiv` has n entries
        let result = unsafe {
            <DeviceCuda as CusolverSytrfDriverAPI<Complex<f64>, true>>::driver_sytrf(
                &device, RowMajor, Lower, 2, &mut a, 2, &mut ipiv, &info,
            )
        };
        #[cfg(rstsr_hip)]
        {
            let err = result.expect_err("hipSOLVER has no Hermitian complex factorization");
            let text = err.to_string();
            assert!(text.contains("Xhetrf"), "{text}");
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            result.rstsr_unwrap();
            info.report(&device, a.view()).rstsr_unwrap();
            let view = a.view();
            let contig = view.to_contig(RowMajor);
            let host = DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(contig.storage()).rstsr_unwrap();
            assert!((host[0] - Complex::new(2.0, 0.0)).norm() < 1e-14, "{host:?}");
            assert!((host[2] - Complex::new(0.5, -0.5)).norm() < 1e-14, "{host:?}");
            assert!((host[3] - Complex::new(2.0, 0.0)).norm() < 1e-14, "{host:?}");
            let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
            assert_eq!(pivots, [1, 2]);
        }
    }

    /// The pinned legacy arm, as on a library without the generic entry: the
    /// real factorization is the typed `?sytrf` call (the same factors, i32
    /// pivots) and the Hermitian complex form is refused.
    #[test]
    fn the_legacy_arm_is_the_typed_entry() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let a = rt::asarray((vec![2.0f64, 1.0, 1.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let mut ipiv = rt::asarray((vec![0i32; 2], [2].c(), &device)).into_dim::<Ix1>();
        let info = InfoSlot::new_f(device.stream(), "Lapack SYTRF", InfoRule::NegativeOnly).rstsr_unwrap();
        {
            let _pin = forced_gate(Gate::Legacy);
            // SAFETY: `a` is a live 2 x 2 operand, `ipiv` has n entries
            unsafe {
                <DeviceCuda as CusolverSytrfDriverAPI<f64, true>>::driver_sytrf(
                    &device, RowMajor, Lower, 2, &mut a, 2, &mut ipiv, &info,
                )
            }
            .rstsr_unwrap();
        }
        info.report(&device, a.view()).rstsr_unwrap();
        let view = a.view();
        let contig = view.to_contig(RowMajor);
        let host = DeviceToCpuAPI::<f64>::to_cpu_vec(contig.storage()).rstsr_unwrap();
        assert!((host[0] - 2.0).abs() < 1e-14, "{host:?}");
        assert!((host[2] - 0.5).abs() < 1e-14, "{host:?}");
        assert!((host[3] - 2.5).abs() < 1e-14, "{host:?}");
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(pivots, [1, 2]);
        // the Hermitian complex form has no legacy route
        let a = rt::asarray((
            vec![Complex::new(2.0, 0.0), Complex::new(1.0, 1.0), Complex::new(1.0, -1.0), Complex::new(3.0, 0.0)],
            [2, 2].c(),
            &device,
        ))
        .into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let info = InfoSlot::new_f(device.stream(), "Lapack HETRF", InfoRule::NegativeOnly).rstsr_unwrap();
        let err = {
            let _pin = forced_gate(Gate::Legacy);
            // SAFETY: `a` is a live 2 x 2 operand, `ipiv` has n entries
            unsafe {
                <DeviceCuda as CusolverSytrfDriverAPI<Complex<f64>, true>>::driver_sytrf(
                    &device, RowMajor, Lower, 2, &mut a, 2, &mut ipiv, &info,
                )
            }
        }
        .expect_err("the legacy arm has no Hermitian route");
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    }

    /// The HIP-only guard itself refuses NaN and Inf anywhere in the operand
    /// (both triangles, real and complex) and accepts the finite control. It
    /// reads the tensor with an `isfinite`/`all` pair and no vendor call.
    #[cfg(rstsr_hip)]
    #[test]
    fn nonfinite_operand_is_refused_by_the_precall_guard() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let f64_at = |vals: Vec<f64>| rt::asarray((vals, [2, 2].c(), &device)).into_dim::<Ix2>();
        let finite = vec![4.0f64, 1.0, 1.0, 3.0];
        assert!(reject_nonfinite_sytrf_input(f64_at(finite.clone()).view()).is_ok());
        for vals in [vec![f64::NAN, 1.0, 1.0, 3.0], vec![4.0, f64::NAN, 1.0, 3.0], vec![4.0, 1.0, 1.0, f64::NAN], vec![
            4.0,
            f64::INFINITY,
            1.0,
            3.0,
        ]] {
            let err = reject_nonfinite_sytrf_input(f64_at(vals).view()).expect_err("non-finite f64 accepted");
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
            assert!(format!("{err:?}").contains("non-finite"), "{err:?}");
        }

        let c64_at = |vals: Vec<Complex<f64>>| rt::asarray((vals, [2, 2].c(), &device)).into_dim::<Ix2>();
        let finite =
            vec![Complex::new(4.0, 0.0), Complex::new(1.0, 1.0), Complex::new(1.0, 1.0), Complex::new(3.0, 0.0)];
        assert!(reject_nonfinite_sytrf_input(c64_at(finite.clone()).view()).is_ok());
        let mut with_nan = finite;
        with_nan[1] = Complex::new(1.0, f64::NAN);
        let err = reject_nonfinite_sytrf_input(c64_at(with_nan).view()).expect_err("non-finite c64 accepted");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");

        let c32_at = |vals: Vec<Complex<f32>>| rt::asarray((vals, [2, 2].c(), &device)).into_dim::<Ix2>();
        let finite =
            vec![Complex::new(4.0, 0.0), Complex::new(1.0, 1.0), Complex::new(1.0, 1.0), Complex::new(3.0, 0.0)];
        assert!(reject_nonfinite_sytrf_input(c32_at(finite.clone()).view()).is_ok());
        let mut with_inf = finite;
        with_inf[2] = Complex::new(f32::INFINITY, 0.0);
        let err = reject_nonfinite_sytrf_input(c32_at(with_inf).view()).expect_err("non-finite c32 accepted");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
    }
}
