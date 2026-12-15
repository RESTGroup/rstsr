//! The CUDA `syevd` translation: the twin of `driver_impl/lapack/eigh/syevd.rs`
//! (ADR-0009), tier for tier — the generic 64-bit entry (`dataTypeA` and the
//! compute type select the scalar, where the CPU file calls one typed FFI
//! entry per dtype), the `_work` tier with the
//! layout branch (`syevd_work`) and the driver tier with query, workspace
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
//!
//! The file name carries the route: `xsyevd` calls the generic entry, and a
//! legacy fallback would be `syevd.rs`.
//!
//! On HIP, the imaginary part of the packed A diagonal is zeroed before the
//! compute call (LAPACK ignores it, hipSOLVER does not).

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{flags, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_eigh::syevd::CusolverSyevdDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{cusolverDnXsyevd, cusolverDnXsyevd_bufferSize};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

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
/// `a` a live `[n, n]` operand on the device; `w` `n` reals; `workspace` the
/// pair sized by the driver tier's query; all on the device's stream.
#[allow(clippy::too_many_arguments)]
unsafe fn syevd_work_on_handle<T: CudaBlasFloat<Real: CudaDType> + CusolverScalar>(
    device: &DeviceCuda,
    raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    order: FlagOrder,
    jobz: char,
    uplo: FlagUpLo,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    w: *mut T::Real,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<CusolverCallOutcome> {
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
    #[cfg(rstsr_hip)]
    {
        // hipSOLVER reads the diagonal imaginary part; LAPACK ignores it.
        let (a_ptr, lda) = (packed.ptr(), packed.ld());
        // SAFETY: the packed matrix is live and sized by the driver tier
        unsafe {
            crate::kernels::eigh::zero_diagonal_imag(device, a_ptr, n, lda)?;
        }
    }
    // SAFETY: live operands; the workspace pair is sized by the driver tier
    let status = unsafe {
        cusolverDnXsyevd(
            raw_handle,
            params.cu(),
            flags::jobz(jobz)?,
            flags::uplo(uplo),
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            packed.ptr().cast::<core::ffi::c_void>(),
            i64::try_from(packed.ld())?,
            T::CUDA_W_TYPE,
            w.cast::<core::ffi::c_void>(),
            T::CUDA_COMPUTE_TYPE,
            workspace.device_ptr_mut(),
            workspace.device_bytes(),
            workspace.host_ptr_mut(),
            workspace.host_bytes(),
            info.device_ptr(),
        )
    };
    let outcome = match check_or_decline("syevd", status)? {
        None => CusolverCallOutcome::Ran,
        Some(status) => CusolverCallOutcome::Declined(status),
    };
    // a declined call returns before the write-back, which only runs on a
    // computed matrix (the CPU thunk: only on `info == 0`)
    if matches!(outcome, CusolverCallOutcome::Declined(_)) {
        return Ok(outcome);
    }
    unpack_c2r(device, order, &packed, a.view_mut(), "A", info)?;
    Ok(outcome)
}

/// The LAPACKE `_work` tier of `syevd`: the layout branch of the CPU
/// thunk on the device's own handle. See [`syevd_work_on_handle`].
///
/// # Safety
/// See [`syevd_work_on_handle`].
#[cfg_attr(not(test), allow(dead_code))] // the tier twin of the CPU `_work`; the drivers run the rules
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn syevd_work<T: CudaBlasFloat<Real: CudaDType> + CusolverScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    jobz: char,
    uplo: FlagUpLo,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    w: *mut T::Real,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<()> {
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "{}", crate::backend::SOLVER_UNAVAILABLE))?;
    // SAFETY: live operands; the workspace pair is sized by the driver tier
    match unsafe { syevd_work_on_handle(device, handle.cu(), order, jobz, uplo, n, a, w, params, workspace, info)? } {
        CusolverCallOutcome::Ran => Ok(()),
        CusolverCallOutcome::Declined(status) => crate::cusolver_wrap::check("syevd", status),
    }
}

/// The LAPACKE high tier of `syevd`: the workspace query (cuSOLVER's
/// `bufferSize` entry, the routine's own query), the workspace, then the
/// compute call through the `_work` tier — two separate statements.
impl<T> CusolverSyevdDriverAPI<T> for DeviceCuda
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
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
        let params = Params::new_f()?;
        run_cusolver_with_rules::<T>(device, "syevd", |raw_handle| {
            // Query optimal working array(s) size: the row-major arm factors the
            // packed scratch; the query's size is address-independent, so that arm
            // passes null
            let (a_query, lda_query): (*const T, usize) = match order {
                ColMajor => (a.view().as_ptr(), a.view().testify_ld(ColMajor, "A")?),
                RowMajor => (std::ptr::null(), n.max(1)),
            };
            let mut device_bytes = 0;
            let mut host_bytes = 0;
            // SAFETY: the sizes are host outputs; `a_query` is null or the live operand
            let status = unsafe {
                cusolverDnXsyevd_bufferSize(
                    raw_handle,
                    params.cu(),
                    flags::jobz(jobz)?,
                    flags::uplo(uplo),
                    i64::try_from(n)?,
                    T::CUDA_DATA_TYPE,
                    a_query.cast::<core::ffi::c_void>(),
                    i64::try_from(lda_query)?,
                    T::CUDA_W_TYPE,
                    w.cast::<core::ffi::c_void>(),
                    T::CUDA_COMPUTE_TYPE,
                    &mut device_bytes,
                    &mut host_bytes,
                )
            };
            if let Some(status) = check_or_decline("syevd buffer size", status)? {
                return Ok(CusolverCallOutcome::Declined(status));
            }
            // allocate the pair (a failed allocation is the CPU's `-1010`)
            let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
            // call the routine
            // SAFETY: live operands; the workspace pair is the query's
            unsafe {
                syevd_work_on_handle(device, raw_handle, order, jobz, uplo, n, a, w, &params, &mut workspace, info)
            }
        })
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
        let params = Params::new_f().rstsr_unwrap();
        let mut workspace = XWorkspace::new_f(&device, 1, 0).rstsr_unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack SYEVD", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: live buffers; the call must refuse before enqueuing
        let err = unsafe {
            syevd_work(&device, RowMajor, 'N', Lower, 2, &mut a, w.as_mut_ptr(), &params, &mut workspace, &info)
        }
        .expect_err("refused");
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");
    }
}
