//! The CUDA `potrf` translation: the twin of `driver_impl/lapack/solve/potrf.rs`
//! (ADR-0009), tier for tier — the typed FFI entry (`xpotrf_ffi`, the
//! `lapack_ffi::lapack::func_` of the CPU file), the `_work` tier with the
//! layout branch (`potrf_work`) and the driver tier with the workspace
//! query, the workspace and the compute call as two statements (the
//! [`CusolverPotrfDriverAPI`] impl for [`DeviceCuda`]). The builder above it
//! (`linalg/lapack_solve/potrf.rs`) holds the seam trait and maps `info` (the
//! CPU's `map_lapack_info` is the info contract here: a failed matrix is
//! NaN-filled and recorded in the stream's poison slot, or raised under the
//! `linalg_check_info` flag).
//!
//! The route order prefers the 64-bit generic entry `cusolverDnXpotrf`,
//! available on every supported toolkit and one `dataTypeA` call for the four
//! dtypes. The legacy typed `cusolverDn<t>potrf` entries cudarc declares are
//! the legacy arm; they are not preferred here because this entry is ungated,
//! so no typed route is wired. The operand type is `T::CUDA_DATA_TYPE` and the
//! compute type the same category (`T::CUDA_COMPUTE_TYPE`, complex included).
//!
//! The file name carries the route: `xpotrf` calls the generic entry, and a
//! legacy fallback would be `potrf.rs`.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{flags, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_solve::potrf::CusolverPotrfDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{cusolverDnXpotrf, cusolverDnXpotrf_bufferSize};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// One column-major `cusolverDnXpotrf` call, enqueued on the handle's stream;
/// `info` is written to device memory.
///
/// # Safety
/// `a`, the workspace pair and `info` live on the handle's stream; `a` is an
/// `[n, n]` operand through `lda`; the workspace is the pair the driver
/// tier's query sized.
#[allow(clippy::too_many_arguments)]
unsafe fn xpotrf_ffi<T: CusolverScalar>(
    raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    params: &Params,
    uplo: FlagUpLo,
    n: usize,
    a: *mut T,
    lda: usize,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
    // SAFETY: the caller guarantees live operands
    let status = unsafe {
        cusolverDnXpotrf(
            raw_handle,
            params.cu(),
            flags::uplo(uplo),
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            a.cast::<core::ffi::c_void>(),
            i64::try_from(lda)?,
            T::CUDA_COMPUTE_TYPE,
            workspace.device_ptr_mut(),
            workspace.device_bytes(),
            workspace.host_ptr_mut(),
            workspace.host_bytes(),
            info.device_ptr(),
        )
    };
    Ok(status)
}

/// The layout branch of the CPU `_work` thunk, on a caller-supplied raw
/// handle: how the compute-policy rules run the call under their own handle
/// scope. A declined call returns [`CusolverCallOutcome::Declined`] with the
/// write-back skipped, so the caller's operand is untouched when the rule
/// list advances.
///
/// # Safety
/// `a` a live `[n, n]` operand on the device; `raw_handle` the scoped handle
/// of [`run_cusolver_with_rules`]; `workspace` the pair sized by that rule's
/// query; all on the device's stream.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn potrf_work_on_handle<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    order: FlagOrder,
    uplo: FlagUpLo,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<CusolverCallOutcome> {
    match order {
        // SAFETY: live operands; the workspace pair is sized by the driver tier
        ColMajor => {
            let status =
                unsafe { xpotrf_ffi(raw_handle, params, uplo, n, a.view_mut().as_mut_ptr(), lda, workspace, info)? };
            Ok(match check_or_decline("potrf", status)? {
                None => CusolverCallOutcome::Ran,
                Some(status) => CusolverCallOutcome::Declined(status),
            })
        },
        RowMajor => {
            // Check leading dimension(s): the CPU thunk's `-4` is a host check here
            rstsr_assert!(
                lda >= n,
                InvalidLayout,
                "Lapack POTRF: illegal leading dimension of A (Fortran argument 4)"
            )?;
            // Allocate memory for temporary array(s) and transpose input matrices
            // SAFETY: `a` is a live operand block
            let mut packed = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
            // Call LAPACK function and adjust info; a declined call returns
            // before the write-back, which only runs on a computed matrix
            // SAFETY: `packed` is the tight scratch of `a`
            let status =
                unsafe { xpotrf_ffi(raw_handle, params, uplo, n, packed.ptr(), packed.ld(), workspace, info)? };
            let outcome = match check_or_decline("potrf", status)? {
                None => CusolverCallOutcome::Ran,
                Some(status) => CusolverCallOutcome::Declined(status),
            };
            if matches!(outcome, CusolverCallOutcome::Declined(_)) {
                return Ok(outcome);
            }
            // Transpose output matrices (the CPU thunk: only on `info == 0`)
            // SAFETY: `packed` borrows `a`, which is unchanged in layout
            unsafe { unpack_c2r(device, order, &packed, a.view_mut(), "A", info)? };
            Ok(outcome)
        },
    }
}

/// The LAPACKE `_work` tier of `potrf`: the layout branch of the CPU thunk,
/// on the device's own handle. See [`potrf_work_on_handle`].
///
/// # Safety
/// See [`potrf_work_on_handle`].
#[cfg_attr(not(test), allow(dead_code))] // the tier twin of the CPU `_work`; the drivers run the rules
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn potrf_work<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    uplo: FlagUpLo,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<()> {
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "{}", crate::backend::SOLVER_UNAVAILABLE))?;
    // SAFETY: live operands; the workspace pair is sized by the driver tier
    match unsafe { potrf_work_on_handle(device, handle.cu(), order, uplo, n, a, lda, params, workspace, info)? } {
        CusolverCallOutcome::Ran => Ok(()),
        CusolverCallOutcome::Declined(status) => crate::cusolver_wrap::check("potrf", status),
    }
}

/// The LAPACKE high tier of `potrf`: the compute-policy rule list runs the
/// workspace query (cuSOLVER's `bufferSize` entry), the workspace and the
/// compute call through the `_work` tier under each rule's handle scope.
impl<T> CusolverPotrfDriverAPI<T> for DeviceCuda
where
    T: CudaBlasFloat + CusolverScalar,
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
        let params = Params::new_f()?;
        run_cusolver_with_rules::<T>(device, "potrf", |raw_handle| {
            // the row-major arm factors the tight packed scratch (`lda_t = n`);
            // the query's size is address-independent, so that arm passes null
            let (a_query, lda_query): (*const T, usize) = match order {
                RowMajor => (std::ptr::null(), n.max(1)),
                _ => (a.view().as_ptr(), lda),
            };
            let mut device_bytes = 0;
            let mut host_bytes = 0;
            // SAFETY: the sizes are host outputs; `a_query` is null or the live operand
            let status = unsafe {
                cusolverDnXpotrf_bufferSize(
                    raw_handle,
                    params.cu(),
                    flags::uplo(uplo),
                    i64::try_from(n)?,
                    T::CUDA_DATA_TYPE,
                    a_query.cast::<core::ffi::c_void>(),
                    i64::try_from(lda_query)?,
                    T::CUDA_COMPUTE_TYPE,
                    &mut device_bytes,
                    &mut host_bytes,
                )
            };
            if let Some(status) = check_or_decline("potrf buffer size", status)? {
                return Ok(CusolverCallOutcome::Declined(status));
            }
            // allocate the pair (a failed allocation is the CPU's `-1010`)
            let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
            // call the routine
            // SAFETY: live operands; the workspace pair is the query's
            unsafe { potrf_work_on_handle(device, raw_handle, order, uplo, n, a, lda, &params, &mut workspace, info) }
        })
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
        let params = Params::new_f().rstsr_unwrap();
        let mut workspace = XWorkspace::new_f(&device, 1, 0).rstsr_unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack POTRF", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: live buffers; the call must refuse before enqueuing
        let err = unsafe { potrf_work(&device, RowMajor, Lower, 2, &mut a, 1, &params, &mut workspace, &info) }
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
