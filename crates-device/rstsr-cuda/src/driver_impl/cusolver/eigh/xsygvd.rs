//! The generic 64-bit `cusolverDnXsygvd` route of the CUDA `sygvd`
//! translation (the twin of `driver_impl/lapack/eigh/sygvd.rs`): the
//! workspace query, the pair of `XWorkspace` buffers, the compute call and
//! the pack bridge, dispatched from [`super::sygvd`] wherever the loaded
//! library exports the entry (CUDA >= 13.2), with the legacy typed
//! `cusolverDn<t>(sy|he)gvd` as the fallback.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::x_symbol::{sygvd_available, sygvd_entry};
use crate::cusolver_wrap::{flags, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::InfoSlot;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;

/// Whether this process can call the generic entry.
pub(crate) fn xsygvd_available() -> bool {
    sygvd_available()
}

/// The generic 64-bit `cusolverDnXsygvd` of a `(a, b)` pair, enqueued on the
/// device's stream: the workspace query, the pair of `XWorkspace` buffers,
/// the compute call, and the pack bridge of a row-major operand.
///
/// # Safety
/// `a`, `b` live `[n, n]` operands on the device; `w` `n` reals; all on the
/// device's stream.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn xsygvd_driver<T>(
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
) -> Result<()>
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
{
    // resolve here so a missing entry is reported before any query
    let entry = sygvd_entry()?;
    // Check leading dimension(s): the CPU thunk's `-6`/`-8` are host checks
    // here, raised as the builder's `testify_ld` raises them
    let (lda_query, ldb_query) = match order {
        ColMajor => (a.view().testify_ld(ColMajor, "A")?, b.view().testify_ld(ColMajor, "B")?),
        RowMajor => {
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
            (n.max(1), n.max(1))
        },
    };
    let params = Params::new_f()?;
    run_cusolver_with_rules::<T>(device, "sygvd", |raw_handle| {
        // Query optimal working array(s) size: the query's size is
        // address-independent, so the row-major arm passes null
        let (a_query, b_query): (*const T, *const T) = match order {
            ColMajor => (a.view().as_ptr(), b.view().as_ptr()),
            RowMajor => (std::ptr::null(), std::ptr::null()),
        };
        let mut device_bytes = 0;
        let mut host_bytes = 0;
        // SAFETY: the sizes are host outputs; the query pointers are null or the live operands
        let status = unsafe {
            (entry.buffer_size)(
                raw_handle,
                params.cu(),
                flags::itype(itype)?,
                flags::jobz(jobz)?,
                flags::uplo(uplo),
                i64::try_from(n)?,
                T::CUDA_DATA_TYPE,
                a_query.cast::<core::ffi::c_void>(),
                i64::try_from(lda_query)?,
                T::CUDA_DATA_TYPE,
                b_query.cast::<core::ffi::c_void>(),
                i64::try_from(ldb_query)?,
                T::CUDA_W_TYPE,
                w.cast::<core::ffi::c_void>(),
                T::CUDA_COMPUTE_TYPE,
                &mut device_bytes,
                &mut host_bytes,
            )
        };
        if let Some(status) = check_or_decline("sygvd buffer size", status)? {
            return Ok(CusolverCallOutcome::Declined(status));
        }
        // allocate the (device, host) pair (a failed allocation is the CPU's `-1010`)
        let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
        // Allocate memory for temporary array(s) and transpose input matrices
        let mut packed_a = pack_r2c(device, order, a.view_mut(), "A")?;
        let mut packed_b = pack_r2c(device, order, b.view_mut(), "B")?;
        // SAFETY: live operands; the workspace pair is the query's
        let status = unsafe {
            (entry.sygvd)(
                raw_handle,
                params.cu(),
                flags::itype(itype)?,
                flags::jobz(jobz)?,
                flags::uplo(uplo),
                i64::try_from(n)?,
                T::CUDA_DATA_TYPE,
                packed_a.ptr().cast::<core::ffi::c_void>(),
                i64::try_from(packed_a.ld())?,
                T::CUDA_DATA_TYPE,
                packed_b.ptr().cast::<core::ffi::c_void>(),
                i64::try_from(packed_b.ld())?,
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
        if let Some(status) = check_or_decline("sygvd", status)? {
            // a declined call returns before the write-backs, which only run
            // on a computed pair (the CPU thunk: only on `info == 0`)
            return Ok(CusolverCallOutcome::Declined(status));
        }
        unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info)?;
        unpack_c2r(device, order, &packed_b, b.view_mut(), "B", info)?;
        Ok(CusolverCallOutcome::Ran)
    })
}
