//! The CUDA `getrf` translation: the twin of `driver_impl/lapack/solve/getrf.rs`
//! (ADR-0009), tier for tier — the FFI entry (`getrf_ffi`), the `_work` tier
//! with the layout branch (`getrf_work`) and the driver tier with the
//! workspace query, the workspace and the compute call as two statements (the
//! [`CusolverGetrfDriverAPI`] impl for [`DeviceCuda`]).
//!
//! The route is the 64-bit generic entry `cusolverDnXgetrf`, available on every
//! supported toolkit: there is no typed `cusolverDn<t>getrf` twin to prefer.
//! Its pivots are `i64`, the generic API's width; the builder's public tensor
//! keeps the CPU's `i32` (`blas_int`), so the driver tier narrows them with
//! `astype`; the seam keeps the CPU's width. The workspace pair is
//! byte-sized (`XWorkspace`), as for the other generic entries.
//!
//! The file name carries the route: `xgetrf` calls the generic entry, and a
//! legacy fallback would be `getrf.rs`.

use crate::cusolver_wrap::{check, CusolverHandle, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_solve::getrf::CusolverGetrfDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{cusolverDnXgetrf, cusolverDnXgetrf_bufferSize};

/// One column-major `cusolverDnXgetrf` call, enqueued on the handle's stream;
/// `ipiv` and `info` are written to device memory.
///
/// # Safety
/// `a`, `ipiv`, the workspace pair and `info` live on the handle's stream;
/// `a` is an `[m, n]` operand through `lda`; `ipiv` has `min(m, n)` entries.
#[allow(clippy::too_many_arguments)]
unsafe fn getrf_ffi<T: CusolverScalar>(
    handle: &CusolverHandle,
    params: &Params,
    m: usize,
    n: usize,
    a: *mut T,
    lda: usize,
    ipiv: *mut i64,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<()> {
    // SAFETY: the caller guarantees live operands
    let status = unsafe {
        cusolverDnXgetrf(
            handle.cu(),
            params.cu(),
            i64::try_from(m)?,
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            a.cast::<core::ffi::c_void>(),
            i64::try_from(lda)?,
            ipiv,
            T::CUDA_COMPUTE_TYPE,
            workspace.device_ptr_mut(),
            workspace.device_bytes(),
            workspace.host_ptr_mut(),
            workspace.host_bytes(),
            info.device_ptr(),
        )
    };
    check("getrf", status)
}

/// The workspace pair `Xgetrf` asks for, sized by the toolkit's query.
///
/// # Safety
/// `a` is null, or a live device pointer; the query does not read it.
pub(crate) unsafe fn getrf_workspace<T: CusolverScalar>(
    device: &DeviceCuda,
    handle: &CusolverHandle,
    params: &Params,
    m: usize,
    n: usize,
    a: *const T,
    lda: usize,
) -> Result<XWorkspace> {
    let mut device_bytes = 0;
    let mut host_bytes = 0;
    // SAFETY: the sizes are host outputs; `a` is null or live
    let status = unsafe {
        cusolverDnXgetrf_bufferSize(
            handle.cu(),
            params.cu(),
            i64::try_from(m)?,
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            a.cast::<core::ffi::c_void>(),
            i64::try_from(lda)?,
            T::CUDA_COMPUTE_TYPE,
            &mut device_bytes,
            &mut host_bytes,
        )
    };
    check("getrf buffer size", status)?;
    XWorkspace::new_f(device, device_bytes, host_bytes)
}

/// The generic factorization of a column-major block, workspace included: the
/// driver tier's two statements, for the callers that compose the factorization
/// with a solve (`gesv`).
///
/// # Safety
/// `a` a live `[m, n]` column-major operand on the device; `ipiv` `min(m, n)`
/// entries; `info` the caller's slot; all on the device's stream.
pub(crate) unsafe fn xgetrf_factor<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    m: usize,
    n: usize,
    a: *mut T,
    lda: usize,
    ipiv: *mut i64,
    info: &InfoSlot,
) -> Result<()> {
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    let params = Params::new_f()?;
    // SAFETY: the caller guarantees a live operand
    let mut workspace = unsafe { getrf_workspace(device, handle, &params, m, n, a.cast_const(), lda)? };
    // SAFETY: live operands; the workspace is the pair the query sized
    unsafe { getrf_ffi(handle, &params, m, n, a, lda, ipiv, &mut workspace, info) }
}

/// The LAPACKE `_work` tier of `getrf`: the layout branch of the CPU thunk.
/// Column-major: the caller's buffer through the given `lda`. Row-major: an
/// illegal leading dimension is the `-4` of Fortran argument numbering, a host
/// check here; the operand is relaid out into a tight column-major scratch
/// (`lda_t = m.max(1)`), the routine is called on it, and the factor is written
/// back on the slot's rule — `NegativeOnly`, so a complete factorization with a
/// zero pivot (`info > 0`) is data and its factors land.
///
/// # Safety
/// `a` a live `[m, n]` operand on the device; `ipiv` `min(m, n)` entries;
/// `workspace` the pair the driver tier's query sized; all on the device's
/// stream.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn getrf_work<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    m: usize,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    ipiv: *mut i64,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<()> {
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    match order {
        // SAFETY: live operands; the workspace pair is sized by the driver tier
        ColMajor => unsafe { getrf_ffi(handle, params, m, n, a.view_mut().as_mut_ptr(), lda, ipiv, workspace, info) },
        RowMajor => {
            // Check leading dimension(s): the CPU thunk's `-4` is a host check here
            rstsr_assert!(
                lda >= n,
                InvalidLayout,
                "Lapack GETRF: illegal leading dimension of A (Fortran argument 4)"
            )?;
            // Allocate memory for temporary array(s) and transpose input matrices
            // SAFETY: `a` is a live operand block
            let mut packed = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
            // Call LAPACK function and adjust info
            // SAFETY: `packed` is the tight scratch of `a`
            unsafe { getrf_ffi(handle, params, m, n, packed.ptr(), packed.ld(), ipiv, workspace, info)? };
            // Transpose output matrices (the CPU thunk: on `info >= 0`)
            // SAFETY: `packed` borrows `a`, which is unchanged in layout
            unsafe { unpack_c2r(device, order, &packed, a.view_mut(), "A", info) }
        },
    }
}

impl<T> CusolverGetrfDriverAPI<T> for DeviceCuda
where
    T: CudaBlasFloat + CusolverScalar,
{
    unsafe fn driver_getrf(
        device: &DeviceCuda,
        order: FlagOrder,
        m: usize,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()> {
        let handle = device
            .stream()
            .cusolver()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
        let params = Params::new_f()?;
        let k = m.min(n);
        // SAFETY: the caller's contract is this function's
        let mut pivots: Tensor<i64, DeviceCuda, Ix1> = unsafe { empty_f(([k], device))?.into_dim::<Ix1>() };
        // the row-major arm factors the tight packed scratch (`lda_t = m`); the
        // query's size is address-independent, so that arm passes null
        let (a_query, lda_query): (*const T, usize) = match order {
            RowMajor => (std::ptr::null(), m.max(1)),
            _ => (a.view().as_ptr(), lda),
        };
        // SAFETY: the sizes are host outputs; `a_query` is null or the live operand
        let mut workspace = unsafe { getrf_workspace(device, handle, &params, m, n, a_query, lda_query)? };
        // SAFETY: `a` is a live m x n operand, `pivots` k integers
        unsafe { getrf_work(device, order, m, n, a, lda, pivots.as_mut_ptr(), &params, &mut workspace, info)? };
        // the seam keeps the CPU's `i32`: convert, then write the caller's tensor
        let narrowed = pivots.view().astype::<i32>().into_owned();
        ipiv.assign_f(&narrowed)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::lapack_solve::getrf::DGETRF;
    use rstsr::prelude::*;

    /// One column-major `getrf` through the builder: the factors, the pivots
    /// and the `info` rule the driver tier threads.
    fn factor(device: &DeviceCuda, values: Vec<f64>, n: usize) -> (Vec<f64>, Vec<i32>) {
        let a = rt::asarray((values, [n, n].f(), device)).into_dim::<Ix2>();
        let (a, ipiv) = DGETRF::default().a(a.view()).build().rstsr_unwrap().run_with_info().rstsr_unwrap();
        let host: Vec<f64> = crate::transfer::d2h_full(a.view().raw()).rstsr_unwrap();
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        (host, pivots)
    }

    /// The generic entry factors the operand in place through the column-major
    /// arm, and the builder hands the pivots back 0-based (the CPU's
    /// `ipiv -= 1`).
    #[test]
    fn the_generic_entry_factors_in_place_and_zero_bases_the_pivots() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // [[0, 1], [2, 3]] in column-major storage: the first pivot swaps the rows
        let (host, ipiv) = factor(&device, vec![0.0, 2.0, 1.0, 3.0], 2);
        assert_eq!(ipiv, [1, 1], "the library's [2, 2] minus one");
        // L = [[1, 0], [0, 1]], U = [[2, 3], [0, 1]] (column-major storage)
        assert!((host[0] - 2.0).abs() < 1e-14, "{host:?}");
        assert!((host[1] - 0.0).abs() < 1e-14, "{host:?}");
        assert!((host[2] - 3.0).abs() < 1e-14, "{host:?}");
        assert!((host[3] - 1.0).abs() < 1e-14, "{host:?}");
    }

    /// The row-major arm runs the routine on a tight column-major scratch and
    /// writes the factor back on a non-failing `info` — the CPU thunk's c2r.
    #[test]
    fn row_major_operand_is_factored_through_the_bridge() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // A = [[4, 2], [2, 3]] row-major: no interchange, L21 = 1/2, U22 = 2
        let a = rt::asarray((vec![4.0f64, 2.0, 2.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let (a, ipiv) = DGETRF::default().a(a.view()).build().rstsr_unwrap().run_with_info().rstsr_unwrap();
        let host: Vec<f64> = crate::transfer::d2h_full(a.view().to_contig(RowMajor).raw()).rstsr_unwrap();
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(pivots, [0, 1]);
        // row-major [[4, 2], [0.5, 2]]: L21 = 1/2, U22 = 2
        assert!((host[0] - 4.0).abs() < 1e-14, "{host:?}");
        assert!((host[1] - 2.0).abs() < 1e-14, "{host:?}");
        assert!((host[2] - 0.5).abs() < 1e-14, "{host:?}");
        assert!((host[3] - 2.0).abs() < 1e-14, "{host:?}");
    }

    /// A tall row-major operand (`m > n`): the workspace query sizes for the
    /// packed scratch's leading dimension, not the operand's row stride.
    #[test]
    fn tall_row_major_operand_sizes_the_workspace_for_the_packed_scratch() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // A = [[1, 2], [3, 4], [5, 6]] row-major: both pivots interchange, and
        // the packed factor is [[5, 6], [0.2, 0.8], [0.6, 0.5]]
        let a = rt::asarray((vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2].c(), &device)).into_dim::<Ix2>();
        let (a, ipiv) = DGETRF::default().a(a.view()).build().rstsr_unwrap().run_with_info().rstsr_unwrap();
        let host: Vec<f64> = crate::transfer::d2h_full(a.view().to_contig(RowMajor).raw()).rstsr_unwrap();
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(pivots, [2, 2], "the library's [3, 3] minus one");
        assert!((host[0] - 5.0).abs() < 1e-14, "{host:?}");
        assert!((host[1] - 6.0).abs() < 1e-14, "{host:?}");
        assert!((host[2] - 0.2).abs() < 1e-14, "{host:?}");
        assert!((host[3] - 0.8).abs() < 1e-14, "{host:?}");
        assert!((host[4] - 0.6).abs() < 1e-14, "{host:?}");
        assert!((host[5] - 0.5).abs() < 1e-14, "{host:?}");
    }

    /// A singular matrix is data for the tier that returns the factors
    /// (`NegativeOnly`) and an error for the one that checks `info`
    /// (`AnyNonzero`), as on the CPU.
    #[test]
    fn a_singular_matrix_is_data_or_an_error_by_tier() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // [[1, 2], [2, 4]]: rank one, U22 = 0
        let values = vec![1.0f64, 2.0, 2.0, 4.0];
        let a = rt::asarray((values.clone(), [2, 2].f(), &device)).into_dim::<Ix2>();
        let built = DGETRF::default().a(a.view()).build().rstsr_unwrap();
        let (a, ipiv) = built.run_with_info().rstsr_unwrap();
        let host: Vec<f64> = crate::transfer::d2h_full(a.view().raw()).rstsr_unwrap();
        assert!(host[3].abs() < 1e-14, "{host:?}");
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(pivots, [1, 1], "the row interchange of the first pivot");
        drop(a);

        // the default policy records the failure in the stream's poison slot
        // instead of waiting for the device
        let _ = crate::linalg::poisoned_f(&device).rstsr_unwrap();
        let a = rt::asarray((values, [2, 2].f(), &device)).into_dim::<Ix2>();
        DGETRF::default().a(a.view()).build().rstsr_unwrap().run().rstsr_unwrap();
        let poison = crate::linalg::poisoned_f(&device).rstsr_unwrap().expect("the failure is recorded");
        assert_eq!(poison.routine, "Lapack GETRF", "{poison:?}");
        assert!(crate::linalg::poisoned_f(&device).rstsr_unwrap().is_none(), "the query clears the record");
    }
}
