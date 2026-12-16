//! The generic-API plumbing: the option structure (`cusolverDnParams_t`) and
//! the (device, host) byte workspace pair the X routines take.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::x_symbol::indefinite_entry;
use crate::cusolver_wrap::{check, flags, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::pinned::{DeviceCudaPinned, PinnedBuffer};
use crate::prelude_dev::*;
use core::ffi::c_void;
use cudarc::cusolver::sys::{cusolverDnCreateParams, cusolverDnDestroyParams, cusolverDnParams_t};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// The generic-API options (`cusolverDnCreateParams`), dropped on scope exit.
/// A fresh structure selects the library's default algorithm: the
/// per-function `SetAdvOptions` call is optional and version-gated.
pub(crate) struct Params(cusolverDnParams_t);

impl Params {
    pub(crate) fn new_f() -> Result<Self> {
        let mut params: cusolverDnParams_t = core::ptr::null_mut();
        // SAFETY: the out-pointer is valid for the call
        let status = unsafe { cusolverDnCreateParams(&mut params) };
        check("create params", status)?;
        Ok(Self(params))
    }

    pub(crate) fn cu(&self) -> cusolverDnParams_t {
        self.0
    }
}

impl Drop for Params {
    fn drop(&mut self) {
        // SAFETY: created by `new_f`, dropped once
        unsafe { cusolverDnDestroyParams(self.0) };
    }
}

/// The byte-sized workspace pair of the X routines: one device buffer and, when
/// the query asks for one, one page-locked word-aligned host buffer. The device
/// pointer is non-null even at size zero; the host pointer is null there, which
/// the routines accept (the non-SVD routines measured so far ask for none, and
/// the entry suites exercise them on this path).
pub(crate) struct XWorkspace {
    device: CudaBuffer<u8>,
    host: Option<PinnedBuffer<u64>>,
    device_bytes: usize,
    host_bytes: usize,
}

impl XWorkspace {
    pub(crate) fn new_f(device: &DeviceCuda, device_bytes: usize, host_bytes: usize) -> Result<Self> {
        let host = match host_bytes {
            0 => None,
            _ => {
                let pinned = DeviceCudaPinned::new_f(device.ordinal())?;
                let words = host_bytes.div_ceil(core::mem::size_of::<u64>());
                Some(pinned.zeros_f::<u64>(words)?)
            },
        };
        Ok(Self {
            device: CudaBuffer::<u8>::new_f(device.stream(), device_bytes.max(1))?,
            host,
            device_bytes,
            host_bytes,
        })
    }

    pub(crate) fn device_ptr_mut(&mut self) -> *mut c_void {
        self.device.device_ptr_mut().cast()
    }

    pub(crate) fn host_ptr_mut(&mut self) -> *mut c_void {
        self.host.as_mut().map_or(core::ptr::null_mut(), |host| host.ptr().cast())
    }

    pub(crate) fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    pub(crate) fn host_bytes(&self) -> usize {
        self.host_bytes
    }
}

/// The generic indeterminate factorization the two entries share
/// (`cusolverDnXsytrf`, `cusolverDnXhetrf`): the workspace query, the byte
/// workspace pair and the call. `HERMITIAN` selects the entry; either way the
/// pivots are the generic API's 64-bit ones and the solve is `Xsytrs`/`Xhetrs`
/// with the same width.
///
/// # Safety
/// `a` is an `[n, n]` column-major operand through `lda` and `ipiv` has `n`
/// entries; both, and `info`, live on the device's stream.
pub(crate) unsafe fn factorize_indefinite<T, const HERMITIAN: bool>(
    device: &DeviceCuda,
    uplo: FlagUpLo,
    n: usize,
    a: *mut T,
    lda: usize,
    ipiv: *mut i64,
    info: &InfoSlot,
) -> Result<()>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let routine = if HERMITIAN { "hetrf" } else { "sytrf" };
    let entry = indefinite_entry(HERMITIAN)?;
    run_cusolver_with_rules::<T>(device, routine, |raw_handle| {
        let params = Params::new_f()?;
        let (mut device_bytes, mut host_bytes) = (0usize, 0usize);
        // SAFETY: the caller guarantees live operands; the sizes are host outputs
        let status = unsafe {
            (entry.buffer_size)(
                raw_handle,
                params.cu(),
                flags::uplo(uplo),
                i64::try_from(n)?,
                T::CUDA_DATA_TYPE,
                a.cast::<c_void>(),
                i64::try_from(lda)?,
                ipiv,
                T::CUDA_COMPUTE_TYPE,
                &mut device_bytes,
                &mut host_bytes,
            )
        };
        if let Some(status) =
            check_or_decline(if HERMITIAN { "hetrf buffer size" } else { "sytrf buffer size" }, status)?
        {
            return Ok(CusolverCallOutcome::Declined(status));
        }
        let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
        // SAFETY: the caller guarantees live operands and the workspace pair
        let status = unsafe {
            (entry.factorize)(
                raw_handle,
                params.cu(),
                flags::uplo(uplo),
                i64::try_from(n)?,
                T::CUDA_DATA_TYPE,
                a.cast::<c_void>(),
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
        Ok(match check_or_decline(routine, status)? {
            None => CusolverCallOutcome::Ran,
            Some(status) => CusolverCallOutcome::Declined(status),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::cusolver::sys::*;
    #[cfg(rstsr_hip)]
    use hiprc::import_as_cuda as cudarc;
    use rstsr::prelude::*;

    /// The X host workspace is word-aligned pinned memory: cuSOLVER may store
    /// typed data there, not only bytes.
    #[test]
    fn host_workspace_is_pinned_and_aligned() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let mut workspace = XWorkspace::new_f(&device, 1, 9).rstsr_unwrap();
        assert_eq!(workspace.device_bytes(), 1);
        assert_eq!(workspace.host_bytes(), 9);
        let host = workspace.host_ptr_mut() as usize;
        assert_eq!(host % core::mem::align_of::<u64>(), 0);
        assert_ne!(host, 0);
    }

    /// A zero-byte host workspace is legal: the pin is skipped and the pointer
    /// passed to the routine is null; the device pointer stays non-null.
    #[test]
    fn host_workspace_is_skipped_at_zero_bytes() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let mut workspace = XWorkspace::new_f(&device, 0, 0).rstsr_unwrap();
        assert_eq!(workspace.device_bytes(), 0);
        assert_eq!(workspace.host_bytes(), 0);
        assert!(!workspace.device_ptr_mut().is_null());
        assert!(workspace.host_ptr_mut().is_null());
    }

    unsafe fn sizes_getrf(
        handle: cusolverDnHandle_t,
        params: cusolverDnParams_t,
        a: *const core::ffi::c_void,
        lda: i64,
    ) -> (usize, usize) {
        let (mut d, mut h) = (0usize, 0usize);
        // SAFETY: the pointers are test-owned device storage (or null)
        let status = unsafe {
            cusolverDnXgetrf_bufferSize(
                handle,
                params,
                4,
                3,
                cudaDataType::CUDA_R_64F,
                a,
                lda,
                cudaDataType::CUDA_R_64F,
                &mut d,
                &mut h,
            )
        };
        crate::cusolver_wrap::check("getrf query", status).unwrap();
        (d, h)
    }

    unsafe fn sizes_potrf(
        handle: cusolverDnHandle_t,
        params: cusolverDnParams_t,
        a: *const core::ffi::c_void,
        lda: i64,
    ) -> (usize, usize) {
        let (mut d, mut h) = (0usize, 0usize);
        // SAFETY: the pointers are test-owned device storage (or null)
        let status = unsafe {
            cusolverDnXpotrf_bufferSize(
                handle,
                params,
                cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
                4,
                cudaDataType::CUDA_R_64F,
                a,
                lda,
                cudaDataType::CUDA_R_64F,
                &mut d,
                &mut h,
            )
        };
        crate::cusolver_wrap::check("potrf query", status).unwrap();
        (d, h)
    }

    unsafe fn sizes_geqrf(
        handle: cusolverDnHandle_t,
        params: cusolverDnParams_t,
        a: *const core::ffi::c_void,
        lda: i64,
        tau: *mut core::ffi::c_void,
    ) -> (usize, usize) {
        let (mut d, mut h) = (0usize, 0usize);
        // SAFETY: the pointers are test-owned device storage (or null)
        let status = unsafe {
            cusolverDnXgeqrf_bufferSize(
                handle,
                params,
                4,
                3,
                cudaDataType::CUDA_R_64F,
                a,
                lda,
                cudaDataType::CUDA_R_64F,
                tau,
                cudaDataType::CUDA_R_64F,
                &mut d,
                &mut h,
            )
        };
        crate::cusolver_wrap::check("geqrf query", status).unwrap();
        (d, h)
    }

    unsafe fn sizes_syevd(
        handle: cusolverDnHandle_t,
        params: cusolverDnParams_t,
        a: *const core::ffi::c_void,
        lda: i64,
        w: *mut core::ffi::c_void,
    ) -> (usize, usize) {
        let (mut d, mut h) = (0usize, 0usize);
        // SAFETY: the pointers are test-owned device storage (or null)
        let status = unsafe {
            cusolverDnXsyevd_bufferSize(
                handle,
                params,
                cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
                4,
                cudaDataType::CUDA_R_64F,
                a,
                lda,
                cudaDataType::CUDA_R_64F,
                w,
                cudaDataType::CUDA_R_64F,
                &mut d,
                &mut h,
            )
        };
        crate::cusolver_wrap::check("syevd query", status).unwrap();
        (d, h)
    }

    #[cfg(not(rstsr_hip))]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sizes_gesvd(
        handle: cusolverDnHandle_t,
        params: cusolverDnParams_t,
        jobu: core::ffi::c_schar,
        jobvt: core::ffi::c_schar,
        a: *const core::ffi::c_void,
        lda: i64,
        s: *const core::ffi::c_void,
        u: *mut core::ffi::c_void,
        ldu: i64,
        vt: *mut core::ffi::c_void,
        ldvt: i64,
    ) -> (usize, usize) {
        let (mut d, mut h) = (0usize, 0usize);
        // SAFETY: the pointers are test-owned device storage (or null)
        let status = unsafe {
            cusolverDnXgesvd_bufferSize(
                handle,
                params,
                jobu,
                jobvt,
                6,
                4,
                cudaDataType::CUDA_R_64F,
                a,
                lda,
                cudaDataType::CUDA_R_64F,
                s,
                cudaDataType::CUDA_R_64F,
                u,
                ldu,
                cudaDataType::CUDA_R_64F,
                vt,
                ldvt,
                cudaDataType::CUDA_R_64F,
                &mut d,
                &mut h,
            )
        };
        crate::cusolver_wrap::check("gesvd query", status).unwrap();
        (d, h)
    }

    // [HIP] hipSOLVER has no `Xgesvd`; the address-independence probe of its
    // workspace query stays CUDA-only (the legacy query sees only `m` and `n`).

    /// The `*_bufferSize` result does not depend on the operand address: the
    /// caller's pointer, an odd-offset pointer and null all size the same
    /// workspace. The driver tiers may therefore query with the address the
    /// call will not use (the row-major scratch, or null) without changing the
    /// allocation.
    #[test]
    fn workspace_query_is_pointer_independent() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let handle = device.stream().cusolver().unwrap().cu();
        let params = Params::new_f().unwrap();
        let params = params.cu();
        let a = rt::asarray((vec![0.0f64; 24], [6usize, 4].c(), &device)).into_dim::<Ix2>();
        let tau = rt::asarray((vec![0.0f64; 3], [3usize].c(), &device)).into_dim::<Ix1>();
        let w = rt::asarray((vec![0.0f64; 4], [4usize].c(), &device)).into_dim::<Ix1>();
        let base = a.view().as_ptr();
        // SAFETY: one element past the base stays inside the 24-element buffer
        let odd = unsafe { base.add(1) };
        let null = core::ptr::null::<f64>();
        let tau_ptr = (tau.view().as_ptr() as *mut f64).cast::<core::ffi::c_void>();
        let w_ptr = (w.view().as_ptr() as *mut f64).cast::<core::ffi::c_void>();
        // SAFETY: every pointer names test-owned device storage (or null)
        unsafe {
            let getrf = (sizes_getrf(handle, params, base.cast(), 6), sizes_getrf(handle, params, null.cast(), 6));
            assert_eq!(getrf.0, getrf.1, "getrf");
            let potrf = (sizes_potrf(handle, params, base.cast(), 4), sizes_potrf(handle, params, null.cast(), 4));
            assert_eq!(potrf.0, potrf.1, "potrf");
            assert_eq!(
                sizes_geqrf(handle, params, base.cast(), 6, tau_ptr),
                sizes_geqrf(handle, params, null.cast(), 6, tau_ptr),
                "geqrf"
            );
            assert_eq!(
                sizes_geqrf(handle, params, odd.cast(), 6, tau_ptr),
                sizes_geqrf(handle, params, null.cast(), 6, tau_ptr),
                "geqrf odd"
            );
            assert_eq!(
                sizes_syevd(handle, params, base.cast(), 4, w_ptr),
                sizes_syevd(handle, params, null.cast(), 4, w_ptr),
                "syevd"
            );
            assert_eq!(
                sizes_syevd(handle, params, odd.cast(), 4, w_ptr),
                sizes_syevd(handle, params, null.cast(), 4, w_ptr),
                "syevd odd"
            );
        }
        #[cfg(not(rstsr_hip))]
        {
            // 6x4 query fixture: k = min(6, 4) singular values
            let s = rt::asarray((vec![0.0f64; 4], [4usize].c(), &device)).into_dim::<Ix1>();
            // full-size U covers both jobs (the query reads only the address and ldu)
            let u = rt::asarray((vec![0.0f64; 36], [6usize, 6].c(), &device)).into_dim::<Ix2>();
            let vt = rt::asarray((vec![0.0f64; 16], [4usize, 4].c(), &device)).into_dim::<Ix2>();
            let s_ptr = s.view().as_ptr().cast::<core::ffi::c_void>();
            let u_ptr = u.view().as_ptr() as *mut core::ffi::c_void;
            let vt_ptr = vt.view().as_ptr() as *mut core::ffi::c_void;
            let (n7, n7v) = ('N' as core::ffi::c_schar, 'N' as core::ffi::c_schar);
            let null_mut = core::ptr::null_mut::<core::ffi::c_void>();
            // SAFETY: every pointer names test-owned device storage (or null)
            unsafe {
                assert_eq!(
                    sizes_gesvd(handle, params, n7, n7v, base.cast(), 6, s_ptr, null_mut, 1, null_mut, 1),
                    sizes_gesvd(handle, params, n7, n7v, null.cast(), 6, s_ptr, null_mut, 1, null_mut, 1),
                    "gesvd"
                );
                assert_eq!(
                    sizes_gesvd(handle, params, n7, n7v, odd.cast(), 6, s_ptr, null_mut, 1, null_mut, 1),
                    sizes_gesvd(handle, params, n7, n7v, null.cast(), 6, s_ptr, null_mut, 1, null_mut, 1),
                    "gesvd odd"
                );
                // U/VT-bearing jobs: the row-major arm queries with null on the
                // packed-scratch operands, so the null and live pointers must size
                // the same workspace for 'S' and 'A' as well.
                for (jobu, jobvt, ldu, ldvt) in [
                    ('S' as core::ffi::c_schar, 'S' as core::ffi::c_schar, 6i64, 4i64),
                    ('A' as core::ffi::c_schar, 'A' as core::ffi::c_schar, 6i64, 4i64),
                ] {
                    assert_eq!(
                        sizes_gesvd(handle, params, jobu, jobvt, base.cast(), 6, s_ptr, u_ptr, ldu, vt_ptr, ldvt),
                        sizes_gesvd(handle, params, jobu, jobvt, base.cast(), 6, s_ptr, null_mut, ldu, null_mut, ldvt),
                        "gesvd U/VT-bearing job"
                    );
                    assert_ne!(
                        sizes_gesvd(handle, params, jobu, jobvt, base.cast(), 6, s_ptr, u_ptr, ldu, vt_ptr, ldvt).0,
                        0,
                        "gesvd U/VT-bearing job allocates a device workspace"
                    );
                }
            }
        }
    }
}
