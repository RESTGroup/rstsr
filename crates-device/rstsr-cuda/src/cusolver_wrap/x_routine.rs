//! The generic-API plumbing: the option structure (`cusolverDnParams_t`) and
//! the (device, host) byte workspace pair the X routines take.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::{check, flags, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
use core::ffi::c_void;
use cudarc::cusolver::sys::{
    cusolverDnCreateParams, cusolverDnDestroyParams, cusolverDnParams_t, cusolverDnXhetrf, cusolverDnXhetrf_bufferSize,
    cusolverDnXsytrf, cusolverDnXsytrf_bufferSize,
};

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

/// The byte-sized workspace pair of the X routines: one device buffer and one
/// host buffer, each allocated at the queried size floored at one byte.
pub(crate) struct XWorkspace {
    device: CudaBuffer<u8>,
    host: Vec<u8>,
    device_bytes: usize,
    host_bytes: usize,
}

impl XWorkspace {
    pub(crate) fn new_f(device: &DeviceCuda, device_bytes: usize, host_bytes: usize) -> Result<Self> {
        Ok(Self {
            device: CudaBuffer::<u8>::new_f(device.stream(), device_bytes.max(1))?,
            host: vec![0u8; host_bytes.max(1)],
            device_bytes,
            host_bytes,
        })
    }

    pub(crate) fn device_ptr_mut(&mut self) -> *mut c_void {
        self.device.device_ptr_mut().cast()
    }

    pub(crate) fn host_ptr_mut(&mut self) -> *mut c_void {
        self.host.as_mut_ptr().cast()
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
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    let params = Params::new_f()?;
    let (mut device_bytes, mut host_bytes) = (0usize, 0usize);
    // SAFETY: the caller guarantees live operands; the sizes are host outputs
    // (the pointers are read for alignment only)
    let status = unsafe {
        if HERMITIAN {
            cusolverDnXhetrf_bufferSize(
                handle.cu(),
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
        } else {
            cusolverDnXsytrf_bufferSize(
                handle.cu(),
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
        }
    };
    check(if HERMITIAN { "hetrf buffer size" } else { "sytrf buffer size" }, status)?;
    let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
    // SAFETY: the caller guarantees live operands and the workspace pair
    let status = unsafe {
        if HERMITIAN {
            cusolverDnXhetrf(
                handle.cu(),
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
        } else {
            cusolverDnXsytrf(
                handle.cu(),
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
        }
    };
    check(routine, status)
}
