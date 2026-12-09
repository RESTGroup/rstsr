//! The generic-API plumbing: the option structure (`cusolverDnParams_t`) and
//! the (device, host) byte workspace pair the X routines take.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::check;
use crate::device::DeviceCuda;
use crate::prelude_dev::*;
use core::ffi::c_void;
use cudarc::cusolver::sys::{cusolverDnCreateParams, cusolverDnDestroyParams, cusolverDnParams_t};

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
