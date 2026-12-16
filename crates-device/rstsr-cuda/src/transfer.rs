//! Host <-> device transfers (pageable `Vec<T>` paths; the pinned-buffer
//! paths live in [`crate::pinned::transfer`]).
//!
//! Copies use the raw driver API on byte views, keeping the storage layer
//! dtype-agnostic. All transfers synchronize before host data is touched;
//! the async API surface supersedes that.

use crate::buffer::CudaBuffer;
use crate::error::{map_driver_result, map_driver_result_alloc};
use crate::prelude_dev::*;
use cudarc::driver::result;
use cudarc::driver::sys::CUdeviceptr;
use cudarc::driver::{DevicePtr, DevicePtrMut};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// Base device address of `raw` as a raw `CUdeviceptr` (byte view).
pub(crate) fn base_ptr<T>(raw: &CudaBuffer<T>) -> CUdeviceptr {
    let (ptr, _record) = DevicePtr::<u8>::device_ptr(&raw.slice, raw.slice.stream());
    ptr
}

/// Mutable base device address of `raw` as a raw `CUdeviceptr` (byte view).
pub(crate) fn base_ptr_mut<T>(raw: &mut CudaBuffer<T>) -> CUdeviceptr {
    let stream = raw.slice.stream().clone();
    let (ptr, _record) = DevicePtrMut::<u8>::device_ptr_mut(&mut raw.slice, &stream);
    ptr
}

/// D2H of one element (used by `get_index` / `to_scalar`). Panics through
/// the error mapping on driver failure; infallible in the trait.
// DEFER: batched/fallible variant; per-element sync is debug-grade.
pub(crate) fn d2h_scalar<T: Copy>(raw: &CudaBuffer<T>, index: usize) -> T {
    let esz = core::mem::size_of::<T>();
    let stream = raw.slice.stream();
    let mut host = core::mem::MaybeUninit::<T>::uninit();
    // SAFETY: the destination is a T-aligned, esz-byte writable slot
    let host_bytes = unsafe { core::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, esz) };
    unsafe {
        map_driver_result(result::memcpy_dtoh_async(
            host_bytes,
            base_ptr(raw) + (index * esz) as u64,
            stream.cu_stream(),
        ))
        .rstsr_unwrap();
        map_driver_result(stream.synchronize()).rstsr_unwrap();
    }
    // SAFETY: the driver wrote all esz bytes of the slot (T is a POD copy dtype)
    unsafe { host.assume_init() }
}

/// H2D of one element (used by `set_index`).
// DEFER: batched variant; per-element sync is debug-grade.
pub(crate) fn h2d_scalar<T: Copy>(raw: &mut CudaBuffer<T>, index: usize, value: T) {
    let esz = core::mem::size_of::<T>();
    // stage the value's bytes on the host (type-erased copy)
    let mut host = vec![0u8; esz];
    unsafe {
        core::ptr::copy_nonoverlapping(core::ptr::addr_of!(value) as *const u8, host.as_mut_ptr(), esz);
    }
    let stream = raw.slice.stream().clone();
    let ptr = base_ptr_mut(raw);
    unsafe {
        map_driver_result(result::memcpy_htod_async(ptr + (index * esz) as u64, &host, stream.cu_stream()))
            .rstsr_unwrap();
        map_driver_result(stream.synchronize()).rstsr_unwrap();
    }
}

/// H2D of one element on the buffer's allocation stream, without synchronizing: the caller orders
/// its use against the same stream.
pub(crate) fn upload_scalar<T: Copy>(raw: &CudaBuffer<T>, index: usize, value: &T) -> Result<()> {
    let esz = core::mem::size_of::<T>();
    let ptr = base_ptr(raw);
    let stream = raw.slice.stream().clone();
    // SAFETY: the source is `esz` readable bytes of a POD value
    let bytes = unsafe { core::slice::from_raw_parts(value as *const T as *const u8, esz) };
    unsafe { map_driver_result(result::memcpy_htod_async(ptr + (index * esz) as u64, bytes, stream.cu_stream())) }
}

/// D2H of one element on the buffer's allocation stream, without synchronizing: the caller
/// synchronizes before reading the destination.
pub(crate) fn download_scalar<T: Copy>(raw: &CudaBuffer<T>, index: usize, value: &mut T) -> Result<()> {
    let esz = core::mem::size_of::<T>();
    let ptr = base_ptr(raw);
    let stream = raw.slice.stream().clone();
    // SAFETY: the destination is `esz` writable bytes of a POD value
    let bytes = unsafe { core::slice::from_raw_parts_mut(value as *mut T as *mut u8, esz) };
    unsafe { map_driver_result(result::memcpy_dtoh_async(bytes, ptr + (index * esz) as u64, stream.cu_stream())) }
}

/// Full-buffer D2H into a host `Vec` (blocking; `to_cpu_vec` path).
pub(crate) fn d2h_full<T: Copy>(raw: &CudaBuffer<T>) -> Result<Vec<T>> {
    let esz = core::mem::size_of::<T>();
    let byte_len = raw.len * esz;
    // stage into the destination's spare capacity as bytes: `Vec<u8>` would
    // not be guaranteed `align_of::<T>()`-aligned for the T reinterpretation
    let mut vec: Vec<T> = Vec::with_capacity(raw.len);
    if byte_len > 0 {
        // SAFETY: the spare capacity holds `raw.len` T-aligned elements
        let bytes = unsafe { core::slice::from_raw_parts_mut(vec.as_mut_ptr() as *mut u8, byte_len) };
        let stream = raw.slice.stream();
        unsafe {
            map_driver_result(result::memcpy_dtoh_async(bytes, base_ptr(raw), stream.cu_stream()))?;
            map_driver_result(stream.synchronize())?;
        }
        // SAFETY: every element was written by the driver (POD dtypes only)
        unsafe { vec.set_len(raw.len) };
    }
    Ok(vec)
}

/// Full-buffer H2D from a host `Vec` (blocking; `outof_cpu_vec` path).
pub(crate) fn h2d_full<T: Copy>(device: &DeviceCuda, vec: Vec<T>) -> Result<CudaBuffer<T>> {
    let len = vec.len();
    let esz = core::mem::size_of::<T>();
    let byte_len = len * esz;
    let mut buf = CudaBuffer::<T>::new_f(device.stream(), len)?;
    if byte_len > 0 {
        let bytes = unsafe { core::slice::from_raw_parts(vec.as_ptr() as *const u8, byte_len) };
        let stream = buf.slice.stream().clone();
        let ptr = base_ptr_mut(&mut buf);
        unsafe {
            map_driver_result_alloc(result::memcpy_htod_async(ptr, bytes, stream.cu_stream()), byte_len)?;
            map_driver_result(stream.synchronize())?;
        }
    }
    Ok(buf)
}

/// Device-to-device full-buffer copy into an already-allocated destination.
pub(crate) fn dtod_full<T>(src: &CudaBuffer<T>, dst: &mut CudaBuffer<T>) -> Result<()> {
    rstsr_assert_eq!(src.len, dst.len, InvalidValue)?;
    let byte_len = src.len * core::mem::size_of::<T>();
    if byte_len == 0 {
        return Ok(());
    }
    let sptr = base_ptr(src);
    let dptr = base_ptr_mut(dst);
    let stream = dst.slice.stream();
    #[cfg(not(rstsr_hip))]
    if src.slice.stream().context().ordinal() != stream.context().ordinal() {
        return cuda_dtod_cross_ordinal(src.slice.stream(), stream, sptr, dptr, byte_len);
    }
    // HIP contexts are per ordinal, so an event recorded on the source stream cannot be waited
    // on by the destination stream: synchronize the source side instead.
    #[cfg(rstsr_hip)]
    if src.slice.stream().context().ordinal() != stream.context().ordinal() {
        return hip_dtod_cross_ordinal(src.slice.stream(), stream, sptr, dptr, byte_len);
    }
    // the copy runs on the destination's stream; order the source's pending
    // work into it
    let _guard = crate::kernel::order_input_raw(src, stream)?;
    unsafe {
        map_driver_result(result::memcpy_dtod_async(dptr, sptr, byte_len, stream.cu_stream()))?;
        map_driver_result(stream.synchronize())?;
    }
    Ok(())
}

/// HIP: cross-ordinal device-to-device copy through the peer path.
///
/// The peer copy is tried first; peer access is queried and enabled only if the driver reports
/// it as not enabled. A failed or unsupported peer copy is a named error (the caller's
/// fresh destination is dropped, so no partial output escapes); there is no host staging.
#[cfg(rstsr_hip)]
fn hip_dtod_cross_ordinal(
    src_stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    dst_stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    sptr: CUdeviceptr,
    dptr: CUdeviceptr,
    byte_len: usize,
) -> Result<()> {
    let src_ordinal = src_stream.context().ordinal();
    let dst_ordinal = dst_stream.context().ordinal();
    map_driver_result(src_stream.synchronize())?;
    map_driver_result(dst_stream.context().bind_to_thread())?;
    let copy = || unsafe {
        hiprc::hip::result::memcpy_peer_async(
            core::ptr::with_exposed_provenance_mut(dptr as usize),
            dst_ordinal as i32,
            core::ptr::with_exposed_provenance(sptr as usize),
            src_ordinal as i32,
            byte_len,
            dst_stream.cu_stream(),
        )
    };
    if let Err(err) = copy() {
        if err.0 != hiprc::hip::sys::hipError_t::hipErrorPeerAccessNotEnabled {
            return Err(hip_cross_copy_error(err, src_ordinal, dst_ordinal));
        }
        let can_access = hiprc::hip::result::device::can_access_peer(dst_ordinal as i32, src_ordinal as i32)
            .map_err(|err| hip_cross_copy_error(err, src_ordinal, dst_ordinal))?;
        if !can_access {
            return Err(rstsr_error!(
                DeviceError,
                "hip: cross-ordinal copy from ordinal {src_ordinal} to ordinal {dst_ordinal}: \
                 peer access is unavailable"
            ));
        }
        match hiprc::hip::result::device::enable_peer_access(src_ordinal as i32, 0) {
            Ok(()) => {},
            Err(err) if err.code() == hiprc::hip::sys::hipError_t::hipErrorPeerAccessAlreadyEnabled => {},
            Err(err) => return Err(hip_cross_copy_error(err, src_ordinal, dst_ordinal)),
        }
        copy().map_err(|err| hip_cross_copy_error(err, src_ordinal, dst_ordinal))?;
    }
    map_driver_result(dst_stream.synchronize())?;
    Ok(())
}

#[cfg(rstsr_hip)]
fn hip_cross_copy_error(err: cudarc::driver::DriverError, src_ordinal: usize, dst_ordinal: usize) -> Error {
    rstsr_error!(
        DeviceError,
        "hip: cross-ordinal copy from ordinal {src_ordinal} to ordinal {dst_ordinal} failed: {err}"
    )
}

/// CUDA: cross-ordinal device-to-device copy with explicit contexts and peer recovery.
///
/// A source-context event orders pending source work before the destination stream. The peer copy
/// is tried first; only `CUDA_ERROR_PEER_ACCESS_NOT_ENABLED` triggers query/enable and one retry.
#[cfg(not(rstsr_hip))]
fn cuda_dtod_cross_ordinal(
    src_stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    dst_stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    sptr: CUdeviceptr,
    dptr: CUdeviceptr,
    byte_len: usize,
) -> Result<()> {
    let _context_guard = CudaDestinationContextGuard(dst_stream.context());
    let src_ordinal = src_stream.context().ordinal();
    let dst_ordinal = dst_stream.context().ordinal();
    let source_event =
        map_driver_result(src_stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)))?;
    map_driver_result(dst_stream.wait(&source_event))?;

    let src_context = src_stream.context().cu_ctx();
    let dst_context = dst_stream.context().cu_ctx();
    let copy =
        || unsafe { result::memcpy_peer_async(dst_context, dptr, src_context, sptr, byte_len, dst_stream.cu_stream()) };
    if let Err(err) = copy() {
        if !cuda_copy_needs_peer_enable(&err) {
            return Err(cuda_cross_copy_error(err, src_ordinal, dst_ordinal));
        }
        let mut can_access = 0i32;
        unsafe {
            cudarc::driver::sys::cuDeviceCanAccessPeer(
                &mut can_access,
                dst_stream.context().cu_device(),
                src_stream.context().cu_device(),
            )
        }
        .result()
        .map_err(|err| cuda_cross_copy_error(err, src_ordinal, dst_ordinal))?;
        if can_access == 0 {
            return Err(rstsr_error!(
                DeviceError,
                "cuda: cross-ordinal copy from ordinal {src_ordinal} to ordinal {dst_ordinal}: \
                 peer access is unavailable"
            ));
        }
        map_driver_result(dst_stream.context().bind_to_thread())?;
        cuda_peer_enable_result(unsafe { cudarc::driver::sys::cuCtxEnablePeerAccess(src_context, 0) })
            .map_err(|err| cuda_cross_copy_error(err, src_ordinal, dst_ordinal))?;
        copy().map_err(|err| cuda_cross_copy_error(err, src_ordinal, dst_ordinal))?;
    }
    map_driver_result(dst_stream.synchronize())?;
    drop(source_event);
    map_driver_result(dst_stream.context().bind_to_thread())?;
    Ok(())
}

#[cfg(not(rstsr_hip))]
struct CudaDestinationContextGuard<'a>(&'a std::sync::Arc<cudarc::driver::CudaContext>);

#[cfg(not(rstsr_hip))]
impl Drop for CudaDestinationContextGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.bind_to_thread();
    }
}

#[cfg(not(rstsr_hip))]
fn cuda_copy_needs_peer_enable(err: &cudarc::driver::DriverError) -> bool {
    err.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED
}

#[cfg(not(rstsr_hip))]
fn cuda_peer_enable_result(
    status: cudarc::driver::sys::CUresult,
) -> core::result::Result<(), cudarc::driver::DriverError> {
    use cudarc::driver::sys::CUresult;
    match status {
        CUresult::CUDA_SUCCESS | CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => Ok(()),
        _ => Err(cudarc::driver::DriverError(status)),
    }
}

#[cfg(not(rstsr_hip))]
fn cuda_cross_copy_error(err: cudarc::driver::DriverError, src_ordinal: usize, dst_ordinal: usize) -> Error {
    rstsr_error!(
        DeviceError,
        "cuda: cross-ordinal copy from ordinal {src_ordinal} to ordinal {dst_ordinal} failed: {err}"
    )
}

/// Zero-fill the whole buffer on its allocation stream (`zeros` fast path;
/// the linalg poison slot's clear). A shared reference suffices: the stream
/// orders the write.
pub(crate) fn memset_zero<T>(raw: &CudaBuffer<T>) -> Result<()> {
    let byte_len = raw.len * core::mem::size_of::<T>();
    if byte_len == 0 {
        return Ok(());
    }
    let ptr = base_ptr(raw);
    let stream = raw.slice.stream();
    unsafe {
        map_driver_result(result::memset_d8_async(ptr, 0, byte_len, stream.cu_stream()))?;
    }
    Ok(())
}

/// Fill the whole buffer by repeating a host value. Upload one element, then
/// geometric dtod doubling.
///
/// DEFER: device fill kernel.
pub(crate) fn fill_naive<T: Copy>(raw: &mut CudaBuffer<T>, fill: &T) -> Result<()> {
    let n = raw.len;
    if n == 0 {
        return Ok(());
    }
    h2d_scalar(raw, 0, *fill);
    let esz = core::mem::size_of::<T>();
    let ptr = base_ptr_mut(raw);
    let stream = raw.slice.stream();
    let mut done = 1usize;
    while done < n {
        let count = done.min(n - done);
        unsafe {
            map_driver_result(result::memcpy_dtod_async(
                ptr + (done * esz) as u64,
                ptr,
                count * esz,
                stream.cu_stream(),
            ))?;
        }
        done += count;
    }
    map_driver_result(stream.synchronize())
}

#[cfg(all(test, not(rstsr_hip)))]
mod cuda_peer_tests {
    use super::*;
    use cudarc::driver::sys::CUresult;

    #[test]
    fn peer_status_decisions_are_explicit() {
        let not_enabled = cudarc::driver::DriverError(CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED);
        let unsupported = cudarc::driver::DriverError(CUresult::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED);
        assert!(cuda_copy_needs_peer_enable(&not_enabled));
        assert!(!cuda_copy_needs_peer_enable(&unsupported));
        assert!(cuda_peer_enable_result(CUresult::CUDA_SUCCESS).is_ok());
        assert!(cuda_peer_enable_result(CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED).is_ok());
        assert_eq!(cuda_peer_enable_result(CUresult::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED), Err(unsupported));
    }
}
