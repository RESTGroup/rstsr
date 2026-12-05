//! The per-stream poison slot: one 4 × `i32` device record
//! `{poisoned, routine, slice, info}`, marked by the fused poison kernel
//! and read-and-cleared by [`poisoned`] — the only synchronization point of
//! the no-read-back policy.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::kernels_ops::gather_to_host;
use crate::prelude_dev::*;
use std::cell::Cell;
use std::sync::{Arc, Mutex, OnceLock};

/// The names of the info-bearing routines: the poison slot stores a small
/// integer, assigned to a name on first use (no closed list to maintain).
pub(crate) fn routine_id(name: &'static str) -> i32 {
    let mut names = routine_names().lock().unwrap_or_else(|e| e.into_inner());
    match names.iter().position(|n| *n == name) {
        Some(i) => i as i32 + 1,
        None => {
            names.push(name);
            names.len() as i32
        },
    }
}

/// The name behind a slot's routine integer.
fn routine_name(id: i32) -> Result<&'static str> {
    let names = routine_names().lock().unwrap_or_else(|e| e.into_inner());
    match usize::try_from(id).ok().and_then(|i| i.checked_sub(1)).and_then(|i| names.get(i)).copied() {
        Some(name) => Ok(name),
        None => rstsr_raise!(RuntimeError, "cuda linalg: unknown routine id {id} in the poison slot"),
    }
}

fn routine_names() -> &'static Mutex<Vec<&'static str>> {
    static NAMES: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
    NAMES.get_or_init(|| Mutex::new(Vec::new()))
}

thread_local! {
    /// The stack index of the slice an entry is on (see [`with_slice_index`]).
    static SLICE_INDEX: Cell<usize> = const { Cell::new(0) };
}

/// Run `f` as the call on stack slice `i`: a matrix failing inside is reported
/// by [`poisoned_f`] with that index (the builders add it to the slice index
/// they pass the poison kernel, `0` for a single-matrix call). The previous
/// index is restored on return, including on an early `?`.
pub(crate) fn with_slice_index<R>(i: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            SLICE_INDEX.with(|index| index.set(self.0));
        }
    }
    let _restore = Restore(SLICE_INDEX.with(|index| index.replace(i)));
    f()
}

/// The stack index of the slice the current entry call is on.
pub(crate) fn slice_index() -> usize {
    SLICE_INDEX.with(Cell::get)
}

/// The 4 × `i32` per-stream record: `{poisoned, routine, slice, info}`,
/// zero at creation, flipped by the poison kernel's `atomicExch`.
#[derive(Debug)]
pub struct PoisonSlot {
    buf: CudaBuffer<i32>,
}

impl PoisonSlot {
    /// The zeroed slot on `exec` (its allocation stream).
    pub(crate) fn new_f(exec: &Arc<CudaStreamObj>) -> Result<Self> {
        let mut buf = CudaBuffer::new_f(exec, 4)?;
        // SAFETY: byte-zeroing the fresh slot on its allocation stream
        unsafe {
            crate::error::map_driver_result(cudarc::driver::result::memset_d8_async(
                buf.device_ptr_mut() as u64,
                0,
                16,
                exec.inner().cu_stream(),
            ))?;
        }
        Ok(Self { buf })
    }

    pub(crate) fn buf(&self) -> &CudaBuffer<i32> {
        &self.buf
    }
}

/// A recorded first failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinalgPoison {
    /// The routine that failed (the name its builder passes).
    pub routine: &'static str,
    /// The stack index of the failed slice.
    pub slice: usize,
    /// The library's `info` value.
    pub info: i32,
}

/// Query and clear the device's poison state: one synchronized read of
/// four integers, then an async re-zero.
/// `Ok(None)` = no failure on this stream since the previous query.
pub fn poisoned_f(device: &DeviceCuda) -> Result<Option<LinalgPoison>> {
    let slot = device
        .stream()
        .linalg_poison()
        .ok_or_else(|| rstsr_error!(DeviceError, "cuda linalg: the poison slot could not be allocated"))?;
    let vals = gather_to_host(device, slot.buf(), &[0, 1, 2, 3])?;
    // clear after the read: async zero-fill on the same stream, so any later
    // poison marker (enqueued before this read or after) keeps its ordering
    // SAFETY: the slot is interior-mutable by design — the poison kernel and
    // this clear both write it through the stream's serializing order; zero
    // bytes over the 16-byte record on its allocation stream
    unsafe {
        crate::error::map_driver_result(cudarc::driver::result::memset_d8_async(
            slot.buf().device_ptr() as *const u8 as u64,
            0,
            16,
            device.stream().inner().cu_stream(),
        ))?;
    }
    if vals[0] != 0 {
        Ok(Some(LinalgPoison { routine: routine_name(vals[1])?, slice: vals[2].max(0) as usize, info: vals[3] }))
    } else {
        Ok(None)
    }
}

/// The infallible convenience form of [`poisoned_f`]: `None` when the stream
/// is clean, and also when the record could not be read (an unavailable slot
/// or an unknown routine reads as `None`).
pub fn poisoned(device: &DeviceCuda) -> Option<LinalgPoison> {
    poisoned_f(device).ok().flatten()
}
