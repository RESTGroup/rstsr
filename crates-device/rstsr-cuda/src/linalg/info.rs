//! The info contract: the per-call device `info` slot of a builder call and
//! what happens to it after the library call. A nonzero `info` is a failure
//! (every routine translated so far; `getrf` would need a rule).

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::linalg::poison::{routine_id, slice_index};
use crate::prelude_dev::*;
use std::sync::Arc;

/// The device `info` slot of one builder call, with the name of its routine.
pub struct InfoSlot {
    buf: CudaBuffer<i32>,
    routine: &'static str,
}

impl InfoSlot {
    /// A zeroed slot on `exec` (the pool may hand back dirty memory; a
    /// matrix the library never touches must read as "no info").
    pub(crate) fn new_f(exec: &Arc<CudaStreamObj>, routine: &'static str) -> Result<Self> {
        let buf = CudaBuffer::new_f(exec, 1)?;
        crate::transfer::memset_zero(&buf)?;
        Ok(Self { buf, routine })
    }

    /// The slot as a buffer, for a kernel that reads it on the device.
    pub(crate) fn buf(&self) -> &CudaBuffer<i32> {
        &self.buf
    }

    /// The slot as a buffer, for a kernel that writes it (tests).
    #[cfg(test)]
    pub(crate) fn buf_mut(&mut self) -> &mut CudaBuffer<i32> {
        &mut self.buf
    }

    /// The device pointer the library writes `info` through.
    pub(crate) fn device_ptr(&self) -> *mut i32 {
        self.buf.device_ptr() as *mut i32
    }

    /// The policy after the library call. Under the `linalg_check_info` flag,
    /// `info` is read back once (one D2H copy and one stream wait) and a
    /// nonzero value raises what the CPU raises, naming the slice by its index in
    /// the stack the entry is solving (a lone matrix is slice 0). By default
    /// nothing waits for the device: one kernel NaN-fills the failed output
    /// `a` (its strides when 2-D; a fresh 1-D buffer of any other rank is
    /// contiguous) and records the first failure of the stream.
    pub(crate) fn report<T: CudaDType, D: DimAPI>(
        &self,
        device: &DeviceCuda,
        a: TensorView<'_, T, DeviceCuda, D>,
    ) -> Result<()> {
        if device.flags().linalg_check_info {
            let v = crate::transfer::d2h_full(&self.buf)?[0];
            if v != 0 {
                rstsr_raise!(
                    InvalidValue,
                    "cuda linalg: {} failed at slice {} (info = {v})",
                    self.routine,
                    slice_index()
                )?;
            }
            Ok(())
        } else if let Some(slot) = device.stream().linalg_poison() {
            crate::kernels::poison::poison_and_mark(
                device,
                &self.buf,
                a,
                routine_id(self.routine),
                slot.buf(),
                slice_index(),
            )
        } else {
            Ok(())
        }
    }
}
