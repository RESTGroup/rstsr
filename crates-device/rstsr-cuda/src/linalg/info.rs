//! The info contract: per-call info slots, the fused poison-and-mark
//! launch, and the opt-in synchronous check that raises what the CPU raises.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
pub use crate::kernels::poison::InfoRule;
use crate::kernels_ops::gather_to_host;
use crate::linalg::poison::PoisonSlot;
use crate::prelude_dev::*;
use std::sync::Arc;

/// One `i32` per slice of a call (the driver writes through its slot).
pub struct InfoSlots {
    buf: CudaBuffer<i32>,
    batch: usize,
}

impl InfoSlots {
    /// `batch` info slots, zeroed (the pool may hand back dirty memory; a
    /// slice the library never touches must read as "no info").
    pub(crate) fn new_f(exec: &Arc<CudaStreamObj>, batch: usize) -> Result<Self> {
        let mut buf = CudaBuffer::new_f(exec, batch.max(1))?;
        let bytes = core::mem::size_of::<i32>() * batch;
        if bytes > 0 {
            // SAFETY: byte-zeroing the fresh buffer on its allocation stream
            unsafe {
                crate::error::map_driver_result(cudarc::driver::result::memset_d8_async(
                    buf.device_ptr_mut() as u64,
                    0,
                    bytes,
                    exec.inner().cu_stream(),
                ))?;
            }
        }
        Ok(Self { buf, batch })
    }

    /// The number of slices.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// The raw info array for the driver's per-slice writes.
    pub(crate) fn buf(&self) -> &CudaBuffer<i32> {
        &self.buf
    }

    /// The fused launch: NaN-fill every failed slice (base pointer `data`,
    /// per-slice `offsets`) and record the first failure into the stream's
    /// poison slot, by its stack index. Fully async.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn poison_and_mark<T: CudaDType>(
        &self,
        device: &DeviceCuda,
        data: *mut T,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        stride_row: usize,
        stride_col: usize,
        rule: InfoRule,
        routine: &'static str,
        slot: &PoisonSlot,
    ) -> Result<()> {
        crate::kernels::poison::poison_and_mark(
            device,
            self.buf(),
            data,
            offsets,
            rows * cols,
            rows,
            cols,
            stride_row,
            stride_col,
            rule,
            crate::linalg::poison::routine_id(routine),
            slot.buf(),
            crate::linalg::poison::slice_index(),
        )
    }
}

/// The opt-in check: read the info array back once (one D2H + one stream
/// wait) and raise what the CPU raises, naming the slice by its index in the
/// stack the entry is solving (a lone matrix is slice 0). Only flag users pay
/// the sync.
pub fn check_info_f(device: &DeviceCuda, info: &InfoSlots, rule: InfoRule, what: &str) -> Result<()> {
    let idx: Vec<usize> = (0..info.batch()).collect();
    let vals = gather_to_host(device, info.buf(), &idx)?;
    let base = crate::linalg::poison::slice_index();
    for (i, v) in vals.iter().enumerate() {
        let bad = match rule {
            InfoRule::AnyNonzero => *v != 0,
            InfoRule::NegativeOnly => *v < 0,
        };
        if bad {
            rstsr_raise!(InvalidValue, "cuda linalg: {what} failed at slice {} (info = {v})", base + i)?;
        }
    }
    Ok(())
}
