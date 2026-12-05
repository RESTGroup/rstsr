//! The info contract: the per-call device `info` slot of a builder call and
//! what happens to it after the library call.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
pub use crate::kernels::poison::InfoRule;
use crate::linalg::poison::{routine_id, slice_index};
use crate::prelude_dev::*;
use std::sync::Arc;

/// The device `info` slot of one builder call, with the rule and the name of
/// its routine.
pub struct InfoSlot {
    buf: CudaBuffer<i32>,
    rule: InfoRule,
    what: &'static str,
}

impl InfoSlot {
    /// A zeroed slot on `exec` (the pool may hand back dirty memory; a
    /// matrix the library never touches must read as "no info").
    pub(crate) fn new_f(exec: &Arc<CudaStreamObj>, rule: InfoRule, what: &'static str) -> Result<Self> {
        let buf = CudaBuffer::new_f(exec, 1)?;
        crate::transfer::memset_zero(&buf)?;
        Ok(Self { buf, rule, what })
    }

    /// The device pointer the library writes `info` through.
    pub(crate) fn device_ptr(&self) -> *mut i32 {
        self.buf.device_ptr() as *mut i32
    }

    /// The policy after the library call. Under the `linalg_check_info` flag,
    /// `info` is read back once (one D2H copy and one stream wait) and a
    /// failure raises what the CPU raises, naming the slice by its index in
    /// the stack the entry is solving (a lone matrix is slice 0). By default
    /// nothing waits for the device: one kernel NaN-fills the failed matrix
    /// `a` (2-D, its own strides) and records the first failure of the
    /// stream.
    pub(crate) fn report<T: CudaDType>(
        &self,
        device: &DeviceCuda,
        a: TensorView<'_, T, DeviceCuda, Ix2>,
    ) -> Result<()> {
        if device.flags().linalg_check_info {
            let v = crate::transfer::d2h_full(&self.buf)?[0];
            let bad = match self.rule {
                InfoRule::AnyNonzero => v != 0,
                InfoRule::NegativeOnly => v < 0,
            };
            if bad {
                rstsr_raise!(
                    InvalidValue,
                    "cuda linalg: {} failed at slice {} (info = {v})",
                    self.what,
                    slice_index()
                )?;
            }
            Ok(())
        } else if let Some(slot) = device.stream().linalg_poison() {
            crate::kernels::poison::poison_and_mark(
                device,
                &self.buf,
                a,
                self.rule,
                routine_id(self.what),
                slot.buf(),
                slice_index(),
            )
        } else {
            Ok(())
        }
    }
}
