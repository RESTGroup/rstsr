//! The info contract: the per-call device `info` slot of a builder call and
//! what happens to it after the library call.

use crate::backend::BACKEND_LOWER as backend;
use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::linalg::poison::{routine_id, slice_index};
use crate::prelude_dev::*;
use std::sync::Arc;

/// When a nonzero `info` is a failure: the CPU's `map_lapack_info` rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfoRule {
    /// Every nonzero value is a failure (the CPU raises `map_lapack_info`).
    AnyNonzero,
    /// Only a negative value is a failure. A positive one is a valid result:
    /// `?getrf`/`?sytrf` return the pivot where the factor became exactly
    /// singular, and the factors themselves are complete.
    NegativeOnly,
}

impl InfoRule {
    fn failed(self, info: i32) -> bool {
        match self {
            Self::AnyNonzero => info != 0,
            Self::NegativeOnly => info < 0,
        }
    }
}

/// The device `info` slot of one builder call, with the name of its routine
/// and the rule that decides what a nonzero value means.
pub struct InfoSlot {
    buf: CudaBuffer<i32>,
    routine: &'static str,
    rule: InfoRule,
}

impl InfoSlot {
    /// A zeroed slot on `exec` (the pool may hand back dirty memory; a
    /// matrix the library never touches must read as "no info").
    pub(crate) fn new_f(exec: &Arc<CudaStreamObj>, routine: &'static str, rule: InfoRule) -> Result<Self> {
        let buf = CudaBuffer::new_f(exec, 1)?;
        crate::transfer::memset_zero(&buf)?;
        Ok(Self { buf, routine, rule })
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

    /// What a nonzero `info` means for this slot's routine: the rule the
    /// poison kernel and the bridged write-backs apply.
    pub(crate) fn rule(&self) -> InfoRule {
        self.rule
    }

    /// The device pointer the library writes `info` through.
    pub(crate) fn device_ptr(&self) -> *mut i32 {
        self.buf.device_ptr() as *mut i32
    }

    /// The policy after the library call. Under the `linalg_check_info` flag,
    /// `info` is read back once (one D2H copy and one stream wait) and a
    /// failing value raises what the CPU raises, naming the slice by its index
    /// in the stack the entry is solving (a lone matrix is slice 0). By
    /// default nothing waits for the device: one kernel NaN-fills the failed output
    /// `a` (its strides when 2-D; a fresh 1-D buffer of any other rank is
    /// contiguous) and records the first failure of the stream.
    pub(crate) fn report<T: CudaDType, D: DimAPI>(
        &self,
        device: &DeviceCuda,
        a: TensorView<'_, T, DeviceCuda, D>,
    ) -> Result<()> {
        if device.flags().linalg_check_info {
            let v = crate::transfer::d2h_full(&self.buf)?[0];
            if self.rule.failed(v) {
                rstsr_raise!(
                    InvalidValue,
                    "{backend} linalg: {} failed at slice {} (info = {v})",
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
                self.rule,
            )
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::InfoRule;

    /// The rule is the CPU's `map_lapack_info`: every nonzero value is an
    /// error, except the factorization routines' positive pivot index.
    #[test]
    fn the_rule_decides_what_a_nonzero_info_means() {
        assert!(!InfoRule::AnyNonzero.failed(0));
        assert!(InfoRule::AnyNonzero.failed(1));
        assert!(InfoRule::AnyNonzero.failed(-2));
        assert!(!InfoRule::NegativeOnly.failed(0));
        assert!(!InfoRule::NegativeOnly.failed(2));
        assert!(InfoRule::NegativeOnly.failed(-2));
    }
}
