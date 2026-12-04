//! Shared helpers of the linalg builders: the NaN fill pattern.

use crate::dtype::CudaDType;

/// The NaN fill pattern of a dtype as two `u64` words (kernel arguments;
/// complex pairs carry two NaNs; half precision carries the canonical f16
/// quiet NaN, zero-extended).
pub(crate) fn nan_words<T: CudaDType>() -> (u64, u64) {
    match core::mem::size_of::<T>() {
        4 => (f32::NAN.to_bits() as u64, 0),
        8 => (f64::NAN.to_bits(), 0),
        16 => (f64::NAN.to_bits(), f64::NAN.to_bits()),
        2 => (0x7E00u64, 0),
        _ => (f64::NAN.to_bits(), f64::NAN.to_bits()),
    }
}
