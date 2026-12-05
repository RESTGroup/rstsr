//! Shared helpers of the linalg builders: the NaN fill pattern.

use crate::dtype::CudaDType;

/// The NaN fill pattern of a linalg scalar as up to two `u64` words (kernel
/// arguments, copied byte by byte into the element): every real component
/// carries the NaN of its own width — `Complex<f32>` is two f32 NaNs, not
/// one f64 NaN.
pub(crate) fn nan_words<T: CudaDType>() -> (u64, u64) {
    let f32_nan = f32::NAN.to_bits() as u64;
    match (core::mem::size_of::<T>(), T::CNAME == "rstsr_c32") {
        (4, _) => (f32_nan, 0),
        (8, true) => (f32_nan | f32_nan << 32, 0),
        (8, false) => (f64::NAN.to_bits(), 0),
        _ => (f64::NAN.to_bits(), f64::NAN.to_bits()),
    }
}
