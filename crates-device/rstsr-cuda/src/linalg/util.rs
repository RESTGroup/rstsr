//! Shared helpers of the linalg builders and entries.

use crate::dtype::CudaDType;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::stack::{stack_slice_at, stack_slice_at_mut, StackLayout};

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

/// Local twin of `rstsr_linalg_traits::stack::check_mutable_batch_stack`, kept
/// crate-local so `rstsr-hip` packages build against registry `rstsr-linalg-traits`.
/// Reject a mutable batch layout with a zero-stride (broadcast) batch axis.
pub(crate) fn check_mutable_batch_stack(stack: &StackLayout) -> Result<()> {
    if stack.is_empty() || stack.inner_shape().iter().product::<usize>() == 0 {
        return Ok(()); // empty batches and zero-size matrices hold no elements to alias
    }
    let batch_shape = stack.batch_shape();
    let offsets: Vec<usize> = stack.offsets()?.collect();
    let mut axis_c_stride = 1usize;
    for axis in (0..batch_shape.len()).rev() {
        let d = batch_shape[axis];
        if d > 1 && (offsets[axis_c_stride] as isize - offsets[0] as isize) == 0 {
            return Err(rstsr_error!(
                InvalidLayout,
                "mutable stack input cannot have a zero-stride (broadcast) batch axis of extent {d}; pass a read-only view"
            ));
        }
        axis_c_stride *= d;
    }
    Ok(())
}

/// Local twin of `rstsr_linalg_traits::stack::stack_for_each_ref`, kept
/// crate-local so `rstsr-hip` packages build against registry `rstsr-linalg-traits`.
/// Call `f(i, slice)` on each matrix slice of `a` without materializing the stack.
pub(crate) fn stack_for_each_ref<T, B, F>(
    a: TensorReference<'_, T, B, IxD>,
    stack: &StackLayout,
    mut f: F,
) -> Result<()>
where
    B: DeviceAPI<T>,
    F: for<'r> FnMut(usize, TensorReference<'r, T, B, Ix2>) -> Result<()>,
{
    if a.is_ref() {
        for i in 0..stack.len() {
            let slice = stack_slice_at(a.view(), stack, i)?.into_dim::<Ix2>();
            f(i, slice.into())?;
        }
    } else {
        check_mutable_batch_stack(stack)?;
        let mut a_mut = TensorMut::from(a);
        for i in 0..stack.len() {
            let slice = stack_slice_at_mut(a_mut.view_mut(), stack, i)?.into_dim::<Ix2>();
            f(i, slice.into())?;
        }
    }
    Ok(())
}
