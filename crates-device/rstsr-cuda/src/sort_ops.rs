//! `sort`/`argsort` on CUDA (and, through the shared sources, HIP).
//!
//! Both operations share one generated kernel (`kernels::sort`): a sort writes the sorted values;
//! an argsort writes the axis-local positions as `usize`. Ordering is the CPU pair order with
//! stable ties and NaN last in both directions; direct calls also support complex dtypes with the
//! exact CPU `ExtSortCmp` rules. The public tensor wrappers keep declining complex dtypes.
//!
//! # Output, cost and streams
//!
//! The output is a fresh buffer of the input shape with layout
//! `shape.new_contig(None, device.default_order())` and offset 0; every element is written once.
//! The short tier (`axis_size <= 512`) uses one static shared-memory tile per block, no scratch,
//! and `O(axis_size log^2 axis_size)` bitonic comparisons per line. The long tier
//! (`axis_size > 512`) sorts <= 512 chunks with the bitonic tile and then runs bottom-up merge
//! passes in device scratch (`2 * n_total` keys plus `2 * n_total` `u64` positions). A merge pass
//! at width `w` costs `O(n_total log w)` pair comparisons and `O(n_total)` moves; with
//! `ceil(log2(axis_size / 512))` passes the long tier totals `O(axis_size log^2 axis_size)`
//! comparisons and `O(n_total)` output/scratch per line. Both tiers launch one block per line
//! (`min(n_lines, 65535)` blocks, grid-stride). No kernel uses atomics, CUB/Thrust, PTX or a host
//! fallback; no operand data is copied and no host synchronization is issued (only the packed
//! rest-layout metadata argument buffer is uploaded for the launch). Allocations and launches are
//! issued on the execution stream (`self.stream()`), and an input produced elsewhere is ordered
//! through `order_input` before the launch.
//!
//! For `alloc_trace` accounting, a call that returns normally leaves exactly one live logical
//! buffer (the output). While the launch is in flight, the short tier holds the output plus one
//! transient packed-metadata argument buffer, and the long tier additionally holds the two scratch
//! buffers; their logical lifetime ends after enqueue, while physical release is backend-defined.
//! A validation error allocates nothing.
//!
//! Empty inputs (`shape` contains a zero dimension) allocate exactly one zero-length output buffer
//! on the execution stream and launch nothing: no scratch, no guards, no kernel. Direct-call
//! validation still checks the axis, shape/stride structure and input offset first, and skips
//! stride-overlap and address-extent checks for the empty case.
//!
//! # Direct-call validation order
//!
//! 1. `axis` (as `usize`, no signed wrap): `AxisError`; a value above `isize::MAX` is reported as
//!    `isize::MAX` in the error payload.
//! 2. shape/stride length equality and shape size: any zero dim gives size 0; otherwise the checked
//!    product must fit `isize::MAX` (`InvalidLayout`). Only for nonempty inputs,
//!    `check_strides(true)` then rejects overlapping strides and non-representable extents
//!    (`InvalidLayout`; broadcast strides are accepted).
//! 3. input offset: `offset > buffer.len()` is `InvalidLayout` (always, including empty inputs).
//! 4. empty input: return after allocating the zero-length output.
//! 5. nonempty input bounds: checked i128 address range; a negative minimum is `ValueOutOfRange`,
//!    an extent outside `isize` and `upper > buffer.len()` are `InvalidLayout`.
//! 6. geometry (`SortPlan`) and long-tier scratch-size check.
//! 7. output buffer allocation, then (long tier) scratch allocation, both on the execution stream;
//!    any error releases everything allocated so far.
//! 8. input ordering, kernel source/load, layout pack, launch, output ordering.
//!
//! Backend-originated messages are prefixed `"{backend} {op}: ..."`; `AxisError`,
//! `ValueOutOfRange` from the shared bounds pattern and `check_strides` keep their shared shapes.
//! `stable` is accepted and ignored: the pair order is always stable.
//!
//! The large `n_total` shapes and zero-dim checks use checked arithmetic before `check_strides`,
//! because `Layout::size()` is an unchecked product and would wrap for a `[usize::MAX, 2, 0]`
//! shape.

#![allow(clippy::type_complexity)]

use core::mem::MaybeUninit;

use crate::backend::BACKEND_LOWER as backend;
use crate::dtype::{CudaDType, CudaSortCmp};
use crate::kernels::sort::{sort_launch, SortOp, SortPlan};
use crate::prelude_dev::*;

/// Validate a direct-call `usize` axis against `ndim` without signed wrap.
///
/// A representable out-of-range value is reported as itself; a value above `isize::MAX` saturates
/// the `AxisError` payload to `isize::MAX` rather than folding through `as isize`.
pub(crate) fn check_sort_axis(axis: usize, ndim: usize) -> Result<usize> {
    if axis > isize::MAX as usize {
        // `isize::MAX` is out of range for every realizable `ndim` (a `Vec` cannot be longer than
        // `isize::MAX`); construct the structured `AxisError` directly with the saturated payload.
        return Err(rstsr_axis_error!(isize::MAX, ndim));
    }
    rstsr_check_axis!(axis as isize, ndim)
}

/// Structural shape/stride checks before `check_strides`: length equality, zero-dim size 0, and a
/// checked nonempty product that fits `isize::MAX`.
pub(crate) fn check_shape_meta(shape: &[usize], stride: &[isize], what: &str) -> Result<usize> {
    if shape.len() != stride.len() {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} {what}: shape and stride lengths differ ({} vs {})",
            shape.len(),
            stride.len()
        );
    }
    if shape.contains(&0) {
        return Ok(0);
    }
    let mut n = 1usize;
    for &d in shape {
        match n.checked_mul(d) {
            Some(v) if v <= isize::MAX as usize => n = v,
            _ => {
                return rstsr_raise!(InvalidLayout, "{backend} {what}: shape size overflows isize (shape {shape:?})");
            },
        }
    }
    Ok(n)
}

/// Input offset always lies within the allocation (`offset <= buffer.len()`).
pub(crate) fn check_input_offset(len: usize, offset: usize, what: &str) -> Result<()> {
    if offset > len {
        return rstsr_raise!(InvalidLayout, "{backend} {what}: input offset {offset} exceeds buffer length {len}");
    }
    Ok(())
}

/// Checked i128 address range of a nonempty layout: `(min, upper_exclusive)`.
///
/// Stride-0 and size-1 dims contribute nothing. A negative minimum is
/// [`RSTSRError::ValueOutOfRange`] (shared pattern, unprefixed); an extent outside `isize` is a
/// backend-prefixed `InvalidLayout`.
pub(crate) fn checked_layout_range(
    shape: &[usize],
    stride: &[isize],
    offset: usize,
    what: &str,
) -> Result<(usize, usize)> {
    let mut min: i128 = offset as i128;
    let mut max: i128 = offset as i128;
    for (&d, &s) in shape.iter().zip(stride.iter()) {
        if d <= 1 || s == 0 {
            continue;
        }
        let span = (d as i128 - 1)
            .checked_mul(s as i128)
            .ok_or_else(|| rstsr_error!(InvalidLayout, "{backend} {what}: address extent overflows"))?;
        if span < 0 {
            min = min
                .checked_add(span)
                .ok_or_else(|| rstsr_error!(InvalidLayout, "{backend} {what}: address extent overflows"))?;
        } else {
            max = max
                .checked_add(span)
                .ok_or_else(|| rstsr_error!(InvalidLayout, "{backend} {what}: address extent overflows"))?;
        }
    }
    if min < isize::MIN as i128 || max > isize::MAX as i128 {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} {what}: input layout address range [{min}, {max}] does not fit isize"
        );
    }
    let min_isize = min as isize;
    let max_isize = max as isize;
    rstsr_pattern!(min_isize, 0.., ValueOutOfRange)?;
    Ok((min_isize as usize, (max_isize as i128 + 1) as usize))
}

/// Bounds check against a buffer length, using the checked address range.
pub(crate) fn check_input_range_fits(
    shape: &[usize],
    stride: &[isize],
    offset: usize,
    len: usize,
    what: &str,
) -> Result<()> {
    let (_, upper) = checked_layout_range(shape, stride, offset, what)?;
    if upper > len {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} {what}: input layout addresses up to {upper}, buffer length {len}"
        );
    }
    Ok(())
}

/// Validated input geometry; `plan` is `None` for empty inputs.
struct SortInput {
    shape: Vec<usize>,
    axis: usize,
    n_total: usize,
    plan: Option<SortPlan>,
}

/// Run the documented direct-call validation sequence for a non-`D` layout.
fn validate_sort_input<T>(a: &CudaBuffer<T>, la: &Layout<IxD>, axis: usize, what: &str) -> Result<SortInput> {
    let axis = check_sort_axis(axis, la.ndim())?;
    let shape = la.shape().clone();
    let stride = la.stride().clone();
    let n_total = check_shape_meta(&shape, &stride, what)?;
    if n_total > 0 {
        la.check_strides(true)?;
    }
    check_input_offset(a.len(), la.offset(), what)?;
    if n_total == 0 {
        return Ok(SortInput { shape, axis, n_total, plan: None });
    }
    check_input_range_fits(&shape, &stride, la.offset(), a.len(), what)?;
    let plan = SortPlan::new(n_total, shape[axis], what)?;
    Ok(SortInput { shape, axis, n_total, plan: Some(plan) })
}

/// Shared body of `sort_axes` and `argsort_axes`: validate, allocate output, launch, return
/// `(storage, output_layout)`. Empty inputs never reach the kernel.
fn sort_axes_impl<T, TOut>(
    device: &DeviceCuda,
    op: SortOp,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    axis: usize,
    descending: bool,
) -> Result<(Storage<DataOwned<CudaBuffer<TOut>>, TOut, DeviceCuda>, Layout<IxD>)>
where
    T: CudaSortCmp,
    TOut: CudaDType,
    DeviceCuda: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
{
    let what = op.name();
    if TOut::CNAME != op.output_name(T::CNAME) {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} {what}: output type {} does not match input type {}",
            TOut::CNAME,
            T::CNAME
        );
    }
    let input = validate_sort_input(a, la, axis, what)?;
    let lo = input.shape.new_contig(None, device.default_order());
    let (_, idx_max) = lo.bounds_index()?;
    if idx_max != input.n_total {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} {what}: output layout size {idx_max} does not match input size {}",
            input.n_total
        );
    }

    // SAFETY: the kernel writes every element exactly once (short and long tiers), and an empty
    // output has no addressable element (`new_contig` zero strides); `empty_impl` asks the caller
    // to guarantee exactly this before the buffer is read.
    let mut st: Storage<DataOwned<CudaBuffer<TOut>>, TOut, DeviceCuda> = unsafe { device.empty_impl(input.n_total)? };

    if let Some(plan) = input.plan {
        let buf: &mut CudaBuffer<TOut> = st.raw_mut();
        sort_launch(device, op, buf, &lo, a, la, input.axis, descending, &plan)?;
    }

    Ok((st, lo))
}

impl<T, D> OpSortAPI<T, D> for DeviceCuda
where
    D: DimAPI,
    T: CudaSortCmp,
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>,
{
    fn sort_axes(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        axis: usize,
        descending: bool,
        stable: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<T>>::Raw>, T, Self>, Layout<IxD>)> {
        let _ = stable;
        let la = la.to_dim::<IxD>()?;
        sort_axes_impl::<T, T>(self, SortOp::Sort, a, &la, axis, descending)
    }
}

impl<T, D> OpArgSortAPI<T, D> for DeviceCuda
where
    D: DimAPI,
    T: CudaSortCmp,
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>,
{
    fn argsort_axes(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        axis: usize,
        descending: bool,
        stable: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<usize>>::Raw>, usize, Self>, Layout<IxD>)> {
        let _ = stable;
        let la = la.to_dim::<IxD>()?;
        sort_axes_impl::<T, usize>(self, SortOp::Argsort, a, &la, axis, descending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};
    use num::Complex;

    fn assert_sort_traits<T, D>()
    where
        T: CudaSortCmp,
        D: DimAPI,
        DeviceCuda: OpSortAPI<T, D> + OpArgSortAPI<T, D>,
    {
    }

    /// Compile-time coverage: both device traits are instantiated for all 17 dtypes and for
    /// static (`Ix1`, `Ix2`) and dynamic (`IxD`) dimensions; no device is created.
    #[test]
    fn trait_bounds_instantiate_all_sort_dtypes_and_layouts() {
        macro_rules! check {
            ($($t:ty),* $(,)?) => {
                $(
                    {
                        assert_sort_traits::<$t, Ix1>();
                        assert_sort_traits::<$t, Ix2>();
                        assert_sort_traits::<$t, IxD>();
                    }
                )*
            };
        }
        check!(
            bool,
            i8,
            i16,
            i32,
            i64,
            isize,
            u8,
            u16,
            u32,
            u64,
            usize,
            f32,
            f64,
            f16,
            bf16,
            Complex<f32>,
            Complex<f64>,
        );
    }

    fn axis_payload(err: &Error) -> Option<(isize, usize)> {
        match &err.inner {
            RSTSRError::AxisError { axis, ndim } => Some((*axis, *ndim)),
            _ => None,
        }
    }

    fn is_layout(err: &Error) -> bool {
        matches!(err.inner, RSTSRError::InvalidLayout(_))
    }

    fn is_out_of_range(err: &Error) -> bool {
        matches!(err.inner, RSTSRError::ValueOutOfRange(_))
    }

    #[test]
    fn axis_validation_is_unsigned_and_saturates_unrepresentable() {
        assert_eq!(check_sort_axis(0, 1).unwrap(), 0);
        assert_eq!(check_sort_axis(2, 3).unwrap(), 2);
        assert_eq!(axis_payload(&check_sort_axis(1, 1).unwrap_err()), Some((1, 1)));
        assert_eq!(axis_payload(&check_sort_axis(3, 2).unwrap_err()), Some((3, 2)));
        assert_eq!(axis_payload(&check_sort_axis(0, 0).unwrap_err()), Some((0, 0)));
        // `usize::MAX` would wrap to -1 through `rstsr_check_axis!`; it must not fold to the last
        // axis, and its payload saturates to `isize::MAX`.
        assert_eq!(axis_payload(&check_sort_axis(usize::MAX, 3).unwrap_err()), Some((isize::MAX, 3)));
        assert_eq!(axis_payload(&check_sort_axis(isize::MAX as usize + 1, 2).unwrap_err()), Some((isize::MAX, 2)));
        assert_eq!(axis_payload(&check_sort_axis(isize::MAX as usize, 2).unwrap_err()), Some((isize::MAX, 2)));
    }

    #[test]
    fn shape_meta_checks_lengths_zero_dims_and_overflow() {
        assert_eq!(check_shape_meta(&[], &[], "sort").unwrap(), 1);
        assert_eq!(check_shape_meta(&[4, 3], &[3, 1], "sort").unwrap(), 12);
        assert_eq!(check_shape_meta(&[0, 4], &[4, 1], "sort").unwrap(), 0);
        assert_eq!(check_shape_meta(&[usize::MAX, 2, 0], &[0, 0, 0], "sort").unwrap(), 0);

        let err = check_shape_meta(&[2, 3], &[1], "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
        let err = check_shape_meta(&[usize::MAX, 2], &[2, 1], "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
        let err = check_shape_meta(&[isize::MAX as usize, 2], &[2, 1], "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
        assert_eq!(check_shape_meta(&[isize::MAX as usize], &[1], "sort").unwrap(), isize::MAX as usize);
    }

    #[test]
    fn input_offset_is_checked_against_buffer_length() {
        assert!(check_input_offset(8, 0, "sort").is_ok());
        assert!(check_input_offset(8, 8, "sort").is_ok());
        assert!(check_input_offset(0, 0, "sort").is_ok());
        let err = check_input_offset(8, 9, "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
        assert!(is_layout(&check_input_offset(0, 1, "sort").unwrap_err()));
        let msg = format!("{:?}", check_input_offset(8, 9, "sort").unwrap_err());
        let prefix = format!("{} sort:", crate::backend::BACKEND_LOWER);
        assert!(msg.contains(&prefix), "backend/op prefix missing: {msg}");
    }

    #[test]
    fn address_ranges_are_checked_in_i128() {
        // C-order [2, 3], offset 2: positions 2..7 inclusive -> [2, 8).
        assert_eq!(checked_layout_range(&[2, 3], &[3, 1], 2, "sort").unwrap(), (2, 8));
        // Negative stride: dim 0 spans -1, dim 1 spans +6 from offset 5 -> [4, 12).
        assert_eq!(checked_layout_range(&[2, 3], &[-1, 3], 5, "sort").unwrap(), (4, 12));
        // Broadcast strides contribute nothing.
        assert_eq!(checked_layout_range(&[2, 3], &[0, 0], 7, "sort").unwrap(), (7, 8));
        assert_eq!(checked_layout_range(&[1, 1], &[-9, 9], 3, "sort").unwrap(), (3, 4));
        // Size-1 dims contribute nothing even with extreme strides.
        assert_eq!(checked_layout_range(&[1, 2], &[isize::MAX, 1], 0, "sort").unwrap(), (0, 2));

        let err = checked_layout_range(&[2], &[-1], 0, "sort").unwrap_err();
        assert!(is_out_of_range(&err), "{err:?}");
        assert_eq!(checked_layout_range(&[2], &[-1], 1, "sort").unwrap(), (0, 2));

        // Extents outside isize are backend-prefixed InvalidLayout, not ValueOutOfRange.
        let err = checked_layout_range(&[2, 2], &[isize::MAX, isize::MAX], 1, "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
        // i128 keeps the span exact before the style check.
        let err = checked_layout_range(&[3], &[isize::MIN], 0, "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
        // A representable negative extent is ValueOutOfRange.
        let err = checked_layout_range(&[2], &[isize::MIN], 0, "sort").unwrap_err();
        assert!(is_out_of_range(&err), "{err:?}");
    }

    #[test]
    fn range_fit_compares_upper_exclusive_to_buffer_len() {
        assert!(check_input_range_fits(&[2, 3], &[3, 1], 0, 6, "sort").is_ok());
        assert!(check_input_range_fits(&[2, 3], &[1, 2], 0, 6, "sort").is_ok());
        assert!(check_input_range_fits(&[2, 3], &[-1, 3], 5, 12, "sort").is_ok());
        let err = check_input_range_fits(&[2, 3], &[3, 1], 0, 5, "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
        let err = check_input_range_fits(&[2, 3], &[-1, 3], 5, 11, "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
        assert!(check_input_range_fits(&[2, 3], &[0, 0], 7, 8, "sort").is_ok());
        let err = check_input_range_fits(&[2, 3], &[0, 0], 7, 7, "sort").unwrap_err();
        assert!(is_layout(&err), "{err:?}");
    }

    /// The three error kinds are distinct and the backend prefix is on layout errors only.
    #[test]
    fn error_kinds_and_prefixes_are_distinct() {
        let sort_prefix = format!("{} sort:", crate::backend::BACKEND_LOWER);
        let argsort_prefix = format!("{} argsort:", crate::backend::BACKEND_LOWER);
        let axis_err = check_sort_axis(5, 2).unwrap_err();
        assert!(matches!(axis_err.inner, RSTSRError::AxisError { .. }));
        assert!(!format!("{axis_err:?}").contains(&sort_prefix));
        let range_err = checked_layout_range(&[2], &[-1], 0, "argsort").unwrap_err();
        assert!(is_out_of_range(&range_err));
        assert!(!format!("{range_err:?}").contains(&argsort_prefix));
        let bounds_err = check_input_range_fits(&[2], &[1], 0, 1, "argsort").unwrap_err();
        assert!(is_layout(&bounds_err));
        assert!(format!("{bounds_err:?}").contains(&argsort_prefix));
    }
}
