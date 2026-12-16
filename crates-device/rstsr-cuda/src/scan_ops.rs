//! `cumsum`/`cumprod` on CUDA.
//!
//! Plain and explicit-dtype rows share one kernel (`kernels::scan`). Unlike the reduce family
//! there is no reduction plan here: the line split, grouped Hillis–Steele warp scan and chunk carry
//! are kernel properties rather than layout-planner choices. Floating scans use tolerance-based
//! parity because the grouped arithmetic is not CPU left-to-right order; integer scans are exact
//! modulo their output width.
//!
//! The output layout is computed exactly as the CPU does it — the shape with the scan axis grown by
//! one when `include_initial`, then `layout_for_array_copy(.., K)` — because the output layout is
//! observable (same numbers, different strides depending on the device would be a divergence).
//!
//! # Why the axis split needs a "probe" layout
//!
//! `layout_for_array_copy` derives the axis *arrangement* from a layout's shape and strides, and a
//! grown scan axis makes the two inconsistent, which `Layout::new` rejects. The CPU's
//! `cumulative_cpu_serial` builds it with `Layout::new_unchecked` for exactly that reason; this
//! mirrors it, with the same argument: the probe is never iterated or dereferenced. It keeps the
//! stride magnitudes (K order ignores signs), so a negative input stride does not send the grown
//! shape through the checked negative-stride narrowing path.
//!
//! # Bounds
//!
//! `CudaArith` covers real and complex scans; complex values shuffle their two components
//! independently. Half remains excluded because its arithmetic needs explicit promotion.

#![allow(clippy::type_complexity)]

use core::mem::MaybeUninit;

use crate::dtype::{CudaArith, CudaDType};
use crate::kernels::scan::{scan_launch, ScanOp};
use crate::prelude_dev::*;

fn scan_impl<TIn, TOut>(
    device: &DeviceCuda,
    op: ScanOp,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    axis: isize,
    include_initial: bool,
) -> Result<(Storage<DataOwned<CudaBuffer<TOut>>, TOut, DeviceCuda>, Layout<IxD>)>
where
    TIn: CudaDType,
    TOut: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
{
    let axis = rstsr_check_axis!(axis, la.ndim())?;
    // `dim_split_axes` gives the scan axis on its own and everything else as one layout, which is
    // the "line" decomposition the kernel wants.
    let (ls, lm) = la.dim_split_axes(&[axis as isize])?;
    let size_m = ls.shape()[0];
    let step_in = ls.stride()[0];

    let mut shape_o = la.shape().clone();
    shape_o[axis] = if include_initial { size_m + 1 } else { size_m };
    let mut stride_probe: Vec<isize> = la.stride().clone();
    stride_probe.iter_mut().for_each(|s| *s = s.abs());
    // SAFETY: the probe layout is never iterated or dereferenced; it only feeds
    // `layout_for_array_copy` (K order), which reads its shape and stride
    // magnitudes to derive the axis arrangement. Nonnegative strides also avoid
    // the negative-stride narrowing path that would re-validate the grown shape.
    let probe = unsafe { Layout::new_unchecked(shape_o, stride_probe, la.offset()) };
    let lo = layout_for_array_copy(&probe, TensorIterOrder::K)?;
    let lo_rest = lo.dim_chop(axis as isize)?;
    let step_out = lo.stride()[axis];

    // SAFETY: each line writes its own `size_m` (plus the initial slot when asked) consecutive
    // positions, so every element of `lo` is written before it is read.
    let mut st: Storage<DataOwned<CudaBuffer<TOut>>, TOut, DeviceCuda> = unsafe { device.empty_impl(lo.size())? };

    if lm.size() > 0 && lo.size() > 0 {
        let buf: &mut CudaBuffer<TOut> = st.raw_mut();
        // SAFETY: layout-identical `MaybeUninit` transmute, the crate's standing convention.
        let buf_uninit: &mut CudaBuffer<MaybeUninit<TOut>> =
            unsafe { &mut *(buf as *mut CudaBuffer<TOut> as *mut CudaBuffer<MaybeUninit<TOut>>) };
        scan_launch(device, op, buf_uninit, &lo_rest, a, &lm, size_m, step_in, step_out, include_initial)?;
    }

    Ok((st, lo))
}

impl<T, D> OpCumSumAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>,
    T: CudaDType + CudaArith + num::Zero,
    D: DimAPI,
{
    type TOut = T;

    fn cumulative_sum(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axis: isize,
        include_initial: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        scan_impl::<T, T>(self, ScanOp::Sum, a, &la.to_dim::<IxD>()?, axis, include_initial)
    }
}

impl<T, D> OpCumProdAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>,
    T: CudaDType + CudaArith + num::One,
    D: DimAPI,
{
    type TOut = T;

    fn cumulative_prod(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axis: isize,
        include_initial: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        scan_impl::<T, T>(self, ScanOp::Prod, a, &la.to_dim::<IxD>()?, axis, include_initial)
    }
}

impl<T, TOut, D> OpCumSumDtypeAPI<T, TOut, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
    T: CudaDType + DTypeCastAPI<TOut>,
    TOut: CudaDType + CudaArith + num::Zero,
    D: DimAPI,
{
    fn cumulative_sum_dtype(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axis: isize,
        include_initial: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<TOut>>::Raw>, TOut, Self>, Layout<IxD>)> {
        scan_impl::<T, TOut>(self, ScanOp::Sum, a, &la.to_dim::<IxD>()?, axis, include_initial)
    }
}

impl<T, TOut, D> OpCumProdDtypeAPI<T, TOut, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
    T: CudaDType + DTypeCastAPI<TOut>,
    TOut: CudaDType + CudaArith + num::One,
    D: DimAPI,
{
    fn cumulative_prod_dtype(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axis: isize,
        include_initial: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<TOut>>::Raw>, TOut, Self>, Layout<IxD>)> {
        scan_impl::<T, TOut>(self, ScanOp::Prod, a, &la.to_dim::<IxD>()?, axis, include_initial)
    }
}
