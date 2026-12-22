//! `argmin`/`argmax` on CUDA: four raveled rows and two unraveled rows.
//!
//! | trait | op | output | NaN policy |
//! |---|---|---|---|
//! | `OpArgMaxAPI` | `argmax` | `usize` | a leading NaN wins; a later one is ignored |
//! | `OpArgMinAPI` | `argmin` | `usize` | same |
//! | `OpNanArgMaxAPI` | `nanargmax` | `usize` | NaN elements are skipped; all-NaN raises |
//! | `OpNanArgMinAPI` | `nanargmin` | `usize` | same |
//! | `OpUnraveledArgMaxAPI` | `unraveled_argmax` | one `usize` tensor per reduced axis | same as `argmax` |
//! | `OpUnraveledArgMinAPI` | `unraveled_argmin` | one `usize` tensor per reduced axis | same as `argmin` |
//!
//! A sibling of [`crate::reduce_ops`] rather than a block inside it, because this family does not
//! follow the value-reduction contract:
//!
//! 1. **An empty contraction is an error, not a fill.** `sum([])` is `0`; `argmax([])` has no
//!    answer, and the CPU raises `InvalidLayout` with the reason phrase "empty sequence is not
//!    allowed for reduce_arg.". CUDA/HIP raise the same error kind and phrase for raveled and
//!    unraveled rows, so callers see one contract across devices. An empty *output* with nonempty
//!    reduced axes stays legal. This module therefore does not use `reduce_axes_setup`, whose whole
//!    point is the fill-versus-allocate decision.
//! 2. **The index is raveled over the *logical* C-order of the reduced axes**, which the plan's
//!    stride-sorted traversal would not necessarily enumerate in. The planner therefore takes
//!    [`crate::kernels::reduce_plan::ContractOrder::Logical`]: it folds the longest caller-order
//!    arithmetic-progression suffix into the inner run and maps the prefix through an outer
//!    [`crate::kernels::reduce_plan::KeepMap`], so `m` stays the caller-order C order even for
//!    gapped or permuted axes. No axis sorting is performed, so ties and NaN handling keep the
//!    CPU's caller-order convention. Value reductions use `ContractOrder::Free`, where summation
//!    order is not observable.
//! 3. **The NaN policies have an error contract**, so their output is read back and checked. That
//!    is the price of parity with the CPU, and it is paid only by the two `nan` rows.
//!
//! The two unraveled rows return one dense `usize` storage per normalized caller axis in caller
//! order, all sharing the raveled output layout (same shape/stride/offset as `arg*_axes`,
//! `keepdims` applied by the wrapper). One reduced axis (`k = 1`) reuses the raveled index buffer
//! directly. Several axes (`k > 1`) allocate the `k` empty output buffers and launch a small
//! coordinate-decomposition kernel (`kernels::reduce_arg`) with a tiny pointer-table and shape
//! upload; there is no output-sized D2H read-back, so multi-axis calls do not synchronize on their
//! results. `_all` stays a host `D` coordinate and therefore keeps one scalar read-back. `k = 0`
//! returns an empty `Vec` before any device call; a 0-D `_all` returns the empty coordinate.
//!
//! # The read-back
//!
//! `nanargmin`/`nanargmax` raise when a slice is all-NaN, exactly as NumPy and the CPU do. A kernel
//! cannot raise, so it writes an out-of-range index (`n_contract`) and this module reads the output
//! back to look for it. That is an output-sized D2H on *every* call of the two NaN rows — a real
//! cost, and the reason the plain rows do not pay it. The alternative was to return an
//! out-of-range index silently, which is a wrong answer that looks like a number.

#![allow(clippy::type_complexity)]

use core::mem::MaybeUninit;

use crate::dtype::{CudaCmp, CudaDType};
use crate::kernels::reduce_arg::{reduce_arg_coords_launch, reduce_arg_launch, ArgOp};
use crate::kernels::reduce_plan::{classify_reduce_k_ordered, ContractOrder};
use crate::prelude_dev::*;

/// The shared half of all rows: split, layout, plan, launch, and (for the NaN rows) validate.
fn arg_axes_impl<TIn>(
    device: &DeviceCuda,
    op: ArgOp,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    axes: &[isize],
    validate: bool,
) -> Result<(Storage<DataOwned<CudaBuffer<usize>>, usize, DeviceCuda>, Layout<IxD>, Layout<IxD>)>
where
    TIn: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>
        + DeviceToCpuAPI<usize>,
{
    let (las, lm) = la.dim_split_axes(axes)?;
    if las.size() == 0 {
        rstsr_raise!(InvalidLayout, "empty sequence is not allowed for reduce_arg.")?;
    }

    let lo = layout_for_array_copy(&lm, TensorIterOrder::K)?;
    let n_out = lo.size();
    let plan = classify_reduce_k_ordered(
        la,
        &lo,
        axes,
        core::mem::size_of::<TIn>(),
        ContractOrder::Logical,
        device.ordinal_obj().device_tuning(),
    )?;

    // SAFETY: the kernel writes all `n_out` elements (or there are none), which is what
    // `empty_impl` asks the caller to guarantee before the buffer is read.
    let mut st: Storage<DataOwned<CudaBuffer<usize>>, usize, DeviceCuda> = unsafe { device.empty_impl(n_out)? };

    if n_out > 0 {
        let buf: &mut CudaBuffer<usize> = st.raw_mut();
        // SAFETY: layout-identical `MaybeUninit` transmute, the crate's standing convention.
        let buf_uninit: &mut CudaBuffer<MaybeUninit<usize>> =
            unsafe { &mut *(buf as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>) };
        reduce_arg_launch(device, op, buf_uninit, &lo, a, &las, &plan)?;
    }

    // The kernel writes `n_contract` for "no element won", which is only reachable for the NaN
    // rows. Checked here so the error arrives at the call the user wrote, not at whatever reads the
    // index.
    if validate && op.skips_nan() && n_out > 0 {
        let host: Vec<usize> = DeviceToCpuAPI::<usize>::to_cpu_vec::<DataOwned<CudaBuffer<usize>>>(&st)?;
        if host.iter().any(|v| *v >= plan.n_contract) {
            rstsr_raise!(InvalidValue, "All-NaN slice encountered")?;
        }
    }

    Ok((st, lo, las))
}

/// `*_all`: reduce every axis and hand back the single index.
fn arg_all_impl<TIn>(device: &DeviceCuda, op: ArgOp, a: &CudaBuffer<TIn>, la: &Layout<IxD>) -> Result<usize>
where
    TIn: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>
        + DeviceToCpuAPI<usize>,
{
    let axes: Vec<isize> = (0..la.ndim() as isize).collect();
    // `validate = false`: the single value is checked below, so a read-back here would be the same
    // copy twice.
    let (st, _lo, _las) = arg_axes_impl(device, op, a, la, &axes, false)?;
    let host: Vec<usize> = DeviceToCpuAPI::<usize>::to_cpu_vec::<DataOwned<CudaBuffer<usize>>>(&st)?;
    match host.first() {
        None => rstsr_raise!(InvalidLayout, "empty sequence is not allowed for reduce_arg."),
        Some(v) if *v >= la.size() && op.skips_nan() => {
            rstsr_raise!(InvalidValue, "All-NaN slice encountered")
        },
        Some(v) => Ok(*v),
    }
}

/// Shared half of the two unraveled rows: raveled indices, then one coordinate storage per reduced
/// axis in caller order.
fn unraveled_arg_axes_impl<TIn>(
    device: &DeviceCuda,
    op: ArgOp,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    axes: &[isize],
) -> Result<(Vec<Storage<DataOwned<CudaBuffer<usize>>, usize, DeviceCuda>>, Layout<IxD>)>
where
    TIn: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>
        + DeviceToCpuAPI<usize>,
{
    if axes.is_empty() {
        return Ok((Vec::new(), Layout::new(vec![], vec![], 0)?));
    }
    let (st_idx, lo, las) = arg_axes_impl(device, op, a, la, axes, false)?;
    if axes.len() == 1 {
        return Ok((vec![st_idx], lo));
    }
    let n_out = lo.size();
    let mut out: Vec<Storage<DataOwned<CudaBuffer<usize>>, usize, DeviceCuda>> = (0..las.ndim())
        .map(|_| {
            // SAFETY: the coordinate kernel writes every slot of every buffer when `n_out > 0`.
            unsafe { device.empty_impl(n_out) }
        })
        .collect::<Result<Vec<_>>>()?;
    if n_out > 0 {
        let mut outs: Vec<&mut CudaBuffer<usize>> = out.iter_mut().map(|s| s.raw_mut()).collect();
        reduce_arg_coords_launch(device, st_idx.raw(), &las, &mut outs)?;
    }
    Ok((out, lo))
}

fn unraveled_arg_all_impl<TIn, D>(device: &DeviceCuda, op: ArgOp, a: &CudaBuffer<TIn>, la: &Layout<D>) -> Result<D>
where
    TIn: CudaDType,
    D: DimAPI,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>
        + DeviceToCpuAPI<usize>,
{
    if la.ndim() == 0 {
        return Ok(la.shape().unravel_index_c(0));
    }
    let flat = arg_all_impl(device, op, a, &la.to_dim::<IxD>()?)?;
    Ok(la.shape().unravel_index_c(flat))
}

/// One row per trait. The four differ only in the `ArgOp`, so they are one macro invocation each
/// rather than four near-identical impls.
macro_rules! impl_arg {
    ($tr:ident, $op:expr, $all:ident, $axes:ident) => {
        impl<T, D> $tr<T, D> for DeviceCuda
        where
            Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
                + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
                + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
                + DeviceCreationAnyAPI<usize>
                + DeviceToCpuAPI<usize>,
            // `CudaCmp` is the ordering bound, and it is what excludes complex — the same exclusion
            // the CPU makes with `PartialOrd`.
            T: CudaDType + CudaCmp,
            D: DimAPI,
        {
            type TOut = usize;

            fn $all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<usize> {
                arg_all_impl(self, $op, a, &la.to_dim::<IxD>()?)
            }

            fn $axes(
                &self,
                a: &CudaBuffer<T>,
                la: &Layout<D>,
                axes: &[isize],
            ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)>
            {
                let (st, lo, _las) = arg_axes_impl(self, $op, a, &la.to_dim::<IxD>()?, axes, true)?;
                Ok((st, lo))
            }
        }
    };
}

impl_arg!(OpArgMaxAPI, ArgOp::Max, argmax_all, argmax_axes);
impl_arg!(OpArgMinAPI, ArgOp::Min, argmin_all, argmin_axes);
impl_arg!(OpNanArgMaxAPI, ArgOp::NanMax, nanargmax_all, nanargmax_axes);
impl_arg!(OpNanArgMinAPI, ArgOp::NanMin, nanargmin_all, nanargmin_axes);

macro_rules! impl_unraveled_arg {
    ($tr:ident, $op:expr, $all:ident, $axes:ident) => {
        impl<T, D> $tr<T, D> for DeviceCuda
        where
            Self: DeviceAPI<T>
                + DeviceAPI<usize>
                + DeviceRawAPI<T, Raw = CudaBuffer<T>>
                + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
                + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
                + DeviceCreationAnyAPI<usize>
                + DeviceToCpuAPI<usize>,
            T: CudaDType + CudaCmp,
            D: DimAPI,
        {
            fn $all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<D> {
                unraveled_arg_all_impl(self, $op, a, la)
            }

            fn $axes(
                &self,
                a: &CudaBuffer<T>,
                la: &Layout<D>,
                axes: &[isize],
            ) -> Result<(Vec<Storage<DataOwned<<Self as DeviceRawAPI<usize>>::Raw>, usize, Self>>, Layout<IxD>)> {
                unraveled_arg_axes_impl(self, $op, a, &la.to_dim::<IxD>()?, axes)
            }
        }
    };
}

impl_unraveled_arg!(OpUnraveledArgMaxAPI, ArgOp::Max, unraveled_argmax_all, unraveled_argmax_axes);
impl_unraveled_arg!(OpUnraveledArgMinAPI, ArgOp::Min, unraveled_argmin_all, unraveled_argmin_axes);
