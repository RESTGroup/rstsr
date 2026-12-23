//! `isin` on CUDA (and, through the shared sources, HIP).
//!
//! Element membership of `x1` in the set of values in `x2`: the fresh output is `bool` with `x1`'s
//! shape. Membership is value equality (`==`); a NaN key or NaN-bearing complex key is never a
//! member, and `invert` flips the final verdict once. The shared kernel is
//! `crate::kernels::isin`: gather `x2` in device default order, sort the gather with the
//! public device trait [`OpSortAPI::sort_axes`], then run one grid-stride membership launch using
//! the searching lower-bound helper plus comparator equality. No host fallback, readback or
//! synchronization is issued.
//!
//! # Contract and dtypes
//!
//! `x1` may have any rank (`D1`: 0-D, fixed ranks, or dynamic) and any valid layout; `x2` may have
//! any shape/rank and any valid layout. There is no broadcasting between operands: the output has
//! exactly `x1`'s shape. Both operands are read-only and may alias each other. The output is a
//! fresh buffer, offset 0, layout `x1.shape().new_contig(None, device.default_order())`; logical
//! values are identical under `RowMajor` and `ColMajor` defaults.
//!
//! CUDA/HIP support the same 17 `CudaSortCmp` dtypes as sorting/searching: `bool`, the ten signed
//! and unsigned integer types through 64 bits (`i8`/`i16`/`i32`/`i64`/`isize`,
//! `u8`/`u16`/`u32`/`u64`/`usize`), `f32`/`f64`, `f16`/`bf16`, and `Complex<f32>`/`Complex<f64>`.
//! Complex values are supported publicly and directly. `i128`/`u128`, custom types and mixed
//! dtypes are compile-time absent (no `OpIsinAPI` impl for them; not a runtime refusal, no host
//! fallback). `i64`/`isize` and `u64`/`usize` share their C names and render identical kernels.
//!
//! # Direct-call validation order
//!
//! The public wrapper is unchanged: it checks only that `x1` and `x2` are on the same device, then
//! calls the device trait with the `x1` layout as `Layout<D1>` and the `x2` layout converted to
//! `IxD`. CUDA/HIP direct calls validate on the host, before allocation, gather, upload or launch,
//! in this order:
//!
//! 1. `x1` layout conversion to `IxD` (infallible for the supported ranks).
//! 2. `x1` structural shape/stride length equality and checked shape size: any zero dim gives size
//!    0; otherwise the product must fit `isize::MAX` (`InvalidLayout`).
//! 3. `x2` structural shape/stride length equality and checked shape size, even when `x1` is empty.
//! 4. `x1` offset, then `x2` offset, against their buffer lengths (`offset > len` is
//!    `InvalidLayout`, always; `offset == len` is allowed here and rejected later only when the
//!    corresponding nonempty input is readable).
//! 5. `n1 == 0`: empty-output early return after structural and offset checks; overlap, extent and
//!    address bounds are skipped for both operands (the output is empty and nothing is read).
//! 6. `n1 > 0`: `check_strides(true)` on `x1` (accepts stride-0 broadcast; rejects overlapping
//!    strides), then checked `i128` address extent/range and buffer bounds. This runs even when
//!    `x2` is empty because the output shape and positions depend on `x1`.
//! 7. `n2 > 0` only: the same overlap/extent/bounds checks on `x2`. An empty `x2` skips them; a 0-D
//!    `x2` is nonempty and has one address, so `offset == len` is rejected by bounds.
//! 8. Pure-host planning (route, metadata, guards, grid) and the defensive output-layout size
//!    check.
//!
//! Backend-originated messages are prefixed `"{backend} isin x1: ..."` / `"... isin x2: ..."`;
//! the shared `check_strides` overlap message and the shared negative-minimum `ValueOutOfRange`
//! pattern keep their unprefixed shapes. An output-layout mismatch is
//! `"{backend} isin: output layout size X does not match input size N"`. A valid layout whose
//! allocation is impossible fails in the allocator rather than as `InvalidLayout` (for example a
//! huge broadcast view): checked buffer byte-size overflow and out-of-memory map to `MemoryError`,
//! while other driver allocation errors may surface as `DeviceError`. There is no `AxisError`, no
//! `UnImplemented` for supported dtypes and no panic on malformed layouts. The CPU direct traits
//! keep their lenient direct-call behavior; the strong validation is CUDA/HIP-specific.
//!
//! # Empty, 0-D and unread inputs
//!
//! Outcomes by size:
//!
//! - `n1 == 0`: one zero-length output buffer, zero launches, no metadata, guards or reads; even a
//!   nonempty `x2` whose bounds/overlap would fail is unread and unchecked.
//! - `n1 > 0, m == 0`: one membership launch writes `invert` for every output element without
//!   reading `x1` or `x2`; no gather, sort, metadata or guards.
//! - `n1 > 0, m == 1`: gather + membership (two launches, no sort).
//! - `n1 > 0, m > 1`: gather + sort + membership (three launches).
//!
//! Huge-empty shapes such as `[usize::MAX, 2, 0]` are accepted structurally as size 0 without
//! multiplying dimensions; this is CUDA/HIP direct-trait behavior (wrapping them in a `Tensor`
//! would overflow the core layout size, and CPU direct calls do not provide it). 0-D `x1` is one
//! key; 0-D `x2` is a one-value set.
//!
//! # Layouts, addressing and metadata
//!
//! `x1` is never materialized: the membership kernel addresses it through `rstsr_iter_offset`
//! with `LayoutPack` metadata of `16 * (rank + 1)` bytes uploaded asynchronously on the execution
//! stream for nonempty `x1` of rank > 0 (rank-0 `x1` uses the offset shortcut and no metadata).
//! `x2` is gathered into a fresh flat `[m]` buffer in device default order through the existing
//! `copy_same_dtype` helper, which accepts arbitrary valid layouts and rank changes; this is
//! the only operand copy. The sorted buffer is either the gather itself (`m == 1`) or the output
//! of `sort_axes` on the flat gather (`m > 1`). Byte-size overflow and out-of-memory allocation
//! failure of the gather or sorted storage map to `MemoryError`; other driver allocation errors
//! use the existing backend mapping (`DeviceError`).
//!
//! # Streams, read set and allocation order
//!
//! After validation, the output is allocated first; then the gather (`m > 0`) and sorted storage
//! (`m > 1`) are allocated. In the launch helper, the `x1` metadata pack is uploaded and the
//! `x1` guard is recorded before the membership launch. The output is allocated first so a
//! failure never leaves input scratch. `x2` is ordered on the execution stream before the gather
//! only when `m > 0`; `x1` is ordered before the membership launch only when `n1 > 0 && m > 0`.
//! When `m == 0` (or
//! `n1 == 0`) the unread input is not guarded: a pending foreign producer on the unread operand
//! cannot block result readiness. The `x1` metadata upload precedes the `x1` guard; metadata is
//! host→device data and is asynchronous. All transient buffers, metadata packs and guard events
//! stay alive through their enqueue and are released stream-ordered before return. There is no
//! blocking H2D/D2H, no host synchronization, no host readback and no host fallback. The kernel
//! reads `x2` values only through the gather and never reads a host copy.
//!
//! # Accepted costs
//!
//! For `n1 > 0, m > 0`: one gather launch (`O(m)` reads/writes), one sort launch (short tier
//! `m <= 512`: `O(m log^2 m)` comparisons and no scratch; long tier `m > 512`: the same asymptotic
//! comparison count plus `2m` keys and `2m` `u64` positions of scratch), and one membership
//! launch with `BLOCK = 256`, `ISIN_MAX_BLOCKS = 4096`, grid-stride and one binary search using
//! `O(log m)` pure-comparator calls per output (`O(n1 log m)` total). `x2` duplicate values are
//! sorted, not deduplicated; `m == 1` skips the sort. No kernel uses atomics, CUB/Thrust, shared
//! memory, PTX or a host fallback. These are correctness-first costs, not a performance claim.
//!
//! With `alloc_trace`, a successful call returns with exactly one live buffer (the output),
//! including empty outputs; a validation error leaves zero. A failed allocation/compile/launch
//! drops all partial allocations and leaves zero.

#![allow(clippy::type_complexity)]

use core::mem::MaybeUninit;

use crate::backend::BACKEND_LOWER as backend;
use crate::dtype::CudaSortCmp;
use crate::kernel::{make_key, order_input, order_output, FlatLaunch};
use crate::kernels::isin::{isin_grid_blocks, render_isin, ISIN_BLOCK, ISIN_ENTRY};
use crate::kernels_ops::{copy_same_dtype, FlatLayout, LayoutPack};
use crate::prelude_dev::*;
use crate::sort_ops::{check_input_offset, check_input_range_fits, check_shape_meta};

/// One raw layout as needed by the pure validation entry point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IsinLayoutInput<'a> {
    pub shape: &'a [usize],
    pub stride: &'a [isize],
    pub offset: usize,
    pub len: usize,
}

/// Pure result of validation and launch planning; no allocation, transfer or stream work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IsinPlan {
    pub n1: usize,
    pub m: usize,
    /// Launch geometry (`1..=4096`) for a nonempty output; `0` for empty.
    pub grid: usize,
    /// `x1` `LayoutPack` metadata (nonempty `x1`, `m > 0`, `x1` rank > 0).
    pub metadata: bool,
    /// Read guard on `x1` (only when the membership kernel reads it: `n1 > 0 && m > 0`).
    pub guard_x1: bool,
    /// Read guard on `x2` (only when the gather reads it: `n1 > 0 && m > 0`).
    pub guard_x2: bool,
    /// Gather `x2` into the flat sorted buffer (`n1 > 0 && m > 0`).
    pub gather: bool,
    /// Sort the gather through `sort_axes` (`n1 > 0 && m > 1`).
    pub sort: bool,
    /// Membership launch (`n1 > 0`; writes `invert` when `m == 0`).
    pub launch: bool,
}

impl IsinPlan {
    /// Number of kernel launches implied by this plan (0, 1, 2 or 3).
    #[allow(dead_code)]
    pub(crate) fn launches(&self) -> usize {
        usize::from(self.gather) + usize::from(self.sort) + usize::from(self.launch)
    }
}

/// Output layout: fresh default-order contiguous layout of `x1`'s shape, offset 0.
pub(crate) fn isin_output_layout(shape: &[usize], order: FlagOrder) -> Layout<IxD> {
    shape.to_vec().new_contig(None, order)
}

/// Defensive check that the fresh output layout has exactly the planned element count.
///
/// The empty-output case skips `bounds_index` (the CUDA/HIP empty-output rule): an empty
/// default-order layout has all-zero strides, and `bounds_index` may overflow on a huge zero
/// dimension; the zero dimension itself proves the size is zero. This is scoped to this path,
/// not a universal rule: sorting and the CPU devices still call `bounds_index` for empty outputs.
pub(crate) fn check_output_layout(out: &Layout<IxD>, expected: usize) -> Result<()> {
    if expected == 0 {
        debug_assert!(out.shape().contains(&0), "empty output layout must contain a zero dimension");
        return Ok(());
    }
    let (_, idx_max) = out.bounds_index()?;
    if idx_max != expected {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} isin: output layout size {idx_max} does not match input size {expected}"
        );
    }
    Ok(())
}

/// Run the documented direct-call validation order and return the launch plan.
///
/// The empty-output path validates structural/offset only; the nonempty-output path then checks
/// `x1` overlap/extent/bounds (always) and `x2` overlap/extent/bounds (only when nonempty).
pub(crate) fn validate_isin_plan(x1: IsinLayoutInput<'_>, x2: IsinLayoutInput<'_>) -> Result<IsinPlan> {
    let n1 = check_shape_meta(x1.shape, x1.stride, "isin x1")?;
    let m = check_shape_meta(x2.shape, x2.stride, "isin x2")?;
    check_input_offset(x1.len, x1.offset, "isin x1")?;
    check_input_offset(x2.len, x2.offset, "isin x2")?;
    if n1 == 0 {
        return Ok(IsinPlan {
            n1,
            m,
            grid: 0,
            metadata: false,
            guard_x1: false,
            guard_x2: false,
            gather: false,
            sort: false,
            launch: false,
        });
    }

    // SAFETY: shape/stride lengths and the checked nonempty shape product (<= isize::MAX) were
    // validated above, so `check_strides` cannot overflow `Layout::size()`; the layout is used
    // only for the shared stride checks.
    let l1 = unsafe { Layout::<IxD>::new_unchecked(x1.shape.to_vec(), x1.stride.to_vec(), x1.offset) };
    l1.check_strides(true)?;
    check_input_range_fits(x1.shape, x1.stride, x1.offset, x1.len, "isin x1")?;

    if m > 0 {
        // SAFETY: same as for x1; `m > 0` and the checked product fits `isize::MAX`.
        let l2 = unsafe { Layout::<IxD>::new_unchecked(x2.shape.to_vec(), x2.stride.to_vec(), x2.offset) };
        l2.check_strides(true)?;
        check_input_range_fits(x2.shape, x2.stride, x2.offset, x2.len, "isin x2")?;
    }

    let grid = isin_grid_blocks(n1);
    if grid == 0 || grid > u32::MAX as usize {
        return rstsr_raise!(InvalidLayout, "{backend} isin: grid {grid} out of range");
    }
    let gather = m > 0;
    Ok(IsinPlan {
        n1,
        m,
        grid,
        metadata: gather && !x1.shape.is_empty(),
        guard_x1: gather,
        guard_x2: gather,
        gather,
        sort: m > 1,
        launch: true,
    })
}

/// Launch the membership kernel on the execution stream.
///
/// The output was freshly allocated on the execution stream by the caller and has length
/// `plan.n1 > 0`. This function records the `x1` read guard after building the optional `x1`
/// metadata, compiles/loads the kernel, launches one grid and orders output ownership. Transient
/// metadata and guards stay alive through enqueue.
#[allow(clippy::too_many_arguments)]
fn isin_launch<T>(
    device: &DeviceCuda,
    out: &mut CudaBuffer<MaybeUninit<bool>>,
    x1: &CudaBuffer<T>,
    l1: &Layout<IxD>,
    sorted: Option<&CudaBuffer<T>>,
    plan: &IsinPlan,
    invert: bool,
) -> Result<()>
where
    T: CudaSortCmp,
{
    let exec = device.stream();

    // x1 metadata upload precedes the x1 guard; metadata is host->device data, not input data.
    let pack = if plan.metadata {
        let flat = FlatLayout::of(l1);
        Some(LayoutPack::new(exec, &[(&flat, true)])?)
    } else {
        None
    };
    let (x1_shape, x1_strides) = match &pack {
        Some(pack) => (pack.shapes[0], pack.strides[0]),
        None => (0, 0),
    };

    let _gx1 = if plan.guard_x1 { order_input(x1, exec)? } else { None };

    let body = render_isin(ISIN_ENTRY, T::CNAME)?;
    let src = crate::kernel::assemble_source(T::INCLUDES, &body);
    let key = make_key(device.ordinal_obj(), ISIN_ENTRY, &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;

    let col_major = i32::from(matches!(device.default_order(), FlagOrder::F));
    let mut launch = FlatLaunch::new(exec, &f, plan.n1).arg_buf(out);
    launch = if plan.guard_x1 { launch.arg_ptr(x1, 0) } else { launch.arg_u64(0) };
    launch = launch
        .arg_i32(if plan.guard_x1 { l1.ndim() as i32 } else { 0 })
        .arg_u64(x1_shape)
        .arg_u64(x1_strides)
        .arg_usize(if plan.guard_x1 { l1.offset() } else { 0 })
        .arg_ptr_opt(sorted, 0)
        .arg_usize(plan.m)
        .arg_usize(plan.n1)
        .arg_i32(i32::from(invert))
        .arg_i32(col_major);
    launch.explicit_shape((plan.grid as u32, 1, 1), (ISIN_BLOCK as u32, 1, 1)).launch()?;
    let _go = order_output(out, exec)?;
    Ok(())
}

/// Fresh output storage, its shape and the device it belongs to.
type IsinOutput = (Storage<DataOwned<CudaBuffer<bool>>, bool, DeviceCuda>, Layout<IxD>);

/// Shared implementation of the direct `isin` trait entry.
fn isin_impl<T>(
    device: &DeviceCuda,
    x1: &CudaBuffer<T>,
    l1: &Layout<IxD>,
    x2: &CudaBuffer<T>,
    l2: &Layout<IxD>,
    invert: bool,
) -> Result<IsinOutput>
where
    T: CudaSortCmp,
    DeviceCuda: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>
        + DeviceRawAPI<bool, Raw = CudaBuffer<bool>>
        + DeviceRawAPI<MaybeUninit<bool>, Raw = CudaBuffer<MaybeUninit<bool>>>
        + DeviceCreationAnyAPI<bool>,
{
    let plan = validate_isin_plan(
        IsinLayoutInput {
            shape: l1.shape().as_ref(),
            stride: l1.stride().as_ref(),
            offset: l1.offset(),
            len: x1.len(),
        },
        IsinLayoutInput {
            shape: l2.shape().as_ref(),
            stride: l2.stride().as_ref(),
            offset: l2.offset(),
            len: x2.len(),
        },
    )?;

    let out_layout = isin_output_layout(l1.shape().as_ref(), device.default_order());
    check_output_layout(&out_layout, plan.n1)?;

    let exec = device.stream();
    let mut out: Storage<DataOwned<CudaBuffer<MaybeUninit<bool>>>, MaybeUninit<bool>, DeviceCuda> =
        device.uninit_impl(plan.n1)?;

    if plan.n1 == 0 {
        let _go = order_output(out.raw(), exec)?;
        // SAFETY: the output is empty, so there is no addressable element to initialize.
        let st = unsafe { <DeviceCuda as DeviceCreationAnyAPI<bool>>::assume_init_impl(out)? };
        return Ok((st, out_layout));
    }

    // x2 read guard (only when the gather reads it), before the gather's own ordering.
    let _gx2 = if plan.guard_x2 { order_input(x2, exec)? } else { None };

    let flat_m = if plan.gather {
        // SAFETY: `m > 0` and the checked shape product fits `isize::MAX`; `new` validates the
        // flat contiguous layout.
        Some(Layout::<IxD>::new(vec![plan.m], vec![1], 0)?)
    } else {
        None
    };

    let mut gather: Option<CudaBuffer<T>> = None;
    let mut sorted_storage: Option<Storage<DataOwned<CudaBuffer<T>>, T, DeviceCuda>> = None;
    if let Some(flat_m) = flat_m.as_ref() {
        let mut g = CudaBuffer::<T>::new_f(exec, plan.m)?;
        copy_same_dtype(device, &mut g, flat_m, x2, l2)?;
        if plan.sort {
            let (sorted, _) = device.sort_axes(&g, flat_m, 0, false, true)?;
            sorted_storage = Some(sorted);
        }
        gather = Some(g);
    }

    let sorted_ref: Option<&CudaBuffer<T>> = sorted_storage.as_ref().map(|st| st.raw()).or(gather.as_ref());
    isin_launch(device, out.raw_mut(), x1, l1, sorted_ref, &plan, invert)?;
    let g_slice = gather.map(|buf| buf.into_deferred_slice());
    let s_slice = sorted_storage.map(|st| {
        let (data, _device) = st.into_raw_parts();
        data.into_raw().into_deferred_slice()
    });
    if g_slice.is_some() || s_slice.is_some() {
        exec.defer_drop((g_slice, s_slice))?;
    }
    // SAFETY: the membership kernel wrote every output element exactly once (the `m == 0` and
    // NaN branches write `invert`; the normal branch writes `found ^ invert`).
    let st = unsafe { <DeviceCuda as DeviceCreationAnyAPI<bool>>::assume_init_impl(out)? };
    Ok((st, out_layout))
}

impl<T, D1> OpIsinAPI<T, D1> for DeviceCuda
where
    D1: DimAPI,
    T: CudaSortCmp,
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>
        + DeviceRawAPI<bool, Raw = CudaBuffer<bool>>
        + DeviceRawAPI<MaybeUninit<bool>, Raw = CudaBuffer<MaybeUninit<bool>>>
        + DeviceCreationAnyAPI<bool>,
{
    fn isin(
        &self,
        x1: &<Self as DeviceRawAPI<T>>::Raw,
        l1: &Layout<D1>,
        x2: &<Self as DeviceRawAPI<T>>::Raw,
        l2: &Layout<IxD>,
        invert: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<bool>>::Raw>, bool, Self>, Layout<IxD>)> {
        let l1 = l1.to_dim::<IxD>()?;
        isin_impl(self, x1, &l1, x2, l2, invert)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cmp::Ordering;
    use half::{bf16, f16};
    use num::Complex;
    use rstsr_common::prelude_dev::RSTSRError;
    use rstsr_dtype_traits::ExtSortCmp;

    use crate::sort_ops::checked_layout_range;

    fn x<'a>(shape: &'a [usize], stride: &'a [isize], offset: usize, len: usize) -> IsinLayoutInput<'a> {
        IsinLayoutInput { shape, stride, offset, len }
    }

    fn kind(err: &Error) -> &RSTSRError {
        &err.inner
    }

    fn msg(err: &Error) -> String {
        format!("{:?}", err.inner)
    }

    fn assert_layout_msg(err: &Error, needle: &str) {
        assert!(matches!(kind(err), RSTSRError::InvalidLayout(_)), "expected InvalidLayout, got {err:?}");
        assert!(msg(err).contains(needle), "message {:?} missing {needle:?}", msg(err));
    }

    #[test]
    fn shape_meta_matrix() {
        assert_eq!(check_shape_meta(&[], &[], "isin x1").unwrap(), 1);
        assert_eq!(check_shape_meta(&[3], &[1], "isin x1").unwrap(), 3);
        assert_eq!(check_shape_meta(&[2, 3], &[3, 1], "isin x1").unwrap(), 6);
        assert_eq!(check_shape_meta(&[2, 0, usize::MAX], &[1, 2, 3], "isin x1").unwrap(), 0);
        assert_eq!(check_shape_meta(&[usize::MAX, 2, 0], &[0, 0, 0], "isin x2").unwrap(), 0);
        assert_eq!(check_shape_meta(&[isize::MAX as usize], &[1], "isin x1").unwrap(), isize::MAX as usize);

        let err = check_shape_meta(&[2, 3], &[1], "isin x1").unwrap_err();
        assert_layout_msg(&err, "isin x1: shape and stride lengths differ (2 vs 1)");
        let err = check_shape_meta(&[1, 1], &[0], "isin x2").unwrap_err();
        assert_layout_msg(&err, "isin x2: shape and stride lengths differ (2 vs 1)");
        let err = check_shape_meta(&[usize::MAX, 2], &[0, 0], "isin x1").unwrap_err();
        assert_layout_msg(&err, "isin x1: shape size overflows isize");
        let err = check_shape_meta(&[isize::MAX as usize, 2], &[0, 0], "isin x2").unwrap_err();
        assert_layout_msg(&err, "isin x2: shape size overflows isize");
        // An empty shape with mismatched lengths still reports the structural error first.
        let err = check_shape_meta(&[0, 3], &[0], "isin x1").unwrap_err();
        assert_layout_msg(&err, "isin x1: shape and stride lengths differ (2 vs 1)");
    }

    #[test]
    fn offset_and_range_helpers() {
        assert!(check_input_offset(0, 0, "isin x1").is_ok());
        assert!(check_input_offset(3, 3, "isin x1").is_ok());
        let err = check_input_offset(3, 4, "isin x1").unwrap_err();
        assert_layout_msg(&err, "isin x1: input offset 4 exceeds buffer length 3");
        let err = check_input_offset(1, 2, "isin x2").unwrap_err();
        assert_layout_msg(&err, "isin x2: input offset 2 exceeds buffer length 1");

        assert_eq!(checked_layout_range(&[3], &[1], 2, "isin x1").unwrap(), (2, 5));
        assert_eq!(checked_layout_range(&[3], &[-1], 4, "isin x1").unwrap(), (2, 5));
        assert_eq!(checked_layout_range(&[4], &[0], 3, "isin x2").unwrap(), (3, 4));
        assert_eq!(checked_layout_range(&[], &[], 0, "isin x1").unwrap(), (0, 1));

        let err = checked_layout_range(&[3], &[-1], 1, "isin x1").unwrap_err();
        assert!(matches!(kind(&err), RSTSRError::ValueOutOfRange(_)), "got {err:?}");
        assert!(!msg(&err).contains(&format!("{} isin", crate::backend::BACKEND_LOWER)));

        let err = checked_layout_range(&[isize::MAX as usize], &[2], 0, "isin x1").unwrap_err();
        assert_layout_msg(&err, "isin x1: input layout address range");
        assert_layout_msg(&err, "does not fit isize");

        // Helper-level extent overflow (directly reachable only through raw helper calls; plan
        // validation rejects the structural overflow first). Each span fits i128; their sum does
        // not.
        let err = checked_layout_range(&[usize::MAX, usize::MAX], &[isize::MAX, isize::MAX], 0, "isin x1").unwrap_err();
        assert_layout_msg(&err, "isin x1: address extent overflows");
        let err = checked_layout_range(&[usize::MAX, usize::MAX], &[isize::MAX, isize::MAX], 0, "isin x2").unwrap_err();
        assert_layout_msg(&err, "isin x2: address extent overflows");

        assert!(check_input_range_fits(&[3], &[1], 2, 5, "isin x1").is_ok());
        let err = check_input_range_fits(&[3], &[1], 2, 4, "isin x1").unwrap_err();
        assert_layout_msg(&err, "isin x1: input layout addresses up to 5, buffer length 4");
        let err = check_input_range_fits(&[3], &[1], 2, 4, "isin x2").unwrap_err();
        assert_layout_msg(&err, "isin x2: input layout addresses up to 5, buffer length 4");
    }

    #[test]
    fn plan_matrix_route_guards_metadata_and_grid() {
        // n1 > 0, m > 1: gather + sort + membership, x1 metadata for rank > 0.
        let plan = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[2, 2], &[2, 1], 0, 4)).unwrap();
        assert_eq!(plan, IsinPlan {
            n1: 3,
            m: 4,
            grid: 1,
            metadata: true,
            guard_x1: true,
            guard_x2: true,
            gather: true,
            sort: true,
            launch: true
        });
        assert_eq!(plan.launches(), 3);

        // n1 > 0, m == 1: gather + membership (`sort_axes` skipped).
        let plan = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[1], &[1], 0, 1)).unwrap();
        assert_eq!(plan, IsinPlan {
            n1: 3,
            m: 1,
            grid: 1,
            metadata: true,
            guard_x1: true,
            guard_x2: true,
            gather: true,
            sort: false,
            launch: true
        });
        assert_eq!(plan.launches(), 2);

        // n1 > 0, m == 0: one membership launch writing invert; x1/x2 unread, no metadata.
        let plan = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[0], &[1], 0, 0)).unwrap();
        assert_eq!(plan, IsinPlan {
            n1: 3,
            m: 0,
            grid: 1,
            metadata: false,
            guard_x1: false,
            guard_x2: false,
            gather: false,
            sort: false,
            launch: true
        });
        assert_eq!(plan.launches(), 1);

        // n1 == 0, m > 0: no launch, no guards, no metadata, no checks on unread x2.
        let plan = validate_isin_plan(x(&[0], &[1], 0, 0), x(&[2, 2], &[1, 1], 0, 8)).unwrap();
        assert_eq!(plan, IsinPlan {
            n1: 0,
            m: 4,
            grid: 0,
            metadata: false,
            guard_x1: false,
            guard_x2: false,
            gather: false,
            sort: false,
            launch: false
        });
        assert_eq!(plan.launches(), 0);
        let plan = validate_isin_plan(x(&[0], &[1], 0, 0), x(&[3], &[1], 2, 4)).unwrap();
        assert_eq!((plan.n1, plan.m, plan.launches()), (0, 3, 0));

        // 0-D x1: rank 0 skips metadata; one key still launches/gathers/sorts as needed.
        let plan = validate_isin_plan(x(&[], &[], 0, 1), x(&[2, 2], &[2, 1], 0, 4)).unwrap();
        assert_eq!((plan.n1, plan.m, plan.metadata, plan.guard_x1, plan.grid), (1, 4, false, true, 1));
        let plan = validate_isin_plan(x(&[], &[], 0, 1), x(&[1], &[1], 0, 1)).unwrap();
        assert_eq!((plan.metadata, plan.sort, plan.launches()), (false, false, 2));

        // 0-D x2 is a one-value set and is fully bounds-checked.
        let plan = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[], &[], 0, 1)).unwrap();
        assert_eq!((plan.m, plan.guard_x2, plan.launches()), (1, true, 2));

        // Bounded grid boundaries and grid-stride cover.
        for (n1, grid) in [(1usize, 1usize), (255, 1), (256, 1), (257, 2), (1_048_576, 4096), (1_048_577, 4096)] {
            let shape = [n1];
            let stride = [0isize];
            let plan = validate_isin_plan(x(&shape, &stride, 0, 1), x(&[2], &[1], 0, 2)).unwrap();
            assert_eq!((plan.n1, plan.grid), (n1, grid), "n1 {n1}");
            assert!(plan.grid <= u32::MAX as usize);
        }
    }

    #[test]
    fn validation_empty_skip_and_precedence() {
        // Structural x1 before structural x2.
        let err = validate_isin_plan(x(&[2, 3], &[1], 0, 6), x(&[2, 2], &[1], 0, 4)).unwrap_err();
        assert_layout_msg(&err, "isin x1: shape and stride lengths differ");
        let err = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[2, 2], &[1], 0, 4)).unwrap_err();
        assert_layout_msg(&err, "isin x2: shape and stride lengths differ");

        // x2 structural beats x1 offset; x1 offset beats x2 offset.
        let err = validate_isin_plan(x(&[3], &[1], 4, 3), x(&[2, 2], &[1], 0, 4)).unwrap_err();
        assert_layout_msg(&err, "isin x2: shape and stride lengths differ");
        let err = validate_isin_plan(x(&[3], &[1], 4, 3), x(&[1], &[1], 2, 1)).unwrap_err();
        assert_layout_msg(&err, "isin x1: input offset 4 exceeds buffer length 3");
        let err = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[1], &[1], 2, 1)).unwrap_err();
        assert_layout_msg(&err, "isin x2: input offset 2 exceeds buffer length 1");

        // x2 offset beats x1 overlap; x1 overlap beats x1 range; x1 range beats x2 overlap.
        let err = validate_isin_plan(x(&[2, 2], &[1, 1], 0, 8), x(&[1], &[1], 2, 1)).unwrap_err();
        assert_layout_msg(&err, "x2: input offset 2 exceeds buffer length 1");
        let err = validate_isin_plan(x(&[2, 2], &[1, 1], 3, 8), x(&[1], &[1], 0, 1)).unwrap_err();
        assert_layout_msg(&err, "Either stride be zero, or stride too small");
        assert!(!msg(&err).contains(&format!("{} isin", crate::backend::BACKEND_LOWER)));
        let err = validate_isin_plan(x(&[3], &[1], 2, 4), x(&[2, 2], &[1, 1], 0, 8)).unwrap_err();
        assert_layout_msg(&err, "isin x1: input layout addresses up to 5, buffer length 4");
        let err = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[2, 2], &[1, 1], 0, 8)).unwrap_err();
        assert_layout_msg(&err, "Either stride be zero, or stride too small");
        let err = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[3], &[1], 2, 4)).unwrap_err();
        assert_layout_msg(&err, "isin x2: input layout addresses up to 5, buffer length 4");

        // Negative minimum is the shared unprefixed ValueOutOfRange; x2 negative likewise.
        let err = validate_isin_plan(x(&[3], &[-1], 1, 4), x(&[1], &[1], 0, 1)).unwrap_err();
        assert!(matches!(kind(&err), RSTSRError::ValueOutOfRange(_)), "got {err:?}");
        assert!(!msg(&err).contains(&format!("{} isin", crate::backend::BACKEND_LOWER)));
        let err = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[3], &[-1], 1, 4)).unwrap_err();
        assert!(matches!(kind(&err), RSTSRError::ValueOutOfRange(_)), "got {err:?}");
        assert!(!msg(&err).contains(&format!("{} isin", crate::backend::BACKEND_LOWER)));

        // Stride-0 broadcast is accepted on both inputs.
        assert!(validate_isin_plan(x(&[3], &[1], 0, 3), x(&[4], &[0], 0, 1)).is_ok());
        assert!(validate_isin_plan(x(&[4], &[0], 0, 1), x(&[2], &[1], 0, 2)).is_ok());

        // n1 == 0 skips x1/x2 overlap/extent/bounds, but still checks structure and offsets.
        let plan = validate_isin_plan(x(&[0], &[1], 0, 0), x(&[2, 2], &[1, 1], 0, 8)).unwrap();
        assert_eq!(plan.launches(), 0);
        let plan = validate_isin_plan(x(&[0], &[1], 0, 0), x(&[3], &[1], 2, 4)).unwrap();
        assert_eq!(plan.launches(), 0);
        let plan = validate_isin_plan(x(&[0], &[1], 0, 0), x(&[], &[], 1, 1)).unwrap();
        assert_eq!(plan.launches(), 0);
        let plan = validate_isin_plan(x(&[usize::MAX, 2, 0], &[0, 0, 0], 0, 0), x(&[1], &[1], 0, 1)).unwrap();
        assert_eq!(plan.launches(), 0);
        let plan = validate_isin_plan(x(&[0], &[1], 0, 0), x(&[usize::MAX, 2, 0], &[0, 0, 0], 0, 0)).unwrap();
        assert_eq!(plan.launches(), 0);
        let err = validate_isin_plan(x(&[0], &[1], 1, 0), x(&[1], &[1], 0, 1)).unwrap_err();
        assert_layout_msg(&err, "isin x1: input offset 1 exceeds buffer length 0");
        let err = validate_isin_plan(x(&[0], &[1], 0, 0), x(&[2, 2], &[1], 0, 4)).unwrap_err();
        assert_layout_msg(&err, "isin x2: shape and stride lengths differ");
        let err = validate_isin_plan(x(&[0], &[1], 0, 0), x(&[1], &[1], 2, 1)).unwrap_err();
        assert_layout_msg(&err, "isin x2: input offset 2 exceeds buffer length 1");

        // n1 > 0, m == 0: x1 is validated even though nothing is read; x2 is empty.
        let err = validate_isin_plan(x(&[3], &[1], 2, 4), x(&[0], &[1], 0, 0)).unwrap_err();
        assert_layout_msg(&err, "isin x1: input layout addresses up to 5, buffer length 4");
        let err = validate_isin_plan(x(&[3], &[-1], 1, 4), x(&[0], &[1], 0, 0)).unwrap_err();
        assert!(matches!(kind(&err), RSTSRError::ValueOutOfRange(_)));
        let err = validate_isin_plan(x(&[2, 2], &[1, 1], 0, 8), x(&[0], &[1], 0, 0)).unwrap_err();
        assert_layout_msg(&err, "Either stride be zero, or stride too small");
        let plan = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[usize::MAX, 2, 0], &[0, 0, 0], 0, 0)).unwrap();
        assert_eq!((plan.m, plan.launches(), plan.guard_x1, plan.guard_x2), (0, 1, false, false));

        // 0-D x1: offset == len is rejected by bounds, offset == len - 1 is valid.
        let err = validate_isin_plan(x(&[], &[], 1, 1), x(&[1], &[1], 0, 1)).unwrap_err();
        assert_layout_msg(&err, "isin x1: input layout addresses up to 2, buffer length 1");
        let err = validate_isin_plan(x(&[], &[], 2, 1), x(&[1], &[1], 0, 1)).unwrap_err();
        assert_layout_msg(&err, "isin x1: input offset 2 exceeds buffer length 1");
        let plan = validate_isin_plan(x(&[], &[], 0, 1), x(&[1], &[1], 0, 1)).unwrap();
        assert_eq!(plan.n1, 1);
        assert!(validate_isin_plan(x(&[], &[], 0, 1), x(&[], &[], 0, 1)).is_ok());

        // 0-D x2: offset == len is rejected when n1 > 0; offset == len - 1 is valid.
        let err = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[], &[], 1, 1)).unwrap_err();
        assert_layout_msg(&err, "isin x2: input layout addresses up to 2, buffer length 1");
        assert!(validate_isin_plan(x(&[3], &[1], 0, 3), x(&[], &[], 0, 1)).is_ok());

        // Huge nonempty shapes overflow structurally; valid huge broadcasts plan without
        // arithmetic overflow and without a grid refusal (allocation is the hardware limit).
        let err = validate_isin_plan(x(&[usize::MAX, 2], &[0, 0], 0, 0), x(&[1], &[1], 0, 1)).unwrap_err();
        assert_layout_msg(&err, "isin x1: shape size overflows isize");
        let err = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[isize::MAX as usize, 2], &[0, 0], 0, 0)).unwrap_err();
        assert_layout_msg(&err, "isin x2: shape size overflows isize");

        let huge = isize::MAX as usize;
        let plan = validate_isin_plan(x(&[huge], &[0], 0, 1), x(&[2], &[1], 0, 2)).unwrap();
        assert_eq!((plan.n1, plan.grid), (huge, 4096));
        assert_eq!(plan.launches(), 3);
        let plan = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[huge], &[0], 0, 1)).unwrap();
        assert_eq!(plan.m, huge);
        assert_eq!(plan.m.checked_mul(2), Some(huge * 2));
        assert_eq!(plan.launches(), 3);
    }

    #[test]
    fn output_layout_and_defensive_check() {
        let row = isin_output_layout(&[2, 3], FlagOrder::RowMajor);
        assert_eq!(row.shape().as_slice(), &[2, 3]);
        assert_eq!(row.stride().as_slice(), &[3, 1]);
        assert_eq!(row.offset(), 0);
        assert!(row.c_contig());
        let col = isin_output_layout(&[2, 3], FlagOrder::ColMajor);
        assert_eq!(col.shape().as_slice(), &[2, 3]);
        assert_eq!(col.stride().as_slice(), &[1, 2]);
        assert_eq!(col.offset(), 0);
        assert!(col.f_contig());

        for order in [FlagOrder::RowMajor, FlagOrder::ColMajor] {
            let one = isin_output_layout(&[5], order);
            assert_eq!(one.stride().as_slice(), &[1]);
            assert_eq!(one.bounds_index().unwrap(), (0, 5));
            let zero = isin_output_layout(&[], order);
            assert_eq!(zero.shape().as_slice(), &[] as &[usize]);
            assert_eq!(zero.stride().as_slice(), &[] as &[isize]);
            assert_eq!(zero.bounds_index().unwrap(), (0, 1));
            let empty = isin_output_layout(&[0, 3], order);
            assert_eq!(empty.shape().as_slice(), &[0, 3]);
            assert_eq!(empty.stride().as_slice(), &[0, 0]);
            assert_eq!(empty.bounds_index().unwrap(), (0, 0));
            // Huge-empty layouts cannot use `bounds_index` (the zero stride times a huge
            // dimension overflows the dimension-minus-one conversion); their output bounds are
            // skipped by the CUDA/HIP empty-output rule.
            let huge_empty = isin_output_layout(&[usize::MAX, 2, 0], order);
            assert_eq!(huge_empty.shape().as_slice(), &[usize::MAX, 2, 0]);
            assert_eq!(huge_empty.stride().as_slice(), &[0, 0, 0]);
            let huge63 = isin_output_layout(&[1usize << 63, 0], order);
            assert_eq!(huge63.shape().as_slice(), &[1usize << 63, 0]);
            assert_eq!(huge63.stride().as_slice(), &[0, 0]);
        }

        check_output_layout(&isin_output_layout(&[2, 3], FlagOrder::RowMajor), 6).unwrap();
        check_output_layout(&isin_output_layout(&[], FlagOrder::RowMajor), 1).unwrap();
        check_output_layout(&isin_output_layout(&[0, 3], FlagOrder::RowMajor), 0).unwrap();
        check_output_layout(&isin_output_layout(&[usize::MAX, 2, 0], FlagOrder::RowMajor), 0).unwrap();
        let err = check_output_layout(&isin_output_layout(&[2, 3], FlagOrder::RowMajor), 5).unwrap_err();
        assert_layout_msg(&err, "isin: output layout size 6 does not match input size 5");
    }

    #[test]
    fn errors_are_backend_prefixed_where_documented() {
        let backend_label = crate::backend::BACKEND_LOWER;
        let err = validate_isin_plan(x(&[3], &[1], 4, 3), x(&[1], &[1], 0, 1)).unwrap_err();
        assert!(msg(&err).contains(&format!("{backend_label} isin x1: input offset")));
        let err = validate_isin_plan(x(&[2, 3], &[1], 0, 6), x(&[1], &[1], 0, 1)).unwrap_err();
        assert!(msg(&err).contains(&format!("{backend_label} isin x1: shape and stride")));
        let err = validate_isin_plan(x(&[3], &[1], 0, 3), x(&[1], &[1], 2, 1)).unwrap_err();
        assert!(msg(&err).contains(&format!("{backend_label} isin x2: input offset")));
        let err = validate_isin_plan(x(&[3], &[1], 2, 4), x(&[1], &[1], 0, 1)).unwrap_err();
        assert!(msg(&err).contains(&format!("{backend_label} isin x1: input layout addresses")));
        let overlap = validate_isin_plan(x(&[2, 2], &[1, 1], 0, 8), x(&[1], &[1], 0, 1)).unwrap_err();
        assert!(!msg(&overlap).contains(&format!("{backend_label} isin")));
        let negative = validate_isin_plan(x(&[3], &[-1], 1, 4), x(&[1], &[1], 0, 1)).unwrap_err();
        assert!(!msg(&negative).contains(&format!("{backend_label} isin")));
    }

    /// Compile-time matrix: `DeviceCuda` implements `OpIsinAPI` for all 17 `CudaSortCmp` types and
    /// all `D1` ranks; `i128`/`u128`/custom types are compile-time absent.
    #[test]
    fn trait_impl_matrix_covers_all_sort_dtypes_and_dimensions() {
        fn assert_impl<T: CudaSortCmp, D1: DimAPI>()
        where
            DeviceCuda: OpIsinAPI<T, D1>,
        {
        }
        fn all_dims<T: CudaSortCmp>() {
            assert_impl::<T, Ix0>();
            assert_impl::<T, Ix1>();
            assert_impl::<T, Ix2>();
            assert_impl::<T, IxD>();
        }
        all_dims::<bool>();
        all_dims::<i8>();
        all_dims::<i16>();
        all_dims::<i32>();
        all_dims::<i64>();
        all_dims::<isize>();
        all_dims::<u8>();
        all_dims::<u16>();
        all_dims::<u32>();
        all_dims::<u64>();
        all_dims::<usize>();
        all_dims::<f32>();
        all_dims::<f64>();
        all_dims::<f16>();
        all_dims::<bf16>();
        all_dims::<Complex<f32>>();
        all_dims::<Complex<f64>>();
    }

    fn check_comparator_equality<T>(vals: &[T])
    where
        T: ExtSortCmp + PartialEq + Copy + core::fmt::Debug,
    {
        for &a in vals {
            for &b in vals {
                let na = a.ext_is_nan();
                let nb = b.ext_is_nan();
                let cmp = a.ext_total_cmp(&b);
                if !na && !nb {
                    assert_eq!(
                        cmp == Ordering::Equal,
                        a == b,
                        "comparator equality disagrees with `==` for {a:?} / {b:?}"
                    );
                } else if na != nb {
                    assert_ne!(cmp, Ordering::Equal, "NaN/non-NaN must not compare Equal: {a:?} / {b:?}");
                }
                assert_eq!(cmp, b.ext_total_cmp(&a).reverse(), "comparator antisymmetry for {a:?} / {b:?}");
            }
        }
    }

    /// The search path's equality test is `ExtSortCmp::ext_total_cmp(...) == Equal`; for every
    /// non-NaN value of all 17 classes this is exactly `==`. NaN keys are excluded by the kernel
    /// guard; a NaN versus non-NaN pair is never Equal.
    #[test]
    fn comparator_equal_matches_value_equality_for_all_classes() {
        check_comparator_equality(&[false, true]);

        macro_rules! ints {
            ($($t:ty),* $(,)?) => {$(
                let vals = [<$t>::MIN, 0 as $t, 1 as $t, <$t>::MAX];
                check_comparator_equality(&vals);
            )*};
        }
        ints!(i8, i16, i32, i64, isize);
        ints!(u8, u16, u32, u64, usize);

        let f32_sub = f32::from_bits(1);
        check_comparator_equality(&[
            f32::NEG_INFINITY,
            f32::MIN,
            -f32::MIN_POSITIVE,
            -f32_sub,
            -0.0,
            0.0,
            f32_sub,
            f32::MIN_POSITIVE,
            1.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffc0_1234),
            f32::from_bits(0x7f80_0001),
        ]);
        let f64_sub = f64::from_bits(1);
        check_comparator_equality(&[
            f64::NEG_INFINITY,
            f64::MIN,
            -f64::MIN_POSITIVE,
            -f64_sub,
            -0.0,
            0.0,
            f64_sub,
            f64::MIN_POSITIVE,
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(0xfff8_0000_0000_1234),
            f64::from_bits(0x7ff0_0000_0000_0001),
        ]);

        let f16_sub = f16::from_bits(1);
        check_comparator_equality(&[
            f16::NEG_INFINITY,
            f16::MIN,
            -f16::MIN_POSITIVE,
            -f16_sub,
            -f16::ZERO,
            f16::ZERO,
            f16_sub,
            f16::MIN_POSITIVE,
            f16::ONE,
            f16::MAX,
            f16::INFINITY,
            f16::NAN,
            f16::from_bits(0xfe01),
        ]);
        let bf16_sub = bf16::from_bits(1);
        check_comparator_equality(&[
            bf16::NEG_INFINITY,
            bf16::MIN,
            -bf16::MIN_POSITIVE,
            -bf16_sub,
            -bf16::ZERO,
            bf16::ZERO,
            bf16_sub,
            bf16::MIN_POSITIVE,
            bf16::ONE,
            bf16::MAX,
            bf16::INFINITY,
            bf16::NAN,
            bf16::from_bits(0xff81),
        ]);

        let c32 = |re: f32, im: f32| Complex::new(re, im);
        check_comparator_equality(&[
            c32(f32::NEG_INFINITY, 0.0),
            c32(-1.0, 0.0),
            c32(-0.0, 0.0),
            c32(0.0, -0.0),
            c32(0.0, 0.0),
            c32(0.0, 1.0),
            c32(1.0, 0.0),
            c32(f32::INFINITY, 0.0),
            c32(f32::NAN, 1.0),
            c32(1.0, f32::NAN),
            c32(f32::NAN, f32::NAN),
        ]);
        let c64 = |re: f64, im: f64| Complex::new(re, im);
        check_comparator_equality(&[
            c64(f64::NEG_INFINITY, 0.0),
            c64(-1.0, 0.0),
            c64(-0.0, 0.0),
            c64(0.0, -0.0),
            c64(0.0, 0.0),
            c64(0.0, 1.0),
            c64(1.0, 0.0),
            c64(f64::INFINITY, 0.0),
            c64(f64::NAN, 1.0),
            c64(1.0, f64::NAN),
            c64(f64::NAN, f64::NAN),
        ]);
    }

    /// Pure host model of the kernel decision: NaN guard -> lower bound over the sorted set ->
    /// comparator equality -> invert. Compare with naive `PartialEq` membership on CPU for all
    /// classes. This is a test-only mirror; the generated device helpers are exercised on hardware.
    fn model_isin<T>(x2: &[T], key: &T, invert: bool) -> bool
    where
        T: ExtSortCmp + PartialEq,
    {
        if key.ext_is_nan() {
            return invert;
        }
        let mut sorted = x2.to_vec();
        sorted.sort_by(|a, b| a.ext_total_cmp(b));
        let pos = sorted.partition_point(|v| v.ext_total_cmp(key) == Ordering::Less);
        let found = pos < sorted.len() && sorted[pos].ext_total_cmp(key) == Ordering::Equal;
        found ^ invert
    }

    fn check_decision_model<T>(x2: &[T], keys: &[T])
    where
        T: ExtSortCmp + PartialEq + Clone + core::fmt::Debug,
    {
        for key in keys {
            for invert in [false, true] {
                let naive = x2.iter().any(|v| v == key) ^ invert;
                let model = model_isin(x2, key, invert);
                assert_eq!(model, naive, "model vs naive for key {key:?} invert {invert}");
            }
        }
    }

    #[test]
    fn membership_decision_model_matches_naive_membership() {
        check_decision_model(&[false, true], &[false, true]);
        check_decision_model(&[3i32, 1, 3, 2], &[0, 1, 2, 3, 4]);
        check_decision_model(&[i64::MIN, 0, i64::MAX], &[i64::MIN, 1, i64::MAX]);
        check_decision_model(&[u128::MAX, 0, 1], &[0, 1, 2, u128::MAX]);
        check_decision_model(&[isize::MIN, 0, isize::MAX], &[isize::MIN, 1, isize::MAX]);

        let f32_sub = f32::from_bits(1);
        let f32_snan = f32::from_bits(0x7f80_0001);
        let f32_vals =
            [f32::NEG_INFINITY, -f32::NAN, -f32_sub, -0.0, f32::NAN, 0.0, f32_sub, 1.0, f32::INFINITY, f32_snan];
        let f32_keys = [f32::NEG_INFINITY, -0.0, 0.0, f32_sub, 1.0, f32::INFINITY, f32::NAN, f32_snan, 2.0];
        check_decision_model(&f32_vals, &f32_keys);
        check_decision_model(&[], &f32_keys);
        check_decision_model(&f32_vals, &[]);

        let f64_vals = [f64::NAN, -0.0, 0.0, f64::from_bits(1), 1.0, f64::INFINITY, -f64::NAN];
        check_decision_model(&f64_vals, &[0.0, -0.0, 1.0, f64::NAN, 2.0]);
        check_decision_model(&[f16::NAN, f16::ZERO, -f16::ZERO, f16::ONE, f16::from_bits(1)], &[
            f16::ZERO,
            f16::ONE,
            f16::NAN,
            f16::from_bits(1),
            f16::from_bits(2),
        ]);
        check_decision_model(&[bf16::NAN, bf16::ZERO, -bf16::ZERO, bf16::ONE], &[
            bf16::ZERO,
            bf16::ONE,
            bf16::NAN,
            bf16::from_f32(2.0),
        ]);

        let c32 = |re: f32, im: f32| Complex::new(re, im);
        let c32_vals = [
            c32(-1.0, 0.0),
            c32(-0.0, 0.0),
            c32(0.0, -0.0),
            c32(0.0, 0.0),
            c32(0.0, 1.0),
            c32(1.0, 0.0),
            c32(f32::NAN, 1.0),
            c32(1.0, f32::NAN),
            c32(f32::NAN, f32::NAN),
        ];
        let c32_keys = [c32(-1.0, 0.0), c32(0.0, 0.0), c32(2.0, 0.0), c32(f32::NAN, 1.0), c32(1.0, f32::NAN)];
        check_decision_model(&c32_vals, &c32_keys);
        check_decision_model(&c32_vals, &[c32(0.0, 0.0)]);
        check_decision_model(&[c32(f32::NAN, f32::NAN)], &c32_keys);

        let c64 = |re: f64, im: f64| Complex::new(re, im);
        let c64_vals = [c64(-1.0, 0.0), c64(0.0, 0.0), c64(f64::INFINITY, 0.0), c64(f64::NAN, 0.0)];
        check_decision_model(&c64_vals, &[c64(0.0, -0.0), c64(f64::NAN, 0.0), c64(2.0, 0.0)]);
        check_decision_model(&[], &[c64(0.0, 0.0)]);
    }

    /// Static invariants: no host fallback/readback/sync, no extra sort/search route, no
    /// dedupe/hash/atomic machinery; the intended helper reuse is present; the kernel
    /// cache format version stays 6.
    #[test]
    fn production_source_has_no_fallback_readback_or_extra_entries() {
        fn code_only(src: &str) -> String {
            src.lines()
                .filter(|line| {
                    let t = line.trim_start();
                    !(t.starts_with("//!") || t.starts_with("///") || t.starts_with("//"))
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
        let ops = code_only(include_str!("isin_ops.rs").split("#[cfg(test)]").next().unwrap());
        let kernel = code_only(include_str!("kernels/isin.rs").split("#[cfg(test)]").next().unwrap());
        for (name, src) in [("isin_ops.rs", ops.as_str()), ("kernels/isin.rs", kernel.as_str())] {
            for forbidden in [
                "fallback",
                "readback",
                "dtoh",
                "devicetocpu",
                "to_cpu_vec",
                "from_cpu_vec",
                "synchronize",
                "rstsr_hip",
                "#[cfg",
                "cfg(",
                "atomic",
                "cub::",
                "thrust",
                "hipcub",
                "__shared__",
                "__syncthreads",
                "cooperative_groups",
                "asm(",
                "ptx",
                "sort_launch",
                "argsort",
                "search_launch",
                "searchsorted",
                "dedup",
                "hash",
                "memcpy",
            ] {
                assert!(!src.to_lowercase().contains(forbidden), "forbidden token {forbidden} in {name}");
            }
        }
        // Intended reuse is explicit: existing copy helper, sort trait, searching bound helper
        // and shared comparator/NaN builders.
        assert!(ops.contains("copy_same_dtype"));
        assert!(ops.contains("sort_axes"));
        assert!(ops.contains("render_isin"));
        assert!(ops.contains("ISIN_ENTRY"));
        assert!(kernel.contains("render_search_bound_code"));
        assert!(kernel.contains("SEARCH_BOUND_FN"));
        assert!(kernel.contains("SORT_CMP3_FN"));
        assert!(kernel.contains("SORT_IS_NAN_FN"));
        assert!(include_str!("kernel.rs").contains("const FORMAT_VERSION: u32 = 6;"));
    }
}
