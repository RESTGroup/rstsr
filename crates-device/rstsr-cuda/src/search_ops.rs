//! `searchsorted` on CUDA (and, through the shared source, HIP).
//!
//! One generated kernel (`kernels::search`, entry `rstsr_searchsorted`) handles every supported
//! dtype, both sides and every valid `x2` rank. Each thread computes one output position by an
//! ascending binary search over `x1` (or `x1[sorter]`) using the CPU `ExtSortCmp` order; the
//! generated bound helper is a pure comparator lower/upper bound, so real NaN values land after
//! finite values and complex NaN-bearing values follow the part-wise `ExtSortCmp` order. Complex
//! values are supported publicly and directly on CUDA/HIP; this differs from the public
//! `sort`/`argsort` wrappers, which keep declining complex dtypes.
//!
//! # Contract and validation
//!
//! `x1` must be one-dimensional and sorted ascending under `ExtSortCmp` (or permuted by a valid
//! `sorter`). Sortedness and sorter permutation/sortedness are preconditions and are **not
//! validated**; unsorted `x1` is unspecified. `x2` may have any rank (including 0-D) and need not
//! be sorted or monotone. `i128`/`u128`, custom comparators, mixed-dtype `x2` and caller-supplied
//! device sorters are compile-time absent.
//!
//! The host sorter is validated only for length (`n1`) and `0..n1` entries (`InvalidValue`, the
//! wrapper message texts), even when the output is empty; no uniqueness, permutation or sortedness
//! check is performed. Positions index the permuted sequence `x1[sorter]`.
//!
//! Direct calls validate in this order: `x1` rank; `x1` structural shape/stride size; `x2`
//! structural size; offsets of `x1` then `x2` (`offset > buffer.len()`); sorter length/range;
//! empty-output early return; then for nonempty output `x1` overlap/extents/bounds (skipped when
//! `n1 == 0`) and `x2` overlap/extents/bounds. Empty output skips nonempty-input overlap/extents/
//! bounds. A 0-D `x2` at `offset == len` is rejected by its `[offset, offset + 1)` address range.
//! The public wrapper keeps its own earlier sorter and rank checks, so a direct call and the
//! wrapper can report different first errors (documented in the CUDA/HIP docs).
//!
//! # Layouts, output and empty cases
//!
//! Arbitrary valid input layouts are read directly without materialization: `x1` is addressed by
//! offset and signed stride; nonempty `x2` rank > 0 uses `rstsr_iter_offset` with a `LayoutPack`
//! metadata upload (`16 * (rank + 1)` bytes, async, no host sync); rank-0 `x2` uses no metadata.
//! The output is fresh, shape `x2`, offset 0, `shape.new_contig(None, device.default_order())`.
//! Both device orders produce identical logical values. An empty `x2` allocates one zero-length
//! output and launches nothing; an empty `x1` with nonempty `x2` uses the same kernel, which writes
//! zeros without reading `x1` or the sorter.
//!
//! # Streams, uploads and accepted costs
//!
//! Validation completes before any allocation or transfer. A nonempty call then allocates the
//! output on the execution stream, optionally uploads a nonempty sorter with one blocking H2D copy
//! and one execution-stream synchronization (`sorter.is_some() && n1 > 0 && n2 > 0`), uploads the
//! `x2` metadata asynchronously (no sync), records the input guards, compiles/loads the kernel and
//! launches one grid. The sorter upload happens **before** the foreign-input guards so its
//! synchronization cannot wait on a pending foreign producer; it still waits for prior work
//! already enqueued on the execution stream. Calls without an uploaded sorter have no host sync.
//! There is no D2H readback, sortedness check, host fallback or input copy.
//!
//! `BLOCK = 256`, `MAX_SEARCH_BLOCKS = 4096`, grid-stride; worst-case cost is
//! `O(n2 * log2(n1 + 1))` comparisons in one launch, correctness-first with no throughput claim.
//! With `alloc_trace`, a returned success or empty call leaves one live buffer (the output) and a
//! validation error leaves zero; the optional sorter and metadata are transient and their logical
//! lifetime ends after enqueue, while physical release is backend-defined.

use core::mem::MaybeUninit;

use crate::backend::BACKEND_LOWER as backend;
use crate::dtype::CudaSortCmp;
use crate::kernel::{make_key, order_input, order_output, FlatLaunch};
use crate::kernels::adv_index::upload_indices;
use crate::kernels::search::{render_search, search_grid_blocks, SEARCH_BLOCK, SEARCH_ENTRY};
use crate::prelude_dev::*;

/// One raw layout as needed by the pure validation entry point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SearchLayoutInput<'a> {
    pub shape: &'a [usize],
    pub stride: &'a [isize],
    pub offset: usize,
    pub len: usize,
}

/// Pure result of validation and launch planning; no allocation, transfer or stream work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SearchPlan {
    pub n1: usize,
    pub n2: usize,
    /// Launch geometry (`1..=SEARCH_MAX_BLOCKS`) for a nonempty output; `0` for empty.
    pub grid: usize,
    pub upload_sorter: bool,
    pub metadata: bool,
    pub guard_x1: bool,
    pub guard_x2: bool,
    pub launch: bool,
}

/// Output layout: fresh default-order contiguous layout of `x2`'s shape, offset 0.
pub(crate) fn search_output_layout(shape: &[usize], order: FlagOrder) -> Layout<IxD> {
    shape.to_vec().new_contig(None, order)
}

/// Structural shape/stride validation: length equality, zero-dim zero scan, checked product that
/// fits `isize::MAX`.
pub(crate) fn check_search_shape_meta(shape: &[usize], stride: &[isize], label: &str) -> Result<usize> {
    if shape.len() != stride.len() {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} searchsorted: {label} shape/stride length mismatch ({} vs {})",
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
                return rstsr_raise!(InvalidLayout, "{backend} searchsorted: {label} shape size overflows");
            },
        }
    }
    Ok(n)
}

/// Offset check (`offset <= buffer.len()`), always including empty layouts.
pub(crate) fn check_search_offset(len: usize, offset: usize, label: &str) -> Result<()> {
    if offset > len {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} searchsorted: {label} offset {offset} exceeds buffer length {len}"
        );
    }
    Ok(())
}

/// Checked `i128` address range `(min, upper_exclusive)` of a nonempty layout.
pub(crate) fn checked_search_layout_range(
    shape: &[usize],
    stride: &[isize],
    offset: usize,
    label: &str,
) -> Result<(usize, usize)> {
    let extent_error =
        || rstsr_error!(InvalidLayout, "{backend} searchsorted: {label} layout address extent overflows");
    let mut min: i128 = offset as i128;
    let mut max: i128 = offset as i128;
    for (&d, &s) in shape.iter().zip(stride.iter()) {
        if d <= 1 || s == 0 {
            continue;
        }
        let span = (d as i128 - 1).checked_mul(s as i128).ok_or_else(extent_error)?;
        if span < 0 {
            min = min.checked_add(span).ok_or_else(extent_error)?;
        } else {
            max = max.checked_add(span).ok_or_else(extent_error)?;
        }
    }
    if min < isize::MIN as i128 || max > isize::MAX as i128 {
        return Err(extent_error());
    }
    let min_isize = min as isize;
    rstsr_pattern!(min_isize, 0.., ValueOutOfRange)?;
    Ok((min_isize as usize, (max + 1) as usize))
}

/// Overlap check (shared `check_strides(true)`, allowing stride-0 broadcast) followed by the
/// checked address bounds for one nonempty input.
fn check_search_nonempty_layout(input: SearchLayoutInput<'_>, label: &str) -> Result<()> {
    // SAFETY: shape/stride lengths and the checked nonempty shape product (<= isize::MAX) were
    // validated by `validate_search_plan` before this call, so `check_strides` cannot overflow
    // `Layout::size()`; the layout is used only for the shared stride checks.
    let layout = unsafe { Layout::<IxD>::new_unchecked(input.shape.to_vec(), input.stride.to_vec(), input.offset) };
    layout.check_strides(true)?;
    let (_, upper) = checked_search_layout_range(input.shape, input.stride, input.offset, label)?;
    if upper > input.len {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} searchsorted: {label} layout addresses up to {upper}, buffer length {}",
            input.len
        );
    }
    Ok(())
}

/// Sorter validation: length and `0..n1` range only; no uniqueness/permutation/sortedness check.
pub(crate) fn validate_search_sorter(sorter: Option<&[usize]>, n1: usize) -> Result<()> {
    if let Some(sorter) = sorter {
        if sorter.len() != n1 {
            return rstsr_raise!(InvalidValue, "searchsorted sorter must have the same length as x1.");
        }
        for &idx in sorter {
            if idx >= n1 {
                return rstsr_raise!(InvalidValue, "searchsorted sorter entries must be within x1 bounds.");
            }
        }
    }
    Ok(())
}

/// Run the documented direct-call validation order and return the launch plan.
///
/// The empty-output path validates rank/structural/offset/sorter only; the nonempty path then
/// checks overlap/extents/bounds for `x1` (when `n1 > 0`) and `x2`.
pub(crate) fn validate_search_plan(
    x1: SearchLayoutInput<'_>,
    x2: SearchLayoutInput<'_>,
    sorter: Option<&[usize]>,
) -> Result<SearchPlan> {
    if x1.shape.len() != 1 {
        return rstsr_raise!(InvalidLayout, "searchsorted requires a one-dimensional x1.");
    }
    let n1 = check_search_shape_meta(x1.shape, x1.stride, "x1")?;
    let n2 = check_search_shape_meta(x2.shape, x2.stride, "x2")?;
    check_search_offset(x1.len, x1.offset, "x1")?;
    check_search_offset(x2.len, x2.offset, "x2")?;
    validate_search_sorter(sorter, n1)?;
    if n2 == 0 {
        return Ok(SearchPlan {
            n1,
            n2,
            grid: 0,
            upload_sorter: false,
            metadata: false,
            guard_x1: false,
            guard_x2: false,
            launch: false,
        });
    }
    if n1 > 0 {
        check_search_nonempty_layout(x1, "x1")?;
    }
    check_search_nonempty_layout(x2, "x2")?;
    let grid = search_grid_blocks(n2);
    if grid == 0 || grid > u32::MAX as usize {
        return rstsr_raise!(InvalidLayout, "{backend} searchsorted: grid {grid} out of range");
    }
    Ok(SearchPlan {
        n1,
        n2,
        grid,
        upload_sorter: sorter.is_some() && n1 > 0,
        metadata: !x2.shape.is_empty(),
        guard_x1: n1 > 0,
        guard_x2: true,
        launch: true,
    })
}

/// Launch one nonempty `searchsorted` on the execution stream.
///
/// The output buffer was freshly allocated on the execution stream by the caller. This function
/// performs the sorter upload (if planned), metadata upload, input guards, kernel load/compile and
/// one grid launch; transient buffers and guards stay alive through enqueue.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_launch<T>(
    device: &DeviceCuda,
    out: &mut CudaBuffer<MaybeUninit<usize>>,
    x1: &CudaBuffer<T>,
    l1: &Layout<IxD>,
    x2: &CudaBuffer<T>,
    l2: &Layout<IxD>,
    side_right: bool,
    sorter: Option<&[usize]>,
    plan: &SearchPlan,
) -> Result<()>
where
    T: CudaSortCmp,
{
    use crate::kernels_ops::{FlatLayout, LayoutPack};

    let exec = device.stream();

    // Sorter upload before guards: the blocking copy's stream sync must not wait on a pending
    // foreign producer that the input guards would make the execution stream depend on.
    let sorter_buf = if plan.upload_sorter {
        let sorter = sorter.ok_or_else(|| {
            rstsr_error!(
                InvalidLayout,
                "{backend} searchsorted: internal plan requested a sorter upload without a sorter"
            )
        })?;
        Some(upload_indices(device, sorter)?)
    } else {
        None
    };

    let pack = if plan.metadata {
        let flat = FlatLayout::of(l2);
        Some(LayoutPack::new(exec, &[(&flat, true)])?)
    } else {
        None
    };

    let _gx1 = if plan.guard_x1 { order_input(x1, exec)? } else { None };
    let _gx2 = if plan.guard_x2 { order_input(x2, exec)? } else { None };

    let body = render_search(SEARCH_ENTRY, T::CNAME)?;
    let src = crate::kernel::assemble_source(T::INCLUDES, &body);
    let key = make_key(device.ordinal_obj(), SEARCH_ENTRY, &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;

    let (x2_shape, x2_strides) = match &pack {
        Some(pack) => (pack.shapes[0], pack.strides[0]),
        None => (0, 0),
    };
    let col_major = i32::from(matches!(device.default_order(), FlagOrder::F));
    let mut launch = FlatLaunch::new(exec, &f, plan.n2).arg_buf(out);
    launch = if plan.guard_x1 { launch.arg_ptr(x1, 0) } else { launch.arg_u64(0) };
    launch = launch
        .arg_usize(l1.offset())
        .arg_bytes(&l1.stride()[0].to_ne_bytes())
        .arg_buf(x2)
        .arg_i32(l2.ndim() as i32)
        .arg_u64(x2_shape)
        .arg_u64(x2_strides)
        .arg_usize(l2.offset())
        .arg_ptr_opt(sorter_buf.as_ref(), 0)
        .arg_usize(plan.n1)
        .arg_usize(plan.n2)
        .arg_i32(i32::from(side_right))
        .arg_i32(col_major);
    launch.explicit_shape((plan.grid as u32, 1, 1), (SEARCH_BLOCK as u32, 1, 1)).launch()?;
    let _go = order_output(out, exec)?;
    Ok(())
}

/// Fresh output buffer, its shape and the device it belongs to.
type SearchOutput = (Storage<DataOwned<CudaBuffer<usize>>, usize, DeviceCuda>, Layout<IxD>);

/// Shared implementation of the direct `searchsorted` trait entry.
fn search_impl<T>(
    device: &DeviceCuda,
    x1: &CudaBuffer<T>,
    l1: &Layout<IxD>,
    x2: &CudaBuffer<T>,
    l2: &Layout<IxD>,
    side_right: bool,
    sorter: Option<&[usize]>,
) -> Result<SearchOutput>
where
    T: CudaSortCmp,
    DeviceCuda: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>,
{
    let plan = validate_search_plan(
        SearchLayoutInput {
            shape: l1.shape().as_ref(),
            stride: l1.stride().as_ref(),
            offset: l1.offset(),
            len: x1.len(),
        },
        SearchLayoutInput {
            shape: l2.shape().as_ref(),
            stride: l2.stride().as_ref(),
            offset: l2.offset(),
            len: x2.len(),
        },
        sorter,
    )?;

    let layout_c = search_output_layout(l2.shape().as_ref(), device.default_order());
    if plan.n2 != 0 {
        let (_, idx_max) = layout_c.bounds_index()?;
        if idx_max != plan.n2 {
            return rstsr_raise!(
                InvalidLayout,
                "{backend} searchsorted: output layout size {idx_max} does not match x2 size {}",
                plan.n2
            );
        }
    }

    let mut st = device.uninit_impl(plan.n2)?;
    if plan.launch {
        search_launch(device, st.raw_mut(), x1, l1, x2, l2, side_right, sorter, &plan)?;
    }
    // SAFETY: the kernel writes every output element exactly once for a nonempty output; an empty
    // output has no addressable element.
    let st = unsafe { <DeviceCuda as DeviceCreationAnyAPI<usize>>::assume_init_impl(st)? };
    Ok((st, layout_c))
}

impl<T, D2> OpSearchSortedAPI<T, T, D2> for DeviceCuda
where
    D2: DimAPI,
    T: CudaSortCmp,
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>,
{
    fn searchsorted(
        &self,
        x1: &<Self as DeviceRawAPI<T>>::Raw,
        l1: &Layout<IxD>,
        x2: &<Self as DeviceRawAPI<T>>::Raw,
        l2: &Layout<D2>,
        side_right: bool,
        sorter: Option<&[usize]>,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<usize>>::Raw>, usize, Self>, Layout<IxD>)> {
        let l2 = l2.to_dim::<IxD>()?;
        search_impl(self, x1, l1, x2, &l2, side_right, sorter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};
    use num::Complex;
    use rstsr_common::prelude_dev::RSTSRError;

    fn x<'a>(shape: &'a [usize], stride: &'a [isize], offset: usize, len: usize) -> SearchLayoutInput<'a> {
        SearchLayoutInput { shape, stride, offset, len }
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

    fn assert_value_msg(err: &Error, needle: &str) {
        assert!(matches!(kind(err), RSTSRError::InvalidValue(_)), "expected InvalidValue, got {err:?}");
        assert!(msg(err).contains(needle), "message {:?} missing {needle:?}", msg(err));
    }

    #[test]
    fn shape_meta_matrix() {
        assert_eq!(check_search_shape_meta(&[3], &[1], "x1").unwrap(), 3);
        assert_eq!(check_search_shape_meta(&[], &[], "x2").unwrap(), 1);
        assert_eq!(check_search_shape_meta(&[2, 0, usize::MAX], &[1, 2, 3], "x2").unwrap(), 0);
        assert_eq!(check_search_shape_meta(&[usize::MAX, 2, 0], &[0, 0, 0], "x2").unwrap(), 0);
        let err = check_search_shape_meta(&[2, 3], &[1], "x1").unwrap_err();
        assert_layout_msg(&err, "x1 shape/stride length mismatch (2 vs 1)");
        let err = check_search_shape_meta(&[usize::MAX, 2], &[0, 0], "x2").unwrap_err();
        assert_layout_msg(&err, "x2 shape size overflows");
        let err = check_search_shape_meta(&[1, 1], &[0], "x2").unwrap_err();
        assert_layout_msg(&err, "x2 shape/stride length mismatch");
        let err = check_search_shape_meta(&[isize::MAX as usize + 1], &[1], "x1").unwrap_err();
        assert_layout_msg(&err, "x1 shape size overflows");
    }

    #[test]
    fn offset_matrix() {
        assert!(check_search_offset(0, 0, "x1").is_ok());
        assert!(check_search_offset(5, 5, "x1").is_ok());
        let err = check_search_offset(5, 6, "x2").unwrap_err();
        assert_layout_msg(&err, "x2 offset 6 exceeds buffer length 5");
    }

    #[test]
    fn bounds_matrix() {
        // Positive/negative/stepped/offset, shape-1 ignored stride, stride-0 broadcast, 0-D.
        let range = |shape: &[usize], stride: &[isize], offset| {
            let (_, upper) = checked_search_layout_range(shape, stride, offset, "x2").unwrap();
            let layout = unsafe { Layout::<IxD>::new_unchecked(shape.to_vec(), stride.to_vec(), offset) };
            let (min, max) = layout.bounds_index().unwrap();
            assert_eq!((min, upper), (min, max));
            upper
        };
        assert_eq!(range(&[3], &[1], 2), 5);
        assert_eq!(range(&[3], &[-1], 4), 5);
        assert_eq!(range(&[3], &[2], 1), 6);
        assert_eq!(range(&[2, 2], &[3, 1], 2), 7);
        assert_eq!(range(&[2, 2], &[1, 2], 2), 6);
        assert_eq!(range(&[1], &[-9], 4), 5);
        assert_eq!(range(&[4], &[0], 3), 4);
        assert_eq!(range(&[], &[], 3), 4);
        assert_eq!(checked_search_layout_range(&[], &[], 0, "x2").unwrap(), (0, 1));

        let err = checked_search_layout_range(&[3], &[-1], 1, "x1").unwrap_err();
        assert!(matches!(kind(&err), RSTSRError::ValueOutOfRange(_)), "got {err:?}");
        assert_eq!(checked_search_layout_range(&[3], &[1], 8, "x2").unwrap(), (8, 11));
        let err = checked_search_layout_range(&[usize::MAX], &[2], 0, "x1").unwrap_err();
        assert_layout_msg(&err, "layout address extent overflows");
        let err = checked_search_layout_range(&[2, 2], &[isize::MAX, 1], 0, "x2").unwrap_err();
        assert_layout_msg(&err, "layout address extent overflows");
    }

    #[test]
    fn nonempty_layout_overlap_and_bounds() {
        let ok = |shape: &[usize], stride: &[isize], offset, len| {
            validate_search_plan(x(&[3], &[1], 0, 3), x(shape, stride, offset, len), None)
        };
        assert!(ok(&[2, 2], &[2, 1], 0, 4).is_ok());
        assert!(ok(&[2, 2], &[1, 2], 0, 8).is_ok());
        assert!(ok(&[4], &[0], 0, 1).is_ok());
        assert!(ok(&[1, 3], &[0, 1], 0, 3).is_ok());

        let err = ok(&[2, 2], &[1, 1], 0, 8).unwrap_err();
        assert_layout_msg(&err, "overlapped");
        let err = ok(&[3], &[1], 2, 4).unwrap_err();
        assert_layout_msg(&err, "x2 layout addresses up to 5, buffer length 4");
        let err = ok(&[3], &[-1], 1, 4).unwrap_err();
        assert!(matches!(kind(&err), RSTSRError::ValueOutOfRange(_)));
        let err = ok(&[3], &[0], 4, 4).unwrap_err();
        assert_layout_msg(&err, "addresses up to 5, buffer length 4");
    }

    #[test]
    fn sorter_validation_matrix() {
        assert!(validate_search_sorter(None, 3).is_ok());
        assert!(validate_search_sorter(Some(&[0, 1, 2]), 3).is_ok());
        assert!(validate_search_sorter(Some(&[2, 1, 0]), 3).is_ok());
        assert!(validate_search_sorter(Some(&[1, 1, 1]), 3).is_ok(), "duplicates are not rejected");
        assert!(validate_search_sorter(Some(&[]), 0).is_ok());
        let err = validate_search_sorter(Some(&[0, 1]), 3).unwrap_err();
        assert_value_msg(&err, "must have the same length as x1");
        let err = validate_search_sorter(Some(&[0, 1, 3]), 3).unwrap_err();
        assert_value_msg(&err, "must be within x1 bounds");
        let err = validate_search_sorter(Some(&[0]), 0).unwrap_err();
        assert_value_msg(&err, "must have the same length as x1");
    }

    #[test]
    fn plan_matrix_upload_guard_metadata_and_grid() {
        let plan = validate_search_plan(x(&[3], &[1], 0, 3), x(&[2, 2], &[2, 1], 0, 4), None).unwrap();
        assert_eq!(plan, SearchPlan {
            n1: 3,
            n2: 4,
            grid: 1,
            upload_sorter: false,
            metadata: true,
            guard_x1: true,
            guard_x2: true,
            launch: true
        });
        let plan = validate_search_plan(x(&[3], &[1], 0, 3), x(&[2, 2], &[2, 1], 0, 4), Some(&[0, 1, 2])).unwrap();
        assert!(plan.upload_sorter && plan.guard_x1 && plan.guard_x2 && plan.metadata && plan.launch);
        let plan = validate_search_plan(x(&[0], &[1], 0, 0), x(&[2, 2], &[2, 1], 0, 4), Some(&[])).unwrap();
        assert!(!plan.upload_sorter && !plan.guard_x1 && plan.guard_x2 && plan.metadata && plan.launch);
        assert_eq!(plan.n1, 0);
        let plan = validate_search_plan(x(&[3], &[1], 0, 3), x(&[0], &[1], 0, 0), None).unwrap();
        assert_eq!(plan, SearchPlan {
            n1: 3,
            n2: 0,
            grid: 0,
            upload_sorter: false,
            metadata: false,
            guard_x1: false,
            guard_x2: false,
            launch: false
        });
        let plan = validate_search_plan(x(&[0], &[1], 0, 0), x(&[], &[], 0, 1), None).unwrap();
        assert!(!plan.metadata && plan.launch && plan.guard_x2 && !plan.guard_x1);
        assert_eq!(plan.n2, 1);
        // Sorter supplied with an empty output is not uploaded, guarded or launched.
        let plan = validate_search_plan(x(&[3], &[1], 0, 3), x(&[1, 0], &[0, 0], 0, 0), Some(&[0, 1, 2])).unwrap();
        assert_eq!(plan, SearchPlan {
            n1: 3,
            n2: 0,
            grid: 0,
            upload_sorter: false,
            metadata: false,
            guard_x1: false,
            guard_x2: false,
            launch: false
        });
        let plan = validate_search_plan(x(&[0], &[1], 0, 0), x(&[2, 0], &[0, 0], 0, 0), Some(&[])).unwrap();
        assert_eq!(plan, SearchPlan {
            n1: 0,
            n2: 0,
            grid: 0,
            upload_sorter: false,
            metadata: false,
            guard_x1: false,
            guard_x2: false,
            launch: false
        });

        // Grid cap and grid-stride boundaries.
        let plan = validate_search_plan(x(&[3], &[1], 0, 3), x(&[1024], &[1], 0, 1024), None).unwrap();
        assert_eq!((plan.grid, plan.n2, plan.metadata, plan.launch), (4, 1024, true, true));
        let plan = validate_search_plan(x(&[3], &[1], 0, 3), x(&[1025], &[1], 0, 1025), None).unwrap();
        assert_eq!((plan.grid, plan.n2, plan.metadata, plan.launch), (5, 1025, true, true));
        let huge_x2 = [1_048_577usize];
        let plan = validate_search_plan(x(&[3], &[1], 0, 3), x(&huge_x2, &[1], 0, 1_048_577), None).unwrap();
        assert_eq!(plan.grid, 4096);
        assert_eq!(plan.n2, 1_048_577);
        assert!(plan.metadata);
    }

    #[test]
    fn output_layout_matrix() {
        let row = search_output_layout(&[2, 3], FlagOrder::RowMajor);
        assert_eq!(row.shape().as_slice(), &[2, 3]);
        assert_eq!(row.stride().as_slice(), &[3, 1]);
        assert_eq!(row.offset(), 0);
        assert!(row.c_contig());
        let col = search_output_layout(&[2, 3], FlagOrder::ColMajor);
        assert_eq!(col.shape().as_slice(), &[2, 3]);
        assert_eq!(col.stride().as_slice(), &[1, 2]);
        assert_eq!(col.offset(), 0);
        assert!(col.f_contig());
        for order in [FlagOrder::RowMajor, FlagOrder::ColMajor] {
            let one = search_output_layout(&[5], order);
            assert_eq!(one.stride().as_slice(), &[1]);
            let zero = search_output_layout(&[], order);
            assert_eq!(zero.shape().as_slice(), &[] as &[usize]);
            assert_eq!(zero.stride().as_slice(), &[] as &[isize]);
            assert_eq!(zero.offset(), 0);
            assert_eq!(zero.bounds_index().unwrap(), (0, 1));
            let empty = search_output_layout(&[2, 0], order);
            assert_eq!(empty.shape().as_slice(), &[2, 0]);
            assert_eq!(empty.stride().as_slice(), &[0, 0]);
            assert_eq!(empty.offset(), 0);
            let huge_empty = search_output_layout(&[usize::MAX, 2, 0], order);
            assert_eq!(huge_empty.shape().as_slice(), &[usize::MAX, 2, 0]);
            assert_eq!(huge_empty.offset(), 0);
            assert_eq!(huge_empty.bounds_index().unwrap(), (0, 0));
            let huge63 = search_output_layout(&[1usize << 63, 0], order);
            assert_eq!(huge63.shape().as_slice(), &[1usize << 63, 0]);
            assert_eq!(huge63.stride().as_slice(), &[0, 0]);
            assert_eq!(huge63.offset(), 0);
        }
    }

    #[test]
    fn validation_order_and_direct_precedence() {
        // 2-D x1 beats malformed sorter.
        let err = validate_search_plan(x(&[2, 3], &[3, 1], 0, 6), x(&[1], &[1], 0, 1), Some(&[0])).unwrap_err();
        assert_layout_msg(&err, "searchsorted requires a one-dimensional x1.");
        // x2 offset > len beats malformed sorter (x1 valid).
        let err = validate_search_plan(x(&[3], &[1], 0, 3), x(&[1], &[1], 2, 1), Some(&[0])).unwrap_err();
        assert_layout_msg(&err, "x2 offset 2 exceeds buffer length 1");
        // x1 offset > len beats sorter.
        let err = validate_search_plan(x(&[3], &[1], 4, 3), x(&[1], &[1], 0, 1), Some(&[0])).unwrap_err();
        assert_layout_msg(&err, "x1 offset 4 exceeds buffer length 3");
        // x1 empty + malformed sorter errors InvalidValue.
        let err = validate_search_plan(x(&[0], &[1], 0, 0), x(&[1], &[1], 0, 1), Some(&[0])).unwrap_err();
        assert_value_msg(&err, "must have the same length as x1");
        // Empty output skips nonempty x1 bounds (negative min), even with malformed geometry.
        let plan = validate_search_plan(x(&[3], &[-1], 1, 3), x(&[2, 0], &[0, 0], 0, 0), None).unwrap();
        assert!(!plan.launch && plan.n2 == 0 && plan.n1 == 3);
        // Empty output still validates x1 structural/offset and x2 structural/offset/sorter.
        let err = validate_search_plan(x(&[2, 3], &[3, 1], 0, 6), x(&[0], &[1], 0, 0), None).unwrap_err();
        assert_layout_msg(&err, "one-dimensional x1");
        let err = validate_search_plan(x(&[3], &[1], 0, 3), x(&[0], &[1], 1, 0), None).unwrap_err();
        assert_layout_msg(&err, "x2 offset 1 exceeds buffer length 0");
        // x2 offset == len is allowed for empty x2.
        assert!(validate_search_plan(x(&[3], &[1], 0, 3), x(&[0], &[1], 0, 0), None).is_ok());
        // 0-D x2 at offset == len is rejected by bounds.
        let err = validate_search_plan(x(&[3], &[1], 0, 3), x(&[], &[], 1, 1), None).unwrap_err();
        assert_layout_msg(&err, "x2 layout addresses up to 2, buffer length 1");
        // 0-D x2 at offset == len - 1 is valid.
        assert!(validate_search_plan(x(&[3], &[1], 0, 3), x(&[], &[], 0, 1), None).is_ok());
        // x1 nonempty bounds are checked when output is nonempty.
        let err = validate_search_plan(x(&[3], &[-1], 1, 3), x(&[1], &[1], 0, 1), None).unwrap_err();
        assert!(matches!(kind(&err), RSTSRError::ValueOutOfRange(_)));
        // Huge empty x2 accepted.
        let plan = validate_search_plan(x(&[3], &[1], 3, 3), x(&[usize::MAX, 2, 0], &[0, 0, 0], 0, 0), None).unwrap();
        assert_eq!(plan.n2, 0);
        assert!(!plan.launch);
        // Sorter is validated even for empty output.
        let err = validate_search_plan(x(&[3], &[1], 0, 3), x(&[0], &[1], 0, 0), Some(&[0, 1])).unwrap_err();
        assert_value_msg(&err, "must have the same length as x1");
        // Validation never allocates; the pure plan rejects all cells before launch planning.
        assert!(validate_search_plan(x(&[3], &[1], 4, 3), x(&[], &[], 0, 1), None).is_err());
    }

    #[test]
    fn errors_are_backend_prefixed_where_documented() {
        let backend_label = crate::backend::BACKEND_LOWER;
        let err = validate_search_plan(x(&[3], &[1], 0, 3), x(&[3], &[1], 5, 3), None).unwrap_err();
        assert!(msg(&err).contains(&format!("{backend_label} searchsorted: x2 offset")));
        let err = validate_search_plan(x(&[2, 3], &[3, 1], 0, 6), x(&[1], &[1], 0, 1), None).unwrap_err();
        assert!(msg(&err).contains("searchsorted requires a one-dimensional x1."));
        assert!(!msg(&err).contains(&format!("{backend_label} searchsorted")));
        let err = validate_search_sorter(Some(&[0, 1]), 3).unwrap_err();
        assert!(!msg(&err).contains(&format!("{backend_label} searchsorted")));
    }

    /// Compile-time matrix: `DeviceCuda` implements the op for all 17 `CudaSortCmp` types and all
    /// `D2` ranks, with `V = T`; `i128`/`u128` are intentionally absent from `CudaSortCmp`.
    #[test]
    fn trait_impl_matrix_covers_all_sort_dtypes_and_dimensions() {
        fn assert_impl<T: CudaSortCmp, D2: DimAPI>()
        where
            DeviceCuda: OpSearchSortedAPI<T, T, D2>,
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

    /// Static invariants: production code has no host fallback/readback, sort/argsort call,
    /// backend divergence or runtime input copy.
    #[test]
    fn production_source_has_no_fallback_readback_sort_call_or_divergence() {
        fn code_only(src: &str) -> String {
            src.lines()
                .filter(|line| {
                    let t = line.trim_start();
                    !(t.starts_with("//!") || t.starts_with("///") || t.starts_with("//"))
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
        let ops = code_only(include_str!("search_ops.rs").split("#[cfg(test)]").next().unwrap());
        let kernel = code_only(include_str!("kernels/search.rs").split("#[cfg(test)]").next().unwrap());
        for (name, src) in [("search_ops.rs", ops.as_str()), ("kernels/search.rs", kernel.as_str())] {
            for forbidden in [
                "fallback",
                "readback",
                "dtoh",
                "memcpy",
                "synchronize",
                "devicetocpu",
                "opsortapi",
                "opargsortapi",
                "sort_ops",
                "argsort",
                "rstsr_sort_axes",
                "rstsr_argsort_axes",
                "rstsr_hip",
                "#[cfg",
                "cfg(",
                "devicecpu",
            ] {
                assert!(!src.to_lowercase().contains(forbidden), "forbidden token {forbidden} in {name}");
            }
        }
        let rendered = crate::kernels::search::render_search(crate::kernels::search::SEARCH_ENTRY, "double").unwrap();
        for forbidden in ["fallback", "readback", "dtoh", "rstsr_hip", "rstsr_sort_axes", "argsort"] {
            assert!(!rendered.to_lowercase().contains(forbidden), "forbidden token {forbidden} in rendered source");
        }
    }
}
