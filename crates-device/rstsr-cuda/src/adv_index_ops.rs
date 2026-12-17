//! Indexing family on CUDA (and HIP through the shared symlink tree):
//! `index_select`, `index_put`, `take_along_axis`, `put_along_axis`, `array_index`,
//! `array_index_assign`, `nonzero`, `mask_select` and `mask_fill`.
//!
//! ```text
//! index_select   c[..., k, ...] = a[..., indices[k], ...]
//! index_put      a[..., indices[k], ...] = v[..., k, ...]
//! take_along_axis  c[out] = a[..., idx[out], ...]          (broadcast output shape)
//! put_along_axis   a[..., idx[out], ...] = cast(v[out])     (last along axis wins)
//! array_index    c[out] = a[base + indexed offsets]        (fancy gather)
//! array_index_assign  a[base + indexed offsets] = v[out]   (fancy scatter)
//! nonzero        coordinates of every entry `!= 0`, in device default order
//! mask_select    compact the blocks selected by a boolean mask
//! mask_fill      store a scalar into every masked element
//! ```
//!
//! `index_select`/`index_put` share the one-axis addressing family in
//! `kernels::adv_index`: gather for select and the paired winner-table scatter
//! for put. Fancy indexing uses the host address planner, descriptor table and
//! separate gather/scatter kernels in `kernels::fancy_index`.
//!
//! # Why the checks are on the host, and why they are not optional
//!
//! The trait hands us `indices` as a host slice, so the two properties that decide whether the
//! kernel is *safe* or *order-dependent* can be established before a single thread runs:
//!
//! - **range**: an out-of-range index is an out-of-bounds read (select) or **write** (put), which
//!   on a GPU silently touches whatever the caching allocator put next door. There is no fault for
//!   it. The CPU raises `IndexError`; this raises before launching.
//! - **duplicates**: the CPU's `index_put` loops over `k` and writes, so a repeated index means
//!   *last write wins*. The host folds repeated destinations into a deterministic `(dest, src_k)`
//!   winner table (last `k` per destination, sorted by destination) and the paired scatter kernel
//!   gives each destination slot exactly one writer. `index_select` is exempt: gathering the same
//!   element twice is well defined.
//!
//! The winner plan costs one hash pass and a sort over distinct destinations, `O(n log n)` on the
//! host, once per put. This is an accepted host-staging cost; `index_select` does not pay it.
//!
//! `take_along_axis` / `put_along_axis` receive resolved device indices: the tensor layer reads the
//! index tensor back once, validates and resolves negatives on the host, and uploads the resolved
//! vector for a nonempty selection. Direct callers own the resolved-index range precondition. The
//! direct validators still check the broadcast output shape (0-vs-1 -> 0, never `max`), arbitrary
//! injective output/destination layouts, strict already-broadcast value shapes for put, offsets and
//! bounds; empty selections run structural/offset checks and return before guards or launches.
//! The tensor read-back runs on the index storage's allocation stream and synchronizes it; the
//! original index buffer is never ordered to the execution stream, so a raw foreign-stream
//! producer must order it before the call. Direct kernels order their supplied input/output
//! buffers on the execution stream and record outputs after the launch.
//!
//! `nonzero` and the mask operations use the fixed-grid compaction kernels in
//! `kernels::compaction`; this module performs the host validation and
//! dispatches the 0-d mask path. See the trait docs for the canonical output
//! placement of `mask_select` and its caller-guaranteed capacity precondition
//! (at least `count * B`; not host-validated, and a zero-count call writes
//! nothing even with a short or empty buffer).
//!
//! Fancy indexing (`array_index` / `array_index_assign`) validates the
//! structural metadata, indexer layouts and buffer bounds on the host, then
//! uploads a descriptor table. The gather kernel runs one thread per output
//! element; the scatter kernel runs one thread per base position and visits
//! broadcast positions serially in device order, preserving exact
//! last-write-wins for duplicates without atomics. Empty-broadcast calls still
//! validate structural shapes and return before indexer buffer bounds, guards,
//! tables or launches.
//!
//! # What is absent
//!
//! - `sort` / `argsort`, `unique` and `searchsorted`: still outside this module.

#![allow(clippy::type_complexity)]
use crate::backend::BACKEND_LOWER as backend;

use core::mem::MaybeUninit;

use crate::dtype::{CudaDType, CudaEqCmp};
use crate::kernels::adv_index::{
    gather_launch, put_along_axis_launch, scatter_launch, take_along_axis_launch, upload_indices,
};
use crate::kernels::compaction;
use crate::kernels::fancy_index::{array_index_assign_launch, array_index_launch, FancyPlan, IndexerLayout};
use crate::prelude_dev::*;

/// Shapes must agree on every axis except the indirectly addressed one, or the copy would read and
/// write unrelated elements. The CPU relies on the caller for this; the GPU checks it, because the
/// failure mode here is memory corruption rather than an error.
fn check_rest_shapes(dst: &[usize], src: &[usize], axis: usize, what: &str) -> Result<()> {
    if dst.len() != src.len() {
        rstsr_raise!(InvalidLayout, "{what}: rank mismatch {} vs {}", dst.len(), src.len())?;
    }
    for ax in 0..dst.len() {
        if ax != axis && dst[ax] != src[ax] {
            rstsr_raise!(
                InvalidLayout,
                "{what}: axis {ax} is {} on one side and {} on the other; only axis {axis} may differ",
                dst[ax],
                src[ax]
            )?;
        }
    }
    Ok(())
}

/// The core's boolean-mask structural check, repeated for direct trait callers
/// (the tensor layer already calls the original).
fn check_mask_axes(la: &Layout<IxD>, lm: &Layout<IxD>) -> Result<()> {
    if lm.ndim() > la.ndim() {
        rstsr_raise!(
            IndexError,
            "boolean-mask index has {} axes, but the indexed tensor has only {}",
            lm.ndim(),
            la.ndim()
        )?;
    }
    for d in 0..lm.ndim() {
        let (m, x) = (lm.shape()[d], la.shape()[d]);
        if m != x && m != 0 {
            rstsr_raise!(
                IndexError,
                "boolean-mask axis {d} has size {m}, but the indexed tensor has size {x} (must match, or be 0)"
            )?;
        }
    }
    Ok(())
}

/// Check that every index a layout can address lies inside the buffer.
fn check_buffer_bounds<T>(buf: &CudaBuffer<T>, layout: &Layout<IxD>, what: &str) -> Result<()> {
    check_layout_bounds(buf, layout, what, "operand")
}

/// Check a layout offset against a buffer length even for an empty selection.
fn check_layout_offset(len: usize, offset: usize, what: &str, label: &str) -> Result<()> {
    if offset > len {
        rstsr_raise!(InvalidLayout, "{backend} {what}: {label} offset {offset} exceeds the buffer length {len}")?;
    }
    Ok(())
}

/// Check a non-empty layout's address range against a buffer length.
fn check_layout_bounds<T>(buf: &CudaBuffer<T>, layout: &Layout<IxD>, what: &str, label: &str) -> Result<()> {
    let (_, upper) = layout.bounds_index()?;
    if upper > buf.len() {
        rstsr_raise!(
            InvalidLayout,
            "{backend} {what}: {label} layout addresses up to index {upper}, but the buffer has {} elements",
            buf.len()
        )?;
    }
    Ok(())
}

/// Build the shared fancy-index address plan from the trait metadata.
fn build_fancy_plan(
    la: &Layout<IxD>,
    base_layout: &Layout<IxD>,
    indexers: &[ArrayAuxIndexer<'_, DeviceCuda>],
    consec: usize,
    order: FlagOrder,
    what: &str,
) -> Result<FancyPlan> {
    let metas: Vec<IndexerLayout<'_>> =
        indexers.iter().map(|ix| IndexerLayout { src_axis: ix.src_axis, layout: &ix.layout }).collect();
    FancyPlan::new(la, base_layout, &metas, consec, order, &format!("{backend} {what}"))
}

/// Validate that every indexer layout's address range fits its buffer.
fn check_indexer_bounds(indexers: &[ArrayAuxIndexer<'_, DeviceCuda>], what: &str) -> Result<()> {
    for ix in indexers {
        let (offset, upper) = ix.layout.bounds_index()?;
        let len = ix.indices.len();
        if offset > len || (ix.layout.size() > 0 && upper > len) {
            rstsr_raise!(
                InvalidLayout,
                "{backend} {what}: indexer on axis {} addresses up to {upper} (offset {offset}), but its buffer has {len} elements",
                ix.src_axis
            )?;
        }
    }
    Ok(())
}

/// Product of the trailing shape after the masked leading axes (`B`), with an
/// explicit overflow check.
fn mask_trailing_size(shape: &[usize], dm: usize, what: &str) -> Result<usize> {
    if dm > shape.len() {
        rstsr_raise!(InvalidLayout, "{backend} {what}: mask axes {dm} exceed tensor rank {}", shape.len())?;
    }
    let mut size = 1_usize;
    for &extent in &shape[dm..] {
        if let Some(next) = size.checked_mul(extent) {
            size = next;
        } else {
            return rstsr_raise!(InvalidLayout, "{backend} {what}: trailing block size overflows usize");
        }
    }
    Ok(size)
}

/// `index_select`: no ordering requirement (a gather has no side effects), so duplicates are fine.
impl<T, D> DeviceIndexSelectAPI<T, D> for DeviceCuda
where
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType,
{
    fn index_select(
        &self,
        c: &mut CudaBuffer<MaybeUninit<T>>,
        lc: &Layout<D>,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axis: usize,
        indices: &[usize],
    ) -> Result<()> {
        let (lc, la) = (lc.to_dim::<IxD>()?, la.to_dim::<IxD>()?);
        let axis = rstsr_check_axis!(axis as isize, lc.ndim())?;
        check_rest_shapes(lc.shape(), la.shape(), axis, "{backend} index_select")?;
        if lc.shape()[axis] != indices.len() {
            rstsr_raise!(
                InvalidLayout,
                "{backend} index_select: axis {axis} of the output is {} but {} indices were given",
                lc.shape()[axis],
                indices.len()
            )?;
        }
        // The CPU's own check, verbatim: an empty index list selects nothing, so there is no
        // maximum to test and an empty axis is legal.
        if let Some(&max) = indices.iter().max() {
            if max >= la.shape()[axis] {
                rstsr_raise!(
                    IndexError,
                    "{backend} index_select: index {max} is out of range for axis {axis} of extent {}",
                    la.shape()[axis]
                )?;
            }
        }

        let n = lc.size();
        if n == 0 {
            return Ok(());
        }
        let idx = upload_indices(self, indices)?;
        gather_launch(self, c, &lc, a, &la, axis, &idx, n)
    }
}

/// Number of elements in the rest slice: the product of `shape` with `axis` omitted.
fn index_put_rest_size(shape: &[usize], axis: usize, what: &str) -> Result<usize> {
    let mut n_rest = 1_usize;
    for (ax, &extent) in shape.iter().enumerate() {
        if ax == axis {
            continue;
        }
        n_rest = match n_rest.checked_mul(extent) {
            Some(n) => n,
            None => return rstsr_raise!(InvalidLayout, "{what}: rest size overflows usize"),
        };
    }
    Ok(n_rest)
}

/// Expected `take_along_axis` output shape: the axis extent comes from the
/// indices; other axes broadcast with the 0-vs-1 -> 0 rule (equal or size-1
/// extents otherwise; never `max` of 0 and 1).
fn take_along_axis_expected_shape(la: &Layout<IxD>, lidx: &Layout<IxD>, axis: usize, what: &str) -> Result<Vec<usize>> {
    if la.ndim() != lidx.ndim() {
        rstsr_raise!(InvalidLayout, "{backend} {what}: rank mismatch {} vs {}", la.ndim(), lidx.ndim())?;
    }
    let mut expected = Vec::with_capacity(la.ndim());
    for ax in 0..la.ndim() {
        let d1 = la.shape()[ax];
        let d2 = lidx.shape()[ax];
        let extent = if ax == axis {
            d2
        } else if d1 == d2 {
            d1
        } else if d1 == 1 {
            d2
        } else if d2 == 1 {
            d1
        } else {
            rstsr_raise!(
                InvalidLayout,
                "{backend} {what}: shapes {d1} and {d2} along axis {ax} are not broadcast-compatible"
            )?;
            unreachable!()
        };
        expected.push(extent);
    }
    Ok(expected)
}

/// Checked product of expected extents (reported as a layout error, not a
/// debug panic, when it overflows).
fn checked_shape_size(shape: &[usize], what: &str, label: &str) -> Result<usize> {
    let mut n = 1_usize;
    for &extent in shape {
        n = match n.checked_mul(extent) {
            Some(v) => v,
            None => return rstsr_raise!(InvalidLayout, "{backend} {what}: {label} overflows usize"),
        };
    }
    Ok(n)
}

/// Host last-occurrence winner plan: `[dest_0, src_k_0, dest_1, src_k_1, ...]`
/// sorted by destination, keeping only the last `k` for each destination.
fn index_put_winner_pairs(indices: &[usize]) -> Vec<usize> {
    let mut last: std::collections::HashMap<usize, usize> = std::collections::HashMap::with_capacity(indices.len());
    for (k, &dest) in indices.iter().enumerate() {
        last.insert(dest, k);
    }
    let mut entries: Vec<(usize, usize)> = last.into_iter().collect();
    entries.sort_unstable_by_key(|&(dest, _)| dest);
    let mut pairs = Vec::with_capacity(entries.len() * 2);
    for (dest, src_k) in entries {
        pairs.push(dest);
        pairs.push(src_k);
    }
    pairs
}

/// `index_put`: host last-occurrence winner plan + paired scatter kernel.
impl<TC, TA> DeviceIndexPutAPI<TC, TA> for DeviceCuda
where
    Self: DeviceRawAPI<TC, Raw = CudaBuffer<TC>> + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>,
    TC: CudaDType,
    TA: CudaDType + DTypeCastAPI<TC>,
{
    fn index_put(
        &self,
        a: &mut CudaBuffer<TC>,
        la: &Layout<IxD>,
        axis: usize,
        indices: &[usize],
        value: &CudaBuffer<TA>,
        lvalue: &Layout<IxD>,
    ) -> Result<()> {
        let what = "index_put";
        let axis = rstsr_check_axis!(axis as isize, la.ndim())?;
        check_rest_shapes(lvalue.shape(), la.shape(), axis, &format!("{backend} {what}"))?;
        if lvalue.shape()[axis] != indices.len() {
            rstsr_raise!(
                InvalidLayout,
                "{backend} index_put: the value has {} on axis {axis} but {} indices were given",
                lvalue.shape()[axis],
                indices.len()
            )?;
        }
        if let Some(&max) = indices.iter().max() {
            if max >= la.shape()[axis] {
                rstsr_raise!(
                    IndexError,
                    "{backend} index_put: index {max} is out of range for axis {axis} of extent {}",
                    la.shape()[axis]
                )?;
            }
        }

        // Writes need an injective coordinate-to-storage map: broadcasted or overlapping
        // destinations would alias distinct logical slots.
        rstsr_assert!(!la.is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
        la.check_strides(false)?;

        let n_rest = index_put_rest_size(la.shape(), axis, &format!("{backend} {what}"))?;
        let n_selection = match indices.len().checked_mul(n_rest) {
            Some(n) => n,
            None => return rstsr_raise!(InvalidLayout, "{backend} index_put: selection size overflows usize"),
        };
        if lvalue.size() != n_selection {
            rstsr_raise!(
                InvalidLayout,
                "{backend} index_put: value selection has {} elements, expected {n_selection}",
                lvalue.size()
            )?;
        }
        // The value offset is rejected even for an empty selection; bounds are checked only when
        // at least one element is actually read/written.
        check_layout_offset(value.len(), lvalue.offset(), what, "value")?;
        if n_selection == 0 {
            return Ok(());
        }
        check_layout_bounds(value, lvalue, what, "value")?;
        check_layout_bounds(&*a, la, what, "destination")?;

        // Last occurrence in `indices` wins; every unique destination has one writer in the kernel.
        let pairs = index_put_winner_pairs(indices);
        let n_unique = pairs.len() / 2;
        let n_out = match n_unique.checked_mul(n_rest) {
            Some(n) => n,
            None => return rstsr_raise!(InvalidLayout, "{backend} index_put: winner write size overflows usize"),
        };
        if n_out == 0 {
            return Ok(());
        }
        scatter_launch(self, a, la, axis, &pairs, n_rest, value, lvalue, n_out)
    }
}

/// `take_along_axis`: broadcast-shaped output with an arbitrary injective
/// output layout; one thread per logical output, addressed through the output
/// strides and the (possibly clamped) source/index rest shapes.
impl<T, DA, DI> DeviceTakeAlongAxisAPI<T, DA, DI> for DeviceCuda
where
    DA: DimAPI,
    DI: DimAPI,
    Self: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
    T: CudaDType,
{
    fn take_along_axis(
        &self,
        c: &mut CudaBuffer<MaybeUninit<T>>,
        layout_c: &Layout<IxD>,
        a: &CudaBuffer<T>,
        la: &Layout<DA>,
        idx: &CudaBuffer<usize>,
        lidx: &Layout<DI>,
        axis: usize,
    ) -> Result<()> {
        let axis = rstsr_check_axis!(axis as isize, la.ndim())?;
        let la = la.to_dim::<IxD>()?;
        let lidx = lidx.to_dim::<IxD>()?;

        // Structural validation precedes bounds/guards; an empty output still
        // runs every structural and output-offset check below.
        let expected = take_along_axis_expected_shape(&la, &lidx, axis, "take_along_axis")?;
        let n = checked_shape_size(&expected, "take_along_axis", "output size")?;
        let got_shape: &[usize] = layout_c.shape().as_ref();
        if got_shape != expected.as_slice() {
            rstsr_raise!(
                InvalidLayout,
                "{backend} take_along_axis: output layout shape {:?} does not match the broadcast output shape {:?}",
                layout_c.shape(),
                expected
            )?;
        }
        layout_c.check_strides(false)?;
        check_layout_offset(c.len(), layout_c.offset(), "take_along_axis", "output")?;
        if n == 0 {
            return Ok(());
        }
        check_layout_bounds(&*c, layout_c, "take_along_axis", "output")?;
        check_layout_bounds(a, &la, "take_along_axis", "tensor")?;
        check_layout_bounds(idx, &lidx, "take_along_axis", "indices")?;
        crate::kernel::checked_grid(n)?;

        take_along_axis_launch(self, c, layout_c, a, &la, idx, &lidx, axis, n)
    }
}

/// `put_along_axis`: broadcasted destination writes with an arbitrary injective
/// destination layout; rest lines run in parallel and the axis is visited
/// serially in ascending order, so duplicate targets keep the last value.
impl<TC, TA, DA, DI> DevicePutAlongAxisAPI<TC, DA, DI, TA> for DeviceCuda
where
    DA: DimAPI,
    DI: DimAPI,
    Self: DeviceAPI<TC>
        + DeviceAPI<TA>
        + DeviceAPI<usize>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
    TC: CudaDType,
    TA: CudaDType + DTypeCastAPI<TC>,
{
    fn put_along_axis(
        &self,
        a: &mut CudaBuffer<TC>,
        la: &Layout<DA>,
        idx: &CudaBuffer<usize>,
        lidx: &Layout<DI>,
        values: &CudaBuffer<TA>,
        lvalues: &Layout<DI>,
        axis: usize,
    ) -> Result<()> {
        let axis = rstsr_check_axis!(axis as isize, la.ndim())?;
        let la = la.to_dim::<IxD>()?;
        let lidx = lidx.to_dim::<IxD>()?;
        let lvalues = lvalues.to_dim::<IxD>()?;

        // Writes require an injective, non-broadcasted destination; these checks
        // also run for an empty selection.
        rstsr_assert!(!la.is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
        la.check_strides(false)?;
        let what = format!("{backend} put_along_axis");
        check_rest_shapes(lidx.shape(), la.shape(), axis, &what)?;
        let got_values_shape: &[usize] = lvalues.shape().as_ref();
        let want_shape: &[usize] = lidx.shape().as_ref();
        if got_values_shape != want_shape {
            rstsr_raise!(
                InvalidLayout,
                "{backend} put_along_axis: values shape {:?} does not match the indices shape {:?} (values must be already broadcast)",
                lvalues.shape(),
                lidx.shape()
            )?;
        }
        let n_rest = index_put_rest_size(lidx.shape(), axis, &what)?;
        let n_axis = lidx.shape()[axis];
        let n_sel = match n_rest.checked_mul(n_axis) {
            Some(n) => n,
            None => return rstsr_raise!(InvalidLayout, "{backend} put_along_axis: selection size overflows usize"),
        };
        check_layout_offset(values.len(), lvalues.offset(), "put_along_axis", "value")?;
        if n_sel == 0 {
            return Ok(());
        }
        check_layout_bounds(values, &lvalues, "put_along_axis", "value")?;
        check_layout_bounds(&*a, &la, "put_along_axis", "destination")?;
        check_layout_bounds(idx, &lidx, "put_along_axis", "indices")?;
        crate::kernel::checked_grid(n_rest)?;
        let cast = crate::kernels_ops::cast_expr_c(TA::CNAME, TC::CNAME, "v[ovj]")?;

        put_along_axis_launch(self, a, &la, idx, &lidx, values, &lvalues, axis, n_rest, &cast)
    }
}

/// Fancy gather (`array_index`): `c[out] = a[src]` through the shared address
/// planner and descriptor-table kernel.
impl<T> DeviceArrayIndexAPI<T> for DeviceCuda
where
    Self: DeviceAPI<T>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
    T: CudaDType,
{
    fn array_index(
        &self,
        c: &mut CudaBuffer<MaybeUninit<T>>,
        lc: &Layout<IxD>,
        a: &CudaBuffer<T>,
        la: &Layout<IxD>,
        base_layout: &Layout<IxD>,
        indexers: &[ArrayAuxIndexer<'_, Self>],
        consec: usize,
        order: FlagOrder,
    ) -> Result<()> {
        let what = "array_index";
        let plan = build_fancy_plan(la, base_layout, indexers, consec, order, what)?;
        plan.check_out_shape(lc, &format!("{backend} {what}"))?;

        // Write-side structural checks: non-canonical offset/permutation is
        // allowed, overlap and broadcast-style zero strides on non-trivial
        // axes are not.
        lc.check_strides(false)?;
        check_layout_offset(c.len(), lc.offset(), what, "output")?;
        let n = plan.n_total;
        if n > 0 {
            check_layout_bounds(&*c, lc, what, "output")?;
            check_layout_bounds(a, la, what, "source")?;
            check_layout_bounds(a, base_layout, what, "source base")?;
        }

        // Empty broadcast: structural checks ran, but never touch the indexer
        // buffers (they may be empty even when their layouts are non-empty).
        if plan.n_bulk == 0 {
            return Ok(());
        }
        check_indexer_bounds(indexers, what)?;
        if plan.n_base == 0 || n == 0 {
            return Ok(());
        }

        let buffers: Vec<&CudaBuffer<usize>> = indexers.iter().map(|ix| ix.indices).collect();
        array_index_launch(self, c, lc, a, base_layout, &plan, &buffers)
    }
}

/// Fancy scatter (`array_index_assign`): base positions in parallel, broadcast
/// positions serial in device order, so duplicate destinations keep exact
/// last-write-wins semantics without atomics or a winner-ID table.
impl<TC, TA> DeviceArrayIndexAssignAPI<TC, TA> for DeviceCuda
where
    Self: DeviceAPI<TC>
        + DeviceAPI<TA>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
    TC: CudaDType,
    TA: CudaDType + DTypeCastAPI<TC>,
{
    fn array_index_assign(
        &self,
        a: &mut CudaBuffer<TC>,
        la: &Layout<IxD>,
        base_layout: &Layout<IxD>,
        indexers: &[ArrayAuxIndexer<'_, Self>],
        value: &CudaBuffer<TA>,
        lvalue: &Layout<IxD>,
        consec: usize,
        order: FlagOrder,
    ) -> Result<()> {
        let what = "array_index_assign";
        let plan = build_fancy_plan(la, base_layout, indexers, consec, order, what)?;
        plan.check_out_shape(lvalue, &format!("{backend} {what}"))?;

        rstsr_assert!(!la.is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
        la.check_strides(false)?;
        base_layout.check_strides(false)?;
        let n = plan.n_total;
        check_layout_offset(value.len(), lvalue.offset(), what, "value")?;
        if n > 0 {
            check_layout_bounds(value, lvalue, what, "value")?;
            check_layout_bounds(&*a, la, what, "destination")?;
            check_layout_bounds(&*a, base_layout, what, "destination base")?;
        }

        if plan.n_bulk == 0 {
            return Ok(());
        }
        check_indexer_bounds(indexers, what)?;
        if plan.n_base == 0 || n == 0 {
            return Ok(());
        }

        let buffers: Vec<&CudaBuffer<usize>> = indexers.iter().map(|ix| ix.indices).collect();
        array_index_assign_launch(self, a, base_layout, value, lvalue, &plan, &buffers)
    }
}

/// `nonzero`: count and coordinate fill in the device default order. The
/// capacity precondition is the count returned by [`Self::nonzero_count`].
impl<T, D> OpNonzeroAPI<T, D> for DeviceCuda
where
    D: DimAPI,
    T: CudaDType + CudaEqCmp,
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>,
{
    fn nonzero_count(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<usize> {
        let la = la.to_dim::<IxD>()?;
        check_buffer_bounds(a, &la, "nonzero_count")?;
        if la.size() == 0 {
            return Ok(0);
        }
        compaction::nonzero_count_device(self, a, &la)
    }

    fn nonzero_fill(
        &self,
        out: &mut [&mut CudaBuffer<MaybeUninit<usize>>],
        a: &CudaBuffer<T>,
        la: &Layout<D>,
    ) -> Result<()> {
        let la = la.to_dim::<IxD>()?;
        let rank = la.ndim();
        if out.len() != rank {
            rstsr_raise!(
                InvalidLayout,
                "{backend} nonzero_fill: expected {rank} coordinate buffers, got {}",
                out.len()
            )?;
        }
        let cap = out.first().map(|b| b.len());
        for (d, buf) in out.iter().enumerate() {
            if Some(buf.len()) != cap {
                rstsr_raise!(
                    InvalidLayout,
                    "{backend} nonzero_fill: coordinate buffer {d} has length {}, expected {}",
                    buf.len(),
                    cap.unwrap_or(0)
                )?;
            }
        }
        check_buffer_bounds(a, &la, "nonzero_fill")?;
        if rank == 0 || la.size() == 0 || out.iter().all(|buf| buf.is_empty()) {
            return Ok(());
        }
        compaction::nonzero_fill_device(self, out, a, &la)
    }
}

/// Boolean mask indexing: elementwise `mask_fill` and canonical-placement
/// `mask_select`. For `mask_select`, the caller guarantees the output capacity
/// is at least `count * B`; the host does not validate it, and a zero-count
/// call writes nothing even when `c` is shorter than `B` or empty. `mask_fill`
/// writes `a` in place.
impl<TA, DA, DM> DeviceMaskIndexAPI<TA, DA, DM> for DeviceCuda
where
    DA: DimAPI,
    DM: DimAPI,
    TA: CudaDType,
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<bool, Raw = CudaBuffer<bool>>
        + DeviceRawAPI<MaybeUninit<TA>, Raw = CudaBuffer<MaybeUninit<TA>>>,
{
    fn mask_select(
        &self,
        c: &mut CudaBuffer<MaybeUninit<TA>>,
        a: &CudaBuffer<TA>,
        la: &Layout<DA>,
        mask: &CudaBuffer<bool>,
        lm: &Layout<DM>,
    ) -> Result<()> {
        let (la, lm) = (la.to_dim::<IxD>()?, lm.to_dim::<IxD>()?);
        check_mask_axes(&la, &lm)?;
        check_buffer_bounds(a, &la, "mask_select")?;
        check_buffer_bounds(mask, &lm, "mask_select")?;
        let dm = lm.ndim();
        let bsize = mask_trailing_size(la.shape(), dm, "mask_select")?;
        // A zero trailing block or empty caller buffer can never be written.
        // A nonempty `c` shorter than one block is still valid when count == 0:
        // capacity is caller-guaranteed to be at least count * B, not checked here.
        if bsize == 0 || c.is_empty() {
            return Ok(());
        }
        let col_major = self.default_order() == ColMajor;
        if dm == 0 {
            return compaction::mask_select_device(self, c, a, &la, mask, &lm, 0, bsize, col_major);
        }
        if lm.size() == 0 {
            return Ok(());
        }
        compaction::mask_select_device(self, c, a, &la, mask, &lm, dm, bsize, col_major)
    }

    fn mask_fill(
        &self,
        a: &mut CudaBuffer<TA>,
        la: &Layout<DA>,
        mask: &CudaBuffer<bool>,
        lm: &Layout<DM>,
        value: TA,
    ) -> Result<()> {
        let (la, lm) = (la.to_dim::<IxD>()?, lm.to_dim::<IxD>()?);
        rstsr_assert!(!la.is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
        la.check_strides(false)?;
        check_mask_axes(&la, &lm)?;
        check_buffer_bounds(a, &la, "mask_fill")?;
        check_buffer_bounds(mask, &lm, "mask_fill")?;
        if la.size() == 0 || lm.size() == 0 {
            return Ok(());
        }
        // The kernel reads `mask` while writing `a`; raw/Cow callers can build
        // that alias even though the safe API cannot. The empty early return
        // above precedes this check, so zero-size buffers are never compared.
        if core::any::TypeId::of::<TA>() == core::any::TypeId::of::<bool>()
            && std::ptr::eq(a.device_ptr() as *const (), mask.device_ptr() as *const ())
        {
            rstsr_raise!(InvalidValue, "{backend} mask_fill: mask must not alias the destination tensor")?;
        }
        compaction::mask_fill_device(self, a, &la, mask, &lm, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rest-shape check is what stands between a wrong call and memory corruption, so its
    /// accept/reject boundary is pinned rather than inferred.
    #[test]
    fn rest_shapes_must_match_off_the_axis() {
        assert!(check_rest_shapes(&[4, 5, 6], &[4, 9, 6], 1, "t").is_ok());
        assert!(check_rest_shapes(&[4, 5, 6], &[4, 9, 7], 1, "t").is_err());
        assert!(check_rest_shapes(&[4, 5], &[4, 5, 6], 1, "t").is_err());
        // the axis itself may differ by any amount, including to zero
        assert!(check_rest_shapes(&[4, 0, 6], &[4, 9, 6], 1, "t").is_ok());
    }

    #[test]
    fn mask_axes_and_trailing_size_boundaries() {
        let la: Layout<IxD> = vec![3, 2, 4].new_contig(None, RowMajor);
        let lm_ok: Layout<IxD> = vec![3, 2].new_contig(None, RowMajor);
        assert!(check_mask_axes(&la, &lm_ok).is_ok());
        let lm_zero: Layout<IxD> = vec![0, 2].new_contig(None, RowMajor);
        assert!(check_mask_axes(&la, &lm_zero).is_ok());
        let lm_bad: Layout<IxD> = vec![3, 6].new_contig(None, RowMajor);
        let err = check_mask_axes(&la, &lm_bad).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::IndexError(_)), "got {err}");
        let lm_rank: Layout<IxD> = vec![3, 2, 4, 1].new_contig(None, RowMajor);
        assert!(matches!(check_mask_axes(&la, &lm_rank).unwrap_err().inner, RSTSRError::IndexError(_)));

        assert_eq!(mask_trailing_size(&[3, 2, 4], 0, "t").unwrap(), 24);
        assert_eq!(mask_trailing_size(&[3, 2, 4], 2, "t").unwrap(), 4);
        assert_eq!(mask_trailing_size(&[3, 2, 4], 3, "t").unwrap(), 1);
        assert_eq!(mask_trailing_size(&[], 0, "t").unwrap(), 1);
        let over = mask_trailing_size(&[usize::MAX, 2], 0, "t").unwrap_err();
        assert!(matches!(over.inner, RSTSRError::InvalidLayout(_)), "got {over}");
    }

    #[test]
    fn index_put_winner_pairs_keep_last_occurrence_sorted() {
        assert_eq!(index_put_winner_pairs(&[]), Vec::<usize>::new());
        // dest0 -> k4, dest1 -> k3, dest2 -> k2; emitted sorted by destination.
        assert_eq!(index_put_winner_pairs(&[2, 0, 2, 1, 0]), vec![0, 4, 1, 3, 2, 2]);
        assert_eq!(index_put_winner_pairs(&[5, 5, 5]), vec![5, 2]);
        assert_eq!(index_put_winner_pairs(&[1, 0]), vec![0, 1, 1, 0]);
        // The last duplicate wins even when source positions are out of order.
        assert_eq!(index_put_winner_pairs(&[4, 1, 4, 2, 1]), vec![1, 4, 2, 3, 4, 2]);
    }

    #[test]
    fn index_put_rest_size_boundaries() {
        assert_eq!(index_put_rest_size(&[2, 3, 4], 1, "t").unwrap(), 8);
        assert_eq!(index_put_rest_size(&[2, 3, 4], 0, "t").unwrap(), 12);
        assert_eq!(index_put_rest_size(&[2], 0, "t").unwrap(), 1);
        assert_eq!(index_put_rest_size(&[0, 3], 0, "t").unwrap(), 3);
        let over = index_put_rest_size(&[2, usize::MAX, usize::MAX], 0, "t").unwrap_err();
        assert!(matches!(over.inner, RSTSRError::InvalidLayout(_)), "got {over}");
    }

    #[test]
    fn take_along_axis_expected_shape_uses_broadcast_not_max() {
        let la = |shape: &[usize]| -> Layout<IxD> { shape.to_vec().new_contig(None, RowMajor) };
        let lidx = |shape: &[usize]| -> Layout<IxD> { shape.to_vec().new_contig(None, RowMajor) };

        // Axis extent always comes from indices, even if the tensor differs there.
        assert_eq!(take_along_axis_expected_shape(&la(&[2, 3]), &lidx(&[2, 5]), 1, "t").unwrap(), vec![2, 5]);
        // Non-axis: 0 with 1 broadcasts to 0 in either orientation; size 1 collapses.
        assert_eq!(take_along_axis_expected_shape(&la(&[0, 3]), &lidx(&[1, 2]), 1, "t").unwrap(), vec![0, 2]);
        assert_eq!(take_along_axis_expected_shape(&la(&[1, 3]), &lidx(&[0, 2]), 1, "t").unwrap(), vec![0, 2]);
        assert_eq!(take_along_axis_expected_shape(&la(&[2, 1, 3]), &lidx(&[2, 4, 1]), 2, "t").unwrap(), vec![2, 4, 1]);
        assert_eq!(take_along_axis_expected_shape(&la(&[2, 3]), &lidx(&[2, 1]), 1, "t").unwrap(), vec![2, 1]);
        assert_eq!(take_along_axis_expected_shape(&la(&[2, 3]), &lidx(&[1, 2]), 1, "t").unwrap(), vec![2, 2]);
        // 0 is not broadcast-compatible with a non-1 extent.
        let err = take_along_axis_expected_shape(&la(&[0, 3]), &lidx(&[2, 2]), 1, "take_along_axis").unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "got {err}");
        assert!(err.to_string().contains("shapes 0 and 2 along axis 0"), "got {err}");
        // The axis extent is always the indices extent, even when the tensor axis is empty.
        assert_eq!(take_along_axis_expected_shape(&la(&[2, 0]), &lidx(&[2, 2]), 1, "t").unwrap(), vec![2, 2]);
        // Rank mismatch.
        let err = take_along_axis_expected_shape(&la(&[2, 3]), &lidx(&[2, 3, 1]), 1, "take_along_axis").unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "got {err}");
        assert!(err.to_string().contains("rank mismatch 2 vs 3"), "got {err}");

        assert_eq!(checked_shape_size(&[2, 3, 4], "take_along_axis", "output size").unwrap(), 24);
        assert_eq!(checked_shape_size(&[], "take_along_axis", "output size").unwrap(), 1);
        assert_eq!(checked_shape_size(&[0, usize::MAX], "take_along_axis", "output size").unwrap(), 0);
        let over = checked_shape_size(&[usize::MAX, 2], "take_along_axis", "output size").unwrap_err();
        assert!(matches!(over.inner, RSTSRError::InvalidLayout(_)), "got {over}");
        assert!(over.to_string().contains("output size overflows usize"), "got {over}");
    }

    #[test]
    fn trait_impls_cover_generic_dims() {
        fn put<TC: CudaDType, TA: CudaDType + DTypeCastAPI<TC>>()
        where
            DeviceCuda: DeviceIndexPutAPI<TC, TA>,
        {
        }
        fn nonzero<T: CudaDType + CudaEqCmp, D: DimAPI>()
        where
            DeviceCuda: OpNonzeroAPI<T, D>,
        {
        }
        fn mask<T: CudaDType, DA: DimAPI, DM: DimAPI>()
        where
            DeviceCuda: DeviceMaskIndexAPI<T, DA, DM>,
        {
        }
        fn fancy<T: CudaDType>()
        where
            DeviceCuda: DeviceArrayIndexAPI<T>,
        {
        }
        fn fancy_assign<TC: CudaDType, TA: CudaDType + DTypeCastAPI<TC>>()
        where
            DeviceCuda: DeviceArrayIndexAssignAPI<TC, TA>,
        {
        }
        fn take_along<T: CudaDType, DA: DimAPI, DI: DimAPI>()
        where
            DeviceCuda: DeviceTakeAlongAxisAPI<T, DA, DI>,
        {
        }
        fn put_along<TC: CudaDType, TA: CudaDType + DTypeCastAPI<TC>, DA: DimAPI, DI: DimAPI>()
        where
            DeviceCuda: DevicePutAlongAxisAPI<TC, DA, DI, TA>,
        {
        }
        use num::complex::Complex;
        nonzero::<i32, IxD>();
        nonzero::<f64, Ix0>();
        nonzero::<bool, Ix2>();
        nonzero::<half::f16, IxD>();
        nonzero::<Complex<f64>, IxD>();
        mask::<f64, IxD, IxD>();
        mask::<f64, Ix0, Ix0>();
        mask::<Complex<f32>, Ix2, Ix1>();
        mask::<half::bf16, Ix3, Ix3>();
        fancy::<f64>();
        fancy::<bool>();
        fancy::<half::f16>();
        fancy::<Complex<f64>>();
        fancy_assign::<f64, i32>();
        fancy_assign::<f32, f64>();
        fancy_assign::<bool, i32>();
        fancy_assign::<Complex<f64>, Complex<f32>>();
        put::<f64, i32>();
        put::<f32, f64>();
        put::<bool, i32>();
        put::<i32, bool>();
        put::<Complex<f64>, Complex<f32>>();
        take_along::<f64, IxD, IxD>();
        take_along::<f32, Ix0, Ix0>();
        take_along::<bool, Ix2, Ix2>();
        take_along::<half::f16, IxD, IxD>();
        take_along::<Complex<f64>, Ix0, IxD>();
        put_along::<f64, i32, Ix0, Ix0>();
        put_along::<bool, i32, Ix2, Ix2>();
        put_along::<half::bf16, bool, IxD, IxD>();
        put_along::<Complex<f64>, Complex<f32>, Ix0, IxD>();
    }
}
