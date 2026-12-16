//! `index_select`, `index_put`, `nonzero`, `mask_select` and `mask_fill` on CUDA.
//!
//! ```text
//! index_select   c[..., k, ...] = a[..., indices[k], ...]
//! index_put      a[..., indices[k], ...] = v[..., k, ...]
//! nonzero        coordinates of every entry `!= 0`, in device default order
//! mask_select    compact the blocks selected by a boolean mask
//! mask_fill      store a scalar into every masked element
//! ```
//!
//! Both are one kernel (the `kernels::adv_index` module) because both are "one axis addressed
//! indirectly, everything else copied". What differs is the direction of the store and the checks
//! this module performs before launching.
//!
//! # Why the checks are on the host, and why they are not optional
//!
//! The trait hands us `indices` as a host slice, so the two properties that decide whether the
//! kernel is *safe* — every index in range, and (for the scatter) no index repeated — can be
//! established before a single thread runs:
//!
//! - **range**: an out-of-range index is an out-of-bounds read (select) or **write** (put), which
//!   on a GPU silently touches whatever the caching allocator put next door. There is no fault for
//!   it. The CPU raises `IndexError`; this raises before launching.
//! - **duplicates**: the CPU's `index_put` loops over `k` and writes, so a repeated index means
//!   *last write wins*. Threads have no order, so instead of a race that resolves differently on
//!   each run, duplicates are refused by name. `index_select` is exempt: gathering the same element
//!   twice is well defined.
//!
//! The duplicate check costs a sort of the index vector, `O(n log n)` on the host, once per call.
//! That is the same order as the H2D that uploads it and small next to any real scatter, but it is
//! a real cost and the reason `index_select` does not pay it.
//!
//! `nonzero` and the mask operations use the fixed-grid compaction kernels in
//! `kernels::compaction`; this module performs the host validation and handles
//! the 0-d mask shortcut. See the trait docs for the canonical output placement
//! of `mask_select` and the capacity precondition.
//!
//! # What is absent
//!
//! - `take_along_axis` / `put_along_axis`: the index buffer lives on the *device*, so the range
//!   check above would need a read-back on every call. Deferred until something needs it — the same
//!   rule that keeps `sort`/`unique` out.
//! - `array_index` / `array_index_assign`: the multi-axis fancy-indexing family is a separate
//!   increment (indexer tables and host-side address planning).

#![allow(clippy::type_complexity)]
use crate::backend::BACKEND_LOWER as backend;

use core::mem::MaybeUninit;

use crate::dtype::{CudaDType, CudaEqCmp};
use crate::kernels::adv_index::{gather_launch, scatter_launch, upload_indices};
use crate::kernels::compaction;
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
    let (_, upper) = layout.bounds_index()?;
    if upper > buf.len() {
        rstsr_raise!(
            InvalidLayout,
            "{backend} {what}: layout addresses up to index {upper}, but the buffer has {} elements",
            buf.len()
        )?;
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

/// `index_put`: writes in place, so duplicate indices are refused rather than raced.
impl<TC, TA> DeviceIndexPutAPI<TC, TA> for DeviceCuda
where
    Self: DeviceRawAPI<TC, Raw = CudaBuffer<TC>> + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>,
    TC: CudaDType,
    TA: CudaDType,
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
        let axis = rstsr_check_axis!(axis as isize, la.ndim())?;
        check_rest_shapes(lvalue.shape(), la.shape(), axis, "{backend} index_put")?;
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
        // The CPU writes sequentially over `k`, so a repeat means last-wins. Threads have no order.
        if indices.len() > 1 {
            let mut sorted = indices.to_vec();
            sorted.sort_unstable();
            if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
                rstsr_raise!(
                    InvalidValue,
                    "{backend} index_put: index {} appears more than once; the CPU resolves repeats as \
                     last-write-wins, which is not expressible without an ordering between threads. \
                     Deduplicate the indices, or use the CPU device.",
                    w[0]
                )?;
            }
        }

        let n = lvalue.size();
        if n == 0 {
            return Ok(());
        }
        let idx = upload_indices(self, indices)?;
        scatter_launch(self, a, la, axis, &idx, value, lvalue, n)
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
/// `mask_select`. The output capacity precondition is `count * B` for
/// `mask_select`; `mask_fill` writes `a` in place.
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
        // Necessary capacity check: a nonempty output holds at least one block.
        if !c.is_empty() && c.len() < bsize {
            rstsr_raise!(
                InvalidLayout,
                "{backend} mask_select: output buffer has {} elements, fewer than one trailing block ({bsize})",
                c.len()
            )?;
        }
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
    fn trait_impls_cover_generic_dims() {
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
    }
}
