//! `unique_*` on CUDA (and, through the shared sources, HIP).
//!
//! # Ordering and outputs
//!
//! CUDA/HIP orderable dtypes (`bool`, ten integer types through 64 bits, `f32`/`f64`, `f16`/`bf16`)
//! return unique values in ascending `ExtSortCmp` order with stable first-seen ties; NaNs are
//! distinct entries at the tail with their raw bits, and signed zeros merge keeping the first-seen
//! encoding. The complex pairs (`c32`/`c64`) return the CPU first-occurrence sequence over the
//! device default-order visit sequence (NaNs are distinct, signed zeros merge first-seen).
//! CPU-only `i128`/`u128` and custom `PartialEq` types have no CUDA/HIP `OpUniqueAPI` impl and are
//! compile-time absent here.
//! `indices` is the first-occurrence visit position of each unique entry; `inverse` maps every
//! input visit position to its unique slot and keeps the input shape; counts align with values.
//! The public wrappers derive `unique_counts`/`unique_inverse` from `unique_all`.
//!
//! # Route
//!
//! 1. Gather the logical visit order into a flat `[n]` key buffer with `copy_same_dtype` (one
//!    kernel; arbitrary valid layouts, broadcasts, 0-D and offset views are handled there).
//! 2. Stable argsort the keys with F25's public `OpArgSortAPI::argsort_axes`: the pair order is
//!    `(value, visit_position)`, so equal orderable groups are contiguous and tie-ordered by first
//!    occurrence.
//! 3. Run the dedicated unique flags/totals kernel (`kernels::unique`) on the fixed compaction
//!    grid, scan the block totals with the shared `compaction::scan_launch`, and read back only the
//!    `grid + 1` offsets words (`8 * (grid + 1)` bytes, at most 2056 bytes because `grid <= 256`)
//!    with one blocking sync on the execution stream.
//! 4. Validate `1 <= u <= n`; then preload and, for complex inputs, complete all precomputation
//!    before output guards are recorded:
//!    - Orderable: preload the emit kernel and write values/indices/counts and the visit-slot
//!      inverse directly into the caller outputs after their guards.
//!    - Complex: preload/run a prepass that writes only the `O(u)` first-occurrence visit positions
//!      (`first_pos`; no caller output is touched), run a second F25 argsort on `first_pos` to get
//!      the first-occurrence order, record `rank[old] = new` by reusing the `first_pos` buffer as
//!      `rank`, release the second-argsort `order`, and preload the final emit. After output
//!      guards, the final emit writes values/indices/counts at their final slots and writes the
//!      `O(n)` inverse directly in final first-occurrence slots (counts use the K1 upper bound; no
//!      pre-guard inverse write and no separate remap pass).
//!
//! Complex adds only `O(u)` prepass/second-argsort scratch (`first_pos` reused as `rank` plus the
//! released second-argsort `order`); `values_sorted`/`counts_sorted` are gone and there is no
//! complex `O(n)` scratch. The scan scratch (`keys`, `perm`, `flags`, `offsets`) and `rank` are
//! allocated before output guards and released stream-ordered after the final emit. All device
//! buffer allocations, kernel loads, the second argsort and the rank build occur before output
//! guards; no device buffer allocation or kernel load occurs after a guard is recorded.
//! Launch counts: orderable inputs use 5 device launches and complex inputs use 8 for both
//! `unique_values` and `unique_all`; complex `unique_values` therefore adds one launch over the
//! former 7-launch route, while complex `unique_all` keeps its former 8-launch count. The single
//! readback and host-sync count are unchanged.
//!
//! No host fallback, output-sized readback, host-computed unique result or atomics are used;
//! every launch runs on `self.stream()`. `n == 0` (including zero-size and huge-empty shapes)
//! validates structure/offset, truncates the outputs and returns without allocating scratch,
//! reading back, guarding or launching. `n == 1` runs the same pipeline.
//!
//! # Direct-call validation order and contracts
//!
//! 1. `to_dim::<IxD>`.
//! 2. Shape/stride structure and checked size (`n = 0` on any zero dim; otherwise product `<=
//!    isize::MAX`).
//! 3. For `n > 0`, `check_strides(true)` (broadcasts accepted, overlapping/non-representable
//!    rejected).
//! 4. Input offset (`> len` rejected, also for empty inputs).
//! 5. `n == 0`: truncate outputs to 0 and return `0`.
//! 6. For `n > 0`, output capacities `>= n` in the fixed order values, indices, inverse, counts.
//! 7. Input address bounds (`ValueOutOfRange` for a negative minimum, `InvalidLayout` for an extent
//!    outside `isize` or an upper bound beyond the buffer).
//! 8. Scratch allocation, launches, readback/`u` validation, complex precompute/kernel preload,
//!    output guards, direct emit, output ordering and truncation.
//!
//! Direct callers must provide non-aliasing buffers: no output may overlap the input or another
//! output. On success values/indices/counts are truncated to `u` and inverse to `n`; output
//! contents are unspecified on any error after readback (see *Guards and streams* for the
//! pre/post-guard split). The final direct-emit tail is asynchronous (like F25/F27): sync the
//! output stream before reading; the readback sync only covers the gather/sort/scan prefix.
//!
//! # Guards and streams
//!
//! Input ordering is helper-owned: `copy_same_dtype` records its input ordering before the
//! gather, and every later kernel reads exec-resident scratch. All device buffer allocations,
//! kernel loads, the complex prepass, second argsort and rank build happen before output guards
//! are recorded. Output guards are recorded only for `n > 0`, after the readback/`u` validation and
//! all precomputation/kernel loading, immediately before the first output write. Each written
//! output is ordered on the execution stream (`order_input`) before the direct emit, and
//! ordered back to its allocation stream (`order_output`) after its final write: orderable
//! outputs after emit; complex `values`/`indices`/`counts` and `inverse` all after the final
//! direct emit; `unique_values` only `values`. Host validation errors, readback failures, an
//! invalid readback `u`, and any allocation, kernel-load, prepass, second-argsort or rank failure
//! before output guards are recorded leave outputs unwritten, truncate nothing, and record no
//! guards; `n == 0` returns before any guard, launch or readback. Once an output guard is
//! recorded (after readback/`u` validation and precompute/preload, before the first output
//! write), a later failure — the final emit launch, output-guard recording, or output ordering —
//! may leave outputs unwritten or partially written, may already have recorded guards, and does
//! not truncate outputs; direct callers must treat output contents as unspecified on any error
//! after readback. Wrapper callers receive an error and no returned outputs.
//!
//! The call blocks only on its count readback. A pending producer on an input stream delays that
//! readback; a pending producer on a foreign output stream never blocks the call and only
//! delays that output stream when the caller later reads or synchronizes it. Wrapper outputs
//! and unique scratch are allocated on the execution stream; direct outputs are caller-owned
//! and may live on another stream. The call no longer holds scratch after enqueue; physical
//! release is backend-defined (a stream-local temporary cache may retain shared scratch and
//! metadata). The pre-guard-allocated final-source scratch is released only after the final
//! emit is enqueued. The final direct-emit tail may still be in flight on return; synchronize the
//! output's allocation stream (or the execution stream) before reading it.

#![allow(clippy::type_complexity)]

use core::mem::MaybeUninit;

use crate::backend::BACKEND_LOWER as backend;
use crate::buffer::CudaBuffer;
use crate::dtype::{is_complex_cname, CudaSortCmp};
use crate::kernel::{order_input, order_output};
use crate::kernels::compaction::{scan_launch, CompactionPlan};
use crate::kernels::unique::{
    unique_emit_launch, unique_emit_preload, unique_final_launch, unique_final_preload, unique_flags_launch,
    unique_prepass_launch, unique_rank_launch,
};
use crate::kernels_ops::copy_same_dtype;
use crate::prelude_dev::*;
use crate::sort_ops::{check_input_offset, check_input_range_fits, check_shape_meta};
use crate::transfer::d2h_full;

/// Host-validation ordering and kind checks shared by the pure unit tests.
fn validate_unique_layout(la: &Layout<IxD>, a_len: usize) -> Result<usize> {
    let shape = la.shape().clone();
    let stride = la.stride().clone();
    let n = check_shape_meta(&shape, &stride, "unique")?;
    if n > 0 {
        la.check_strides(true)?;
    }
    check_input_offset(a_len, la.offset(), "unique")?;
    Ok(n)
}

fn validate_unique_bounds(la: &Layout<IxD>, a_len: usize) -> Result<()> {
    let shape = la.shape().clone();
    let stride = la.stride().clone();
    check_input_range_fits(&shape, &stride, la.offset(), a_len, "unique")?;
    Ok(())
}

fn ensure_unique_output(got: usize, n: usize, label: &str) -> Result<()> {
    if got < n {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} unique: output {label} buffer length {got} is smaller than input size {n}"
        );
    }
    Ok(())
}

fn validate_unique_count(u: usize, n: usize) -> Result<usize> {
    if u == 0 || u > n {
        return rstsr_raise!(
            DeviceError,
            "{backend} unique: device returned unique count {u} for nonempty input of size {n}"
        );
    }
    Ok(u)
}

/// Nonempty unique route phases in issue order; `Readback` is the single host transfer.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UniquePhase {
    Gather,
    ArgsortKeys,
    Flags,
    Scan,
    Readback,
    Prepass,
    ArgsortFirstPos,
    Rank,
    Emit,
}

/// Host plan for a unique call: fixed compaction geometry plus the route phase list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UniquePlan {
    pub n: usize,
    pub grid: usize,
    pub chunk: usize,
    pub readback_words: usize,
    pub complex: bool,
}

impl UniquePlan {
    pub(crate) fn new(n: usize, complex: bool) -> Self {
        let plan = CompactionPlan::new(n);
        Self { n, grid: plan.grid, chunk: plan.chunk, readback_words: if n == 0 { 0 } else { plan.grid + 1 }, complex }
    }

    pub(crate) fn compaction(&self) -> CompactionPlan {
        CompactionPlan { n: self.n, grid: self.grid, chunk: self.chunk }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn phases(&self) -> &'static [UniquePhase] {
        if self.n == 0 {
            return &[];
        }
        const ORDERABLE: [UniquePhase; 6] = [
            UniquePhase::Gather,
            UniquePhase::ArgsortKeys,
            UniquePhase::Flags,
            UniquePhase::Scan,
            UniquePhase::Readback,
            UniquePhase::Emit,
        ];
        const COMPLEX: [UniquePhase; 9] = [
            UniquePhase::Gather,
            UniquePhase::ArgsortKeys,
            UniquePhase::Flags,
            UniquePhase::Scan,
            UniquePhase::Readback,
            UniquePhase::Prepass,
            UniquePhase::ArgsortFirstPos,
            UniquePhase::Rank,
            UniquePhase::Emit,
        ];
        if self.complex {
            &COMPLEX
        } else {
            &ORDERABLE
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn launch_count(&self) -> usize {
        self.phases().iter().filter(|phase| **phase != UniquePhase::Readback).count()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn readback_bytes(&self) -> usize {
        self.readback_words * core::mem::size_of::<usize>()
    }
}

struct UniqueScratch<T> {
    keys: CudaBuffer<T>,
    perm_st: Storage<DataOwned<CudaBuffer<usize>>, usize, DeviceCuda>,
    flags: CudaBuffer<u8>,
    offsets: CudaBuffer<usize>,
    plan: CompactionPlan,
    u: usize,
}

impl<T> UniqueScratch<T> {
    fn perm(&self) -> &CudaBuffer<usize> {
        self.perm_st.raw()
    }
}

fn unique_scan<T>(
    device: &DeviceCuda,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    plan: UniquePlan,
) -> Result<UniqueScratch<T>>
where
    T: CudaSortCmp,
    DeviceCuda: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + OpArgSortAPI<T, IxD>
        + OpArgSortAPI<usize, IxD>,
{
    let n = plan.n;
    let exec = device.stream();
    let keys_layout = vec![n].new_contig(None, device.default_order());
    let mut keys = CudaBuffer::<T>::new_f(exec, n)?;
    copy_same_dtype(device, &mut keys, &keys_layout, a, la)?;
    let (perm_st, _) = <DeviceCuda as OpArgSortAPI<T, IxD>>::argsort_axes(device, &keys, &keys_layout, 0, false, true)?;

    let flags = CudaBuffer::<u8>::new_f(exec, n)?;
    let totals = CudaBuffer::<usize>::new_f(exec, plan.grid)?;
    let offsets = CudaBuffer::<usize>::new_f(exec, plan.readback_words)?;
    let compaction = plan.compaction();
    unique_flags_launch(device, &keys, perm_st.raw(), &flags, &totals, compaction)?;
    scan_launch(device, &totals, &offsets, compaction.grid)?;
    let host_offsets = d2h_full(&offsets)?;
    drop(totals);
    if host_offsets.len() != plan.readback_words {
        return rstsr_raise!(
            DeviceError,
            "{backend} unique: readback returned {} offsets, expected {}",
            host_offsets.len(),
            plan.readback_words
        );
    }
    let u = validate_unique_count(host_offsets[compaction.grid], n)?;
    Ok(UniqueScratch { keys, perm_st, flags, offsets, plan: compaction, u })
}

fn unique_values_device<T>(
    device: &DeviceCuda,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    values: &mut CudaBuffer<MaybeUninit<T>>,
    n: usize,
) -> Result<usize>
where
    T: CudaSortCmp,
    DeviceCuda: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + OpArgSortAPI<T, IxD>
        + OpArgSortAPI<usize, IxD>,
{
    let exec = device.stream();
    let complex = is_complex_cname(T::CNAME);
    let route = UniquePlan::new(n, complex);
    let sc = unique_scan(device, a, la, route)?;
    let u = sc.u;
    let perm = sc.perm();

    if complex {
        let first_pos = CudaBuffer::<usize>::new_f(exec, u)?;
        unique_prepass_launch(device, perm, &sc.flags, &sc.offsets, sc.plan, &first_pos)?;
        let u_layout = vec![u].new_contig(None, device.default_order());
        let (order_st, _) =
            <DeviceCuda as OpArgSortAPI<usize, IxD>>::argsort_axes(device, &first_pos, &u_layout, 0, false, true)?;
        let rank = first_pos;
        unique_rank_launch(device, order_st.raw(), &rank, u)?;
        drop(order_st);
        let final_kernel = unique_final_preload::<T>(device)?;
        let _gv = order_input(&*values, exec)?;
        unique_final_launch(
            device,
            &final_kernel,
            &sc.keys,
            perm,
            &sc.flags,
            &sc.offsets,
            &rank,
            sc.plan,
            &*values,
            None,
            None,
            None,
        )?;
        let _go = order_output(&*values, exec)?;
        values.truncate(u);
    } else {
        let emit_kernel = unique_emit_preload::<T>(device)?;
        let _gv = order_input(&*values, exec)?;
        unique_emit_launch(
            device,
            &emit_kernel,
            &sc.keys,
            perm,
            &sc.flags,
            &sc.offsets,
            sc.plan,
            &*values,
            None,
            None,
            None,
        )?;
        let _go = order_output(&*values, exec)?;
        values.truncate(u);
    }
    drop(sc);
    Ok(u)
}

#[allow(clippy::too_many_arguments)]
fn unique_all_device<T>(
    device: &DeviceCuda,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    values: &mut CudaBuffer<MaybeUninit<T>>,
    indices: &mut CudaBuffer<MaybeUninit<usize>>,
    inverse: &mut CudaBuffer<MaybeUninit<usize>>,
    counts: &mut CudaBuffer<MaybeUninit<usize>>,
    n: usize,
) -> Result<usize>
where
    T: CudaSortCmp,
    DeviceCuda: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + OpArgSortAPI<T, IxD>
        + OpArgSortAPI<usize, IxD>,
{
    let exec = device.stream();
    let complex = is_complex_cname(T::CNAME);
    let route = UniquePlan::new(n, complex);
    let sc = unique_scan(device, a, la, route)?;
    let u = sc.u;
    let perm = sc.perm();

    if complex {
        let first_pos = CudaBuffer::<usize>::new_f(exec, u)?;
        unique_prepass_launch(device, perm, &sc.flags, &sc.offsets, sc.plan, &first_pos)?;
        let u_layout = vec![u].new_contig(None, device.default_order());
        let (order_st, _) =
            <DeviceCuda as OpArgSortAPI<usize, IxD>>::argsort_axes(device, &first_pos, &u_layout, 0, false, true)?;
        let rank = first_pos;
        unique_rank_launch(device, order_st.raw(), &rank, u)?;
        drop(order_st);
        let final_kernel = unique_final_preload::<T>(device)?;
        let _gv = order_input(&*values, exec)?;
        let _gi = order_input(&*indices, exec)?;
        let _ginv = order_input(&*inverse, exec)?;
        let _gc = order_input(&*counts, exec)?;
        unique_final_launch(
            device,
            &final_kernel,
            &sc.keys,
            perm,
            &sc.flags,
            &sc.offsets,
            &rank,
            sc.plan,
            &*values,
            Some(&*indices),
            Some(&*counts),
            Some(&*inverse),
        )?;
        let _go_v = order_output(&*values, exec)?;
        let _go_i = order_output(&*indices, exec)?;
        let _go_inv = order_output(&*inverse, exec)?;
        let _go_c = order_output(&*counts, exec)?;
        values.truncate(u);
        indices.truncate(u);
        counts.truncate(u);
        inverse.truncate(n);
    } else {
        let emit_kernel = unique_emit_preload::<T>(device)?;
        let _gv = order_input(&*values, exec)?;
        let _gi = order_input(&*indices, exec)?;
        let _ginv = order_input(&*inverse, exec)?;
        let _gc = order_input(&*counts, exec)?;
        unique_emit_launch(
            device,
            &emit_kernel,
            &sc.keys,
            perm,
            &sc.flags,
            &sc.offsets,
            sc.plan,
            &*values,
            Some(&*indices),
            Some(&*counts),
            Some(&*inverse),
        )?;
        let _go_v = order_output(&*values, exec)?;
        let _go_i = order_output(&*indices, exec)?;
        let _go_inv = order_output(&*inverse, exec)?;
        let _go_c = order_output(&*counts, exec)?;
        values.truncate(u);
        indices.truncate(u);
        counts.truncate(u);
        inverse.truncate(n);
    }
    drop(sc);
    Ok(u)
}

impl<T, D> OpUniqueAPI<T, D> for DeviceCuda
where
    D: DimAPI,
    T: CudaSortCmp,
    Self: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>
        + OpArgSortAPI<T, IxD>
        + OpArgSortAPI<usize, IxD>,
{
    fn unique_values(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        values: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
    ) -> Result<usize> {
        let la = la.to_dim::<IxD>()?;
        let n = validate_unique_layout(&la, a.len())?;
        if n == 0 {
            values.truncate(0);
            return Ok(0);
        }
        ensure_unique_output(values.len(), n, "values")?;
        validate_unique_bounds(&la, a.len())?;
        unique_values_device(self, a, &la, values, n)
    }

    fn unique_all(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        values: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
        indices: &mut <Self as DeviceRawAPI<MaybeUninit<usize>>>::Raw,
        inverse: &mut <Self as DeviceRawAPI<MaybeUninit<usize>>>::Raw,
        counts: &mut <Self as DeviceRawAPI<MaybeUninit<usize>>>::Raw,
    ) -> Result<usize> {
        let la = la.to_dim::<IxD>()?;
        let n = validate_unique_layout(&la, a.len())?;
        if n == 0 {
            values.truncate(0);
            indices.truncate(0);
            inverse.truncate(0);
            counts.truncate(0);
            return Ok(0);
        }
        ensure_unique_output(values.len(), n, "values")?;
        ensure_unique_output(indices.len(), n, "indices")?;
        ensure_unique_output(inverse.len(), n, "inverse")?;
        ensure_unique_output(counts.len(), n, "counts")?;
        validate_unique_bounds(&la, a.len())?;
        unique_all_device(self, a, &la, values, indices, inverse, counts, n)
    }
}

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;

    use num::Complex;
    use rstsr_dtype_traits::ExtSortCmp;

    use crate::prelude_dev::FlagOrder;

    use super::*;

    fn layout(shape: &[usize], stride: &[isize], offset: usize) -> Layout<IxD> {
        unsafe { Layout::new_unchecked(shape.to_vec(), stride.to_vec(), offset) }
    }

    fn layout_err(err: &Error) -> bool {
        matches!(err.inner, RSTSRError::InvalidLayout(_))
    }

    fn out_of_range(err: &Error) -> bool {
        matches!(err.inner, RSTSRError::ValueOutOfRange(_))
    }

    fn device_err(err: &Error) -> bool {
        matches!(err.inner, RSTSRError::DeviceError(_))
    }

    fn unique_prefix() -> String {
        format!("{} unique:", crate::backend::BACKEND_LOWER)
    }

    #[test]
    fn layout_validation_order_kinds_and_offsets() {
        // structure first: rank mismatch and size overflow
        let bad = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1], 0) };
        assert!(layout_err(&validate_unique_layout(&bad, 8).unwrap_err()));
        let huge = layout(&[usize::MAX, 2], &[2, 1], 0);
        assert!(layout_err(&validate_unique_layout(&huge, 8).unwrap_err()));
        // zero dims short-circuit the product and skip stride checks
        let empty = layout(&[usize::MAX, 2, 0], &[0, 0, 0], 0);
        assert_eq!(validate_unique_layout(&empty, 0).unwrap(), 0);
        // overlap is rejected for nonempty layouts; broadcast stride 0 is accepted
        let overlap = layout(&[2, 3], &[1, 1], 0);
        assert!(layout_err(&validate_unique_layout(&overlap, 6).unwrap_err()));
        let broadcast = layout(&[2, 3], &[0, 1], 0);
        assert_eq!(validate_unique_layout(&broadcast, 3).unwrap(), 6);
        // offset is checked even for empty inputs
        let empty_off = layout(&[0, 2], &[1, 1], 1);
        assert!(layout_err(&validate_unique_layout(&empty_off, 0).unwrap_err()));
        assert_eq!(validate_unique_layout(&layout(&[], &[], 0), 1).unwrap(), 1);
        assert_eq!(validate_unique_layout(&layout(&[2, 3], &[3, 1], 0), 6).unwrap(), 6);
    }

    #[test]
    fn bounded_input_checks_keep_shared_kinds() {
        let la = layout(&[2, 3], &[-1, 3], 5);
        assert!(validate_unique_bounds(&la, 12).is_ok());
        let err = validate_unique_bounds(&la, 11).unwrap_err();
        assert!(layout_err(&err));
        assert!(format!("{err:?}").contains(&unique_prefix()), "{err:?}");
        let neg = layout(&[2], &[-1], 0);
        let err = validate_unique_bounds(&neg, 2).unwrap_err();
        assert!(out_of_range(&err));
        assert!(!format!("{err:?}").contains(&unique_prefix()), "{err:?}");
        let overflow = layout(&[2, 2], &[isize::MAX, isize::MAX], 1);
        assert!(layout_err(&validate_unique_bounds(&overflow, 8).unwrap_err()));
        let broadcast = layout(&[2, 3], &[0, 0], 7);
        assert!(validate_unique_bounds(&broadcast, 8).is_ok());
        assert!(layout_err(&validate_unique_bounds(&broadcast, 7).unwrap_err()));
    }

    #[test]
    fn output_capacity_errors_name_the_buffer_and_input_size() {
        let msg = |got, n, label| format!("{:?}", ensure_unique_output(got, n, label).unwrap_err());
        let err = ensure_unique_output(4, 5, "values").unwrap_err();
        assert!(layout_err(&err));
        assert!(msg(4, 5, "values").contains("output values buffer length 4 is smaller than input size 5"));
        assert!(msg(4, 5, "values").contains(&unique_prefix()));
        assert!(msg(4, 5, "indices").contains("output indices buffer length 4"));
        assert!(msg(4, 5, "inverse").contains("output inverse buffer length 4"));
        assert!(msg(4, 5, "counts").contains("output counts buffer length 4"));
        assert!(ensure_unique_output(5, 5, "values").is_ok());
        assert!(ensure_unique_output(9, 5, "values").is_ok());
    }

    #[test]
    fn readback_count_validation() {
        // u == n is valid for every n > 0 (all-unique), including non-trivial and huge sizes.
        for (u, n) in [(1usize, 1usize), (1, 5), (5, 5), (2, 2), (513, 513), (1025, 1025), (1_048_577, 1_048_577)] {
            assert_eq!(validate_unique_count(u, n).unwrap(), u, "u==n must be accepted ({u}, {n})");
        }
        assert_eq!(validate_unique_count(7, 9).unwrap(), 7);
        for (u, n) in [(0usize, 5usize), (6, 5), (usize::MAX, 5), (2, 1)] {
            let err = validate_unique_count(u, n).unwrap_err();
            assert!(device_err(&err), "{err:?}");
            let msg = format!("{err:?}");
            assert!(msg.contains(&format!("device returned unique count {u} for nonempty input of size {n}")));
            assert!(msg.contains(&unique_prefix()));
        }
    }

    #[test]
    fn compaction_plan_boundaries_for_unique() {
        let expect = [
            (0usize, 0usize, 0usize),
            (1, 1, 1),
            (2, 1, 2),
            (255, 1, 255),
            (256, 1, 256),
            (257, 2, 129),
            (511, 2, 256),
            (512, 2, 256),
            (513, 3, 171),
            (1024, 4, 256),
            (1025, 5, 205),
            (65_535, 256, 256),
            (65_536, 256, 256),
            (65_537, 256, 257),
            (1_048_577, 256, 4097),
        ];
        for (n, grid, chunk) in expect {
            let p = CompactionPlan::new(n);
            assert_eq!((p.n, p.grid, p.chunk), (n, grid, chunk), "n={n}");
            assert!(p.grid <= crate::kernels::compaction::MAX_BLOCKS);
            if n > 0 {
                assert!(grid * chunk >= n, "coverage at n={n}");
                let mut covered = 0;
                for b in 0..p.grid {
                    let (s, e) = p.block_range(b);
                    assert!(s < e && e <= n, "block {b} of {n}");
                    covered += e - s;
                }
                assert_eq!(covered, n, "blocks cover n={n}");
            }
        }
        // The second argsort and rank use CompactionPlan::new(u); u == n is a valid all-unique
        // boundary and must map to the same fixed-grid plan.
        for n in [1usize, 2, 255, 256, 257, 511, 512, 513, 1024, 1025, 65_535, 65_536, 65_537, 1_048_577] {
            let plan_n = CompactionPlan::new(n);
            let plan_all_unique = CompactionPlan::new(n);
            assert_eq!(plan_n, plan_all_unique);
            assert!(plan_n.grid <= crate::kernels::compaction::MAX_BLOCKS);
            assert!(plan_n.chunk == n.div_ceil(plan_n.grid));
        }
    }

    fn assert_unique_impl<T, D>()
    where
        T: CudaSortCmp,
        D: DimAPI,
        DeviceCuda: OpUniqueAPI<T, D>,
    {
    }

    #[test]
    fn unique_api_impl_covers_seventeen_dtypes_and_static_layouts() {
        macro_rules! check {
            ($($t:ty),* $(,)?) => {
                $(
                    {
                        assert_unique_impl::<$t, Ix1>();
                        assert_unique_impl::<$t, Ix2>();
                        assert_unique_impl::<$t, IxD>();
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
            half::f16,
            half::bf16,
            Complex<f32>,
            Complex<f64>,
        );
    }

    fn host_same_value<T: ExtSortCmp>(a: &T, b: &T) -> bool {
        !a.ext_is_nan() && !b.ext_is_nan() && a.ext_total_cmp(b) == Ordering::Equal
    }

    /// Kernel first-position predicate (`j == 0 || NaN || cmp3(prev, key) != 0`), mirrored.
    fn host_new_flag<T: ExtSortCmp>(prev: &T, key: &T) -> bool {
        key.ext_is_nan() || prev.ext_is_nan() || prev.ext_total_cmp(key) != Ordering::Equal
    }

    /// Kernel K1 upper bound (group size, or 1 for a NaN-bearing key), mirrored.
    fn host_upper_bound<T: ExtSortCmp>(keys: &[T], j: usize) -> usize {
        let key = &keys[j];
        if key.ext_is_nan() {
            return 1;
        }
        let mut lo = j + 1;
        let mut hi = keys.len();
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if keys[mid].ext_total_cmp(key) != Ordering::Greater {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo - j
    }

    trait HostBits {
        fn host_bits(&self) -> Vec<u64>;
    }

    macro_rules! host_bits_int {
        ($($t:ty),* $(,)?) => {
            $(impl HostBits for $t {
                fn host_bits(&self) -> Vec<u64> {
                    vec![*self as u64]
                }
            })*
        };
    }
    host_bits_int!(bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

    impl HostBits for f32 {
        fn host_bits(&self) -> Vec<u64> {
            vec![self.to_bits() as u64]
        }
    }
    impl HostBits for f64 {
        fn host_bits(&self) -> Vec<u64> {
            vec![self.to_bits()]
        }
    }
    impl HostBits for half::f16 {
        fn host_bits(&self) -> Vec<u64> {
            vec![self.to_bits() as u64]
        }
    }
    impl HostBits for half::bf16 {
        fn host_bits(&self) -> Vec<u64> {
            vec![self.to_bits() as u64]
        }
    }
    impl HostBits for Complex<f32> {
        fn host_bits(&self) -> Vec<u64> {
            vec![self.re.to_bits() as u64, self.im.to_bits() as u64]
        }
    }
    impl HostBits for Complex<f64> {
        fn host_bits(&self) -> Vec<u64> {
            vec![self.re.to_bits(), self.im.to_bits()]
        }
    }

    fn host_bits_slice<T: HostBits>(xs: &[T]) -> Vec<u64> {
        xs.iter().flat_map(HostBits::host_bits).collect()
    }

    /// Flatten a row-major logical matrix into the visit sequence of `order`.
    fn host_visit_2d<T: Clone>(logical: &[T], rows: usize, cols: usize, order: FlagOrder) -> Vec<T> {
        assert_eq!(logical.len(), rows * cols, "fixture shape");
        match order {
            FlagOrder::RowMajor => logical.to_vec(),
            FlagOrder::ColMajor => {
                let mut out = Vec::with_capacity(logical.len());
                for c in 0..cols {
                    for r in 0..rows {
                        out.push(logical[r * cols + c].clone());
                    }
                }
                out
            },
        }
    }

    /// Check `host_new_flag`/`host_upper_bound` against group scans on sorted keys.
    fn assert_predicate_and_upper_bound<T: ExtSortCmp>(keys: &[T], label: &str) {
        assert!(!keys.is_empty(), "{label}: empty keys");
        for (j, key) in keys.iter().enumerate() {
            let mut end = j + 1;
            while end < keys.len() && host_same_value(key, &keys[end]) {
                end += 1;
            }
            let remaining = end - j;
            if key.ext_is_nan() {
                assert_eq!(remaining, 1, "{label}: NaN group must be singleton at {j}");
                assert_eq!(host_upper_bound(keys, j), 1, "{label}: NaN upper bound at {j}");
            } else {
                assert_eq!(host_upper_bound(keys, j), remaining, "{label}: upper bound at {j}");
            }
            if j > 0 {
                assert_eq!(
                    host_new_flag(&keys[j - 1], key),
                    !host_same_value(&keys[j - 1], key),
                    "{label}: new-flag predicate at {j}"
                );
            }
        }
    }

    /// Orderable route: stable pair order, new-flag slots, first-seen value/index, K1 counts and
    /// inverse, for both default-order visit sequences.
    fn check_orderable_host<T: ExtSortCmp + Clone + core::fmt::Debug + HostBits>(
        logical: &[T],
        rows: usize,
        cols: usize,
        label: &str,
    ) {
        let n = logical.len();
        for order in [FlagOrder::RowMajor, FlagOrder::ColMajor] {
            let visit = host_visit_2d(logical, rows, cols, order);
            let (values, first_pos, counts, inverse, perm) = host_flags_and_emit(&visit);
            let mut want_perm: Vec<usize> = (0..n).collect();
            want_perm.sort_by(|&a, &b| visit[a].ext_total_cmp(&visit[b]).then(a.cmp(&b)));
            let keys: Vec<T> = want_perm.iter().map(|&i| visit[i].clone()).collect();
            assert_eq!(perm, want_perm, "{label} {order:?}: stable pair order");
            assert_predicate_and_upper_bound(&keys, &format!("{label} {order:?}"));
            let mut want_values = Vec::new();
            let mut want_first = Vec::new();
            let mut want_counts = Vec::new();
            let mut want_inverse = vec![0usize; n];
            let mut next_slot = 0usize;
            for j in 0..n {
                if j == 0 || host_new_flag(&keys[j - 1], &keys[j]) {
                    want_values.push(keys[j].clone());
                    want_first.push(want_perm[j]);
                    let mut end = j + 1;
                    while end < n && host_same_value(&keys[j], &keys[end]) {
                        end += 1;
                    }
                    want_counts.push(end - j);
                    want_inverse[want_perm[j]] = next_slot;
                    next_slot += 1;
                } else {
                    want_inverse[want_perm[j]] = next_slot - 1;
                }
            }
            assert_eq!(values.len(), next_slot, "{label} {order:?}: unique slot count");
            assert_eq!(
                host_bits_slice(&values),
                host_bits_slice(&want_values),
                "{label} {order:?}: first-seen value bits"
            );
            assert_eq!(first_pos, want_first, "{label} {order:?}: first positions");
            assert_eq!(counts, want_counts, "{label} {order:?}: K1 counts");
            assert_eq!(inverse, want_inverse, "{label} {order:?}: visit-slot inverse");
            assert_eq!(counts.iter().sum::<usize>(), n, "{label} {order:?}: count sum");
            let mut seen = vec![false; n];
            for &p in &first_pos {
                assert!(p < n && !seen[p], "{label} {order:?}: first positions are distinct");
                seen[p] = true;
            }
        }
    }

    /// Complex route: prepass first positions, second argsort, rank reuse and the direct final
    /// emit must match the CPU first-occurrence contract for both visit orders.
    fn check_complex_host<T: ExtSortCmp + Clone + core::fmt::Debug + HostBits>(
        logical: &[T],
        rows: usize,
        cols: usize,
        label: &str,
    ) {
        let n = logical.len();
        for order in [FlagOrder::RowMajor, FlagOrder::ColMajor] {
            let visit = host_visit_2d(logical, rows, cols, order);
            let keys = host_sorted_keys(&visit);
            assert_predicate_and_upper_bound(&keys, &format!("{label} {order:?}"));
            let (values, indices, counts, inverse, rank, first_pos, order_slots) = host_complex_route(&visit);
            let u = values.len();
            assert_eq!(counts.iter().sum::<usize>(), n, "{label} {order:?}: sorted count sum");
            let (want_values, want_indices, want_counts, want_inverse) = host_naive_first_occurrence(&visit);
            assert_eq!(u, want_values.len(), "{label} {order:?}: u vs first-occurrence count");
            assert_eq!(
                host_bits_slice(&values),
                host_bits_slice(&want_values),
                "{label} {order:?}: first-occurrence value bits"
            );
            assert_eq!(indices, want_indices, "{label} {order:?}: first-occurrence indices");
            assert_eq!(counts, want_counts, "{label} {order:?}: first-occurrence counts");
            assert_eq!(inverse, want_inverse, "{label} {order:?}: direct final inverse");
            let mut expected_order: Vec<usize> = (0..u).collect();
            expected_order.sort_by_key(|&slot| first_pos[slot]);
            assert_eq!(order_slots, expected_order, "{label} {order:?}: second argsort order");
            for (r, &old) in order_slots.iter().enumerate() {
                assert_eq!(rank[old], r, "{label} {order:?}: rank inverse of order");
            }
            let mut seen = vec![false; u];
            for &r in &rank {
                assert!(r < u && !seen[r], "{label} {order:?}: rank must be a permutation");
                seen[r] = true;
            }
        }
    }

    fn host_sorted_keys<T: ExtSortCmp + Clone>(input: &[T]) -> Vec<T> {
        let mut perm: Vec<usize> = (0..input.len()).collect();
        perm.sort_by(|&i, &j| input[i].ext_total_cmp(&input[j]).then(i.cmp(&j)));
        perm.iter().map(|&i| input[i].clone()).collect()
    }

    /// Host mirror of the complex route: prepass `first_pos` in sorted-slot order, second argsort,
    /// rank reuse, then the direct final emit (values/indices/counts at `rank[slot]`, inverse
    /// directly at `inverse[perm[j]] = rank[slot]`).
    fn host_complex_route<T: ExtSortCmp + Clone>(
        input: &[T],
    ) -> (Vec<T>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
        let n = input.len();
        if n == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        let mut perm: Vec<usize> = (0..n).collect();
        perm.sort_by(|&i, &j| input[i].ext_total_cmp(&input[j]).then(i.cmp(&j)));
        let keys: Vec<T> = perm.iter().map(|&i| input[i].clone()).collect();
        let mut flags = vec![0usize; n];
        for j in 0..n {
            if j == 0 || host_new_flag(&keys[j - 1], &keys[j]) {
                flags[j] = 1;
            }
        }
        // Prepass: first_pos[old_slot] = perm[j] for every new flag.
        let mut first_pos = Vec::new();
        for j in 0..n {
            if flags[j] == 1 {
                first_pos.push(perm[j]);
            }
        }
        let u = first_pos.len();
        let mut order: Vec<usize> = (0..u).collect();
        order.sort_by_key(|&slot| first_pos[slot]);
        let mut rank = vec![0usize; u];
        for (r, &old) in order.iter().enumerate() {
            rank[old] = r;
        }
        // Direct final emit over stored flags/offsets/rank.
        let mut values = vec![keys[0].clone(); u];
        let mut indices = vec![0usize; u];
        let mut counts = vec![0usize; u];
        let mut inverse = vec![0usize; n];
        let mut slot = 0usize;
        for j in 0..n {
            let old = if flags[j] == 1 { slot } else { slot - 1 };
            let r = rank[old];
            inverse[perm[j]] = r;
            if flags[j] == 1 {
                values[r] = keys[j].clone();
                indices[r] = perm[j];
                counts[r] = host_upper_bound(&keys, j);
                slot += 1;
            }
        }
        (values, indices, counts, inverse, rank, first_pos, order)
    }

    fn host_naive_first_occurrence<T: ExtSortCmp>(input: &[T]) -> (Vec<T>, Vec<usize>, Vec<usize>, Vec<usize>) {
        let mut values: Vec<T> = Vec::new();
        let mut indices = Vec::new();
        let mut counts = Vec::new();
        let mut inverse = Vec::with_capacity(input.len());
        for (pos, x) in input.iter().enumerate() {
            if let Some(slot) = values.iter().position(|v| host_same_value(v, x)) {
                counts[slot] += 1;
                inverse.push(slot);
            } else {
                values.push(x.clone());
                indices.push(pos);
                counts.push(1);
                inverse.push(values.len() - 1);
            }
        }
        (values, indices, counts, inverse)
    }

    fn host_flags_and_emit<T: ExtSortCmp + Clone>(
        input: &[T],
    ) -> (Vec<T>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
        // F25 pair order: compare by ext_total_cmp, ties by visit position.
        let mut perm: Vec<usize> = (0..input.len()).collect();
        perm.sort_by(|&i, &j| input[i].ext_total_cmp(&input[j]).then(i.cmp(&j)));
        let keys: Vec<T> = perm.iter().map(|&i| input[i].clone()).collect();
        let mut flags = vec![0usize; input.len()];
        for j in 0..input.len() {
            if j == 0 || host_new_flag(&keys[j - 1], &keys[j]) {
                flags[j] = 1;
            }
        }
        let mut values = Vec::new();
        let mut first_pos = Vec::new();
        let mut counts = Vec::new();
        let mut inverse = vec![0usize; input.len()];
        let mut running = 0usize;
        for j in 0..input.len() {
            if flags[j] == 1 {
                let slot = running;
                running += 1;
                values.push(keys[j].clone());
                first_pos.push(perm[j]);
                counts.push(host_upper_bound(&keys, j));
                inverse[perm[j]] = slot;
            } else {
                inverse[perm[j]] = running - 1;
            }
        }
        (values, first_pos, counts, inverse, perm)
    }

    /// Host simulation of the complex route: prepass, second position argsort, rank reuse and
    /// direct final emit, checked against the CPU first-occurrence contract.
    #[test]
    fn complex_direct_final_route_matches_first_occurrence() {
        let input = vec![
            Complex::new(1.0_f64, 0.0),
            Complex::new(-0.0, 0.0),
            Complex::new(0.0, -0.0),
            Complex::new(f64::NAN, 0.0),
            Complex::new(0.0, f64::NAN),
            Complex::new(1.0, 0.0),
            Complex::new(f64::NAN, 0.0),
            Complex::new(f64::NAN, f64::NAN),
            Complex::new(2.0, -0.0),
            Complex::new(0.0, 0.0),
            Complex::new(f64::NAN, 0.0),
        ];
        let (want_values, want_indices, want_counts, want_inverse) = host_naive_first_occurrence(&input);
        let (values, indices, counts, inverse, rank, first_pos, order) = host_complex_route(&input);
        let u = values.len();
        assert_eq!(u, want_values.len());

        assert_eq!(indices, want_indices);
        assert_eq!(counts, want_counts);
        assert_eq!(inverse, want_inverse);
        for (got, want) in values.iter().zip(want_values.iter()) {
            assert_eq!(got.re.to_bits(), want.re.to_bits());
            assert_eq!(got.im.to_bits(), want.im.to_bits());
        }
        let mut expected_order: Vec<usize> = (0..u).collect();
        expected_order.sort_by_key(|&slot| first_pos[slot]);
        assert_eq!(order, expected_order);
        let mut seen = vec![false; u];
        for &r in &rank {
            assert!(r < u && !seen[r]);
            seen[r] = true;
        }
        for (r, &old) in order.iter().enumerate() {
            assert_eq!(rank[old], r);
        }
    }

    /// Orderable flags/emit simulation: stable first-seen ties, NaN tail/count-1, ±0 merging.
    #[test]
    fn orderable_flags_emit_host_simulation() {
        let input = vec![0.0_f64, -0.0, f64::NAN, 1.0, f64::NAN, -0.0, 1.0, 0.0, f64::NAN];
        let (values, first_pos, counts, inverse, _perm) = host_flags_and_emit(&input);
        assert_eq!(values.len(), 5);
        assert_eq!(values[0].to_bits(), 0.0_f64.to_bits(), "first-seen +0 encoding kept");
        assert_eq!(values[1].to_bits(), 1.0_f64.to_bits());
        assert!(values[2..].iter().all(|v| v.is_nan()));
        assert_eq!(counts, vec![4, 2, 1, 1, 1]);
        assert_eq!(first_pos, vec![0, 3, 2, 4, 8]);
        assert_eq!(inverse, vec![0, 0, 2, 1, 3, 0, 1, 0, 4]);
    }

    #[test]
    fn all_seventeen_dtype_host_mirrors_both_visit_orders() {
        // Orderable classes: bool, 10 integer widths, f32/f64, f16/bf16. Each class exercises
        // specials, all-equal (count n) and all-unique (u == n) fixtures under both orders.
        check_orderable_host(&[true, false, true, false, false, true], 2, 3, "bool specials");
        check_orderable_host(&[true; 6], 2, 3, "bool all-equal");
        check_orderable_host(&[false, true], 1, 2, "bool all-unique");

        macro_rules! signed {
            ($t:ty, $label:literal) => {{
                let specials: Vec<$t> = vec![<$t>::MIN, <$t>::MAX, 1, <$t>::MIN, 0, <$t>::MAX];
                check_orderable_host(&specials, 2, 3, concat!($label, " specials"));
                let equal: Vec<$t> = vec![<$t>::MIN; 6];
                check_orderable_host(&equal, 2, 3, concat!($label, " all-equal"));
                let unique: Vec<$t> = (0..6).map(|x| x as $t).collect();
                check_orderable_host(&unique, 2, 3, concat!($label, " all-unique"));
            }};
        }
        signed!(i8, "i8");
        signed!(i16, "i16");
        signed!(i32, "i32");
        signed!(i64, "i64");
        signed!(isize, "isize");

        macro_rules! unsigned {
            ($t:ty, $label:literal) => {{
                let specials: Vec<$t> = vec![<$t>::MAX, 0, 1, <$t>::MAX, 0, 2];
                check_orderable_host(&specials, 2, 3, concat!($label, " specials"));
                let equal: Vec<$t> = vec![<$t>::MAX; 6];
                check_orderable_host(&equal, 2, 3, concat!($label, " all-equal"));
                let unique: Vec<$t> = (0..6).map(|x| x as $t).collect();
                check_orderable_host(&unique, 2, 3, concat!($label, " all-unique"));
            }};
        }
        unsigned!(u8, "u8");
        unsigned!(u16, "u16");
        unsigned!(u32, "u32");
        unsigned!(u64, "u64");
        unsigned!(usize, "usize");

        // f32: q/sNaN payloads/signs, ±inf, ±0 (different first-seen order row vs column),
        // ±subnormal, MIN/MAX and a duplicate.
        let f32_bits = f32::from_bits;
        let f32_specials = vec![
            1.0_f32,
            0.0,
            f32_bits(0x7f80_0003),
            f32::INFINITY,
            -0.0,
            f32_bits(0x7fc0_0001),
            f32_bits(0x0000_0001),
            f32::NEG_INFINITY,
            f32_bits(0x7fc0_0002),
            f32_bits(0x8000_0001),
            f32::MIN,
            1.0,
        ];
        check_orderable_host(&f32_specials, 3, 4, "f32 specials");
        check_orderable_host(&[3.5_f32; 6], 2, 3, "f32 all-equal");
        let f32_unique: Vec<f32> = (0..6).map(|x| x as f32).collect();
        check_orderable_host(&f32_unique, 2, 3, "f32 all-unique");

        let f64_bits = f64::from_bits;
        let f64_specials = vec![
            1.0_f64,
            0.0,
            f64_bits(0x7ff0_0000_0000_0003),
            f64::INFINITY,
            -0.0,
            f64_bits(0x7ff8_0000_0000_0001),
            f64_bits(0x0000_0000_0000_0001),
            f64::NEG_INFINITY,
            f64_bits(0x7ff8_0000_0000_0002),
            f64_bits(0x8000_0000_0000_0001),
            f64::MIN,
            1.0,
        ];
        check_orderable_host(&f64_specials, 3, 4, "f64 specials");
        check_orderable_host(&[3.5_f64; 6], 2, 3, "f64 all-equal");
        let f64_unique: Vec<f64> = (0..6).map(|x| x as f64).collect();
        check_orderable_host(&f64_unique, 2, 3, "f64 all-unique");

        // f16/bf16 raw QNaN, SNaN, ±inf, ±0, ±subnormal, MIN/MAX and duplicate 1.0.
        let h = |bits: u16| half::f16::from_bits(bits);
        let f16_specials = vec![
            h(0x3c00),
            h(0x0000),
            h(0x7d01),
            h(0x7c00),
            h(0x8000),
            h(0x7e00),
            h(0x0001),
            h(0xfc00),
            h(0x7e01),
            h(0x8001),
            h(0xfbff),
            h(0x3c00),
        ];
        check_orderable_host(&f16_specials, 3, 4, "f16 specials");
        check_orderable_host(&[h(0x3c00); 6], 2, 3, "f16 all-equal");
        let f16_unique: Vec<half::f16> = (1..=6).map(|x| half::f16::from_f32(x as f32)).collect();
        check_orderable_host(&f16_unique, 2, 3, "f16 all-unique");

        let b = |bits: u16| half::bf16::from_bits(bits);
        let bf16_specials = vec![
            b(0x3f80),
            b(0x0000),
            b(0x7f81),
            b(0x7f80),
            b(0x8000),
            b(0x7fc0),
            b(0x0001),
            b(0xff80),
            b(0x7fc1),
            b(0x8001),
            b(0xff7f),
            b(0x3f80),
        ];
        check_orderable_host(&bf16_specials, 3, 4, "bf16 specials");
        check_orderable_host(&[b(0x3f80); 6], 2, 3, "bf16 all-equal");
        let bf16_unique: Vec<half::bf16> = (1..=6).map(|x| half::bf16::from_f32(x as f32)).collect();
        check_orderable_host(&bf16_unique, 2, 3, "bf16 all-unique");

        // Complex classes: finite/duplicates, ±0 components, NaN-bearing real/imag and both,
        // sNaN/negative-NaN payloads, infinity, subnormal and interleaved order.
        let c32 = |re: f32, im: f32| Complex::new(re, im);
        let f32_sub = f32::from_bits(0x0000_0001);
        let c32_specials = vec![
            c32(1.0, 2.0),
            c32(0.0, 0.0),
            c32(-0.0, 0.0),
            c32(1.0, 2.0),
            Complex::new(f32_bits(0x7fc0_0001), 0.0),
            Complex::new(0.0, f32_bits(0x7fc0_0001)),
            Complex::new(f32::INFINITY, 1.0),
            c32(f32_sub, -0.0),
            Complex::new(f32_bits(0x7f80_0003), 0.0),
            c32(-0.0, -0.0),
            Complex::new(0.0, f32_bits(0x7f80_0003)),
            Complex::new(f32_bits(0xffc0_0002), 0.0),
        ];
        check_complex_host(&c32_specials, 3, 4, "c32 specials");
        check_complex_host(&[c32(1.0, 2.0); 6], 2, 3, "c32 all-equal");
        let c32_unique: Vec<Complex<f32>> = (0..6).map(|i| c32(i as f32, -(i as f32))).collect();
        check_complex_host(&c32_unique, 2, 3, "c32 all-unique");

        let c64 = |re: f64, im: f64| Complex::new(re, im);
        let f64_sub = f64::from_bits(0x0000_0000_0000_0001);
        let c64_specials = vec![
            c64(1.0, 2.0),
            c64(0.0, 0.0),
            c64(-0.0, 0.0),
            c64(1.0, 2.0),
            Complex::new(f64_bits(0x7ff8_0000_0000_0001), 0.0),
            Complex::new(0.0, f64_bits(0x7ff8_0000_0000_0001)),
            Complex::new(f64::INFINITY, 1.0),
            c64(f64_sub, -0.0),
            Complex::new(f64_bits(0x7ff0_0000_0000_0003), 0.0),
            c64(-0.0, -0.0),
            Complex::new(0.0, f64_bits(0x7ff0_0000_0000_0003)),
            Complex::new(f64_bits(0xfff8_0000_0000_0002), 0.0),
        ];
        check_complex_host(&c64_specials, 3, 4, "c64 specials");
        check_complex_host(&[c64(1.0, 2.0); 6], 2, 3, "c64 all-equal");
        let c64_unique: Vec<Complex<f64>> = (0..6).map(|i| c64(i as f64, -(i as f64))).collect();
        check_complex_host(&c64_unique, 2, 3, "c64 all-unique");
    }

    #[test]
    fn unique_plan_phases_and_launch_counts() {
        use UniquePhase::*;
        let orderable: &[UniquePhase] = &[Gather, ArgsortKeys, Flags, Scan, Readback, Emit];
        let complex: &[UniquePhase] =
            &[Gather, ArgsortKeys, Flags, Scan, Readback, Prepass, ArgsortFirstPos, Rank, Emit];
        let cases: [(bool, &[UniquePhase], usize); 2] = [(false, orderable, 5), (true, complex, 8)];
        for (complex_route, want_phases, want_launches) in cases {
            for n in [1usize, 2, 255, 256, 257, 513, 1025, 65_536, 1_048_577] {
                let plan = UniquePlan::new(n, complex_route);
                assert_eq!(plan.phases(), want_phases, "complex={complex_route} n={n}");
                assert_eq!(plan.launch_count(), want_launches, "launch count n={n}");
                assert_eq!(
                    plan.launch_count(),
                    plan.phases().iter().filter(|phase| **phase != Readback).count(),
                    "launches exclude the single readback"
                );
                assert_eq!(plan.phases().iter().filter(|phase| **phase == Readback).count(), 1);
                assert_eq!(plan.phases().first(), Some(&Gather));
                assert_eq!(plan.phases().get(4), Some(&Readback));
                assert_eq!(plan.phases().last(), Some(&Emit));
                if complex_route {
                    assert_eq!(plan.phases().get(5), Some(&Prepass));
                    assert_eq!(plan.phases().get(6), Some(&ArgsortFirstPos));
                    assert_eq!(plan.phases().get(7), Some(&Rank));
                }
                assert_eq!(plan.compaction(), CompactionPlan::new(n));
                assert_eq!((plan.grid, plan.chunk), (CompactionPlan::new(n).grid, CompactionPlan::new(n).chunk));
                assert_eq!(plan.readback_words, plan.grid + 1);
                assert!(plan.readback_bytes() <= 2056, "<=257 usize words at n={n}");
                assert!(plan.readback_words >= 2);
            }
        }
        // Empty input: production returns before guards/launch/readback; the plan has no phases.
        for complex in [false, true] {
            let plan = UniquePlan::new(0, complex);
            assert!(plan.phases().is_empty());
            assert_eq!(plan.launch_count(), 0);
            assert_eq!(plan.readback_words, 0);
            assert_eq!(plan.readback_bytes(), 0);
            assert_eq!(plan.compaction(), CompactionPlan::new(0));
            assert_eq!((plan.grid, plan.chunk), (0, 0));
        }
        // No value-dependent shortcut: n > 0 always schedules the full route (e.g. all-unique
        // u == n and all-equal u == 1 still take every launch of their route).
        for (complex, _, want_launches) in cases {
            for n in [1usize, 2, 257, 513, 1025] {
                assert_eq!(UniquePlan::new(n, complex).launch_count(), want_launches, "n={n}");
            }
        }
        // Prepass/final emit use CompactionPlan::new(n); the second argsort and rank use
        // CompactionPlan::new(u); both stay on the fixed <=256-block chunk plan for u == n and
        // u < n boundaries.
        for (n, u) in [
            (2usize, 1usize),
            (2, 2),
            (257, 1),
            (257, 256),
            (257, 257),
            (513, 1),
            (513, 512),
            (513, 513),
            (1025, 1024),
            (1025, 1025),
            (1_048_577, 1_048_577),
        ] {
            let full = CompactionPlan::new(n);
            let unique = CompactionPlan::new(u);
            assert!(u <= n);
            assert!(full.grid <= 256 && unique.grid <= 256, "fixed grid n={n} u={u}");
            assert_eq!(full.chunk, n.div_ceil(full.grid));
            assert_eq!(unique.chunk, u.div_ceil(unique.grid));
        }
    }

    fn strip_line_comments(src: &str) -> String {
        src.lines().filter(|line| !line.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
    }

    fn find_at(seg: &str, needle: &str, label: &str) -> usize {
        seg.find(needle).unwrap_or_else(|| panic!("{label}: missing {needle:?}"))
    }

    #[test]
    fn static_route_invariants_and_forbidden_tokens() {
        let ops_full = include_str!("unique_ops.rs");
        let kernels_full = include_str!("kernels/unique.rs");
        let ops = ops_full.split("#[cfg(test)]").next().expect("unique_ops production split");
        let kernels = kernels_full.split("#[cfg(test)]").next().expect("kernels production split");
        let ops_code = strip_line_comments(ops);
        let kernels_code_raw = strip_line_comments(kernels);
        assert_eq!(
            kernels_code_raw.matches("use std::sync::Arc;").count(),
            1,
            "single Arc import for loaded kernel handles"
        );
        let kernels_code = kernels_code_raw.replace("use std::sync::Arc;", "");

        // FORMAT_VERSION stays 6 (kernel.rs is not part of the unique change).
        let kernel_rs = include_str!("kernel.rs");
        assert_eq!(kernel_rs.matches("const FORMAT_VERSION: u32 = 6;").count(), 1, "FORMAT_VERSION == 6");
        assert_eq!(kernel_rs.matches("const FORMAT_VERSION:").count(), 1, "single FORMAT_VERSION definition");

        // No divergent HIP configuration in production unique sources (test harness cfg is
        // host-side only and excluded by the split above).
        for (label, src) in [("unique_ops", ops), ("kernels/unique", kernels)] {
            assert!(!src.contains("cfg(rstsr_hip)"), "{label}: production cfg(rstsr_hip)");
            assert!(!src.contains("import_as_cuda"), "{label}: HIP import shim");
        }

        // Static route: one bounded offsets readback, copy_same_dtype gather, public F25 argsort.
        assert_eq!(ops.matches("d2h_full(").count(), 1, "exactly one blocking readback");
        assert!(ops.contains("d2h_full(&offsets)"));
        for token in ["d2h_full(&flags)", "d2h_full(&keys)", "d2h_full(&values)", "d2h_full(&perm)"] {
            assert!(!ops.contains(token), "output-sized/stray readback: {token}");
        }
        assert_eq!(ops.matches("copy_same_dtype(").count(), 1, "single input gather");
        assert!(ops.contains("copy_same_dtype(device, &mut keys, &keys_layout, a, la)?;"));
        assert!(ops.find("copy_same_dtype(").unwrap() < ops.find("argsort_axes(").unwrap());
        assert_eq!(ops.matches("::argsort_axes(").count(), 3, "F25 public argsort reuse (keys + 2 first_pos)");
        assert!(ops.contains("<DeviceCuda as OpArgSortAPI<T, IxD>>::argsort_axes"));
        assert!(ops.contains("<DeviceCuda as OpArgSortAPI<usize, IxD>>::argsort_axes"));
        assert!(!ops.contains("sort_launch"), "must not reuse F25 private sort launcher");
        assert!(!ops.contains("host_sort"), "must not sort on the host");
        assert!(!ops_code.contains("i128") && !ops_code.contains("u128"), "no i128/u128 unique arms");
        assert!(!kernels_code.contains("i128") && !kernels_code.contains("u128"), "no i128/u128 kernels");
        assert!(ops.contains("is_complex_cname(T::CNAME)"), "17-dtype route marker");

        // No host fallback, H2D/upload, extra synchronization or output-sized host data.
        let sync_call = ["device", ".", "synchronize"].concat();
        assert!(!ops.contains(&sync_call) && !kernels.contains(&sync_call), "no explicit synchronize");
        for token in [
            "to_cpu_vec",
            "to_cpu",
            "h2d_full",
            "upload_scalar",
            "memcpy_htod",
            "memcpy_dtoh",
            "from_host",
            "to_host",
            "copy_from_host",
            "copy_to_host",
            "cudaMemcpy",
            "hipMemcpy",
            "cudaMalloc",
            "hipMalloc",
            "force_sync",
            "StreamSynchronize",
        ] {
            assert!(!ops_code.contains(token), "unique_ops production token {token:?}");
            assert!(!kernels_code.contains(token), "kernels/unique production token {token:?}");
        }
        assert!(!ops.contains("DeviceCpuSerial"), "no CPU fallback");
        assert!(ops.contains("CudaBuffer::<usize>::new_f(exec, plan.readback_words)"));
        assert!(ops.contains("host_offsets.len() != plan.readback_words"));
        assert!(ops.contains("validate_unique_count(host_offsets[compaction.grid], n)"));
        assert!(ops.contains("UniquePlan::new("), "production uses the host plan");
        assert!(ops.contains("plan.readback_words"));

        // Complex route split: prepass -> second argsort -> rank reuse -> preload final ->
        // guards -> direct final emit. No allocation, kernel load, second argsort or transient
        // free may occur after the first output guard.
        let values_fn = ops
            .split("fn unique_values_device")
            .nth(1)
            .expect("unique_values_device body")
            .split("fn unique_all_device")
            .next()
            .expect("unique_values_device boundary");
        let all_fn = ops
            .split("fn unique_all_device")
            .nth(1)
            .expect("unique_all_device body")
            .split("impl<T, D> OpUniqueAPI")
            .next()
            .expect("unique_all_device boundary");
        let split_branches = |body: &str, label: &str| -> (usize, usize) {
            let complex_start = find_at(body, "if complex {", label);
            let else_start = complex_start + find_at(&body[complex_start..], "} else {", label);
            (complex_start, else_start)
        };
        for (label, body, guard_count) in
            [("unique_values_device", values_fn, 1usize), ("unique_all_device", all_fn, 4)]
        {
            let (complex_start, else_start) = split_branches(body, label);
            let complex_seg = &body[complex_start..else_start];
            assert_eq!(
                complex_seg.matches("CudaBuffer::<").count(),
                1,
                "{label}: complex pre-guard scratch allocation count"
            );
            assert_eq!(complex_seg.matches("order_input(").count(), guard_count, "{label}: complex guards");
            assert_eq!(complex_seg.matches("order_output(").count(), guard_count, "{label}: complex outputs");
            let prepass = find_at(complex_seg, "unique_prepass_launch(", label);
            let argsort2 = find_at(complex_seg, "argsort_axes(", label);
            let rank = find_at(complex_seg, "unique_rank_launch(", label);
            let drop_order = find_at(complex_seg, "drop(order_st)", label);
            let preload = find_at(complex_seg, "unique_final_preload", label);
            let first_guard = find_at(complex_seg, "order_input(", label);
            let final_launch = find_at(complex_seg, "unique_final_launch(", label);
            assert!(prepass < argsort2, "{label}: prepass before second argsort");
            assert!(argsort2 < rank, "{label}: second argsort before rank");
            assert!(rank < drop_order, "{label}: rank before dropping second-argsort order");
            assert!(drop_order < preload, "{label}: transient order release before final preload");
            assert!(preload < first_guard, "{label}: final kernel load before output guards");
            assert!(first_guard < final_launch, "{label}: output guards before direct final emit");
            assert!(complex_seg.contains("let rank = first_pos;"), "{label}: first_pos reused as rank");
            assert!(complex_seg.contains("unique_rank_launch(device, order_st.raw(), &rank, u)?;"));
            assert!(!complex_seg.contains("unique_emit_launch("), "{label}: complex must not use orderable emit");
            assert!(!complex_seg.contains("unique_emit_preload"), "{label}: complex must not preload emit");
            let after_guard = &complex_seg[first_guard..];
            for forbidden in [
                "CudaBuffer::<",
                "argsort_axes(",
                "unique_prepass_launch(",
                "unique_rank_launch(",
                "unique_final_preload",
                "unique_emit_preload",
                "drop(order_st)",
            ] {
                assert!(
                    !after_guard.contains(forbidden),
                    "{label}: {forbidden:?} must not occur after the first output guard"
                );
            }
            assert!(
                final_launch < find_at(complex_seg, "order_output(", label),
                "{label}: direct final emit before output ordering"
            );

            let orderable_seg = &body[else_start..];
            assert_eq!(orderable_seg.matches("CudaBuffer::<").count(), 0, "{label}: orderable pre-guard allocs");
            assert_eq!(orderable_seg.matches("order_input(").count(), guard_count, "{label}: orderable guards");
            assert_eq!(orderable_seg.matches("order_output(").count(), guard_count, "{label}: orderable outputs");
            let preload = find_at(orderable_seg, "unique_emit_preload", label);
            let first_guard = find_at(orderable_seg, "order_input(", label);
            let emit = find_at(orderable_seg, "unique_emit_launch(", label);
            assert!(preload < first_guard, "{label}: orderable emit kernel load before guards");
            assert!(first_guard < emit, "{label}: orderable guards before emit");
            assert!(emit < find_at(orderable_seg, "order_output(", label), "{label}: emit before output ordering");
            for forbidden in [
                "argsort_axes(",
                "unique_prepass_launch(",
                "unique_rank_launch(",
                "unique_final_preload",
                "unique_final_launch(",
            ] {
                assert!(
                    !orderable_seg.contains(forbidden),
                    "{label}: orderable segment must not contain {forbidden:?}"
                );
            }
        }
        assert_eq!(ops_code.matches("unique_prepass_launch(").count(), 2, "complex prepass launches");
        assert_eq!(ops_code.matches("unique_rank_launch(").count(), 2, "complex rank launches");
        assert_eq!(ops_code.matches("unique_final_launch(").count(), 2, "complex final launches");
        assert_eq!(ops_code.matches("unique_emit_launch(").count(), 2, "orderable emit launches");
        assert_eq!(ops_code.matches("unique_emit_preload::<T>(device)?").count(), 2, "orderable kernel preloads");
        assert_eq!(ops_code.matches("unique_final_preload::<T>(device)?").count(), 2, "complex kernel preloads");
        assert_eq!(ops_code.matches("order_input(").count(), 10, "total output guards");
        assert_eq!(ops_code.matches("order_output(").count(), 10, "total output ordering");
        for token in [
            "values_sorted",
            "counts_sorted",
            "unique_reorder_launch",
            "unique_remap_launch",
            "unique_reorder_preload",
            "unique_remap_preload",
            "::Reorder",
            "::Remap",
        ] {
            assert!(!ops_code.contains(token), "obsolete unique route token {token:?}");
        }
        assert!(ops_code.contains("::Prepass") && ops_code.contains("::Rank"), "plan phases match route");
        for token in [
            "unique_emit_body",
            "unique_prepass_body",
            "unique_rank_body",
            "unique_final_body",
            "UNIQUE_PREPASS_ENTRY",
            "UNIQUE_RANK_ENTRY",
            "UNIQUE_FINAL_ENTRY",
        ] {
            assert!(kernels_code.contains(token), "kernels/unique missing {token:?}");
        }
        for token in ["UNIQUE_REORDER_ENTRY", "UNIQUE_REMAP_ENTRY", "rstsr_unique_reorder", "rstsr_unique_remap"] {
            assert!(!kernels_code.contains(token), "obsolete unique kernel token {token:?}");
        }
        assert_eq!(ops_code.matches("unique_emit_body").count(), 0, "unique_ops does not render kernels");

        // Forbidden device-code batteries (code lines, so explanatory doc sentences do not
        // false-positive): CUB/Thrust/hipCUB, PTX/asm, dynamic shared memory, atomics, the
        // hardcoded 32-lane scan.rs pattern and host fallback.
        for token in [
            "atomicAdd",
            "atomicCAS",
            "atomicExch",
            "atomic",
            "cub::",
            "CUB",
            "thrust",
            "Thrust",
            "hipcub",
            "hipCUB",
            "asm!",
            "asm volatile",
            "__asm__",
            "extern __shared__",
            "RSTSR_SHFL_UP_SCALAR",
            "warpSize = 32",
            "lane < 32",
            ">> 5",
            "& 31",
            "std::",
        ] {
            assert!(!ops_code.contains(token), "unique_ops forbidden token {token:?}");
            assert!(!kernels_code.contains(token), "kernels/unique forbidden token {token:?}");
        }
        assert_eq!(
            kernels_code.matches("device.ordinal_obj().kernel_function(&key)?").count(),
            5,
            "five inlined loaders"
        );

        // Fixed grid and readback bounds.
        assert_eq!(crate::kernels::compaction::MAX_BLOCKS, 256);
        for n in [1usize, 2, 255, 256, 257, 511, 512, 513, 1024, 1025, 65_535, 65_536, 65_537, 1_048_577, usize::MAX] {
            let plan = UniquePlan::new(n, false);
            assert!(plan.grid <= 256, "grid cap n={n}");
            assert!(plan.readback_bytes() <= 2056, "readback cap n={n}");
            assert_eq!(plan.readback_words, plan.grid + 1);
            assert_eq!(plan.chunk, n.div_ceil(plan.grid));
        }
    }
}
