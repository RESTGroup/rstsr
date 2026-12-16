//! Fancy indexing (F14 gather / F15 scatter): host validation, an indexer
//! descriptor table, and separate rank-generic gather/scatter kernels.
//!
//! # Addressing
//!
//! The core resolves every index array to non-negative, in-bounds `usize`
//! entries, but keeps the index arrays' layouts arbitrary (offset, negative
//! strides, broadcast size-1 dimensions, mixed ranks). This module validates
//! the structural metadata on the host and uploads one small descriptor table
//! in [`KernelScratch`]; the kernels read each index array through its own
//! layout instead of assuming a contiguous buffer.
//!
//! The table layout is all 64-bit words (`rstsr_usz`):
//!
//! ```text
//! word 0: n_indexers
//! word 1: fancy_ndim
//! words [2 .. 2+fancy):         bulk_shape[k]
//! words [2+fancy .. 2+2*fancy): bulk_factor[k]
//! n_indexers records of (4 + fancy) words:
//!   [device_ptr, layout_offset, la_axis_stride_bits, start_k, eff_stride[0..fancy]]
//! ```
//!
//! `bulk_factor[k]` encodes the traversal order (`bulk_flat` is enumerated in
//! the device default order): RowMajor uses the product of the trailing bulk
//! dims, ColMajor the product of the leading bulk dims. Each indexer's
//! effective stride is zero for missing leading dims and size-1 dims, matching
//! the CPU serial reference. Address arithmetic uses unsigned wrapping so
//! negative strides/offsets (validated by the host) land on valid elements.
//!
//! # F14 gather and F15 scatter are separate kernels
//!
//! * `array_index_launch` launches one thread per output element; the output layout `lc` carries
//!   the arrangement and non-overlap is validated by the caller module.
//! * `array_index_assign_launch` launches one thread per base position and loops over the broadcast
//!   positions serially in device order. This keeps the exact last-write-wins order for duplicate
//!   destinations without atomics or a winner-ID table; different base positions are disjoint under
//!   the documented base-layout precondition.
//!
//! Both launches guard their grids, order foreign-stream inputs/outputs, hold
//! explicit read guards for indexer buffers, and keep the descriptor/table
//! scratch alive through the enqueue. Empty paths return before any table,
//! guard, or kernel launch.

use core::mem::MaybeUninit;

use crate::buffer::CudaBuffer;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, checked_grid, make_key, order_input, order_output, FlatLaunch};
use crate::kernels_ops::{cast_expr_c, FlatLayout, KernelScratch, LayoutPack};
use crate::prelude_dev::*;

#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

use super::reduce_unary::render;

/// One array indexer's host-side metadata: source axis and its own layout.
pub(crate) struct IndexerLayout<'a> {
    pub src_axis: usize,
    pub layout: &'a Layout<IxD>,
}

/// One validated descriptor-table record (the device pointer is added at upload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IndexerPlan {
    /// Starting offset into the indexer buffer (its layout's offset).
    pub layout_offset: usize,
    /// Stride of the indexed axis in `la`.
    pub axis_stride: isize,
    /// First bulk dimension this indexer aligns with (trailing-aligned).
    pub start_k: usize,
    /// Effective per-bulk-dimension stride (`0` for missing/size-1 dims).
    pub eff_strides: Vec<isize>,
}

/// Validated address-planning metadata shared by F14 and F15.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FancyPlan {
    pub base_shape: Vec<usize>,
    pub bulk_shape: Vec<usize>,
    pub bulk_factors: Vec<usize>,
    pub indexers: Vec<IndexerPlan>,
    pub consec: usize,
    pub n_base: usize,
    pub n_bulk: usize,
    pub n_total: usize,
}

/// Checked product of a shape slice.
fn checked_shape_size(shape: &[usize], what: &str, label: &str) -> Result<usize> {
    let mut size = 1_usize;
    for &extent in shape {
        match size.checked_mul(extent) {
            Some(next) => size = next,
            None => {
                return rstsr_raise!(InvalidLayout, "{what}: {label} size overflows usize");
            },
        }
    }
    Ok(size)
}

impl FancyPlan {
    /// Validate structural metadata and build the address plan.
    ///
    /// `base_layout` is authoritative for the non-indexed subspace: it may
    /// contain new-axis dimensions (stride 0) and an offset carrying integer
    /// selections, so its rank is not necessarily `la.ndim() - indexers.len()`.
    pub(crate) fn new(
        la: &Layout<IxD>,
        base_layout: &Layout<IxD>,
        indexers: &[IndexerLayout<'_>],
        consec: usize,
        order: FlagOrder,
        what: &str,
    ) -> Result<Self> {
        if indexers.is_empty() {
            return rstsr_raise!(InvalidLayout, "{what}: at least one array indexer is required");
        }
        let mut seen = vec![false; la.ndim()];
        for ix in indexers {
            if ix.src_axis >= la.ndim() {
                return rstsr_raise!(
                    InvalidLayout,
                    "{what}: indexer source axis {} is out of range for a tensor with {} axes",
                    ix.src_axis,
                    la.ndim()
                );
            }
            if seen[ix.src_axis] {
                return rstsr_raise!(
                    InvalidLayout,
                    "{what}: indexer source axis {} appears more than once",
                    ix.src_axis
                );
            }
            seen[ix.src_axis] = true;
        }

        let fancy_ndim = indexers.iter().map(|ix| ix.layout.ndim()).max().unwrap_or(0);
        let base_ndim = base_layout.ndim();
        if base_ndim > i32::MAX as usize || fancy_ndim > i32::MAX as usize {
            return rstsr_raise!(UnImplemented, "{what}: tensor rank exceeds the kernel's int range");
        }
        if consec > base_ndim {
            return rstsr_raise!(
                InvalidLayout,
                "{what}: broadcast insertion position {consec} exceeds the base rank {base_ndim}"
            );
        }
        let base_shape: Vec<usize> = base_layout.shape()[..].to_vec();

        // Trailing-aligned broadcast of all indexer shapes; size-1 dims reuse
        // the broadcast extent (including 1 vs 0, the empty-broadcast rule).
        let mut bulk_shape = vec![1_usize; fancy_ndim];
        for ix in indexers {
            let r = ix.layout.ndim();
            let start_k = fancy_ndim - r;
            for d in 0..r {
                let dim = ix.layout.shape()[d];
                if dim != 1 {
                    let target = &mut bulk_shape[start_k + d];
                    if *target != 1 && *target != dim {
                        return rstsr_raise!(
                            InvalidLayout,
                            "{what}: index arrays cannot broadcast together (conflicting extent {dim} and {})",
                            *target
                        );
                    }
                    *target = dim;
                }
            }
        }

        let n_base = checked_shape_size(&base_shape, what, "base")?;
        let n_bulk = checked_shape_size(&bulk_shape, what, "broadcast")?;
        let n_total = match n_base.checked_mul(n_bulk) {
            Some(n) => n,
            None => return rstsr_raise!(InvalidLayout, "{what}: selected output size overflows usize"),
        };

        let mut bulk_factors = vec![1_usize; fancy_ndim];
        if fancy_ndim > 0 {
            match order {
                RowMajor => {
                    let mut acc = 1_usize;
                    for k in (0..fancy_ndim).rev() {
                        bulk_factors[k] = acc;
                        acc = match acc.checked_mul(bulk_shape[k]) {
                            Some(next) => next,
                            None => {
                                return rstsr_raise!(InvalidLayout, "{what}: broadcast traversal size overflows usize")
                            },
                        };
                    }
                },
                ColMajor => {
                    let mut acc = 1_usize;
                    for k in 0..fancy_ndim {
                        bulk_factors[k] = acc;
                        acc = match acc.checked_mul(bulk_shape[k]) {
                            Some(next) => next,
                            None => {
                                return rstsr_raise!(InvalidLayout, "{what}: broadcast traversal size overflows usize")
                            },
                        };
                    }
                },
            }
        }

        let mut plans = Vec::with_capacity(indexers.len());
        for ix in indexers {
            let r = ix.layout.ndim();
            let start_k = fancy_ndim - r;
            let mut eff_strides = vec![0_isize; fancy_ndim];
            for d in 0..r {
                if ix.layout.shape()[d] != 1 {
                    eff_strides[start_k + d] = ix.layout.stride()[d];
                }
            }
            plans.push(IndexerPlan {
                layout_offset: ix.layout.offset(),
                axis_stride: la.stride()[ix.src_axis],
                start_k,
                eff_strides,
            });
        }

        Ok(Self { base_shape, bulk_shape, bulk_factors, indexers: plans, consec, n_base, n_bulk, n_total })
    }

    /// Expected output/value shape: `base_shape` with `bulk_shape` inserted at `consec`.
    pub(crate) fn out_shape(&self) -> Vec<usize> {
        let mut shape = Vec::with_capacity(self.base_shape.len() + self.bulk_shape.len());
        shape.extend_from_slice(&self.base_shape[..self.consec]);
        shape.extend_from_slice(&self.bulk_shape);
        shape.extend_from_slice(&self.base_shape[self.consec..]);
        shape
    }

    /// Validate that `layout` has exactly the expected output/value shape.
    pub(crate) fn check_out_shape(&self, layout: &Layout<IxD>, what: &str) -> Result<()> {
        let expected = self.out_shape();
        let actual = &layout.shape()[..];
        if actual != expected.as_slice() {
            return rstsr_raise!(
                InvalidLayout,
                "{what}: layout shape {actual:?} does not match the expected selected shape {expected:?}"
            );
        }
        Ok(())
    }

    /// Build the descriptor-table words for `ptrs` (one device pointer per indexer).
    pub(crate) fn table_words(&self, ptrs: &[u64]) -> Result<Vec<u64>> {
        if ptrs.len() != self.indexers.len() {
            return rstsr_raise!(
                InvalidLayout,
                "array indexer table: expected {} device pointers, got {}",
                self.indexers.len(),
                ptrs.len()
            );
        }
        let fancy = self.bulk_shape.len();
        let n_idx = self.indexers.len();
        let rec_words =
            4_usize.checked_add(fancy).ok_or_else(|| rstsr_error!(InvalidLayout, "indexer record size overflows"))?;
        let header = 2_usize.checked_add(
            2_usize
                .checked_mul(fancy)
                .ok_or_else(|| rstsr_error!(InvalidLayout, "array indexer table size overflows"))?,
        );
        let total = header
            .and_then(|v| n_idx.checked_mul(rec_words).and_then(|rec| v.checked_add(rec)))
            .ok_or_else(|| rstsr_error!(InvalidLayout, "array indexer table size overflows"))?;
        if total > u32::MAX as usize {
            return rstsr_raise!(
                UnImplemented,
                "array indexer table has {total} words, exceeding the u32 device limit"
            );
        }

        let mut words = Vec::with_capacity(total);
        words.push(n_idx as u64);
        words.push(fancy as u64);
        words.extend(self.bulk_shape.iter().map(|&v| v as u64));
        words.extend(self.bulk_factors.iter().map(|&v| v as u64));
        for (ix, &ptr) in self.indexers.iter().zip(ptrs) {
            words.push(ptr);
            words.push(ix.layout_offset as u64);
            words.push(ix.axis_stride as usize as u64);
            words.push(ix.start_k as u64);
            for &stride in &ix.eff_strides {
                words.push(stride as usize as u64);
            }
        }
        Ok(words)
    }

    /// Little-native-endian byte representation of [`Self::table_words`].
    pub(crate) fn table_bytes(&self, ptrs: &[u64]) -> Result<Vec<u8>> {
        let words = self.table_words(ptrs)?;
        let mut bytes = Vec::with_capacity(words.len() * 8);
        for word in words {
            bytes.extend_from_slice(&word.to_ne_bytes());
        }
        Ok(bytes)
    }
}

const GATHER_ENTRY: &str = r#"
extern "C" __global__ void rstsr_array_index(
    @T@* __restrict__ c,
    const @T@* __restrict__ a,
    rstsr_usz tbl,
    int base_ndim,
    const rstsr_usz* __restrict__ bshape,
    const rstsr_usz* __restrict__ bstrides,
    rstsr_usz boff,
    const rstsr_usz* __restrict__ cstrides,
    rstsr_usz coff,
    int consec,
    rstsr_usz n_bulk,
    rstsr_usz n)
{
    const rstsr_usz lin = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (lin >= n) return;

    const rstsr_usz* t = reinterpret_cast<const rstsr_usz*>(tbl);
    const rstsr_usz n_indexers = t[0];
    const rstsr_usz fnd = t[1];
    const rstsr_usz* bulk_shape = t + 2;
    const rstsr_usz* bulk_factor = t + 2 + fnd;
    const rstsr_usz* rec = t + 2 + 2 * fnd;
    const rstsr_usz rec_words = 4 + fnd;

    const rstsr_usz base_flat = lin / n_bulk;
    const rstsr_usz bulk_flat = lin % n_bulk;

    rstsr_usz base_off = boff;
    rstsr_usz out_off = coff;
    rstsr_usz rem = base_flat;
    for (int d = base_ndim - 1; d >= 0; --d) {
        const rstsr_usz coord = rem % bshape[d];
        rem /= bshape[d];
        base_off += coord * bstrides[d];
        const int out_axis = (d < consec) ? d : d + (int)fnd;
        out_off += coord * cstrides[out_axis];
    }
    for (rstsr_usz k = 0; k < fnd; ++k) {
        const rstsr_usz coord = (bulk_flat / bulk_factor[k]) % bulk_shape[k];
        out_off += coord * cstrides[(rstsr_usz)consec + k];
    }
    for (rstsr_usz i = 0; i < n_indexers; ++i) {
        const rstsr_usz* r = rec + i * rec_words;
        const rstsr_usz* idx = reinterpret_cast<const rstsr_usz*>(r[0]);
        rstsr_usz idx_off = r[1];
        const rstsr_usz axis_stride = r[2];
        const rstsr_usz start_k = r[3];
        const rstsr_usz* eff = r + 4;
        for (rstsr_usz k = start_k; k < fnd; ++k) {
            const rstsr_usz coord = (bulk_flat / bulk_factor[k]) % bulk_shape[k];
            idx_off += eff[k] * coord;
        }
        base_off += axis_stride * idx[idx_off];
    }
    c[out_off] = a[base_off];
}
"#;

const SCATTER_ENTRY: &str = r#"
extern "C" __global__ void rstsr_array_index_assign(
    @TC@* __restrict__ a,
    const @TV@* __restrict__ v,
    rstsr_usz tbl,
    int base_ndim,
    const rstsr_usz* __restrict__ bshape,
    const rstsr_usz* __restrict__ bstrides,
    rstsr_usz boff,
    const rstsr_usz* __restrict__ vstrides,
    rstsr_usz voff,
    int consec,
    rstsr_usz n_bulk,
    rstsr_usz n_base)
{
    const rstsr_usz base_flat = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (base_flat >= n_base) return;

    const rstsr_usz* t = reinterpret_cast<const rstsr_usz*>(tbl);
    const rstsr_usz n_indexers = t[0];
    const rstsr_usz fnd = t[1];
    const rstsr_usz* bulk_shape = t + 2;
    const rstsr_usz* bulk_factor = t + 2 + fnd;
    const rstsr_usz* rec = t + 2 + 2 * fnd;
    const rstsr_usz rec_words = 4 + fnd;

    rstsr_usz base_off = boff;
    rstsr_usz val_base = voff;
    rstsr_usz rem = base_flat;
    for (int d = base_ndim - 1; d >= 0; --d) {
        const rstsr_usz coord = rem % bshape[d];
        rem /= bshape[d];
        base_off += coord * bstrides[d];
        const int out_axis = (d < consec) ? d : d + (int)fnd;
        val_base += coord * vstrides[out_axis];
    }
    for (rstsr_usz bf = 0; bf < n_bulk; ++bf) {
        rstsr_usz dst = base_off;
        rstsr_usz val = val_base;
        for (rstsr_usz k = 0; k < fnd; ++k) {
            const rstsr_usz coord = (bf / bulk_factor[k]) % bulk_shape[k];
            val += coord * vstrides[(rstsr_usz)consec + k];
        }
        for (rstsr_usz i = 0; i < n_indexers; ++i) {
            const rstsr_usz* r = rec + i * rec_words;
            const rstsr_usz* idx = reinterpret_cast<const rstsr_usz*>(r[0]);
            rstsr_usz idx_off = r[1];
            const rstsr_usz axis_stride = r[2];
            const rstsr_usz start_k = r[3];
            const rstsr_usz* eff = r + 4;
            for (rstsr_usz k = start_k; k < fnd; ++k) {
                const rstsr_usz coord = (bf / bulk_factor[k]) % bulk_shape[k];
                idx_off += eff[k] * coord;
            }
            dst += axis_stride * idx[idx_off];
        }
        a[dst] = @CAST@;
    }
}
"#;

/// Upload an indexer descriptor table and hold the indexer read guards.
struct IndexerTable<'a> {
    _orders: Vec<Option<crate::kernel::Event>>,
    _reads: Vec<cudarc::driver::SyncOnDrop<'a>>,
    _scratch: KernelScratch,
}

impl<'a> IndexerTable<'a> {
    fn upload(
        exec: &'a std::sync::Arc<CudaStreamObj>,
        plan: &FancyPlan,
        buffers: &'a [&'a CudaBuffer<usize>],
    ) -> Result<Self> {
        let mut orders = Vec::with_capacity(buffers.len());
        let mut reads = Vec::with_capacity(buffers.len());
        let mut ptrs = Vec::with_capacity(buffers.len());
        for buf in buffers {
            orders.push(order_input(*buf, exec)?);
            let (ptr, guard) = (*buf).read_ptr_on(exec);
            reads.push(guard);
            ptrs.push(ptr as u64);
        }
        let bytes = plan.table_bytes(&ptrs)?;
        let scratch = KernelScratch::new(exec, &bytes)?;
        Ok(Self { _orders: orders, _reads: reads, _scratch: scratch })
    }

    fn ptr(&self) -> u64 {
        self._scratch.ptr_at(0)
    }
}

/// Gather `c[out] = a[src]` for every output element.
pub(crate) fn array_index_launch<T: CudaDType>(
    device: &DeviceCuda,
    c: &mut CudaBuffer<MaybeUninit<T>>,
    lc: &Layout<IxD>,
    a: &CudaBuffer<T>,
    base_layout: &Layout<IxD>,
    plan: &FancyPlan,
    indexer_buffers: &[&CudaBuffer<usize>],
) -> Result<()> {
    let n = plan.n_total;
    if n == 0 {
        return Ok(());
    }
    checked_grid(n)?;
    let body = render(GATHER_ENTRY, &[("@T@", T::CNAME)]);
    let src = assemble_source(T::INCLUDES, &body);
    let function =
        device.ordinal_obj().kernel_function(&make_key(device.ordinal_obj(), "rstsr_array_index", &src, &[])?)?;

    let exec = device.stream();
    let _ga = order_input(a, exec)?;
    let _gc_in = order_input(c, exec)?;
    let table = IndexerTable::upload(exec, plan, indexer_buffers)?;

    let base_f = FlatLayout::of(base_layout);
    let lc_f = FlatLayout::of(lc);
    let pack = LayoutPack::new(exec, &[(&base_f, true), (&lc_f, false)])?;

    FlatLaunch::new(exec, &function, n)
        .arg_buf(&*c)
        .arg_buf(a)
        .arg_u64(table.ptr())
        .arg_i32(base_layout.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(base_f.offset)
        .arg_u64(pack.strides[1])
        .arg_usize(lc_f.offset)
        .arg_i32(plan.consec as i32)
        .arg_usize(plan.n_bulk)
        .arg_usize(n)
        .launch()?;
    let _gc_out = order_output(c, exec)?;
    Ok(())
}

/// Scatter `a[dst] = cast(value[val])`; base positions run in parallel while
/// each base visits broadcast positions serially in device order.
pub(crate) fn array_index_assign_launch<TC, TV>(
    device: &DeviceCuda,
    a: &mut CudaBuffer<TC>,
    base_layout: &Layout<IxD>,
    value: &CudaBuffer<TV>,
    lvalue: &Layout<IxD>,
    plan: &FancyPlan,
    indexer_buffers: &[&CudaBuffer<usize>],
) -> Result<()>
where
    TC: CudaDType,
    TV: CudaDType + DTypeCastAPI<TC>,
{
    let n_base = plan.n_base;
    if n_base == 0 || plan.n_bulk == 0 {
        return Ok(());
    }
    checked_grid(n_base)?;
    let cast = cast_expr_c(TV::CNAME, TC::CNAME, "v[val]")?;
    let body = render(SCATTER_ENTRY, &[("@TC@", TC::CNAME), ("@TV@", TV::CNAME), ("@CAST@", cast.as_str())]);
    let mut includes: Vec<&'static str> = TV::INCLUDES.to_vec();
    for inc in TC::INCLUDES.iter().copied() {
        if !includes.contains(&inc) {
            includes.push(inc);
        }
    }
    let src = assemble_source(&includes, &body);
    let function =
        device.ordinal_obj().kernel_function(&make_key(device.ordinal_obj(), "rstsr_array_index_assign", &src, &[])?)?;

    let exec = device.stream();
    let _ga = order_input(a, exec)?;
    let _gv = order_input(value, exec)?;
    let table = IndexerTable::upload(exec, plan, indexer_buffers)?;

    let base_f = FlatLayout::of(base_layout);
    let lv_f = FlatLayout::of(lvalue);
    let pack = LayoutPack::new(exec, &[(&base_f, true), (&lv_f, false)])?;

    FlatLaunch::new(exec, &function, n_base)
        .arg_buf(a)
        .arg_buf(value)
        .arg_u64(table.ptr())
        .arg_i32(base_layout.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(base_f.offset)
        .arg_u64(pack.strides[1])
        .arg_usize(lv_f.offset)
        .arg_i32(plan.consec as i32)
        .arg_usize(plan.n_bulk)
        .arg_usize(n_base)
        .launch()?;
    let _ga_out = order_output(a, exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(shape: &[usize], strides: &[isize], offset: usize) -> Layout<IxD> {
        Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), offset).unwrap()
    }

    #[test]
    fn plan_broadcast_factors_and_effective_strides() {
        let la = layout(&[2, 4, 3], &[12, 3, 1], 0);
        let base = layout(&[2], &[12], 0);
        let idx0 = layout(&[2, 1], &[3, 9], 2);
        let idx1 = layout(&[3], &[2], 1);
        let metas = [IndexerLayout { src_axis: 1, layout: &idx0 }, IndexerLayout { src_axis: 2, layout: &idx1 }];
        let row = FancyPlan::new(&la, &base, &metas, 1, RowMajor, "t").unwrap();
        assert_eq!(row.bulk_shape, vec![2, 3]);
        assert_eq!(row.bulk_factors, vec![3, 1]);
        assert_eq!(row.n_base, 2);
        assert_eq!(row.n_bulk, 6);
        assert_eq!(row.n_total, 12);
        assert_eq!(row.out_shape(), vec![2, 2, 3]);
        assert_eq!(row.indexers[0].start_k, 0);
        assert_eq!(row.indexers[0].eff_strides, vec![3, 0]);
        assert_eq!(row.indexers[0].axis_stride, 3);
        assert_eq!(row.indexers[1].start_k, 1);
        assert_eq!(row.indexers[1].eff_strides, vec![0, 2]);
        assert_eq!(row.indexers[1].layout_offset, 1);

        let col = FancyPlan::new(&la, &base, &metas, 1, ColMajor, "t").unwrap();
        assert_eq!(col.bulk_factors, vec![1, 2]);
        assert_eq!(col.n_total, 12);
    }

    #[test]
    fn plan_rank_zero_and_mixed_rank() {
        let la = layout(&[5, 4], &[4, 1], 0);
        let base = layout(&[4], &[1], 0);
        let idx0 = layout(&[], &[], 0);
        let idx1 = layout(&[3], &[1], 0);
        let metas = [IndexerLayout { src_axis: 0, layout: &idx0 }, IndexerLayout { src_axis: 0, layout: &idx1 }];
        // Duplicate source axes are rejected; use one indexer for the rank-0 case.
        assert!(FancyPlan::new(&la, &base, &metas, 0, RowMajor, "t").is_err());

        let metas0 = [IndexerLayout { src_axis: 0, layout: &idx0 }];
        let p0 = FancyPlan::new(&la, &base, &metas0, 0, RowMajor, "t").unwrap();
        assert!(p0.bulk_shape.is_empty());
        assert!(p0.bulk_factors.is_empty());
        assert_eq!(p0.n_bulk, 1);
        assert_eq!(p0.out_shape(), vec![4]);
        assert_eq!(p0.indexers[0].start_k, 0);
        assert!(p0.indexers[0].eff_strides.is_empty());

        let la2 = layout(&[3, 2, 4], &[8, 4, 1], 0);
        let base2 = layout(&[4], &[1], 0);
        let mixed0 = layout(&[], &[], 0);
        let mixed1 = layout(&[2, 4], &[4, 1], 0);
        let mixed = [IndexerLayout { src_axis: 0, layout: &mixed0 }, IndexerLayout { src_axis: 1, layout: &mixed1 }];
        let p = FancyPlan::new(&la2, &base2, &mixed, 0, RowMajor, "t").unwrap();
        assert_eq!(p.bulk_shape, vec![2, 4]);
        assert_eq!(p.bulk_factors, vec![4, 1]);
        assert_eq!(p.out_shape(), vec![2, 4, 4]);
        assert_eq!(p.indexers[0].start_k, 2);
        assert_eq!(p.indexers[0].eff_strides, vec![0, 0]);
        assert_eq!(p.indexers[1].start_k, 0);
        assert_eq!(p.indexers[1].eff_strides, vec![4, 1]);
    }

    #[test]
    fn plan_accepts_empty_broadcast_and_rejects_bad_metadata() {
        let la = layout(&[2, 3, 4], &[12, 4, 1], 0);
        let base = layout(&[4], &[1], 0);
        let empty0 = layout(&[0], &[1], 0);
        let one1 = layout(&[1], &[1], 0);
        let metas = [IndexerLayout { src_axis: 0, layout: &empty0 }, IndexerLayout { src_axis: 1, layout: &one1 }];
        let p = FancyPlan::new(&la, &base, &metas, 0, RowMajor, "t").unwrap();
        assert_eq!(p.bulk_shape, vec![0]);
        assert_eq!(p.n_bulk, 0);
        assert_eq!(p.n_total, 0);
        assert_eq!(p.out_shape(), vec![0, 4]);

        let bad_a = layout(&[2], &[1], 0);
        let bad_b = layout(&[3], &[1], 0);
        let bad = [IndexerLayout { src_axis: 0, layout: &bad_a }, IndexerLayout { src_axis: 1, layout: &bad_b }];
        assert!(matches!(
            FancyPlan::new(&la, &base, &bad, 0, RowMajor, "t").unwrap_err().inner,
            RSTSRError::InvalidLayout(_)
        ));

        let dup = [IndexerLayout { src_axis: 0, layout: &bad_a }, IndexerLayout { src_axis: 0, layout: &bad_a }];
        assert!(FancyPlan::new(&la, &base, &dup, 0, RowMajor, "t").is_err());
        let out_of_range = [IndexerLayout { src_axis: 3, layout: &bad_a }];
        assert!(FancyPlan::new(&la, &base, &out_of_range, 0, RowMajor, "t").is_err());
        assert!(FancyPlan::new(&la, &base, &[], 0, RowMajor, "t").is_err());

        let too_deep_base = layout(&[2, 3, 4], &[12, 4, 1], 0);
        let one = [IndexerLayout { src_axis: 2, layout: &one1 }];
        assert!(FancyPlan::new(&la, &too_deep_base, &one, 4, RowMajor, "t").is_err());

        // Shape mismatch on output/value layout is structural.
        let p_out = FancyPlan::new(&la, &base, &metas, 0, RowMajor, "t").unwrap();
        let wrong_lc = layout(&[1, 4], &[4, 1], 0);
        assert!(p_out.check_out_shape(&wrong_lc, "t").is_err());
        let right_lc = layout(&[0, 4], &[4, 1], 0);
        assert!(p_out.check_out_shape(&right_lc, "t").is_ok());
    }

    #[test]
    fn table_words_layout_and_bytes() {
        let la = layout(&[2, 4, 3], &[12, 3, 1], 0);
        let base = layout(&[2], &[12], 0);
        let idx0 = layout(&[2, 1], &[3, 9], 2);
        let idx1 = layout(&[3], &[2], 1);
        let metas = [IndexerLayout { src_axis: 1, layout: &idx0 }, IndexerLayout { src_axis: 2, layout: &idx1 }];
        let row = FancyPlan::new(&la, &base, &metas, 1, RowMajor, "t").unwrap();
        let words = row.table_words(&[0x1111, 0x2222]).unwrap();
        assert_eq!(words, vec![
            2,
            2,
            2,
            3,
            3,
            1,
            0x1111,
            2,
            3_isize as usize as u64,
            0,
            3_isize as usize as u64,
            0,
            0x2222,
            1,
            1_isize as usize as u64,
            1,
            0,
            2_isize as usize as u64,
        ]);
        assert_eq!(words.len(), 2 + 2 * 2 + 2 * (4 + 2));
        let bytes = row.table_bytes(&[0x1111, 0x2222]).unwrap();
        assert_eq!(bytes.len(), words.len() * 8);
        let roundtrip: Vec<u64> = bytes.as_chunks::<8>().0.iter().map(|chunk| u64::from_ne_bytes(*chunk)).collect();
        assert_eq!(roundtrip, words);
        assert!(row.table_words(&[1]).is_err());

        let la_r0 = layout(&[2, 4], &[4, 1], 0);
        let base_r0 = layout(&[4], &[1], 0);
        let idx0_r0 = layout(&[], &[], 0);
        let metas0 = [IndexerLayout { src_axis: 0, layout: &idx0_r0 }];
        let p0 = FancyPlan::new(&la_r0, &base_r0, &metas0, 0, RowMajor, "t").unwrap();
        assert_eq!(p0.table_words(&[7]).unwrap(), vec![1, 0, 7, 0, 4_isize as usize as u64, 0]);
    }

    #[test]
    fn kernels_render_completely_without_atomics() {
        let gather = render(GATHER_ENTRY, &[("@T@", "double")]);
        assert!(!gather.contains('@'), "gather: unsubstituted token");
        assert!(gather.contains("void rstsr_array_index("));
        assert!(gather.contains("c[out_off] = a[base_off];"));
        assert!(gather.contains("bulk_factor[k]"));
        assert!(!gather.contains("atomic"));

        let cast = cast_expr_c("int", "double", "v[val]").unwrap();
        let scatter = render(SCATTER_ENTRY, &[("@TC@", "double"), ("@TV@", "int"), ("@CAST@", cast.as_str())]);
        assert!(!scatter.contains('@'), "scatter: unsubstituted token");
        assert!(scatter.contains("void rstsr_array_index_assign("));
        assert!(scatter.contains("a[dst] = ((double)(v[val]));"));
        assert!(scatter.contains("for (rstsr_usz bf = 0; bf < n_bulk; ++bf)"));
        assert!(!scatter.contains("atomic"));
    }
}
