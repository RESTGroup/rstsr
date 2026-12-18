//! Fixed-grid compaction kernels for `nonzero` and mask indexing.
//!
//! The count, block scan and emit launches are shared by `nonzero` and
//! `mask_select`. Every nonempty operand is split into at most
//! [`MAX_BLOCKS`] contiguous linear chunks (`chunk = ceil(n / grid)`, so a chunk
//! need not be [`BLOCK`] entries long); each chunk is covered by one
//! [`BLOCK`]-thread block striding over it. Each emit launch re-evaluates the
//! same predicate over the same chunk/tile plan and consumes the block offsets
//! written by the count and scan passes. There are no atomics, so the result
//! order is deterministic and independent of thread scheduling.

use core::mem::MaybeUninit;

use crate::buffer::CudaBuffer;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, checked_grid, make_key, order_input, order_output, FlatLaunch, BLOCK};
use crate::kernels_ops::{FlatLayout, KernelScratch, LayoutPack};
use crate::prelude_dev::*;

#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

use super::exprs::nonzero;
use super::reduce_unary::render;

/// Largest grid used by the count and emit passes.
pub(crate) const MAX_BLOCKS: usize = 256;

/// Host-side fixed-grid plan: `grid` blocks of `chunk` consecutive entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompactionPlan {
    pub n: usize,
    pub grid: usize,
    pub chunk: usize,
}

impl CompactionPlan {
    pub(crate) fn new(n: usize) -> Self {
        if n == 0 {
            return Self { n, grid: 0, chunk: 0 };
        }
        let grid = n.div_ceil(BLOCK as usize).min(MAX_BLOCKS);
        let chunk = n.div_ceil(grid);
        Self { n, grid, chunk }
    }

    /// Half-open linear range owned by block `b`; every block is nonempty for `n > 0`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn block_range(&self, b: usize) -> (usize, usize) {
        debug_assert!(b < self.grid);
        let start = b * self.chunk;
        let end = start + self.chunk.min(self.n - start);
        (start, end)
    }
}

/// Shared ordered tile-prefix helper. All threads of a block participate in
/// every tile; tail lanes carry `0` and the block total is broadcast through
/// shared memory. The warp loop is bounded by the runtime `warpSize` so the
/// same source covers CUDA's 32-lane warps and HIP's 32/64-lane waves.
pub(crate) const PREFIX_HELPER: &str = r#"
#define RSTSR_COMPACT_MAX_WARPS 8

__device__ __forceinline__ rstsr_usz rstsr_compact_tile_prefix(
    rstsr_usz x,
    rstsr_usz* warp_totals,
    rstsr_usz* warp_prefix,
    rstsr_usz* block_total)
{
    const int tid = (int)threadIdx.x;
    const int ws = warpSize;
    const int lane = tid % ws;
    const int wid = tid / ws;
    const int nw = (int)(blockDim.x / ws);
    rstsr_usz incl = x;
    for (int off = 1; off < ws; off <<= 1) {
        const rstsr_usz y = __shfl_up_sync(RSTSR_WARP_MASK, incl, off);
        if (lane >= off) incl += y;
    }
    if (lane == ws - 1) warp_totals[wid] = incl;
    __syncthreads();
    if (tid == 0) {
        rstsr_usz sum = 0;
        for (int w = 0; w < nw; ++w) {
            warp_prefix[w] = sum;
            sum += warp_totals[w];
        }
        *block_total = sum;
    }
    __syncthreads();
    return incl + warp_prefix[wid];
}
"#;

const COUNT_ENTRY: &str = r#"
extern "C" __global__ void rstsr_compact_count(
    const @T@* __restrict__ a,
    int rank,
    const rstsr_usz* __restrict__ shape,
    const rstsr_usz* __restrict__ strides,
    rstsr_usz offset,
    int col_major,
    rstsr_usz n,
    rstsr_usz chunk,
    rstsr_usz* __restrict__ totals)
{
    __shared__ rstsr_usz warp_totals[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz warp_prefix[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz block_total;
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    const rstsr_usz end = start + ((chunk < (n - start)) ? chunk : (n - start));
    rstsr_usz running = 0;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz lin = base + (rstsr_usz)threadIdx.x;
        rstsr_usz x = 0;
        if (lin < end) {
            const rstsr_usz off = rstsr_iter_offset(lin, rank, shape, strides, offset, col_major);
            x = rstsr_compact_pred(a, off);
        }
        (void)rstsr_compact_tile_prefix(x, warp_totals, warp_prefix, &block_total);
        running += block_total;
    }
    if (threadIdx.x == 0) totals[b] = running;
}
"#;

const SCAN_ENTRY: &str = r#"
extern "C" __global__ void rstsr_compact_scan(
    const rstsr_usz* __restrict__ totals,
    rstsr_usz* __restrict__ offsets,
    rstsr_usz nblocks)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    rstsr_usz acc = 0;
    for (rstsr_usz b = 0; b < nblocks; ++b) {
        offsets[b] = acc;
        acc += totals[b];
    }
    offsets[nblocks] = acc;
}
"#;

const NONZERO_FILL_ENTRY: &str = r#"
extern "C" __global__ void rstsr_nonzero_fill(
    const rstsr_usz* __restrict__ out_ptrs,
    const @T@* __restrict__ a,
    int rank,
    const rstsr_usz* __restrict__ shape,
    const rstsr_usz* __restrict__ strides,
    rstsr_usz offset,
    int col_major,
    const rstsr_usz* __restrict__ offsets,
    rstsr_usz n,
    rstsr_usz chunk)
{
    __shared__ rstsr_usz warp_totals[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz warp_prefix[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz block_total;
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    const rstsr_usz end = start + ((chunk < (n - start)) ? chunk : (n - start));
    const rstsr_usz block_base = offsets[b];
    rstsr_usz running = 0;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz lin = base + (rstsr_usz)threadIdx.x;
        rstsr_usz x = 0;
        if (lin < end) {
            const rstsr_usz off = rstsr_iter_offset(lin, rank, shape, strides, offset, col_major);
            x = rstsr_compact_pred(a, off);
        }
        const rstsr_usz incl = rstsr_compact_tile_prefix(x, warp_totals, warp_prefix, &block_total);
        if (x) {
            const rstsr_usz j = block_base + running + (incl - 1);
            rstsr_usz rem = lin;
            if (col_major) {
                for (int d = 0; d < rank; ++d) {
                    const rstsr_usz coord = rem % shape[d];
                    rem /= shape[d];
                    reinterpret_cast<rstsr_usz*>(out_ptrs[d])[j] = coord;
                }
            } else {
                for (int d = rank - 1; d >= 0; --d) {
                    const rstsr_usz coord = rem % shape[d];
                    rem /= shape[d];
                    reinterpret_cast<rstsr_usz*>(out_ptrs[d])[j] = coord;
                }
            }
        }
        running += block_total;
    }
}
"#;

const MASK_SELECT_EMIT_ENTRY: &str = r#"
extern "C" __global__ void rstsr_mask_select_emit(
    @T@* __restrict__ c,
    const @T@* __restrict__ a,
    const bool* __restrict__ mask,
    const rstsr_usz* __restrict__ offsets,
    int arank,
    int dm,
    const rstsr_usz* __restrict__ ashape,
    const rstsr_usz* __restrict__ astrides,
    rstsr_usz aoffset,
    const rstsr_usz* __restrict__ mshape,
    const rstsr_usz* __restrict__ mstrides,
    rstsr_usz moffset,
    int col_major,
    rstsr_usz n,
    rstsr_usz chunk,
    rstsr_usz nblocks,
    rstsr_usz bsize)
{
    __shared__ rstsr_usz warp_totals[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz warp_prefix[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz block_total;
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    const rstsr_usz end = start + ((chunk < (n - start)) ? chunk : (n - start));
    const rstsr_usz block_base = offsets[b];
    const rstsr_usz count = offsets[nblocks];
    const int trank = arank - dm;
    const rstsr_usz* tail_shape = ashape + dm;
    const rstsr_usz* tail_strides = astrides + dm;
    rstsr_usz running = 0;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz lin = base + (rstsr_usz)threadIdx.x;
        rstsr_usz x = 0;
        rstsr_usz moff = 0;
        if (lin < end) {
            moff = rstsr_iter_offset(lin, dm, mshape, mstrides, moffset, col_major);
            x = rstsr_compact_pred(mask, moff);
        }
        const rstsr_usz incl = rstsr_compact_tile_prefix(x, warp_totals, warp_prefix, &block_total);
        if (x) {
            const rstsr_usz j = block_base + running + (incl - 1);
            const rstsr_usz src_base = rstsr_iter_offset(lin, dm, mshape, astrides, aoffset, col_major);
            for (rstsr_usz t = 0; t < bsize; ++t) {
                const rstsr_usz tail_off =
                    rstsr_iter_offset(t, trank, tail_shape, tail_strides, (rstsr_usz)0, col_major);
                const rstsr_usz out_off = col_major ? (j + count * t) : (j * bsize + t);
                c[out_off] = a[src_base + tail_off];
            }
        }
        running += block_total;
    }
}
"#;

const MASK_SELECT_0D_ENTRY: &str = r#"
extern "C" __global__ void rstsr_mask_select_0d(
    @T@* __restrict__ c,
    const @T@* __restrict__ a,
    const bool* __restrict__ mask,
    int arank,
    const rstsr_usz* __restrict__ ashape,
    const rstsr_usz* __restrict__ astrides,
    rstsr_usz aoffset,
    rstsr_usz moffset,
    int col_major,
    rstsr_usz n)
{
    const rstsr_usz t = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (t >= n) return;
    if (rstsr_compact_pred(mask, moffset) == 0) return;
    const rstsr_usz src = rstsr_iter_offset(t, arank, ashape, astrides, aoffset, col_major);
    c[t] = a[src];
}
"#;

const MASK_FILL_ENTRY: &str = r#"
extern "C" __global__ void rstsr_mask_fill(
    @T@* __restrict__ a,
    const bool* __restrict__ mask,
    int arank,
    const rstsr_usz* __restrict__ ashape,
    const rstsr_usz* __restrict__ astrides,
    rstsr_usz aoffset,
    const rstsr_usz* __restrict__ mstrides,
    rstsr_usz moffset,
    int dm,
    int col_major,
    @T@ value,
    rstsr_usz n)
{
    const rstsr_usz lin = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (lin >= n) return;
    rstsr_usz a_off = aoffset;
    rstsr_usz m_off = moffset;
    rstsr_usz rem = lin;
    if (col_major) {
        for (int ax = 0; ax < arank; ++ax) {
            const rstsr_usz coord = rem % ashape[ax];
            rem /= ashape[ax];
            a_off += coord * astrides[ax];
            if (ax < dm) m_off += coord * mstrides[ax];
        }
    } else {
        for (int ax = arank - 1; ax >= 0; --ax) {
            const rstsr_usz coord = rem % ashape[ax];
            rem /= ashape[ax];
            a_off += coord * astrides[ax];
            if (ax < dm) m_off += coord * mstrides[ax];
        }
    }
    if (rstsr_compact_pred(mask, m_off) != 0) a[a_off] = value;
}
"#;

/// Predicate helper shared by count and emit sources: one definition of the
/// element test per rendered dtype, so the count and emit passes cannot drift.
fn pred_helper(cname: &str) -> String {
    let pred = nonzero(cname, "p[off]");
    format!(
        "\n__device__ __forceinline__ rstsr_usz rstsr_compact_pred(const {cname}* p, rstsr_usz off)\n{{\n    return ({pred}) ? (rstsr_usz)1 : (rstsr_usz)0;\n}}\n"
    )
}

fn with_pred(cname: &str, entry: &str) -> String {
    format!("{}\n{}", pred_helper(cname), render(entry, &[("@T@", cname)]))
}

pub(crate) fn count_body(cname: &str) -> String {
    format!("{PREFIX_HELPER}\n{}", with_pred(cname, COUNT_ENTRY))
}

pub(crate) fn scan_body() -> &'static str {
    SCAN_ENTRY
}

pub(crate) fn nonzero_fill_body(cname: &str) -> String {
    format!("{PREFIX_HELPER}\n{}", with_pred(cname, NONZERO_FILL_ENTRY))
}

pub(crate) fn mask_select_emit_body(cname: &str) -> String {
    format!("{PREFIX_HELPER}\n{}\n{}", pred_helper("bool"), render(MASK_SELECT_EMIT_ENTRY, &[("@T@", cname)]))
}

pub(crate) fn mask_select_0d_body(cname: &str) -> String {
    format!("{}\n{}", pred_helper("bool"), render(MASK_SELECT_0D_ENTRY, &[("@T@", cname)]))
}

pub(crate) fn mask_fill_body(cname: &str) -> String {
    format!("{}\n{}", pred_helper("bool"), render(MASK_FILL_ENTRY, &[("@T@", cname)]))
}

fn load_kernel(device: &DeviceCuda, name: &str, source: &str) -> Result<std::sync::Arc<cudarc::driver::CudaFunction>> {
    let key = make_key(device.ordinal_obj(), name, source, &[])?;
    device.ordinal_obj().kernel_function(&key)
}

fn count_launch<T: CudaDType>(
    device: &DeviceCuda,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    totals: &CudaBuffer<usize>,
) -> Result<()> {
    let n = la.size();
    let plan = CompactionPlan::new(n);
    if n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let source = assemble_source(T::INCLUDES, &count_body(T::CNAME));
    let function = load_kernel(device, "rstsr_compact_count", &source)?;
    let la_f = FlatLayout::of(la);
    let pack = LayoutPack::new(exec, &[(&la_f, true)])?;
    let col_major = device.default_order() == ColMajor;
    FlatLaunch::new(exec, &function, plan.grid)
        .arg_buf(a)
        .arg_i32(la.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(la_f.offset)
        .arg_i32(col_major as i32)
        .arg_usize(n)
        .arg_usize(plan.chunk)
        .arg_buf(totals)
        .explicit_shape((plan.grid as u32, 1, 1), (BLOCK, 1, 1))
        .launch()?;
    Ok(())
}

pub(crate) fn scan_launch(
    device: &DeviceCuda,
    totals: &CudaBuffer<usize>,
    offsets: &CudaBuffer<usize>,
    nblocks: usize,
) -> Result<()> {
    let exec = device.stream();
    let source = assemble_source(&[], scan_body());
    let function = load_kernel(device, "rstsr_compact_scan", &source)?;
    FlatLaunch::new(exec, &function, 1)
        .arg_buf(totals)
        .arg_buf(offsets)
        .arg_usize(nblocks)
        .explicit_shape((1, 1, 1), (1, 1, 1))
        .launch()?;
    Ok(())
}

fn nonzero_emit_launch<T: CudaDType>(
    device: &DeviceCuda,
    table: &KernelScratch,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    offsets: &CudaBuffer<usize>,
    plan: CompactionPlan,
) -> Result<()> {
    let exec = device.stream();
    let source = assemble_source(T::INCLUDES, &nonzero_fill_body(T::CNAME));
    let function = load_kernel(device, "rstsr_nonzero_fill", &source)?;
    let la_f = FlatLayout::of(la);
    let pack = LayoutPack::new(exec, &[(&la_f, true)])?;
    let col_major = device.default_order() == ColMajor;
    FlatLaunch::new(exec, &function, plan.grid)
        .arg_u64(table.ptr_at(0))
        .arg_buf(a)
        .arg_i32(la.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(la_f.offset)
        .arg_i32(col_major as i32)
        .arg_buf(offsets)
        .arg_usize(plan.n)
        .arg_usize(plan.chunk)
        .explicit_shape((plan.grid as u32, 1, 1), (BLOCK, 1, 1))
        .launch()?;
    Ok(())
}

/// Count the nonzero entries in the device default order. The block totals
/// are read back and summed on the host; empty operands return before any
/// scratch or launch.
pub(crate) fn nonzero_count_device<T: CudaDType>(
    device: &DeviceCuda,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
) -> Result<usize> {
    let n = la.size();
    if n == 0 {
        return Ok(0);
    }
    let plan = CompactionPlan::new(n);
    let exec = device.stream();
    let _ga = order_input(a, exec)?;
    let totals = CudaBuffer::<usize>::new_f(exec, plan.grid)?;
    count_launch(device, a, la, &totals)?;
    let host = crate::transfer::d2h_full(&totals)?;
    host.iter().try_fold(0usize, |acc, &v| {
        acc.checked_add(v).ok_or_else(|| rstsr_error!(UnImplemented, "nonzero_count: total count overflows usize"))
    })
}

/// Fill the coordinate buffers from the count/scan/emit pipeline. The caller
/// has validated the buffers and handled the empty/0-d cases.
pub(crate) fn nonzero_fill_device<T: CudaDType>(
    device: &DeviceCuda,
    out: &mut [&mut CudaBuffer<MaybeUninit<usize>>],
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
) -> Result<()> {
    let n = la.size();
    let plan = CompactionPlan::new(n);
    let exec = device.stream();
    let _ga = order_input(a, exec)?;
    let totals = CudaBuffer::<usize>::new_f(exec, plan.grid)?;
    let offsets = CudaBuffer::<usize>::new_f(exec, plan.grid + 1)?;
    count_launch(device, a, la, &totals)?;
    scan_launch(device, &totals, &offsets, plan.grid)?;

    let mut order_in = Vec::with_capacity(out.len());
    let mut ptrs = Vec::with_capacity(out.len());
    for buf in out.iter() {
        let buf: &CudaBuffer<MaybeUninit<usize>> = buf;
        order_in.push(order_input(buf, exec)?);
        ptrs.push(buf.device_ptr_on(exec) as u64);
    }
    let mut bytes = Vec::with_capacity(ptrs.len() * 8);
    for ptr in ptrs {
        bytes.extend_from_slice(&ptr.to_ne_bytes());
    }
    let table = KernelScratch::new(exec, &bytes)?;
    nonzero_emit_launch(device, &table, a, la, &offsets, plan)?;

    let mut order_out = Vec::with_capacity(out.len());
    for buf in out.iter() {
        let buf: &CudaBuffer<MaybeUninit<usize>> = buf;
        order_out.push(order_output(buf, exec)?);
    }
    drop(order_out);
    drop(order_in);
    Ok(())
}

/// Dispatches `mask_select`: the 0-d mask path is one gather launch over the
/// trailing block; the general path runs count, scan and canonical-placement
/// emit over the mask. The caller has validated the layouts and handled the
/// empty paths; it also guarantees the output capacity (at least `count * B`,
/// not validated on the host).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mask_select_device<T: CudaDType>(
    device: &DeviceCuda,
    c: &mut CudaBuffer<MaybeUninit<T>>,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    mask: &CudaBuffer<bool>,
    lm: &Layout<IxD>,
    dm: usize,
    bsize: usize,
    col_major: bool,
) -> Result<()> {
    let exec = device.stream();

    if dm == 0 {
        let grid = checked_grid(bsize)?;
        let _ga = order_input(a, exec)?;
        let _gm = order_input(mask, exec)?;
        let _gc_in = order_input(c, exec)?;
        let source = assemble_source(T::INCLUDES, &mask_select_0d_body(T::CNAME));
        let function = load_kernel(device, "rstsr_mask_select_0d", &source)?;
        let la_f = FlatLayout::of(la);
        let pack = LayoutPack::new(exec, &[(&la_f, true)])?;
        FlatLaunch::new(exec, &function, bsize)
            .arg_buf(&*c)
            .arg_buf(a)
            .arg_buf(mask)
            .arg_i32(la.ndim() as i32)
            .arg_u64(pack.shapes[0])
            .arg_u64(pack.strides[0])
            .arg_usize(la_f.offset)
            .arg_usize(lm.offset())
            .arg_i32(col_major as i32)
            .arg_usize(bsize)
            .explicit_shape((grid, 1, 1), (BLOCK, 1, 1))
            .launch()?;
        let _gc_out = order_output(c, exec)?;
        return Ok(());
    }

    let n_mask = lm.size();
    // A zero-entry mask (count == 0) or a zero trailing block writes nothing.
    if n_mask == 0 || bsize == 0 || c.is_empty() {
        return Ok(());
    }
    let plan = CompactionPlan::new(n_mask);
    let _ga = order_input(a, exec)?;
    let _gm = order_input(mask, exec)?;
    let _gc_in = order_input(c, exec)?;
    let totals = CudaBuffer::<usize>::new_f(exec, plan.grid)?;
    let offsets = CudaBuffer::<usize>::new_f(exec, plan.grid + 1)?;
    count_launch(device, mask, lm, &totals)?;
    scan_launch(device, &totals, &offsets, plan.grid)?;

    let la_f = FlatLayout::of(la);
    let lm_f = FlatLayout::of(lm);
    let pack = LayoutPack::new(exec, &[(&lm_f, true), (&la_f, true)])?;
    let source = assemble_source(T::INCLUDES, &mask_select_emit_body(T::CNAME));
    let function = load_kernel(device, "rstsr_mask_select_emit", &source)?;
    FlatLaunch::new(exec, &function, plan.grid)
        .arg_buf(&*c)
        .arg_buf(a)
        .arg_buf(mask)
        .arg_buf(&offsets)
        .arg_i32(la.ndim() as i32)
        .arg_i32(dm as i32)
        .arg_u64(pack.shapes[1])
        .arg_u64(pack.strides[1])
        .arg_usize(la_f.offset)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(lm_f.offset)
        .arg_i32(col_major as i32)
        .arg_usize(n_mask)
        .arg_usize(plan.chunk)
        .arg_usize(plan.grid)
        .arg_usize(bsize)
        .explicit_shape((plan.grid as u32, 1, 1), (BLOCK, 1, 1))
        .launch()?;
    let _gc_out = order_output(c, exec)?;
    Ok(())
}

/// Elementwise masked store: one thread per destination element in device
/// order. The caller has validated the layouts and handled empty operands.
pub(crate) fn mask_fill_device<T: CudaDType>(
    device: &DeviceCuda,
    a: &mut CudaBuffer<T>,
    la: &Layout<IxD>,
    mask: &CudaBuffer<bool>,
    lm: &Layout<IxD>,
    value: T,
) -> Result<()> {
    let n = la.size();
    if n == 0 || lm.size() == 0 {
        return Ok(());
    }
    let grid = checked_grid(n)?;
    let exec = device.stream();
    let _ga_in = order_input(a, exec)?;
    let _gm = order_input(mask, exec)?;
    let la_f = FlatLayout::of(la);
    let lm_f = FlatLayout::of(lm);
    let pack = LayoutPack::new(exec, &[(&la_f, true), (&lm_f, false)])?;
    let source = assemble_source(T::INCLUDES, &mask_fill_body(T::CNAME));
    let function = load_kernel(device, "rstsr_mask_fill", &source)?;
    let mut value_bytes = vec![0u8; core::mem::size_of::<T>()];
    // SAFETY: `T` is a plain scalar; its bytes are its on-device representation.
    unsafe {
        core::ptr::copy_nonoverlapping(
            core::ptr::addr_of!(value) as *const u8,
            value_bytes.as_mut_ptr(),
            core::mem::size_of::<T>(),
        );
    }
    let col_major = device.default_order() == ColMajor;
    FlatLaunch::new(exec, &function, n)
        .arg_buf(a)
        .arg_buf(mask)
        .arg_i32(la.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(la_f.offset)
        .arg_u64(pack.strides[1])
        .arg_usize(lm_f.offset)
        .arg_i32(lm.ndim() as i32)
        .arg_i32(col_major as i32)
        .arg_bytes(&value_bytes)
        .arg_usize(n)
        .explicit_shape((grid, 1, 1), (BLOCK, 1, 1))
        .launch()?;
    let _ga_out = order_output(a, exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_boundaries_cover_without_gaps_or_overlaps() {
        for n in [0usize, 1, 255, 256, 257, 65536, 65537] {
            let plan = CompactionPlan::new(n);
            if n == 0 {
                assert_eq!(plan.grid, 0);
                assert_eq!(plan.chunk, 0);
                continue;
            }
            assert!(plan.grid >= 1 && plan.grid <= MAX_BLOCKS, "n={n}: grid={}", plan.grid);
            assert_eq!(plan.grid, n.div_ceil(BLOCK as usize).min(MAX_BLOCKS), "n={n}");
            let expected_chunk = n.div_ceil(plan.grid);
            assert_eq!(plan.chunk, expected_chunk, "n={n}");
            let mut next = 0;
            for b in 0..plan.grid {
                let (start, end) = plan.block_range(b);
                assert_eq!(start, next, "n={n}, b={b}: no gaps");
                assert!(start < end, "n={n}, b={b}: nonempty block");
                next = end;
            }
            assert_eq!(next, n, "n={n}: last block ends at n");
        }
    }

    #[test]
    fn scan_template_is_static_and_serial() {
        let src = scan_body();
        assert!(src.contains("void rstsr_compact_scan("));
        assert!(!src.contains('@'));
        assert!(src.contains("offsets[nblocks] = acc;"));
        assert!(!src.contains("atomic"));
    }

    #[test]
    fn rendered_sources_are_complete_and_atomic_free() {
        for cname in
            ["bool", "signed char", "int", "float", "double", "__half", "__nv_bfloat16", "rstsr_c32", "rstsr_c64"]
        {
            let count = count_body(cname);
            assert!(!count.contains('@'), "{cname}: count leaves a token");
            assert!(count.contains("void rstsr_compact_count("), "{cname}");
            assert!(count.contains("rstsr_compact_pred("), "{cname}");
            assert!(count.contains("rstsr_compact_tile_prefix("), "{cname}");
            assert!(count.contains("__shfl_up_sync(RSTSR_WARP_MASK"), "{cname}");
            assert!(count.contains(&nonzero(cname, "p[off]")), "{cname}: predicate");
            assert!(count.contains(&format!("const {cname}* p")), "{cname}: predicate param type");
            assert!(!count.contains("atomic"), "{cname}: atomics are forbidden");

            let fill = nonzero_fill_body(cname);
            assert!(!fill.contains('@'), "{cname}: fill leaves a token");
            assert!(fill.contains("void rstsr_nonzero_fill("), "{cname}");
            assert!(fill.contains("rstsr_compact_pred("), "{cname}");
            assert!(fill.contains("out_ptrs"), "{cname}");
            assert!(!fill.contains("atomic"), "{cname}: atomics are forbidden");

            let emit = mask_select_emit_body(cname);
            assert!(!emit.contains('@'), "{cname}: emit leaves a token");
            assert!(emit.contains("void rstsr_mask_select_emit("), "{cname}");
            assert!(emit.contains(&format!("{cname}* __restrict__ c")), "{cname}: emit c type");
            assert!(emit.contains("rstsr_compact_pred(mask, moff)"), "{cname}: emit predicate");
            assert!(emit.contains(&nonzero("bool", "p[off]")), "{cname}: bool predicate");
            assert!(!emit.contains("atomic"), "{cname}: atomics are forbidden");

            let gather = mask_select_0d_body(cname);
            assert!(!gather.contains('@'), "{cname}: 0-d leaves a token");
            assert!(gather.contains("void rstsr_mask_select_0d("), "{cname}");
            assert!(gather.contains(&format!("{cname}* __restrict__ c")), "{cname}");
            assert!(!gather.contains("atomic"), "{cname}");

            let mask_fill = mask_fill_body(cname);
            assert!(!mask_fill.contains('@'), "{cname}: mask_fill leaves a token");
            assert!(mask_fill.contains("void rstsr_mask_fill("), "{cname}");
            assert!(mask_fill.contains(&format!("{cname} value")), "{cname}");
            assert!(mask_fill.contains("a[a_off] = value;"), "{cname}");
            assert!(!mask_fill.contains("atomic"), "{cname}");
        }
    }
}
