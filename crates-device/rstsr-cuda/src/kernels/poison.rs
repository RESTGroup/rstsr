//! The fused linalg poison-and-mark kernel: a failed matrix is NaN-filled
//! and the failure is atomically recorded into the per-stream poison slot
//! (the first one of a stream wins) — one launch, fully async, no host read.
//! What a nonzero `info` means is the slot's [`InfoRule`].

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, make_key, FlatLaunch};
use crate::linalg::info::InfoRule;
use crate::linalg::util::nan_words;
use crate::prelude_dev::*;

const POISON_BODY: &str = r#"
extern "C" __global__ void rstsr_linalg_poison(
    const int* info, int negative_only, @T@* data, rstsr_usz n_slice, rstsr_usz cols,
    rstsr_usz stride_row, rstsr_usz stride_col,
    int routine, int* slot,
    rstsr_u64 nan_a, rstsr_u64 nan_b, rstsr_usz slice_base)
{
    int v = info[0];
    if (negative_only ? (v >= 0) : (v == 0)) return;
    // first failure wins: only the thread that flips 0 -> 1 records details
    if (blockIdx.x == 0 && threadIdx.x == 0 && atomicExch(&slot[0], 1) == 0) {
        slot[1] = routine;
        slot[2] = (int)slice_base;
        slot[3] = v;
    }
    // the NaN pattern, copied byte by byte: a wider store would be unaligned
    // for the 4-byte real components
    @T@ nv;
    const rstsr_u64 words[2] = {nan_a, nan_b};
    char* p = (char*)&nv;
    for (int b = 0; b < (int)sizeof(@T@); ++b) { p[b] = ((const char*)words)[b]; }
    for (rstsr_usz k = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; k < n_slice;
         k += (rstsr_usz)gridDim.x * blockDim.x) {
        rstsr_usz i = k / cols;
        rstsr_usz j = k - i * cols;
        data[i * stride_row + j * stride_col] = nv;
    }
}
"#;

/// Grid cap; the grid-stride loop over slices covers anything larger.
const MAX_BLOCKS: usize = 1 << 20;
/// Threads per block of the fill loop.
const BLOCK: usize = 256;

const READ_AND_CLEAR_BODY: &str = r#"
extern "C" __global__ void rstsr_linalg_poison_read_and_clear(int* slot, int* out)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = 0; i < 4; ++i) { out[i] = slot[i]; }
        for (int i = 0; i < 4; ++i) { slot[i] = 0; }
    }
}
"#;

/// Read the slot into `out` and clear it in one launch: a marker enqueued
/// before this launch is returned, one enqueued after it survives for the
/// next query. Enqueues only; the caller's D2H copy waits.
pub(crate) fn read_and_clear(device: &DeviceCuda, slot: &CudaBuffer<i32>, out: &CudaBuffer<i32>) -> Result<()> {
    let exec = device.stream();
    let src = assemble_source(&[], READ_AND_CLEAR_BODY);
    let key = make_key(device.ordinal_obj(), "rstsr_linalg_poison_read_and_clear", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    // SAFETY: both buffers are live; the launch orders on `exec` only
    FlatLaunch::new(exec, &f, 0).explicit_shape((1, 1, 1), (1, 1, 1)).arg_buf(slot).arg_buf(out).launch()
}

/// Launch the fused poison-and-mark on `a`: a failure NaN-fills every visible
/// element and records the stack slice `slice_base`. A 2-D view keeps its own
/// strides; a contiguous view of any other rank is one row of `len` columns
/// (the entries' eigenvalue outputs are fresh 1-D buffers). Enqueues only;
/// nothing waits.
pub(crate) fn poison_and_mark<T: CudaDType, D: DimAPI>(
    device: &DeviceCuda,
    info: &CudaBuffer<i32>,
    a: TensorView<'_, T, DeviceCuda, D>,
    routine: i32,
    slot: &CudaBuffer<i32>,
    slice_base: usize,
    rule: InfoRule,
) -> Result<()> {
    let exec = device.stream();
    let src = assemble_source(T::INCLUDES, &POISON_BODY.replace("@T@", T::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_linalg_poison", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let (rows, cols, stride_row, stride_col) = if a.ndim() == 2 {
        let stride = a.layout().stride();
        (a.shape()[0], a.shape()[1], stride[0] as usize, stride[1] as usize)
    } else {
        rstsr_assert!(
            a.c_contig(),
            UnImplemented,
            "the poison kernel covers a strided 2-D view or a contiguous view of any other rank"
        )?;
        (1, a.shape().as_ref().iter().product::<usize>(), 0, 1)
    };
    let n_slice = rows * cols;
    let grid = (n_slice / BLOCK + 1).min(MAX_BLOCKS) as u32;
    let (nan_a, nan_b) = nan_words::<T>();
    // SAFETY: `a` is a live view; the launch orders on `exec` only
    FlatLaunch::new(exec, &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK as u32, 1, 1))
        .arg_buf(info)
        .arg_i32((rule == InfoRule::NegativeOnly) as i32)
        .arg_u64(a.as_ptr() as u64)
        .arg_u64(n_slice as u64)
        .arg_u64(cols as u64)
        .arg_u64(stride_row as u64)
        .arg_u64(stride_col as u64)
        .arg_i32(routine)
        .arg_buf(slot)
        .arg_u64(nan_a)
        .arg_u64(nan_b)
        .arg_u64(slice_base as u64)
        .launch()
}
