//! The fused linalg poison-and-mark kernel: failed slices are NaN-filled
//! and the first failure is atomically recorded into the per-stream poison
//! slot — one launch, fully async, no host read.
//!
//! The rule decides which `info` values are "bad" (`potrf`: any nonzero;
//! `getrf`: negative only — a positive `info` is a valid factor).

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, make_key, FlatLaunch};
use crate::kernels_ops::KernelScratch;
use crate::linalg::util::nan_words;
use crate::prelude_dev::*;

/// Which `info` values mark a slice failed (the `map_lapack_info` table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfoRule {
    /// Any nonzero info fails the slice (`potrf`, `potri`, `syevd`, `gesvd`).
    AnyNonzero,
    /// Only negative info fails the slice (`getrf`: positive info is the
    /// pivot index where the factor became exactly singular).
    NegativeOnly,
}

impl InfoRule {
    /// The kernel's integer encoding.
    pub(crate) fn id(self) -> i32 {
        match self {
            InfoRule::AnyNonzero => 0,
            InfoRule::NegativeOnly => 1,
        }
    }
}

const POISON_BODY: &str = r#"
extern "C" __global__ void rstsr_linalg_poison(
    const int* info, @T@* data, const rstsr_usz* offsets,
    rstsr_usz n_slice, rstsr_usz rows, rstsr_usz cols,
    rstsr_usz stride_row, rstsr_usz stride_col,
    int rule, int routine, int* slot,
    rstsr_u64 nan_a, rstsr_u64 nan_b, rstsr_usz batch, rstsr_usz slice_base)
{
    // the NaN pattern, copied byte by byte: a wider store would be unaligned
    // for the 4-byte real components
    @T@ nv;
    const rstsr_u64 words[2] = {nan_a, nan_b};
    char* p = (char*)&nv;
    for (int b = 0; b < (int)sizeof(@T@); ++b) { p[b] = ((const char*)words)[b]; }
    for (rstsr_usz g = blockIdx.x; g < batch; g += gridDim.x) {
        int v = info[g];
        bool bad = (rule == 0) ? (v != 0) : (v < 0);
        if (!bad) continue;
        // first failure wins: only the thread that flips 0 -> 1 records details
        if (threadIdx.x == 0 && atomicExch(&slot[0], 1) == 0) {
            slot[1] = routine;
            slot[2] = (int)(slice_base + g);
            slot[3] = v;
        }
        for (rstsr_usz k = threadIdx.x; k < n_slice; k += blockDim.x) {
            rstsr_usz i = k / cols;
            rstsr_usz j = k - i * cols;
            data[offsets[g] + i * stride_row + j * stride_col] = nv;
        }
    }
}
"#;

/// Grid cap; the grid-stride loop over slices covers anything larger.
const MAX_BLOCKS: usize = 1 << 20;
/// Threads per block of the fill loop.
const BLOCK: u32 = 256;

/// Launch the fused poison-and-mark over `batch` slices of `data` (per-slice
/// element offsets in `offsets`, one 2-D stride geometry shared by all
/// slices); a failure of slice `g` is recorded as stack slice `slice_base + g`.
/// Enqueues only; nothing waits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn poison_and_mark<T: CudaDType>(
    device: &DeviceCuda,
    info: &CudaBuffer<i32>,
    data: *mut T,
    offsets: &[u64],
    n_slice: usize,
    rows: usize,
    cols: usize,
    stride_row: usize,
    stride_col: usize,
    rule: InfoRule,
    routine: i32,
    slot: &CudaBuffer<i32>,
    slice_base: usize,
) -> Result<()> {
    if offsets.is_empty() {
        return Ok(());
    }
    let exec = device.stream();
    let scratch = KernelScratch::new(exec, unsafe {
        // SAFETY: reading the offsets as their `u64` bytes for the upload
        std::slice::from_raw_parts(offsets.as_ptr() as *const u8, offsets.len() * 8)
    })?;
    let src = assemble_source(T::INCLUDES, &POISON_BODY.replace("@T@", T::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_linalg_poison", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let batch = offsets.len() as u64;
    let grid = batch.min(MAX_BLOCKS as u64) as u32;
    let (nan_a, nan_b) = nan_words::<T>();
    // SAFETY: `data` is the base pointer of the caller's live buffer, sized
    // for every slice the offsets name; the launch orders on `exec` only
    FlatLaunch::new(exec, &f, 0)
        .explicit_shape((grid.max(1), 1, 1), (BLOCK, 1, 1))
        .arg_buf(info)
        .arg_u64(data as u64)
        .arg_u64(scratch.ptr_at(0))
        .arg_u64(n_slice as u64)
        .arg_u64(rows as u64)
        .arg_u64(cols as u64)
        .arg_u64(stride_row as u64)
        .arg_u64(stride_col as u64)
        .arg_i32(rule.id())
        .arg_i32(routine)
        .arg_buf(slot)
        .arg_u64(nan_a)
        .arg_u64(nan_b)
        .arg_u64(batch)
        .arg_u64(slice_base as u64)
        .launch()
}
