//! `sort`/`argsort` along one axis: generated kernels and host launch geometry.
//!
//! # Ordering
//!
//! A line is the sequence of `axis_size` elements along `axis`; each slot carries the pair
//! `(value, pos)` where `pos` is the logical position `0..axis_size`. Pairs compare in the CPU
//! pair order: invalid sentinel slots (padding in the shared-memory tile) sort after every valid
//! slot and against each other by position; valid slots compare by value and then by `pos`
//! ascending. Ascending value order is the exact CPU `ExtSortCmp::ext_total_cmp` order (NaN last,
//! `-0.0 == 0.0`, complex part-wise lexicographic with NaN components last); descending treats
//! `ext_is_nan` values as a class after every non-NaN value (NaN-vs-NaN ties by position) and
//! flips the value comparator only for non-NaN pairs. The pair order is stable in the sense that
//! equal values keep their input (logical) order and raw bits, independent of input strides.
//!
//! # Tiers and geometry
//!
//! One block handles one line; `grid = min(n_lines, SORT_MAX_BLOCKS)` and lines beyond the grid
//! stride by `gridDim.x`. Every block has `BLOCK = 256` threads.
//!
//! - **Short (`axis_size <= SORT_SHORT_SIDE = 512`)**: one static shared-memory tile of up to 512
//!   pairs, bitonic-sorted in place. The tile is padded to the next power of two with zero values
//!   and sentinel position `axis_size`. There are no warp-shuffle or 32-lane assumptions; every
//!   stage ends in `__syncthreads()`.
//! - **Long (`axis_size > 512`)**: a bottom-up merge-path sort over the same tile. Each <= 512
//!   chunk is sorted with the bitonic tile and written to device scratch; bottom-up merge passes
//!   with run width `w = 512, 1024, ...` merge adjacent sorted runs of length `min(w, rest)` into
//!   the alternating scratch half using a binary-search merge path (one output element per thread
//!   iteration). The final sorted run is written to the output. A pass at width `w` performs
//!   `O(n_total log w)` pair comparisons (one binary search of range `<= w` per output element) and
//!   `O(n_total)` key/position moves; there are `ceil(log2(axis_size / 512))` merge passes. Chunk
//!   sorting is `O(n_total log^2 512)` comparisons, and the merge phase totals `O(n_total log^2
//!   axis_size)` comparisons, so the long tier is `O(axis_size log^2 axis_size)` per line overall,
//!   matching the short tier's bitonic comparison bound.
//!
//! Scratch is allocated only for the long tier: `2 * n_total` elements of the input dtype and
//! `2 * n_total` positions (`u64`), split at `n_total` into the two merge buffers. The kernel has
//! no atomics, CUB/Thrust, dynamic shared memory, PTX, or host fallback; output is written once
//! per element.
//!
//! # Reuse by comparator-based search
//!
//! [`is_nan_code`] and [`ascending_value_cmp_code`] are `pub(crate)` builders for comparator-based
//! search kernels such as `searchsorted`: each emits one C device function with the fixed name
//! [`SORT_IS_NAN_FN`] or [`SORT_CMP3_FN`] for the given C type name, using the exact CPU
//! `ext_is_nan`/`ext_total_cmp` rules (including the complex branch structure). A caller embeds
//! the returned definitions in its source and calls the named symbols; these helpers are the only
//! shared surface and remain crate-private.

use crate::backend::BACKEND_LOWER as backend;
use crate::buffer::TempBuffer;
use crate::dtype::{is_complex_cname, is_half_cname, CudaDType};
use crate::prelude_dev::*;

use super::reduce_plan::BLOCK;
use super::reduce_unary::render;

/// Axis lengths at or below this use the shared-memory bitonic tile.
pub(crate) const SORT_SHORT_SIDE: usize = 2 * BLOCK;
/// Upper bound on launched blocks; larger line counts use grid-stride.
pub(crate) const SORT_MAX_BLOCKS: usize = 65535;

/// Fixed device helper names emitted by the comparator builders.
pub(crate) const SORT_CMP3_FN: &str = "rstsr_sort_cmp3";
pub(crate) const SORT_IS_NAN_FN: &str = "rstsr_sort_is_nan";

/// Which output the shared kernel writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SortOp {
    Sort,
    Argsort,
}

impl SortOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sort => "sort",
            Self::Argsort => "argsort",
        }
    }

    pub(crate) fn entry(self) -> &'static str {
        match self {
            Self::Sort => "rstsr_sort_axes",
            Self::Argsort => "rstsr_argsort_axes",
        }
    }

    /// The C name of the output element type. Returns `tin` for `sort`; `argsort` always writes
    /// `usize`, spelled `unsigned long long` in generated C (the crate's `usize` C name).
    pub(crate) fn output_name(self, tin: &str) -> &str {
        match self {
            Self::Sort => tin,
            Self::Argsort => "unsigned long long",
        }
    }

    /// The C expression stored per output element, in terms of the pair `key` and `pos`.
    pub(crate) fn output_value(self) -> &'static str {
        match self {
            Self::Sort => "(key)",
            Self::Argsort => "(unsigned long long)(pos)",
        }
    }
}

/// Host-side geometry for one nonempty sort launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SortPlan {
    pub axis_size: usize,
    pub n_lines: usize,
    pub n_total: usize,
    /// Whether the long (scratch + merge) tier is used.
    pub long: bool,
    /// Long-tier scratch length per buffer (the keys and positions buffers each hold this many);
    /// zero for the short tier.
    pub scratch_len: usize,
    /// Blocks to launch (`min(n_lines, SORT_MAX_BLOCKS)`).
    pub grid: usize,
}

/// `next_pow2` for positive `n`; `0` maps to `1` so a zero-length tile is harmless.
#[cfg(test)]
pub(crate) fn next_pow2(n: usize) -> usize {
    let mut m = 1usize;
    while m < n {
        m <<= 1;
    }
    m
}

/// Number of blocks launched for `n_lines` nonempty lines.
pub(crate) fn grid_blocks(n_lines: usize) -> usize {
    n_lines.min(SORT_MAX_BLOCKS)
}

/// Number of merge passes for `axis_size` (`w = 512, 1024, ... < axis_size`).
#[cfg(test)]
pub(crate) fn merge_pass_count(axis_size: usize) -> usize {
    let mut passes = 0usize;
    let mut w = SORT_SHORT_SIDE;
    while w < axis_size {
        passes += 1;
        w <<= 1;
    }
    passes
}

/// Number of <= 512 chunks a long line is split into.
#[cfg(test)]
pub(crate) fn chunk_count(axis_size: usize) -> usize {
    axis_size.div_ceil(SORT_SHORT_SIDE)
}

impl SortPlan {
    /// Plan a nonempty launch (`n_total = n_lines * axis_size > 0`).
    pub(crate) fn new(n_total: usize, axis_size: usize, what: &str) -> Result<Self> {
        if axis_size == 0 || n_total == 0 {
            return rstsr_raise!(
                InvalidLayout,
                "{backend} {what}: empty plan (axis size {axis_size}, total {n_total})"
            );
        }
        if n_total.checked_rem(axis_size) != Some(0) {
            return rstsr_raise!(
                InvalidLayout,
                "{backend} {what}: total size {n_total} is not divisible by axis size {axis_size}"
            );
        }
        let n_lines = n_total / axis_size;
        let long = axis_size > SORT_SHORT_SIDE;
        let scratch_len = if long {
            match n_total.checked_mul(2) {
                Some(v) => v,
                None => return rstsr_raise!(InvalidLayout, "{backend} {what}: long-axis scratch size overflows usize"),
            }
        } else {
            0
        };
        Ok(Self { axis_size, n_lines, n_total, long, scratch_len, grid: grid_blocks(n_lines) })
    }
}

/// C predicate `rstsr_sort_is_nan(T a)` mirroring CPU `ExtSortCmp::ext_is_nan`.
///
/// Shared for comparator-based search (`searchsorted`); keep the symbol, signature and branch
/// structure stable.
pub(crate) fn is_nan_code(cname: &str) -> String {
    let body = if matches!(cname, "float" | "double") {
        "    return isnan(a);\n".to_string()
    } else if is_half_cname(cname) {
        let promote = half_promote(cname);
        format!("    return isnan({promote}(a));\n")
    } else if is_complex_cname(cname) {
        "    return isnan(a.re) || isnan(a.im);\n".to_string()
    } else {
        "    (void)a;\n    return false;\n".to_string()
    };
    format!("__device__ bool {SORT_IS_NAN_FN}({cname} a)\n{{\n{body}}}\n")
}

/// C comparator `int rstsr_sort_cmp3(T a, T b)` returning -1/0/1 for the ascending CPU value order
/// (`ExtSortCmp::ext_total_cmp`), including NaN rules and the exact complex branch structure.
///
/// Shared for comparator-based search (`searchsorted`); keep the symbol, signature and branches
/// stable.
pub(crate) fn ascending_value_cmp_code(cname: &str) -> String {
    let body = if matches!(cname, "float" | "double") {
        "    if (isnan(a) || isnan(b)) {\n\
         \x20       if (isnan(a) && isnan(b)) { return 0; }\n\
         \x20       return isnan(a) ? 1 : -1;\n\
         \x20   }\n\
         \x20   return (a > b) - (a < b);\n"
            .to_string()
    } else if is_half_cname(cname) {
        let promote = half_promote(cname);
        format!(
            "    const float fa = {promote}(a);\n\
             \x20   const float fb = {promote}(b);\n\
             \x20   if (isnan(fa) || isnan(fb)) {{\n\
             \x20       if (isnan(fa) && isnan(fb)) {{ return 0; }}\n\
             \x20       return isnan(fa) ? 1 : -1;\n\
             \x20   }}\n\
             \x20   return (fa > fb) - (fa < fb);\n"
        )
    } else if is_complex_cname(cname) {
        let real = if cname == "rstsr_c64" { "double" } else { "float" };
        format!(
            "    const {real} ar = a.re, ai = a.im, br = b.re, bi = b.im;\n\
             \x20   if (ar < br) {{ return (isnan(ai) && !isnan(bi)) ? 1 : -1; }}\n\
             \x20   if (br < ar) {{ return (isnan(bi) && !isnan(ai)) ? -1 : 1; }}\n\
             \x20   if (ar == br || (isnan(ar) && isnan(br))) {{\n\
             \x20       if (ai < bi || (isnan(bi) && !isnan(ai))) {{ return -1; }}\n\
             \x20       if (bi < ai || (isnan(ai) && !isnan(bi))) {{ return 1; }}\n\
             \x20       return 0;\n\
             \x20   }}\n\
             \x20   return !isnan(ar) ? -1 : 1;\n"
        )
    } else {
        "    return (a > b) - (a < b);\n".to_string()
    };
    format!("__device__ int {SORT_CMP3_FN}({cname} a, {cname} b)\n{{\n{body}}}\n")
}

fn half_promote(cname: &str) -> &'static str {
    if cname == "__half" {
        "__half2float"
    } else {
        "__bfloat162float"
    }
}

fn zero_expr(cname: &str) -> String {
    match cname {
        "rstsr_c32" => "rstsr_make_complex(0.0f, 0.0f)".to_string(),
        "rstsr_c64" => "rstsr_make_complex(0.0, 0.0)".to_string(),
        "__half" => "__float2half(0.0f)".to_string(),
        "__nv_bfloat16" => "__float2bfloat16(0.0f)".to_string(),
        _ => format!("({cname})0"),
    }
}

const SORT_TEMPLATE: &str = r#"@ISNAN_CODE@
@CMP3_CODE@
__device__ bool rstsr_sort_pair_less(
    rstsr_usz pa, const @T@* ka, rstsr_usz pb, const @T@* kb, int descending, rstsr_usz axis_size)
{
    const bool va = pa < axis_size;
    const bool vb = pb < axis_size;
    if (va != vb) { return va; }
    if (!va) { return pa < pb; }
    const @T@ a = *ka;
    const @T@ b = *kb;
    if (descending) {
        const bool na = @ISNAN_FN@(a);
        const bool nb = @ISNAN_FN@(b);
        if (na || nb) {
            if (na && nb) { return pa < pb; }
            return nb;
        }
        const int c = @CMP3_FN@(a, b);
        if (c != 0) { return c > 0; }
        return pa < pb;
    }
    const int c = @CMP3_FN@(a, b);
    if (c != 0) { return c < 0; }
    return pa < pb;
}

__device__ rstsr_usz rstsr_sort_next_pow2(rstsr_usz n)
{
    rstsr_usz m = 1;
    while (m < n) { m <<= 1; }
    return m;
}

__device__ void rstsr_sort_bitonic(
    @T@* keys, rstsr_usz* poss, rstsr_usz m, int descending, rstsr_usz axis_size)
{
    const rstsr_usz tid = (rstsr_usz)threadIdx.x;
    const rstsr_usz threads = (rstsr_usz)blockDim.x;
    for (rstsr_usz k = 2; k <= m; k <<= 1) {
        for (rstsr_usz j = k >> 1; j > 0; j >>= 1) {
            const rstsr_usz npairs = m >> 1;
            for (rstsr_usz p = tid; p < npairs; p += threads) {
                const rstsr_usz low_mask = j - 1;
                const rstsr_usz i = ((p & ~low_mask) << 1) | (p & low_mask);
                const rstsr_usz partner = i + j;
                const bool want_asc = ((i & k) == 0);
                const bool swap = want_asc
                    ? rstsr_sort_pair_less(poss[partner], &keys[partner], poss[i], &keys[i], descending, axis_size)
                    : rstsr_sort_pair_less(poss[i], &keys[i], poss[partner], &keys[partner], descending, axis_size);
                if (swap) {
                    @T@ tk = keys[i];
                    keys[i] = keys[partner];
                    keys[partner] = tk;
                    rstsr_usz tp = poss[i];
                    poss[i] = poss[partner];
                    poss[partner] = tp;
                }
            }
            __syncthreads();
        }
    }
}

__device__ void rstsr_sort_load_chunk(
    const @T@* a, rstsr_usz ibase, rstsr_isz step_in, rstsr_usz start, rstsr_usz len,
    @T@* keys, rstsr_usz* poss, rstsr_usz axis_size, int descending)
{
    const rstsr_usz tid = (rstsr_usz)threadIdx.x;
    const rstsr_usz threads = (rstsr_usz)blockDim.x;
    const rstsr_usz m = rstsr_sort_next_pow2(len);
    for (rstsr_usz i = tid; i < m; i += threads) {
        if (i < len) {
            keys[i] = a[ibase + (rstsr_isz)(start + i) * step_in];
            poss[i] = start + i;
        } else {
            keys[i] = @ZERO@;
            poss[i] = axis_size;
        }
    }
    __syncthreads();
    rstsr_sort_bitonic(keys, poss, m, descending, axis_size);
}

#define RSTSR_SORT_STORE(outp, o, key, pos) ((outp)[(o)] = @OUTVAL@)

extern "C" __global__ void @NAME@(
    @OT@* __restrict__ out,
    const @T@* __restrict__ a,
    int rrank,
    const rstsr_usz* __restrict__ oshape,
    const rstsr_usz* __restrict__ ostrides,
    rstsr_usz ooffset,
    const rstsr_usz* __restrict__ istrides,
    rstsr_usz ioffset,
    rstsr_usz n_lines,
    rstsr_usz axis_size,
    rstsr_isz step_in,
    rstsr_usz step_out,
    int descending,
    @T@* __restrict__ scratch_keys,
    rstsr_usz* __restrict__ scratch_pos)
{
    __shared__ @T@ skey[@S@];
    __shared__ rstsr_usz spos[@S@];
    const rstsr_usz tid = (rstsr_usz)threadIdx.x;
    const rstsr_usz threads = (rstsr_usz)blockDim.x;
    const rstsr_usz n_total = n_lines * axis_size;
    for (rstsr_usz line = (rstsr_usz)blockIdx.x; line < n_lines; line += (rstsr_usz)gridDim.x) {
        const rstsr_usz obase = rstsr_index_to_offset(line, rrank, oshape, ostrides, ooffset);
        const rstsr_usz ibase = rstsr_index_to_offset(line, rrank, oshape, istrides, ioffset);
        if (axis_size <= (rstsr_usz)@S@) {
            rstsr_sort_load_chunk(a, ibase, step_in, 0, axis_size, skey, spos, axis_size, descending);
            for (rstsr_usz i = tid; i < axis_size; i += threads) {
                RSTSR_SORT_STORE(out, obase + i * step_out, skey[i], spos[i]);
            }
            __syncthreads();
        } else {
            @T@* ka = scratch_keys + line * axis_size;
            @T@* kb = scratch_keys + n_total + line * axis_size;
            rstsr_usz* pa = scratch_pos + line * axis_size;
            rstsr_usz* pb = scratch_pos + n_total + line * axis_size;
            for (rstsr_usz start = 0; start < axis_size; start += (rstsr_usz)@S@) {
                const rstsr_usz remain = axis_size - start;
                const rstsr_usz len = remain < (rstsr_usz)@S@ ? remain : (rstsr_usz)@S@;
                rstsr_sort_load_chunk(a, ibase, step_in, start, len, skey, spos, axis_size, descending);
                for (rstsr_usz i = tid; i < len; i += threads) {
                    ka[start + i] = skey[i];
                    pa[start + i] = spos[i];
                }
                __syncthreads();
            }
            for (rstsr_usz w = (rstsr_usz)@S@; w < axis_size; w <<= 1) {
                const rstsr_usz seg = w << 1;
                for (rstsr_usz i = tid; i < axis_size; i += threads) {
                    const rstsr_usz s0 = (i / seg) * seg;
                    const rstsr_usz left_len = (axis_size - s0 < w) ? (axis_size - s0) : w;
                    const rstsr_usz right_len = (axis_size - s0 - left_len < w) ? (axis_size - s0 - left_len) : w;
                    if (right_len == 0) {
                        kb[i] = ka[i];
                        pb[i] = pa[i];
                    } else {
                        const rstsr_usz o = i - s0;
                        const rstsr_usz k = o + 1;
                        rstsr_usz lo = (k > right_len) ? (k - right_len) : 0;
                        rstsr_usz hi = (k < left_len) ? k : left_len;
                        while (lo < hi) {
                            const rstsr_usz mid = (lo + hi) >> 1;
                            const rstsr_usz j = k - mid;
                            if (mid < left_len && j > 0 && rstsr_sort_pair_less(
                                    pa[s0 + mid], &ka[s0 + mid],
                                    pa[s0 + left_len + j - 1], &ka[s0 + left_len + j - 1],
                                    descending, axis_size)) {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        const rstsr_usz il = lo;
                        const rstsr_usz jr = k - il;
                        rstsr_usz chosen;
                        if (il == 0) {
                            chosen = s0 + left_len + jr - 1;
                        } else if (jr == 0) {
                            chosen = s0 + il - 1;
                        } else {
                            const rstsr_usz li = s0 + il - 1;
                            const rstsr_usz ri = s0 + left_len + jr - 1;
                            chosen = rstsr_sort_pair_less(pa[li], &ka[li], pa[ri], &ka[ri], descending, axis_size) ? ri : li;
                        }
                        kb[i] = ka[chosen];
                        pb[i] = pa[chosen];
                    }
                }
                __syncthreads();
                @T@* tk = ka;
                ka = kb;
                kb = tk;
                rstsr_usz* tp = pa;
                pa = pb;
                pb = tp;
            }
            for (rstsr_usz i = tid; i < axis_size; i += threads) {
                RSTSR_SORT_STORE(out, obase + i * step_out, ka[i], pa[i]);
            }
            __syncthreads();
        }
    }
}
"#;

/// Render the complete generated source for one `(op, input, output)` triple.
///
/// `tout` is the C name of the output element type (`tin` for `sort`, `"unsigned long long"` for
/// `argsort`). Unsupported input C names fall into the integer/bool comparator class; callers
/// reach this only through [`crate::dtype::CudaSortCmp`] (or unit tests).
pub(crate) fn render_sort(op: SortOp, name: &str, tin: &str, tout: &str) -> Result<String> {
    if tout != op.output_name(tin) {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} {}: output type {tout} does not match input type {tin}",
            op.name()
        );
    }
    let isnan = is_nan_code(tin);
    let cmp3 = ascending_value_cmp_code(tin);
    let zero = zero_expr(tin);
    let short_side = SORT_SHORT_SIDE.to_string();
    Ok(render(SORT_TEMPLATE, &[
        ("@ISNAN_CODE@", &isnan),
        ("@CMP3_CODE@", &cmp3),
        ("@ISNAN_FN@", SORT_IS_NAN_FN),
        ("@CMP3_FN@", SORT_CMP3_FN),
        ("@NAME@", name),
        ("@OT@", tout),
        ("@T@", tin),
        ("@ZERO@", &zero),
        ("@OUTVAL@", op.output_value()),
        ("@S@", &short_side),
    ]))
}

/// Launch one sort or argsort.
///
/// `lo` is the output layout (`shape.new_contig(None, default_order())`, offset 0); `la` is the
/// input layout of the same shape; `plan` was built from their common nonempty geometry. The
/// caller has already validated `la`, `axis` and the buffer bounds and has allocated the output
/// buffer on the execution stream. `c` is written in full; `a` is only read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sort_launch<TIn, TOut>(
    device: &DeviceCuda,
    op: SortOp,
    c: &mut CudaBuffer<TOut>,
    lo: &Layout<IxD>,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    axis: usize,
    descending: bool,
    plan: &SortPlan,
) -> Result<()>
where
    TIn: CudaDType,
    TOut: CudaDType,
{
    use crate::kernels_ops::{FlatLayout, LayoutPack};

    if plan.n_lines == 0 || plan.axis_size == 0 {
        return Ok(());
    }

    let exec = device.stream();
    let block = BLOCK;

    // Long tier: two scratch buffers (keys and positions), each `2 * n_total` elements. The
    // short tier passes null pointers through `.arg_u64(0)`.
    let (scratch_keys, scratch_pos) = if plan.long {
        let keys = TempBuffer::<TIn>::new_f(exec, plan.scratch_len)?;
        let pos = TempBuffer::<u64>::new_f(exec, plan.scratch_len)?;
        (Some(keys), Some(pos))
    } else {
        (None, None)
    };

    let _ga = crate::kernel::order_input(a, exec)?;

    let entry = op.entry();
    let body = render_sort(op, entry, TIn::CNAME, TOut::CNAME)?;
    let mut includes: Vec<&'static str> = TIn::INCLUDES.to_vec();
    for inc in TOut::INCLUDES.iter().copied() {
        if !includes.contains(&inc) {
            includes.push(inc);
        }
    }
    let src = crate::kernel::assemble_source(&includes, &body);
    let key = crate::kernel::make_key(device.ordinal_obj(), entry, &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;

    let (_, lm_in) = la.dim_split_axes(&[axis as isize])?;
    let (_, lo_rest) = lo.dim_split_axes(&[axis as isize])?;
    if lm_in.size() != plan.n_lines || lo_rest.size() != plan.n_lines {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} {}: rest layout size {} does not match planned line count {}",
            op.name(),
            lm_in.size(),
            plan.n_lines
        );
    }
    let step_in = la.stride()[axis];
    let step_out = lo.stride()[axis];
    if step_out < 0 {
        return rstsr_raise!(InvalidLayout, "{backend} {}: negative output axis stride", op.name());
    }
    let step_out = step_out as usize;

    let lo_f = FlatLayout::of(&lo_rest);
    let li_f = FlatLayout::of(&lm_in);
    // One transient packed argument buffer (rest shape/strides); dropped before this function
    // returns.
    let pack = LayoutPack::new(exec, &[(&lo_f, true), (&li_f, false)])?;

    let grid = plan.grid;
    if grid == 0 || grid > SORT_MAX_BLOCKS || grid > u32::MAX as usize {
        return rstsr_raise!(UnImplemented, "{backend} {}: grid {grid} out of range", op.name());
    }
    let mut launch = crate::kernel::FlatLaunch::new(exec, &f, grid)
        .arg_buf(c)
        .arg_buf(a)
        .arg_i32(lo_rest.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(lo_f.offset)
        .arg_u64(pack.strides[1])
        .arg_usize(li_f.offset)
        .arg_usize(plan.n_lines)
        .arg_usize(plan.axis_size)
        .arg_bytes(&step_in.to_ne_bytes())
        .arg_usize(step_out)
        .arg_i32(descending as i32);
    match (&scratch_keys, &scratch_pos) {
        (Some(keys), Some(pos)) => {
            launch = launch.arg_buf(keys).arg_buf(pos);
        },
        _ => {
            launch = launch.arg_u64(0).arg_u64(0);
        },
    }
    launch.explicit_shape((grid as u32, 1, 1), (block as u32, 1, 1)).launch()?;

    let _go = crate::kernel::order_output(c, exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};
    use num::Complex;

    const ALL_CNAMES: [&str; 15] = [
        "bool",
        "signed char",
        "short",
        "int",
        "long long",
        "unsigned char",
        "unsigned short",
        "unsigned int",
        "unsigned long long",
        "float",
        "double",
        "__half",
        "__nv_bfloat16",
        "rstsr_c32",
        "rstsr_c64",
    ];
    const FLOAT_CNAMES: [&str; 2] = ["float", "double"];
    const HALF_CNAMES: [(&str, &str); 2] = [("__half", "__half2float"), ("__nv_bfloat16", "__bfloat162float")];
    const COMPLEX_CNAMES: [(&str, &str); 2] = [("rstsr_c32", "float"), ("rstsr_c64", "double")];
    const INT_CNAMES: [&str; 9] = [
        "bool",
        "signed char",
        "short",
        "int",
        "long long",
        "unsigned char",
        "unsigned short",
        "unsigned int",
        "unsigned long long",
    ];

    fn includes_for_cname(cname: &str) -> &'static [&'static str] {
        match cname {
            "__half" => <f16 as CudaDType>::INCLUDES,
            "__nv_bfloat16" => <bf16 as CudaDType>::INCLUDES,
            "rstsr_c32" => <Complex<f32> as CudaDType>::INCLUDES,
            "rstsr_c64" => <Complex<f64> as CudaDType>::INCLUDES,
            _ => &[],
        }
    }

    /// Comparator and predicate builders are total over the dtype classes and emit the fixed
    /// symbols comparator-based search kernels will call.
    #[test]
    fn comparator_builders_cover_all_classes() {
        for c in FLOAT_CNAMES {
            let code = ascending_value_cmp_code(c);
            assert!(code.contains(&format!("__device__ int rstsr_sort_cmp3({c} a, {c} b)")));
            assert!(code.contains("if (isnan(a) || isnan(b))"));
            assert!(code.contains("if (isnan(a) && isnan(b)) { return 0; }"));
            assert!(code.contains("return (a > b) - (a < b);"));
            assert!(code.contains("return isnan(a) ? 1 : -1;"));
            assert!(!code.contains('@'));
        }

        for (half, promote) in HALF_CNAMES {
            let code = ascending_value_cmp_code(half);
            assert!(code.contains(&format!("__device__ int rstsr_sort_cmp3({half} a, {half} b)")));
            assert!(code.contains(&format!("const float fa = {promote}(a);")));
            assert!(code.contains(&format!("const float fb = {promote}(b);")));
            assert!(code.contains("if (isnan(fa) || isnan(fb))"));
            assert!(code.contains("if (isnan(fa) && isnan(fb)) { return 0; }"));
            assert!(code.contains("return (fa > fb) - (fa < fb);"));
            assert!(!code.contains('@'));
        }

        for (c, real) in COMPLEX_CNAMES {
            let code = ascending_value_cmp_code(c);
            assert!(code.contains(&format!("__device__ int rstsr_sort_cmp3({c} a, {c} b)")));
            assert!(code.contains(&format!("const {real} ar = a.re, ai = a.im, br = b.re, bi = b.im;")));
            for branch in [
                "if (ar < br) { return (isnan(ai) && !isnan(bi)) ? 1 : -1; }",
                "if (br < ar) { return (isnan(bi) && !isnan(ai)) ? -1 : 1; }",
                "if (ar == br || (isnan(ar) && isnan(br))) {",
                "if (ai < bi || (isnan(bi) && !isnan(ai))) { return -1; }",
                "if (bi < ai || (isnan(ai) && !isnan(bi))) { return 1; }",
                "return !isnan(ar) ? -1 : 1;",
            ] {
                assert!(code.contains(branch), "missing complex branch: {branch}");
            }
            assert!(!code.contains('@'));
        }

        for c in INT_CNAMES {
            let code = ascending_value_cmp_code(c);
            assert!(code.contains(&format!("__device__ int rstsr_sort_cmp3({c} a, {c} b)")));
            assert!(code.contains("return (a > b) - (a < b);"));
            assert!(!code.contains("isnan"));
        }

        // Every C name has exactly one class and all 15 are covered.
        let mut covered: Vec<&str> = FLOAT_CNAMES.to_vec();
        covered.extend(HALF_CNAMES.iter().map(|(c, _)| *c));
        covered.extend(COMPLEX_CNAMES.iter().map(|(c, _)| *c));
        covered.extend(INT_CNAMES);
        assert_eq!(covered.len(), ALL_CNAMES.len());
        for c in ALL_CNAMES {
            assert_eq!(covered.iter().filter(|x| **x == c).count(), 1, "class coverage for {c}");
        }

        // Pair order: validity sentinel first, NaN class before value compare, descending flips
        // only non-NaN pairs, position tiebreak in both directions, and relational ±0 equality.
        let src = render_sort(SortOp::Sort, "e", "double", "double").unwrap();
        assert!(src.contains("const bool va = pa < axis_size;"));
        assert!(src.contains("if (va != vb) { return va; }"));
        let desc = src.find("if (descending) {").expect("descending branch");
        let nan_branch = desc + src[desc..].find("if (na || nb) {").expect("NaN class branch");
        let value_cmp = desc + src[desc..].find("const int c = rstsr_sort_cmp3(a, b);").expect("value compare");
        assert!(nan_branch < value_cmp, "NaN class must precede the value compare");
        assert!(src.contains("if (na && nb) { return pa < pb; }"));
        assert!(src.contains("return nb;"));
        assert!(src.contains("if (c != 0) { return c > 0; }"));
        assert!(src.contains("if (c != 0) { return c < 0; }"));
        assert!(src.matches("return pa < pb;").count() >= 3, "position tiebreak missing");
        assert!(src.contains("const bool want_asc = ((i & k) == 0);"));
        assert!(!src.contains("signbit"), "±0 equality must use relational comparison");
        assert!(!src.contains("atomic"));
    }

    #[test]
    fn is_nan_builders_match_dtype_classes() {
        for c in FLOAT_CNAMES {
            let code = is_nan_code(c);
            assert_eq!(code, format!("__device__ bool rstsr_sort_is_nan({c} a)\n{{\n    return isnan(a);\n}}\n"));
        }
        for (half, promote) in HALF_CNAMES {
            let code = is_nan_code(half);
            assert!(code.contains(&format!("__device__ bool rstsr_sort_is_nan({half} a)")));
            assert!(code.contains(&format!("return isnan({promote}(a));")));
        }
        for (c, _) in COMPLEX_CNAMES {
            let code = is_nan_code(c);
            assert!(code.contains(&format!("__device__ bool rstsr_sort_is_nan({c} a)")));
            assert!(code.contains("return isnan(a.re) || isnan(a.im);"));
        }
        for c in INT_CNAMES {
            let code = is_nan_code(c);
            assert!(code.contains(&format!("__device__ bool rstsr_sort_is_nan({c} a)")));
            assert!(code.contains("(void)a;"));
            assert!(code.contains("return false;"));
            assert!(!code.contains("isnan"));
        }
    }

    /// Aliases share the rendered C names, so `i64`/`isize` and `u64`/`usize` are identical.
    #[test]
    fn alias_cnames_render_identically() {
        for c in ["long long", "unsigned long long"] {
            let a = render_sort(SortOp::Sort, "rstsr_sort_axes", c, c).unwrap();
            let b = render_sort(SortOp::Argsort, "rstsr_argsort_axes", c, "unsigned long long").unwrap();
            assert_eq!(a, render_sort(SortOp::Sort, "rstsr_sort_axes", c, c).unwrap());
            assert_eq!(b, render_sort(SortOp::Argsort, "rstsr_argsort_axes", c, "unsigned long long").unwrap());
            assert!(a.contains(&format!("({c})0")));
        }
        // The real aliases are resolved to the same C spelling by `CudaDType::CNAME`.
        assert_eq!(<i64 as CudaDType>::CNAME, <isize as CudaDType>::CNAME);
        assert_eq!(<u64 as CudaDType>::CNAME, <usize as CudaDType>::CNAME);
        assert_eq!(
            render_sort(SortOp::Sort, "rstsr_sort_axes", <i64 as CudaDType>::CNAME, <i64 as CudaDType>::CNAME).unwrap(),
            render_sort(SortOp::Sort, "rstsr_sort_axes", <isize as CudaDType>::CNAME, <isize as CudaDType>::CNAME)
                .unwrap()
        );
    }

    /// Render with real substitutions and inspect: every C name and both ops yield a complete,
    /// distinct source with the specified entry symbol, both tiers, static shared-memory bounds
    /// and no forbidden machinery.
    #[test]
    fn rendered_source_is_complete() {
        let mut sort_sources = Vec::new();
        let mut argsort_sources = Vec::new();
        for c in ALL_CNAMES {
            let sort_src = render_sort(SortOp::Sort, "rstsr_sort_axes", c, c).unwrap();
            let argsort_src = render_sort(SortOp::Argsort, "rstsr_argsort_axes", c, "unsigned long long").unwrap();
            for (src, entry, out_ty, out_expr) in [
                (&sort_src, "rstsr_sort_axes", c, "(key)"),
                (&argsort_src, "rstsr_argsort_axes", "unsigned long long", "(unsigned long long)(pos)"),
            ] {
                assert!(src.contains(&format!("extern \"C\" __global__ void {entry}(")));
                assert!(src.contains(&format!("{c}* __restrict__ a")));
                assert!(src.contains(&format!("{out_ty}* __restrict__ out")));
                assert!(
                    src.contains(&format!("#define RSTSR_SORT_STORE(outp, o, key, pos) ((outp)[(o)] = {out_expr})"))
                );
                assert!(src.contains(&format!("__shared__ {c} skey[512];")));
                assert!(src.contains("__shared__ rstsr_usz spos[512];"));
                assert!(src.contains("if (axis_size <= (rstsr_usz)512)"));
                assert!(src.contains("for (rstsr_usz w = (rstsr_usz)512; w < axis_size; w <<= 1)"));
                assert!(src.contains("__syncthreads();"));
                assert!(src.contains("rstsr_sort_pair_less"));
                assert!(src.contains("rstsr_usz"));
                assert!(src.contains("scratch_keys + n_total"));
                assert!(src.contains("scratch_pos + n_total"));
                assert!(src.contains("RSTSR_SORT_STORE(out, obase + i * step_out, skey[i], spos[i]);"));
                assert!(!src.contains('@'), "unsubstituted token in {c} {entry} source");
                assert!(!src.contains("extern __shared__"), "dynamic shared memory in {c} {entry} source");
                for forbidden in ["atomic", "#include <cub", "cub::", "hipcub", "thrust::", "asm(", "ptx"] {
                    assert!(!src.contains(forbidden), "forbidden token {forbidden} in {c} {entry} source");
                }
            }
            assert_ne!(sort_src, argsort_src, "sort/argsort sources must differ for {c}");
            sort_sources.push(sort_src);
            argsort_sources.push(argsort_src);
        }

        // Every C name is a distinct dtype-class source; aliases collapsed before rendering, so
        // there are exactly 15 distinct sources for each op.
        let unique_sort: std::collections::HashSet<&str> = sort_sources.iter().map(String::as_str).collect();
        let unique_argsort: std::collections::HashSet<&str> = argsort_sources.iter().map(String::as_str).collect();
        assert_eq!(unique_sort.len(), ALL_CNAMES.len(), "sort dtype-class sources must be distinct");
        assert_eq!(unique_argsort.len(), ALL_CNAMES.len(), "argsort dtype-class sources must be distinct");

        // Distinct class branches are visible in the rendered sources.
        let source_for = |c: &str| sort_sources[ALL_CNAMES.iter().position(|x| *x == c).unwrap()].as_str();
        for c in INT_CNAMES {
            let src = source_for(c);
            assert!(!src.contains("isnan("), "integer/bool {c} source contains a NaN predicate");
            assert!(src.contains("(void)a;"));
        }
        for c in FLOAT_CNAMES {
            assert!(source_for(c).contains("isnan(a) && isnan(b)"));
        }
        for (c, promote) in HALF_CNAMES {
            assert!(source_for(c).contains(&format!("{promote}(a)")));
        }
        for (c, _) in COMPLEX_CNAMES {
            let src = source_for(c);
            assert!(src.contains("if (ar < br)"));
            assert!(src.contains("if (ai < bi || (isnan(bi) && !isnan(ai)))"));
        }

        // Static shared memory: 512 keys plus 512 positions. Complex<f64> (16 B) is the widest
        // key, so the ceiling is 512 * (16 + 8) = 12 KiB; every other dtype is smaller.
        assert_eq!(core::mem::size_of::<Complex<f64>>(), 16);
        assert_eq!(core::mem::size_of::<u64>(), 8);
        assert_eq!(SORT_SHORT_SIDE, 512);
        let max_tile = SORT_SHORT_SIDE * (core::mem::size_of::<Complex<f64>>() + core::mem::size_of::<u64>());
        assert_eq!(max_tile, 12 * 1024);
        let max_key = [
            core::mem::size_of::<bool>(),
            core::mem::size_of::<i64>(),
            core::mem::size_of::<f16>(),
            core::mem::size_of::<bf16>(),
            core::mem::size_of::<f32>(),
            core::mem::size_of::<f64>(),
            core::mem::size_of::<Complex<f32>>(),
            core::mem::size_of::<Complex<f64>>(),
        ]
        .into_iter()
        .max()
        .unwrap();
        assert!(SORT_SHORT_SIDE * (max_key + core::mem::size_of::<u64>()) <= 12 * 1024);

        assert!(render_sort(SortOp::Sort, "x", "double", "unsigned long long").is_err());
        assert!(render_sort(SortOp::Argsort, "x", "double", "double").is_err());
    }

    /// Source assembly: half/bf16 headers and the complex header are spliced once where needed,
    /// no placeholder survives, and the entry symbol remains present for all C names and both ops.
    ///
    /// `make_key` is deliberately not called here: it takes `&CudaOrdinalObj`, whose constructor
    /// initializes a CUDA primary context, so GPU-free `--lib` cannot build the argument; hardware
    /// tests cover keyed loads and alias execution (aliases render identical source and entry, and
    /// `make_key` keys only name/source/arch/options, so their keys are identical).
    #[test]
    fn assembled_source_splices_includes_for_all_cnames() {
        let complex_marker = "// Complex-math prelude for rstsr-cuda generated kernels.";
        for c in ALL_CNAMES {
            for (op, entry, out_ty) in
                [(SortOp::Sort, "rstsr_sort_axes", c), (SortOp::Argsort, "rstsr_argsort_axes", "unsigned long long")]
            {
                let body = render_sort(op, entry, c, out_ty).unwrap();
                let includes = includes_for_cname(c);
                let src = crate::kernel::assemble_source(includes, &body);
                assert!(src.contains(&format!("void {entry}(")));
                assert!(!src.contains("@RSTSR_COMPLEX_HEADER@"));
                assert!(!src.contains('@'), "unsubstituted token in assembled {c} {entry} source");

                let header_count = src.matches(complex_marker).count();
                if is_complex_cname(c) {
                    assert_eq!(header_count, 1, "complex header missing or duplicated for {c} {entry}");
                    assert!(src.contains("#pragma once"));
                } else {
                    assert_eq!(header_count, 0, "complex header unexpectedly present for {c} {entry}");
                }

                if c == "__half" {
                    let inc = if cfg!(rstsr_hip) { "#include <hip/hip_fp16.h>" } else { "#include <cuda_fp16.h>" };
                    assert_eq!(src.matches(inc).count(), 1, "half include for {entry}");
                }
                if c == "__nv_bfloat16" {
                    let inc = if cfg!(rstsr_hip) { "#include <hip/hip_bf16.h>" } else { "#include <cuda_bf16.h>" };
                    assert_eq!(src.matches(inc).count(), 1, "bf16 include for {entry}");
                    if cfg!(rstsr_hip) {
                        assert!(src.contains("typedef __hip_bfloat16 __nv_bfloat16;"));
                    }
                }

                // TIn/TOut both contribute complex/half includes in the launch path; assembly must
                // still splice each include (and the complex header) exactly once.
                let mut doubled = includes.to_vec();
                doubled.extend_from_slice(includes);
                let doubled_src = crate::kernel::assemble_source(&doubled, &body);
                assert_eq!(doubled_src.matches(complex_marker).count(), header_count);
                for inc in includes {
                    if inc.contains("@RSTSR_COMPLEX_HEADER@") {
                        assert!(!doubled_src.contains(inc), "complex marker survived for {c} {entry}");
                    } else {
                        assert_eq!(doubled_src.matches(inc).count(), 1, "include {inc} duplicated for {c} {entry}");
                    }
                }
            }
        }
    }

    /// Both `i64`/`isize` and `u64`/`usize` spec pairs produce no leftover tokens and identical
    /// C for the same C name.
    #[test]
    fn spec_pairs_match_alias_cnames() {
        assert_eq!(
            render_sort(SortOp::Sort, "e", <i64 as CudaDType>::CNAME, <i64 as CudaDType>::CNAME).unwrap(),
            render_sort(SortOp::Sort, "e", <isize as CudaDType>::CNAME, <isize as CudaDType>::CNAME).unwrap()
        );
        assert_eq!(
            render_sort(SortOp::Sort, "e", <u64 as CudaDType>::CNAME, <u64 as CudaDType>::CNAME).unwrap(),
            render_sort(SortOp::Sort, "e", <usize as CudaDType>::CNAME, <usize as CudaDType>::CNAME).unwrap()
        );
    }

    /// Geometry thresholds: 512 is the last short length, 513 the first long one; chunk/pass counts
    /// and the grid cap follow the documented formulas.
    #[test]
    fn geometry_thresholds_and_caps() {
        assert_eq!(SORT_SHORT_SIDE, 512);
        assert_eq!(SORT_MAX_BLOCKS, 65535);
        assert_eq!(next_pow2(0), 1);
        assert_eq!(next_pow2(1), 1);
        assert_eq!(next_pow2(31), 32);
        assert_eq!(next_pow2(32), 32);
        assert_eq!(next_pow2(33), 64);
        assert_eq!(next_pow2(511), 512);
        assert_eq!(next_pow2(512), 512);
        assert_eq!(grid_blocks(0), 0);
        assert_eq!(grid_blocks(1), 1);
        assert_eq!(grid_blocks(65535), 65535);
        assert_eq!(grid_blocks(65536), 65535);
        assert_eq!(grid_blocks(1_000_000), 65535);

        let short = SortPlan::new(2 * 512, 512, "sort").unwrap();
        assert!(!short.long);
        assert_eq!(short.scratch_len, 0);
        assert_eq!(short.n_lines, 2);
        assert_eq!(short.grid, 2);

        let long = SortPlan::new(2 * 513, 513, "sort").unwrap();
        assert!(long.long);
        assert_eq!(long.scratch_len, 2 * 2 * 513);
        assert_eq!(long.n_lines, 2);

        assert_eq!(chunk_count(1), 1);
        assert_eq!(chunk_count(512), 1);
        assert_eq!(chunk_count(513), 2);
        assert_eq!(chunk_count(1024), 2);
        assert_eq!(chunk_count(1025), 3);
        assert_eq!(chunk_count(4096), 8);
        assert_eq!(merge_pass_count(1), 0);
        assert_eq!(merge_pass_count(512), 0);
        assert_eq!(merge_pass_count(513), 1);
        assert_eq!(merge_pass_count(1024), 1);
        assert_eq!(merge_pass_count(1025), 2);
        assert_eq!(merge_pass_count(2048), 2);
        assert_eq!(merge_pass_count(4096), 3);

        let lines = SortPlan::new(70_000 * 4, 4, "argsort").unwrap();
        assert_eq!(lines.n_lines, 70_000);
        assert_eq!(lines.grid, 65535);
        assert!(!lines.long);
    }

    /// Degenerate and overflow plans are rejected rather than launched with nonsense geometry.
    #[test]
    fn invalid_plans_are_rejected() {
        assert!(SortPlan::new(0, 4, "sort").is_err());
        assert!(SortPlan::new(4, 0, "sort").is_err());
        assert!(SortPlan::new(10, 4, "sort").is_err());
        assert!(SortPlan::new(usize::MAX - 1, 3, "sort").is_err());
        // A long plan whose 2*n_total scratch count overflows is rejected.
        assert!(SortPlan::new(usize::MAX, usize::MAX, "sort").is_err());
    }
}
