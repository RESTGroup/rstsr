//! Generated unique-family kernels and their fixed-grid launch geometry.
//!
//! The route is sort-based: `unique_ops` gathers the logical visit order into a flat key
//! buffer, argsorts it with F25's pair-order `argsort_axes`, then runs:
//!
//! 1. [`UNIQUE_FLAGS_ENTRY`]: one flag byte per sorted position (`is_nan(k)` or `is_nan(prev)` or
//!    `cmp3(prev, k) != 0`; position 0 is always new) plus per-block new counts, using the shared
//!    compaction tile-prefix helper;
//! 2. the reused compaction scan (`compaction::scan_launch`) for block offsets;
//! 3. orderable inputs: [`UNIQUE_EMIT_ENTRY`] reads the stored flags and block offsets and writes
//!    first-seen values/indices/counts (K1 local upper bound) and the visit-slot inverse directly;
//! 4. complex inputs: [`UNIQUE_PREPASS_ENTRY`] writes only the `O(u)` first-occurrence visit
//!    positions (`first_pos[slot] = perm[j]`) without touching caller outputs; a second F25 argsort
//!    of `first_pos` gives the first-occurrence order, [`UNIQUE_RANK_ENTRY`] records `rank[old] =
//!    new` (reusing the `first_pos` buffer), and [`UNIQUE_FINAL_ENTRY`] writes
//!    values/indices/counts at their final first-occurrence slots plus the inverse directly at
//!    `inverse[perm[j]] = rank[slot]`, with no separate remap pass.
//!
//! No kernel uses atomics, host fallback, dynamic shared memory, CUB/Thrust/hipCUB or a
//! host-computed result; flags, prepass, emit, rank and final all use the fixed compaction grid
//! (`<= MAX_BLOCKS` blocks with chunk loops) and the reused one-block scan. Outputs are written
//! only after the caller has validated capacities, read back the unique count, completed the
//! complex prepass/argsort/rank, and recorded output guards.

use core::mem::MaybeUninit;
use std::sync::Arc;

use crate::buffer::CudaBuffer;
use crate::cudarc::driver::CudaFunction;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, make_key, FlatLaunch, BLOCK};
use crate::prelude_dev::*;

use super::compaction::{CompactionPlan, PREFIX_HELPER};
use super::reduce_unary::render;
use super::sort::{ascending_value_cmp_code, is_nan_code, SORT_CMP3_FN, SORT_IS_NAN_FN};

pub(crate) const UNIQUE_FLAGS_ENTRY: &str = "rstsr_unique_flags";
pub(crate) const UNIQUE_PREPASS_ENTRY: &str = "rstsr_unique_prepass";
pub(crate) const UNIQUE_EMIT_ENTRY: &str = "rstsr_unique_emit";
pub(crate) const UNIQUE_RANK_ENTRY: &str = "rstsr_unique_rank";
pub(crate) const UNIQUE_FINAL_ENTRY: &str = "rstsr_unique_final";

const FLAGS_ENTRY: &str = r#"
extern "C" __global__ void rstsr_unique_flags(
    const @T@* __restrict__ keys,
    const rstsr_usz* __restrict__ perm,
    rstsr_usz n,
    rstsr_usz chunk,
    unsigned char* __restrict__ flags,
    rstsr_usz* __restrict__ totals)
{
    __shared__ rstsr_usz warp_totals[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz warp_prefix[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz block_total;
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    rstsr_usz end = start + chunk;
    if (end > n) end = n;
    rstsr_usz running = 0;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz j = base + (rstsr_usz)threadIdx.x;
        rstsr_usz x = 0;
        if (j < end) {
            const @T@ k = keys[perm[j]];
            if (j == 0) {
                x = 1;
            } else {
                const @T@ prev = keys[perm[j - 1]];
                x = (@ISNAN_FN@(k) || @ISNAN_FN@(prev) || @CMP3_FN@(prev, k) != 0) ? 1 : 0;
            }
            flags[j] = (unsigned char)x;
        }
        (void)rstsr_compact_tile_prefix(x, warp_totals, warp_prefix, &block_total);
        running += block_total;
    }
    if (threadIdx.x == 0) {
        totals[b] = running;
    }
}
"#;

const PREPASS_ENTRY: &str = r#"
extern "C" __global__ void rstsr_unique_prepass(
    const rstsr_usz* __restrict__ perm,
    const unsigned char* __restrict__ flags,
    const rstsr_usz* __restrict__ offsets,
    rstsr_usz n,
    rstsr_usz chunk,
    rstsr_usz* __restrict__ first_pos)
{
    __shared__ rstsr_usz warp_totals[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz warp_prefix[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz block_total;
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    rstsr_usz end = start + chunk;
    if (end > n) end = n;
    const rstsr_usz base_off = offsets[b];
    rstsr_usz running = 0;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz j = base + (rstsr_usz)threadIdx.x;
        rstsr_usz x = 0;
        if (j < end) {
            x = (rstsr_usz)flags[j];
        }
        const rstsr_usz incl = rstsr_compact_tile_prefix(x, warp_totals, warp_prefix, &block_total);
        if (j < end && x != 0) {
            first_pos[base_off + running + incl - 1] = perm[j];
        }
        running += block_total;
    }
}
"#;

const EMIT_ENTRY: &str = r#"
extern "C" __global__ void rstsr_unique_emit(
    const @T@* __restrict__ keys,
    const rstsr_usz* __restrict__ perm,
    const unsigned char* __restrict__ flags,
    const rstsr_usz* __restrict__ offsets,
    rstsr_usz n,
    rstsr_usz chunk,
    @T@* __restrict__ values,
    rstsr_usz* __restrict__ indices,
    rstsr_usz* __restrict__ counts,
    rstsr_usz* __restrict__ inverse)
{
    __shared__ rstsr_usz warp_totals[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz warp_prefix[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz block_total;
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    rstsr_usz end = start + chunk;
    if (end > n) end = n;
    const rstsr_usz base_off = offsets[b];
    rstsr_usz running = 0;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz j = base + (rstsr_usz)threadIdx.x;
        rstsr_usz x = 0;
        if (j < end) {
            x = (rstsr_usz)flags[j];
        }
        const rstsr_usz incl = rstsr_compact_tile_prefix(x, warp_totals, warp_prefix, &block_total);
        if (j < end) {
            const rstsr_usz slot = base_off + running + incl - 1;
            if (inverse != 0) {
                inverse[perm[j]] = slot;
            }
            if (x != 0) {
                values[slot] = keys[perm[j]];
                if (indices != 0) indices[slot] = perm[j];
                if (counts != 0) counts[slot] = rstsr_unique_upper_bound(keys, perm, j, n);
            }
        }
        running += block_total;
    }
}
"#;

const RANK_ENTRY: &str = r#"
extern "C" __global__ void rstsr_unique_rank(
    const rstsr_usz* __restrict__ order,
    rstsr_usz* __restrict__ rank,
    rstsr_usz u,
    rstsr_usz chunk)
{
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    rstsr_usz end = start + chunk;
    if (end > u) end = u;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz r = base + (rstsr_usz)threadIdx.x;
        if (r < end) {
            rank[order[r]] = r;
        }
    }
}
"#;

const FINAL_ENTRY: &str = r#"
extern "C" __global__ void rstsr_unique_final(
    const @T@* __restrict__ keys,
    const rstsr_usz* __restrict__ perm,
    const unsigned char* __restrict__ flags,
    const rstsr_usz* __restrict__ offsets,
    const rstsr_usz* __restrict__ rank,
    rstsr_usz n,
    rstsr_usz chunk,
    @T@* __restrict__ values,
    rstsr_usz* __restrict__ indices,
    rstsr_usz* __restrict__ counts,
    rstsr_usz* __restrict__ inverse)
{
    __shared__ rstsr_usz warp_totals[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz warp_prefix[RSTSR_COMPACT_MAX_WARPS];
    __shared__ rstsr_usz block_total;
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    rstsr_usz end = start + chunk;
    if (end > n) end = n;
    const rstsr_usz base_off = offsets[b];
    rstsr_usz running = 0;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz j = base + (rstsr_usz)threadIdx.x;
        rstsr_usz x = 0;
        if (j < end) {
            x = (rstsr_usz)flags[j];
        }
        const rstsr_usz incl = rstsr_compact_tile_prefix(x, warp_totals, warp_prefix, &block_total);
        if (j < end) {
            const rstsr_usz slot = base_off + running + incl - 1;
            const rstsr_usz r = rank[slot];
            if (inverse != 0) {
                inverse[perm[j]] = r;
            }
            if (x != 0) {
                values[r] = keys[perm[j]];
                if (indices != 0) indices[r] = perm[j];
                if (counts != 0) counts[r] = rstsr_unique_upper_bound(keys, perm, j, n);
            }
        }
        running += block_total;
    }
}
"#;

const UPPER_BOUND_HELPER: &str = r#"
__device__ rstsr_usz rstsr_unique_upper_bound(
    const @T@* __restrict__ keys,
    const rstsr_usz* __restrict__ perm,
    rstsr_usz j,
    rstsr_usz n)
{
    const @T@ k = keys[perm[j]];
    if (@ISNAN_FN@(k)) return 1;
    rstsr_usz lo = j + 1;
    rstsr_usz hi = n;
    while (lo < hi) {
        const rstsr_usz mid = lo + ((hi - lo) >> 1);
        if (@CMP3_FN@(keys[perm[mid]], k) <= 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo - j;
}
"#;

fn comparator_source(cname: &str, entry: &str) -> String {
    let body = render(entry, &[("@T@", cname), ("@ISNAN_FN@", SORT_IS_NAN_FN), ("@CMP3_FN@", SORT_CMP3_FN)]);
    format!("{PREFIX_HELPER}\n{}{}\n{body}", is_nan_code(cname), ascending_value_cmp_code(cname))
}

pub(crate) fn unique_flags_body(cname: &str) -> String {
    comparator_source(cname, FLAGS_ENTRY)
}

pub(crate) fn unique_prepass_body() -> String {
    format!("{PREFIX_HELPER}\n{PREPASS_ENTRY}")
}

pub(crate) fn unique_emit_body(cname: &str) -> String {
    let subs = [("@T@", cname), ("@ISNAN_FN@", SORT_IS_NAN_FN), ("@CMP3_FN@", SORT_CMP3_FN)];
    let helper = render(UPPER_BOUND_HELPER, &subs);
    let body = render(EMIT_ENTRY, &subs);
    format!("{PREFIX_HELPER}\n{}{}\n{helper}\n{body}", is_nan_code(cname), ascending_value_cmp_code(cname))
}

pub(crate) fn unique_rank_body() -> &'static str {
    RANK_ENTRY
}

pub(crate) fn unique_final_body(cname: &str) -> String {
    let subs = [("@T@", cname), ("@ISNAN_FN@", SORT_IS_NAN_FN), ("@CMP3_FN@", SORT_CMP3_FN)];
    let helper = render(UPPER_BOUND_HELPER, &subs);
    let body = render(FINAL_ENTRY, &subs);
    format!("{PREFIX_HELPER}\n{}{}\n{helper}\n{body}", is_nan_code(cname), ascending_value_cmp_code(cname))
}

fn launch_shape(grid: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    ((grid as u32, 1, 1), (BLOCK, 1, 1))
}

pub(crate) struct UniqueEmitKernel {
    f: Arc<CudaFunction>,
}

pub(crate) struct UniqueFinalKernel {
    f: Arc<CudaFunction>,
}

/// Load the orderable emit kernel before any output guard is recorded.
pub(crate) fn unique_emit_preload<T: CudaDType>(device: &DeviceCuda) -> Result<UniqueEmitKernel> {
    let source = assemble_source(T::INCLUDES, &unique_emit_body(T::CNAME));
    let key = make_key(device.ordinal_obj(), UNIQUE_EMIT_ENTRY, &source, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    Ok(UniqueEmitKernel { f })
}

/// Load the complex final emit kernel before any output guard is recorded.
pub(crate) fn unique_final_preload<T: CudaDType>(device: &DeviceCuda) -> Result<UniqueFinalKernel> {
    let source = assemble_source(T::INCLUDES, &unique_final_body(T::CNAME));
    let key = make_key(device.ordinal_obj(), UNIQUE_FINAL_ENTRY, &source, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    Ok(UniqueFinalKernel { f })
}

pub(crate) fn unique_flags_launch<T: CudaDType>(
    device: &DeviceCuda,
    keys: &CudaBuffer<T>,
    perm: &CudaBuffer<usize>,
    flags: &CudaBuffer<u8>,
    totals: &CudaBuffer<usize>,
    plan: CompactionPlan,
) -> Result<()> {
    if plan.n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let source = assemble_source(T::INCLUDES, &unique_flags_body(T::CNAME));
    let key = make_key(device.ordinal_obj(), UNIQUE_FLAGS_ENTRY, &source, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let ((gx, gy, gz), (bx, by, bz)) = launch_shape(plan.grid);
    FlatLaunch::new(exec, &f, plan.grid)
        .arg_buf(keys)
        .arg_buf(perm)
        .arg_usize(plan.n)
        .arg_usize(plan.chunk)
        .arg_buf(flags)
        .arg_buf(totals)
        .explicit_shape((gx, gy, gz), (bx, by, bz))
        .launch()?;
    Ok(())
}

pub(crate) fn unique_prepass_launch(
    device: &DeviceCuda,
    perm: &CudaBuffer<usize>,
    flags: &CudaBuffer<u8>,
    offsets: &CudaBuffer<usize>,
    plan: CompactionPlan,
    first_pos: &CudaBuffer<usize>,
) -> Result<()> {
    if plan.n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let source = assemble_source(&[], &unique_prepass_body());
    let key = make_key(device.ordinal_obj(), UNIQUE_PREPASS_ENTRY, &source, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let ((gx, gy, gz), (bx, by, bz)) = launch_shape(plan.grid);
    FlatLaunch::new(exec, &f, plan.grid)
        .arg_buf(perm)
        .arg_buf(flags)
        .arg_buf(offsets)
        .arg_usize(plan.n)
        .arg_usize(plan.chunk)
        .arg_buf(first_pos)
        .explicit_shape((gx, gy, gz), (bx, by, bz))
        .launch()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn unique_emit_launch<T: CudaDType>(
    device: &DeviceCuda,
    kernel: &UniqueEmitKernel,
    keys: &CudaBuffer<T>,
    perm: &CudaBuffer<usize>,
    flags: &CudaBuffer<u8>,
    offsets: &CudaBuffer<usize>,
    plan: CompactionPlan,
    values: &CudaBuffer<MaybeUninit<T>>,
    indices: Option<&CudaBuffer<MaybeUninit<usize>>>,
    counts: Option<&CudaBuffer<MaybeUninit<usize>>>,
    inverse: Option<&CudaBuffer<MaybeUninit<usize>>>,
) -> Result<()> {
    if plan.n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let ((gx, gy, gz), (bx, by, bz)) = launch_shape(plan.grid);
    let mut launch = FlatLaunch::new(exec, &kernel.f, plan.grid)
        .arg_buf(keys)
        .arg_buf(perm)
        .arg_buf(flags)
        .arg_buf(offsets)
        .arg_usize(plan.n)
        .arg_usize(plan.chunk)
        .arg_buf(values);
    launch = match indices {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch = match counts {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch = match inverse {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch.explicit_shape((gx, gy, gz), (bx, by, bz)).launch()?;
    Ok(())
}

pub(crate) fn unique_rank_launch(
    device: &DeviceCuda,
    order: &CudaBuffer<usize>,
    rank: &CudaBuffer<usize>,
    u: usize,
) -> Result<()> {
    if u == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let source = assemble_source(&[], unique_rank_body());
    let key = make_key(device.ordinal_obj(), UNIQUE_RANK_ENTRY, &source, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let plan = CompactionPlan::new(u);
    let ((gx, gy, gz), (bx, by, bz)) = launch_shape(plan.grid);
    FlatLaunch::new(exec, &f, plan.grid)
        .arg_buf(order)
        .arg_buf(rank)
        .arg_usize(u)
        .arg_usize(plan.chunk)
        .explicit_shape((gx, gy, gz), (bx, by, bz))
        .launch()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn unique_final_launch<T: CudaDType>(
    device: &DeviceCuda,
    kernel: &UniqueFinalKernel,
    keys: &CudaBuffer<T>,
    perm: &CudaBuffer<usize>,
    flags: &CudaBuffer<u8>,
    offsets: &CudaBuffer<usize>,
    rank: &CudaBuffer<usize>,
    plan: CompactionPlan,
    values: &CudaBuffer<MaybeUninit<T>>,
    indices: Option<&CudaBuffer<MaybeUninit<usize>>>,
    counts: Option<&CudaBuffer<MaybeUninit<usize>>>,
    inverse: Option<&CudaBuffer<MaybeUninit<usize>>>,
) -> Result<()> {
    if plan.n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let ((gx, gy, gz), (bx, by, bz)) = launch_shape(plan.grid);
    let mut launch = FlatLaunch::new(exec, &kernel.f, plan.grid)
        .arg_buf(keys)
        .arg_buf(perm)
        .arg_buf(flags)
        .arg_buf(offsets)
        .arg_buf(rank)
        .arg_usize(plan.n)
        .arg_usize(plan.chunk)
        .arg_buf(values);
    launch = match indices {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch = match counts {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch = match inverse {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch.explicit_shape((gx, gy, gz), (bx, by, bz)).launch()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};
    use num::Complex;

    use crate::dtype::CudaSortCmp;
    use crate::kernel::assemble_source;

    use super::*;

    const ENTRY_NAMES: [&str; 5] =
        [UNIQUE_FLAGS_ENTRY, UNIQUE_PREPASS_ENTRY, UNIQUE_EMIT_ENTRY, UNIQUE_RANK_ENTRY, UNIQUE_FINAL_ENTRY];

    fn assert_no_forbidden_tokens(text: &str, label: &str) {
        for token in [
            "atomic",
            "cub::",
            "thrust::",
            "hipcub",
            "hipCUB",
            "asm ",
            "__asm__",
            "extern __shared__",
            "RSTSR_SHFL_UP_SCALAR",
            "warpSize = 32",
            "lane < 32",
            ">> 5",
            "& 31",
            "to_cpu_vec",
            "memcpy_htod",
            "upload_scalar",
            "h2d_full",
            "std::",
        ] {
            assert!(!text.contains(token), "{label}: forbidden token {token:?}");
        }
    }

    fn assert_include_composition<T: CudaSortCmp>(src: &str, label: &str) {
        for inc in T::INCLUDES {
            if inc.contains("@RSTSR_COMPLEX_HEADER@") {
                assert!(src.contains("struct rstsr_complex"), "{label}: complex header missing");
            } else {
                assert!(src.contains(inc), "{label}: include {inc:?} missing");
            }
        }
    }

    fn assert_entry_isolation(src: &str, entry: &str, label: &str) {
        assert_eq!(src.matches("extern \"C\" __global__ void ").count(), 1, "{label}: exactly one entry");
        assert!(src.contains(&format!("extern \"C\" __global__ void {entry}(")), "{label}: entry {entry} missing");
        for other in ENTRY_NAMES {
            if other != entry {
                assert!(!src.contains(&format!("void {other}(")), "{label}: foreign entry {other} present");
            }
        }
    }

    fn assert_fixed_grid_chunk_loops(body: &str, label: &str) {
        assert!(body.contains("rstsr_usz chunk"), "{label}: chunk argument");
        assert!(body.contains("const rstsr_usz b = (rstsr_usz)blockIdx.x;"), "{label}: block start");
        assert!(body.contains("const rstsr_usz start = b * chunk;"), "{label}: chunk start");
        assert!(body.contains("rstsr_usz end = start + chunk;"), "{label}: chunk end");
        assert!(body.contains("if (end > "), "{label}: tail clamp");
        assert!(
            body.contains("for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x)"),
            "{label}: chunk loop"
        );
        assert!(!body.contains("gridDim"), "{label}: grid-stride loop forbidden");
        assert!(!body.contains("stride"), "{label}: grid-stride name forbidden");
    }

    fn assert_dtype_sources<T: CudaSortCmp>(label: &str) {
        let cname = T::CNAME;
        let includes = T::INCLUDES;
        let flags_body = unique_flags_body(cname);
        let emit_body = unique_emit_body(cname);
        let final_body = unique_final_body(cname);
        let prepass_body = unique_prepass_body();
        let rank_body = unique_rank_body();
        for (kind, body) in [
            ("flags", flags_body.as_str()),
            ("prepass", prepass_body.as_str()),
            ("emit", emit_body.as_str()),
            ("rank", rank_body),
            ("final", final_body.as_str()),
        ] {
            assert!(!body.contains('@'), "{label} {kind}: template token left");
            assert_no_forbidden_tokens(body, &format!("{label} {kind} body"));
        }
        let flags = assemble_source(includes, &flags_body);
        let emit = assemble_source(includes, &emit_body);
        let final_src = assemble_source(includes, &final_body);
        let prepass = assemble_source(&[], &prepass_body);
        let rank_src = assemble_source(&[], rank_body);
        assert!(flags.contains("typedef signed char rstsr_i8;"), "{label}: CUDA prelude missing");
        for (kind, src, entry, dtype_specific) in [
            ("flags", &flags, UNIQUE_FLAGS_ENTRY, true),
            ("prepass", &prepass, UNIQUE_PREPASS_ENTRY, false),
            ("emit", &emit, UNIQUE_EMIT_ENTRY, true),
            ("rank", &rank_src, UNIQUE_RANK_ENTRY, false),
            ("final", &final_src, UNIQUE_FINAL_ENTRY, true),
        ] {
            if dtype_specific {
                assert_include_composition::<T>(src, &format!("{label} {kind}"));
            } else {
                assert!(
                    !src.lines().any(|line| line.trim_start().starts_with("#include")),
                    "{label} {kind}: dtype-free source must not carry includes"
                );
            }
            assert_entry_isolation(src, entry, &format!("{label} {kind}"));
            assert_no_forbidden_tokens(src, &format!("{label} {kind} assembled"));
        }
        for (kind, src, expected_upper) in [
            ("flags", &flags, 0usize),
            ("emit", &emit, 2),
            ("final", &final_src, 2),
            ("prepass", &prepass, 0),
            ("rank", &rank_src, 0),
        ] {
            let has_cmp = kind == "flags" || kind == "emit" || kind == "final";
            assert_eq!(
                src.matches("__device__ bool rstsr_sort_is_nan(").count(),
                usize::from(has_cmp),
                "{label} {kind}: is_nan definition count"
            );
            assert_eq!(
                src.matches("__device__ int rstsr_sort_cmp3(").count(),
                usize::from(has_cmp),
                "{label} {kind}: cmp3 definition count"
            );
            assert_eq!(
                src.matches("__device__ __forceinline__ rstsr_usz rstsr_compact_tile_prefix(").count(),
                usize::from(kind != "rank"),
                "{label} {kind}: prefix helper definition count"
            );
            assert_eq!(
                src.matches("__device__ rstsr_usz rstsr_unique_upper_bound(").count(),
                expected_upper / 2,
                "{label} {kind}: upper bound definition count"
            );
        }
        assert!(flags.contains("flags[j] = (unsigned char)x"), "{label}: flags store");
        assert!(flags.contains("totals[b] = running"), "{label}: block total store");
        assert!(emit.contains("x = (rstsr_usz)flags[j]"), "{label}: emit reads stored flags");
        assert!(emit.contains("counts[slot] = rstsr_unique_upper_bound(keys, perm, j, n)"), "{label}: K1 call");
        assert!(emit.contains("inverse[perm[j]] = slot"), "{label}: orderable inverse write");
        assert!(emit.contains("values[slot] = keys[perm[j]]"), "{label}: orderable values write");
        assert!(emit.contains("indices[slot] = perm[j]"), "{label}: orderable indices write");
        assert!(!emit.contains("first_pos"), "{label}: emit is orderable-only");
        assert!(prepass.contains("first_pos[base_off + running + incl - 1] = perm[j]"), "{label}: prepass first_pos");
        assert!(!prepass.contains("keys["), "{label}: prepass must not read keys");
        assert!(!prepass.contains("values["), "{label}: prepass must not write values");
        assert!(!prepass.contains("inverse["), "{label}: prepass must not write inverse");
        assert!(rank_src.contains("rank[order[r]] = r"), "{label}: rank entry");
        assert!(final_src.contains("values[r] = keys[perm[j]]"), "{label}: final values");
        assert!(final_src.contains("indices[r] = perm[j]"), "{label}: final indices");
        assert!(final_src.contains("counts[r] = rstsr_unique_upper_bound(keys, perm, j, n)"), "{label}: final counts");
        assert!(final_src.contains("inverse[perm[j]] = r"), "{label}: direct final inverse");
        assert!(!final_src.contains("inverse[perm[j]] = slot"), "{label}: no old-slot inverse write");
        assert!(!final_src.contains("first_pos"), "{label}: final does not need first_pos");
        for (kind, body) in [("prepass", prepass_body.as_str()), ("rank", rank_body)] {
            assert!(!body.contains("rstsr_sort_is_nan("), "{label} {kind}: must not carry is_nan");
            assert!(!body.contains("rstsr_sort_cmp3("), "{label} {kind}: must not carry cmp3");
            assert!(!body.contains("rstsr_unique_upper_bound("), "{label} {kind}: must not carry K1");
            assert!(!body.contains("@T@"), "{label} {kind}: dtype-free body");
        }
        assert!(!rank_body.contains("rstsr_compact_tile_prefix"), "{label}: rank must not use prefix helper");
        assert_fixed_grid_chunk_loops(&prepass_body, &format!("{label} prepass"));
        assert_fixed_grid_chunk_loops(&emit_body, &format!("{label} emit"));
        assert_fixed_grid_chunk_loops(rank_body, &format!("{label} rank"));
        assert_fixed_grid_chunk_loops(&final_body, &format!("{label} final"));
        assert_eq!(
            includes.is_empty(),
            !matches!(cname, "__half" | "__nv_bfloat16" | "rstsr_c32" | "rstsr_c64"),
            "{label}: include set class"
        );
    }

    #[test]
    fn all_seventeen_dtypes_assemble_complete_distinct_sources() {
        macro_rules! check {
            ($($t:ty),* $(,)?) => { $( assert_dtype_sources::<$t>(stringify!($t)); )* };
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
            f16,
            bf16,
            Complex<f32>,
            Complex<f64>,
        );
        // All CNAMEs are distinct except the documented i64/isize and u64/usize aliases.
        let mut names = vec![
            bool::CNAME,
            i8::CNAME,
            i16::CNAME,
            i32::CNAME,
            i64::CNAME,
            u8::CNAME,
            u16::CNAME,
            u32::CNAME,
            u64::CNAME,
            f32::CNAME,
            f64::CNAME,
            f16::CNAME,
            bf16::CNAME,
            Complex::<f32>::CNAME,
            Complex::<f64>::CNAME,
        ];
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 15, "15 distinct CNAMEs cover the 17 CudaSortCmp types");
        assert_eq!(i64::CNAME, isize::CNAME);
        assert_eq!(u64::CNAME, usize::CNAME);
    }

    #[test]
    fn prepass_and_rank_sources_are_dtype_free_and_distinct() {
        for (kind, body, entry) in [
            ("prepass", unique_prepass_body(), UNIQUE_PREPASS_ENTRY),
            ("rank", unique_rank_body().to_string(), UNIQUE_RANK_ENTRY),
        ] {
            let src = assemble_source(&[], &body);
            assert!(src.contains("typedef signed char rstsr_i8;"), "{kind}: prelude missing");
            assert!(
                !src.lines().any(|line| line.trim_start().starts_with("#include")),
                "{kind}: must not carry dtype includes"
            );
            assert_entry_isolation(&src, entry, kind);
            assert_no_forbidden_tokens(&body, &format!("{kind} body"));
            assert_no_forbidden_tokens(&src, &format!("{kind} assembled"));
            assert!(!src.contains("rstsr_sort_is_nan("), "{kind}: must not carry is_nan");
            assert!(!src.contains("rstsr_sort_cmp3("), "{kind}: must not carry cmp3");
            assert!(!src.contains("rstsr_unique_upper_bound("), "{kind}: must not carry K1");
            assert_fixed_grid_chunk_loops(&body, kind);
            for cname in ["bool", "double", "__half", "rstsr_c64"] {
                assert!(!body.contains(cname), "{kind} body is dtype-free (found {cname})");
            }
        }
        let prepass = assemble_source(&[], &unique_prepass_body());
        assert!(prepass.contains("first_pos[base_off + running + incl - 1] = perm[j]"));
        assert!(!unique_prepass_body().contains("order"));
        assert!(!unique_prepass_body().contains("rank"));
        let rank = assemble_source(&[], unique_rank_body());
        assert!(rank.contains("rank[order[r]] = r"));
        assert!(!rank.contains("rstsr_compact_tile_prefix"));
        assert!(!rank.contains("first_pos"));
    }

    #[test]
    fn rendered_sources_are_complete_and_fallback_free() {
        for cname in ["bool", "int", "double", "__half", "__nv_bfloat16", "rstsr_c32", "rstsr_c64"] {
            let flags = unique_flags_body(cname);
            let emit = unique_emit_body(cname);
            let final_src = unique_final_body(cname);
            assert_no_forbidden_tokens(&flags, &format!("{cname} flags body"));
            assert_no_forbidden_tokens(&emit, &format!("{cname} emit body"));
            assert_no_forbidden_tokens(&final_src, &format!("{cname} final body"));
            assert!(flags.contains("void rstsr_unique_flags("), "{cname}");
            assert!(emit.contains("void rstsr_unique_emit("), "{cname}");
            assert!(final_src.contains("void rstsr_unique_final("), "{cname}");
            assert!(!flags.contains("rstsr_unique_upper_bound"), "{cname}: flags must not carry K1");
            assert!(emit.contains("inverse[perm[j]] = slot"), "{cname}: orderable inverse write");
            assert!(final_src.contains("inverse[perm[j]] = r"), "{cname}: direct complex inverse write");
            assert!(!final_src.contains("first_pos"), "{cname}: final does not carry first_pos");
        }
    }

    #[test]
    fn alias_cnames_and_complex_variants_render_distinctly() {
        // i64/isize and u64/usize share CNAMEs, so their rendered sources must match.
        assert_eq!(i64::CNAME, isize::CNAME);
        assert_eq!(u64::CNAME, usize::CNAME);
        assert_eq!(i64::INCLUDES, isize::INCLUDES);
        assert_eq!(u64::INCLUDES, usize::INCLUDES);
        for body in [unique_flags_body, unique_emit_body, unique_final_body] {
            assert_eq!(body(i64::CNAME), body(isize::CNAME), "i64/isize render must match");
            assert_eq!(body(u64::CNAME), body(usize::CNAME), "u64/usize render must match");
        }
        let flags_i64 = assemble_source(i64::INCLUDES, &unique_flags_body(i64::CNAME));
        let emit_i64 = assemble_source(i64::INCLUDES, &unique_emit_body(i64::CNAME));
        let flags_isz = assemble_source(isize::INCLUDES, &unique_flags_body(isize::CNAME));
        let emit_isz = assemble_source(isize::INCLUDES, &unique_emit_body(isize::CNAME));
        assert_eq!(flags_i64, flags_isz, "assembled alias sources must match");
        assert_eq!(emit_i64, emit_isz, "assembled alias sources must match");
        // Alias CNAME+source equality implies the same cache-key inputs
        // (entry/source/arch/options). Distinct dtype families must not fold into the same
        // comparator/variant.
        assert_ne!(unique_flags_body("rstsr_c64"), unique_flags_body("double"));
        assert_ne!(unique_flags_body("__half"), unique_flags_body("__nv_bfloat16"));
        assert_ne!(unique_flags_body("rstsr_c32"), unique_flags_body("rstsr_c64"));
        assert_ne!(unique_emit_body("bool"), unique_emit_body("int"));
        assert_ne!(unique_final_body("rstsr_c64"), unique_final_body("double"));
        assert_ne!(unique_emit_body("float"), unique_emit_body("double"));
    }

    #[test]
    fn emit_and_final_mark_direct_outputs_and_direct_inverse() {
        let emit = unique_emit_body("rstsr_c64");
        assert!(emit.contains("rstsr_c64"));
        assert!(emit.contains("indices[slot] = perm[j]"));
        assert!(emit.contains("inverse[perm[j]] = slot"));
        assert!(emit.contains("__device__ rstsr_usz rstsr_unique_upper_bound("));
        assert!(emit.contains("counts[slot] = rstsr_unique_upper_bound(keys, perm, j, n)"));
        assert!(!emit.contains("first_pos"));
        let emit_double = unique_emit_body("double");
        assert!(emit_double.contains("double"));
        assert!(!emit_double.contains("isnan(a.re)"));
        assert_ne!(emit, emit_double);

        let final_src = unique_final_body("rstsr_c64");
        assert!(final_src.contains("rstsr_c64"));
        assert!(final_src.contains("inverse[perm[j]] = r;"));
        assert!(final_src.contains("const rstsr_usz r = rank[slot];"));
        assert!(final_src.contains("values[r] = keys[perm[j]];"));
        assert!(final_src.contains("indices[r] = perm[j];"));
        assert!(final_src.contains("counts[r] = rstsr_unique_upper_bound(keys, perm, j, n);"));
        assert!(final_src.contains("isnan(a.re) || isnan(a.im)"));
        assert!(!final_src.contains("inverse[perm[j]] = slot"));
        let final_double = unique_final_body("double");
        assert!(final_double.contains("isnan(a)"));
        assert!(!final_double.contains("isnan(a.re)"));
        assert_ne!(final_src, final_double);

        let flags = unique_flags_body("rstsr_c64");
        assert!(flags.contains("isnan(a.re) || isnan(a.im)"));
        assert!(!flags.contains("isnan(a)"));
        assert!(flags.contains("k = keys[perm[j]]"));
        assert!(flags.contains("prev = keys[perm[j - 1]]"));
    }

    #[test]
    fn fixed_grid_chunk_plan_boundaries() {
        let cases = [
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
        for (n, want_grid, want_chunk) in cases {
            let plan = CompactionPlan::new(n);
            assert_eq!((plan.n, plan.grid, plan.chunk), (n, want_grid, want_chunk), "n={n}");
            assert!(plan.grid <= 256, "fixed grid cap at n={n}");
            if n > 0 {
                assert!(plan.grid >= 1, "nonempty grid at n={n}");
                assert_eq!(plan.chunk, n.div_ceil(plan.grid), "chunk covers n at n={n}");
                assert!(plan.grid * plan.chunk >= n, "chunk coverage at n={n}");
                assert!((plan.grid - 1) * plan.chunk < n, "last block is nonempty at n={n}");
                let mut covered = 0;
                for b in 0..plan.grid {
                    let (start, end) = plan.block_range(b);
                    assert_eq!(start, b * plan.chunk, "block start");
                    assert!(start < end && end <= n, "block range within n at n={n}");
                    covered += end - start;
                }
                assert_eq!(covered, n, "blocks cover all entries at n={n}");
            }
        }
        assert_eq!(CompactionPlan::new(usize::MAX).grid, 256, "no artificial cap / no refusal arm");
        // Prepass/emit/final use CompactionPlan::new(n); the second argsort and rank use
        // CompactionPlan::new(u), both fixed-grid chunk loops.
        for n in [2usize, 257, 513, 1024, 1025, 65_537, 1_048_577] {
            let plan = CompactionPlan::new(n);
            assert!(plan.grid <= 256);
            assert_eq!(CompactionPlan::new(n), plan);
        }
    }
}
