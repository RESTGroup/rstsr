//! Generated unique-family kernels and their fixed-grid launch geometry.
//!
//! The route is sort-based: `unique_ops` gathers the logical visit order into a flat key
//! buffer, argsorts it with F25's pair-order `argsort_axes`, then runs:
//!
//! 1. [`UNIQUE_FLAGS_ENTRY`]: one flag byte per sorted position (`is_nan(k)` or `is_nan(prev)` or
//!    `cmp3(prev, k) != 0`; position 0 is always new) plus per-block new counts, using the shared
//!    compaction tile-prefix helper;
//! 2. the reused compaction scan (`compaction::scan_launch`) for block offsets;
//! 3. [`UNIQUE_EMIT_ENTRY`]: reads the stored flags, consumes the block offsets, and writes
//!    first-seen values/indices/counts (K1 local upper bound) and the visit-slot inverse. Complex
//!    inputs write the sorted-slot scratch (`values_sorted`, `first_pos`, `counts_sorted`) and the
//!    old slot map, then reorder by first-occurrence position;
//! 4. [`UNIQUE_REORDER_ENTRY`] and [`UNIQUE_REMAP_ENTRY`] (complex only): a second F25 argsort of
//!    `first_pos` gives the first-occurrence order; fixed-grid chunk loops scatter
//!    values/indices/counts, record `rank[old] = new`, and rewrite the inverse slots to the final
//!    first-occurrence indices.
//!
//! No kernel uses atomics, host fallback, dynamic shared memory, CUB/Thrust/hipCUB or a
//! host-computed result; flags, emit, reorder and remap all use the fixed compaction grid
//! (`<= MAX_BLOCKS` blocks with chunk loops) and the reused one-block scan. Outputs are written
//! only after the caller has validated capacities and read back the unique count.

use core::mem::MaybeUninit;

use crate::buffer::CudaBuffer;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, make_key, FlatLaunch, BLOCK};
use crate::prelude_dev::*;

use super::compaction::{CompactionPlan, PREFIX_HELPER};
use super::reduce_unary::render;
use super::sort::{ascending_value_cmp_code, is_nan_code, SORT_CMP3_FN, SORT_IS_NAN_FN};

pub(crate) const UNIQUE_FLAGS_ENTRY: &str = "rstsr_unique_flags";
pub(crate) const UNIQUE_EMIT_ENTRY: &str = "rstsr_unique_emit";
pub(crate) const UNIQUE_REORDER_ENTRY: &str = "rstsr_unique_reorder";
pub(crate) const UNIQUE_REMAP_ENTRY: &str = "rstsr_unique_remap";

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
    rstsr_usz* __restrict__ first_pos,
    rstsr_usz* __restrict__ inverse,
    int complex_mode)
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
                const @T@ k = keys[perm[j]];
                values[slot] = k;
                if (complex_mode) {
                    if (first_pos != 0) first_pos[slot] = perm[j];
                } else if (indices != 0) {
                    indices[slot] = perm[j];
                }
                if (counts != 0) {
                    counts[slot] = rstsr_unique_upper_bound(keys, perm, j, n);
                }
            }
        }
        running += block_total;
    }
}
"#;

const REORDER_ENTRY: &str = r#"
extern "C" __global__ void rstsr_unique_reorder(
    const @T@* __restrict__ values_sorted,
    const rstsr_usz* __restrict__ first_pos,
    const rstsr_usz* __restrict__ counts_sorted,
    const rstsr_usz* __restrict__ order,
    @T@* __restrict__ values,
    rstsr_usz* __restrict__ indices,
    rstsr_usz* __restrict__ counts,
    rstsr_usz* __restrict__ rank,
    rstsr_usz u,
    rstsr_usz chunk,
    int with_all)
{
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    rstsr_usz end = start + chunk;
    if (end > u) end = u;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz r = base + (rstsr_usz)threadIdx.x;
        if (r < end) {
            const rstsr_usz old = order[r];
            values[r] = values_sorted[old];
            if (rank != 0) rank[old] = r;
            if (with_all) {
                if (indices != 0) indices[r] = first_pos[old];
                if (counts != 0) counts[r] = counts_sorted[old];
            }
        }
    }
}
"#;

const REMAP_ENTRY: &str = r#"
extern "C" __global__ void rstsr_unique_remap(
    rstsr_usz* __restrict__ inverse,
    const rstsr_usz* __restrict__ rank,
    rstsr_usz n,
    rstsr_usz chunk)
{
    const rstsr_usz b = (rstsr_usz)blockIdx.x;
    const rstsr_usz start = b * chunk;
    rstsr_usz end = start + chunk;
    if (end > n) end = n;
    for (rstsr_usz base = start; base < end; base += (rstsr_usz)blockDim.x) {
        const rstsr_usz i = base + (rstsr_usz)threadIdx.x;
        if (i < end) {
            inverse[i] = rank[inverse[i]];
        }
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

pub(crate) fn unique_emit_body(cname: &str) -> String {
    let subs = [("@T@", cname), ("@ISNAN_FN@", SORT_IS_NAN_FN), ("@CMP3_FN@", SORT_CMP3_FN)];
    let helper = render(UPPER_BOUND_HELPER, &subs);
    let body = render(EMIT_ENTRY, &subs);
    format!("{PREFIX_HELPER}\n{}{}\n{helper}\n{body}", is_nan_code(cname), ascending_value_cmp_code(cname))
}

pub(crate) fn unique_reorder_body(cname: &str) -> String {
    render(REORDER_ENTRY, &[("@T@", cname)])
}

pub(crate) fn unique_remap_body() -> &'static str {
    REMAP_ENTRY
}

fn launch_shape(grid: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    ((grid as u32, 1, 1), (BLOCK, 1, 1))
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn unique_emit_launch<T: CudaDType>(
    device: &DeviceCuda,
    keys: &CudaBuffer<T>,
    perm: &CudaBuffer<usize>,
    flags: &CudaBuffer<u8>,
    offsets: &CudaBuffer<usize>,
    plan: CompactionPlan,
    values: &CudaBuffer<MaybeUninit<T>>,
    indices: Option<&CudaBuffer<MaybeUninit<usize>>>,
    counts: Option<&CudaBuffer<MaybeUninit<usize>>>,
    first_pos: Option<&CudaBuffer<usize>>,
    inverse: Option<&CudaBuffer<MaybeUninit<usize>>>,
    complex_mode: bool,
) -> Result<()> {
    if plan.n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let source = assemble_source(T::INCLUDES, &unique_emit_body(T::CNAME));
    let key = make_key(device.ordinal_obj(), UNIQUE_EMIT_ENTRY, &source, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let ((gx, gy, gz), (bx, by, bz)) = launch_shape(plan.grid);
    let mut launch = FlatLaunch::new(exec, &f, plan.grid)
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
    launch = match first_pos {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch = match inverse {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch.arg_i32(complex_mode as i32).explicit_shape((gx, gy, gz), (bx, by, bz)).launch()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn unique_reorder_launch<T: CudaDType>(
    device: &DeviceCuda,
    values_sorted: &CudaBuffer<MaybeUninit<T>>,
    first_pos: &CudaBuffer<usize>,
    counts_sorted: Option<&CudaBuffer<MaybeUninit<usize>>>,
    order: &CudaBuffer<usize>,
    values: &CudaBuffer<MaybeUninit<T>>,
    indices: Option<&CudaBuffer<MaybeUninit<usize>>>,
    counts: Option<&CudaBuffer<MaybeUninit<usize>>>,
    rank: Option<&CudaBuffer<usize>>,
    u: usize,
    with_all: bool,
) -> Result<()> {
    if u == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let source = assemble_source(T::INCLUDES, &unique_reorder_body(T::CNAME));
    let key = make_key(device.ordinal_obj(), UNIQUE_REORDER_ENTRY, &source, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let plan = CompactionPlan::new(u);
    let grid = plan.grid;
    let ((gx, gy, gz), (bx, by, bz)) = launch_shape(grid);
    let mut launch = FlatLaunch::new(exec, &f, grid).arg_buf(values_sorted).arg_buf(first_pos);
    launch = match counts_sorted {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch = launch.arg_buf(order).arg_buf(values);
    launch = match indices {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch = match counts {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch = match rank {
        Some(buf) => launch.arg_buf(buf),
        None => launch.arg_u64(0),
    };
    launch
        .arg_usize(u)
        .arg_usize(plan.chunk)
        .arg_i32(with_all as i32)
        .explicit_shape((gx, gy, gz), (bx, by, bz))
        .launch()?;
    Ok(())
}

pub(crate) fn unique_remap_launch(
    device: &DeviceCuda,
    inverse: &CudaBuffer<MaybeUninit<usize>>,
    rank: &CudaBuffer<usize>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let source = assemble_source(&[], unique_remap_body());
    let key = make_key(device.ordinal_obj(), UNIQUE_REMAP_ENTRY, &source, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let plan = CompactionPlan::new(n);
    let grid = plan.grid;
    let ((gx, gy, gz), (bx, by, bz)) = launch_shape(grid);
    FlatLaunch::new(exec, &f, grid)
        .arg_buf(inverse)
        .arg_buf(rank)
        .arg_usize(n)
        .arg_usize(plan.chunk)
        .explicit_shape((gx, gy, gz), (bx, by, bz))
        .launch()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};
    use num::Complex;

    use crate::dtype::CudaSortCmp;
    use crate::kernel::assemble_source;

    use super::*;

    const ENTRY_NAMES: [&str; 4] = [UNIQUE_FLAGS_ENTRY, UNIQUE_EMIT_ENTRY, UNIQUE_REORDER_ENTRY, UNIQUE_REMAP_ENTRY];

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

    fn assert_reorder_remap_chunk_loops(body: &str, label: &str) {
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
        let reorder_body = unique_reorder_body(cname);
        for (kind, body) in [("flags", &flags_body), ("emit", &emit_body), ("reorder", &reorder_body)] {
            assert!(!body.contains('@'), "{label} {kind}: template token left");
            assert_no_forbidden_tokens(body, &format!("{label} {kind} body"));
        }
        let flags = assemble_source(includes, &flags_body);
        let emit = assemble_source(includes, &emit_body);
        let reorder = assemble_source(includes, &reorder_body);
        assert!(flags.contains("typedef signed char rstsr_i8;"), "{label}: CUDA prelude missing");
        for (kind, src, entry) in [
            ("flags", &flags, UNIQUE_FLAGS_ENTRY),
            ("emit", &emit, UNIQUE_EMIT_ENTRY),
            ("reorder", &reorder, UNIQUE_REORDER_ENTRY),
        ] {
            assert_include_composition::<T>(src, &format!("{label} {kind}"));
            assert_entry_isolation(src, entry, &format!("{label} {kind}"));
            assert_no_forbidden_tokens(src, &format!("{label} {kind} assembled"));
        }
        for (kind, src) in [("flags", &flags), ("emit", &emit)] {
            assert_eq!(
                src.matches("__device__ bool rstsr_sort_is_nan(").count(),
                1,
                "{label} {kind}: is_nan definition must appear once"
            );
            assert_eq!(
                src.matches("__device__ int rstsr_sort_cmp3(").count(),
                1,
                "{label} {kind}: cmp3 definition must appear once"
            );
            assert_eq!(
                src.matches("__device__ __forceinline__ rstsr_usz rstsr_compact_tile_prefix(").count(),
                1,
                "{label} {kind}: prefix helper definition must appear once"
            );
        }
        assert_eq!(
            flags.matches("__device__ rstsr_usz rstsr_unique_upper_bound(").count(),
            0,
            "{label}: flags must not inline the emit upper bound"
        );
        assert_eq!(
            emit.matches("__device__ rstsr_usz rstsr_unique_upper_bound(").count(),
            1,
            "{label}: emit upper bound definition"
        );
        assert_eq!(emit.matches("rstsr_unique_upper_bound(").count(), 2, "{label}: emit definition + call");
        assert!(
            emit.find("__device__ rstsr_usz rstsr_unique_upper_bound(").unwrap()
                < emit.find("void rstsr_unique_emit(").unwrap(),
            "{label}: upper bound must precede the emit entry"
        );
        for helper in [SORT_IS_NAN_FN, SORT_CMP3_FN, "rstsr_compact_tile_prefix", "rstsr_unique_upper_bound"] {
            assert!(!reorder.contains(helper), "{label}: reorder must not carry {helper}");
        }
        assert!(!reorder_body.contains("gridDim"), "{label}: reorder must not use grid-stride");
        assert!(flags.contains("flags[j] = (unsigned char)x"), "{label}: flags store");
        assert!(flags.contains("totals[b] = running"), "{label}: block total store");
        assert!(emit.contains("x = (rstsr_usz)flags[j]"), "{label}: emit reads stored flags");
        assert!(emit.contains("counts[slot] = rstsr_unique_upper_bound(keys, perm, j, n)"), "{label}: K1 call");
        assert!(emit.contains("inverse[perm[j]] = slot"), "{label}: orderable/complex inverse write");
        assert!(reorder.contains("void rstsr_unique_reorder("), "{label}: reorder entry");
        assert!(reorder.contains("values[r] = values_sorted[old]"), "{label}: reorder values");
        assert!(reorder.contains("rank[old] = r"), "{label}: reorder rank");
        assert!(reorder.contains("indices[r] = first_pos[old]"), "{label}: reorder indices");
        assert!(reorder.contains("counts[r] = counts_sorted[old]"), "{label}: reorder counts");
        assert_reorder_remap_chunk_loops(&reorder_body, &format!("{label} reorder"));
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
    fn remap_source_is_dtype_free_and_distinct() {
        let remap = assemble_source(&[], unique_remap_body());
        assert_include_composition_remap(&remap);
        assert_entry_isolation(&remap, UNIQUE_REMAP_ENTRY, "remap");
        assert_no_forbidden_tokens(remap.as_str(), "remap assembled");
        assert_no_forbidden_tokens(unique_remap_body(), "remap body");
        assert!(remap.contains("inverse[i] = rank[inverse[i]]"));
        assert!(!remap.contains("rstsr_sort_is_nan("));
        assert!(!remap.contains("rstsr_sort_cmp3("));
        assert!(!remap.contains("rstsr_compact_tile_prefix"));
        assert!(!remap.contains("rstsr_unique_upper_bound"));
        for cname in ["bool", "double", "__half", "rstsr_c64"] {
            assert!(!unique_remap_body().contains(cname), "remap body is dtype-free (found {cname})");
        }
        assert_reorder_remap_chunk_loops(unique_remap_body(), "remap");
    }

    fn assert_include_composition_remap(src: &str) {
        assert!(src.contains("typedef signed char rstsr_i8;"));
        assert!(
            !src.lines().any(|line| line.trim_start().starts_with("#include")),
            "remap must not carry dtype includes"
        );
    }

    #[test]
    fn rendered_sources_are_complete_and_fallback_free() {
        for cname in ["bool", "int", "double", "__half", "__nv_bfloat16", "rstsr_c32", "rstsr_c64"] {
            let flags = unique_flags_body(cname);
            let emit = unique_emit_body(cname);
            let reorder = unique_reorder_body(cname);
            assert_no_forbidden_tokens(&flags, &format!("{cname} flags body"));
            assert_no_forbidden_tokens(&emit, &format!("{cname} emit body"));
            assert_no_forbidden_tokens(&reorder, &format!("{cname} reorder body"));
            assert!(flags.contains("void rstsr_unique_flags("), "{cname}");
            assert!(emit.contains("void rstsr_unique_emit("), "{cname}");
            assert!(reorder.contains("void rstsr_unique_reorder("), "{cname}");
            assert!(!flags.contains("rstsr_unique_upper_bound"), "{cname}: flags must not carry K1");
            assert!(emit.contains("first_pos[slot] = perm[j]"), "{cname}: complex scratch write");
            assert!(!reorder.contains("rstsr_unique_upper_bound"), "{cname}");
        }
    }

    #[test]
    fn alias_cnames_and_complex_variants_render_distinctly() {
        // i64/isize and u64/usize share CNAMEs, so their rendered sources must match.
        assert_eq!(i64::CNAME, isize::CNAME);
        assert_eq!(u64::CNAME, usize::CNAME);
        assert_eq!(i64::INCLUDES, isize::INCLUDES);
        assert_eq!(u64::INCLUDES, usize::INCLUDES);
        for body in [unique_flags_body, unique_emit_body, unique_reorder_body] {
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
        assert_ne!(unique_reorder_body("rstsr_c64"), unique_reorder_body("double"));
        assert_ne!(unique_emit_body("float"), unique_emit_body("double"));
    }

    #[test]
    fn emit_marks_complex_first_pos_and_orderable_indices() {
        let emit = unique_emit_body("rstsr_c64");
        assert!(emit.contains("rstsr_c64"));
        assert!(emit.contains("if (complex_mode)"));
        assert!(emit.contains("first_pos[slot] = perm[j]"));
        assert!(emit.contains("indices[slot] = perm[j]"));
        assert!(emit.contains("isnan(a.re) || isnan(a.im)"));
        assert!(emit.contains("inverse[perm[j]] = slot"));
        assert!(emit.contains("__device__ rstsr_usz rstsr_unique_upper_bound("));
        assert!(emit.contains("counts[slot] = rstsr_unique_upper_bound(keys, perm, j, n)"));
        let emit_double = unique_emit_body("double");
        assert!(emit_double.contains("double"));
        assert!(emit_double.contains("isnan(a)"));
        assert!(!emit_double.contains("isnan(a.re)"));
        assert_ne!(emit, emit_double);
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
        // Orderable all/values and complex values/all use the same geometry; reorder uses
        // CompactionPlan::new(u) and remap CompactionPlan::new(n), both fixed-grid chunk loops.
        for n in [2usize, 257, 513, 1024, 1025, 65_537, 1_048_577] {
            let plan = CompactionPlan::new(n);
            assert!(plan.grid <= 256);
            assert_eq!(CompactionPlan::new(n), plan);
        }
    }
}
