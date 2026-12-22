//! Vecdot kernel family.
//!
//! One kernel, planned by [`super::reduce_plan::classify_vecdot`]: the contracted part is walked as
//! a common constant-step inner run plus per-operand outer maps, the output part as per-operand
//! [`super::reduce_plan::KeepMap`]s in the output buffer's storage order, and the write as a dense
//! `c[j]` fast path or an explicit output map. There is no separate contiguous/strided kernel: both
//! are the same source with different plan fields.
//!
//! # Thread mapping and split
//!
//! ```text
//! lane   = threadIdx.x & (LANES - 1)                        // low bits: the coalesced axis
//! output = blockIdx.x * OPB + (threadIdx.x >> LOG2_LANES)    // high bits: which output
//! cta    = blockIdx.y                                        // contracted slice
//! ```
//!
//! Lanes go on the contracted run when it is unit-stride in both operands, on the output when the
//! output's fastest axis is unit-stride in both, and otherwise on the side with lower sector waste
//! (the planner decides; see [`super::reduce_plan::VecDotPlan`]). When the output is too small to
//! fill the grid, `classify_vecdot` raises lanes to fill a block and splits the contracted run over
//! `blockIdx.y`; a second kernel combines those partials. That replaces the old strategy of raising
//! lanes on a strided contraction to reach an occupancy target.
//!
//! Lane in the **low** bits keeps the lanes that share an output inside one warp, so the reduction
//! tree is a `__shfl_down_sync` chain while `LANES <= 32`; above 32, warps stage through shared
//! memory exactly as in the unary kernels.
//!
//! # The guard is not a `return`
//!
//! `if (j >= n_out) return;` would take part of a warp out of the shuffles below and make the mask
//! undefined. The guard wraps only the accumulation and the final store; an out-of-range thread
//! keeps `acc == 0`, participates in the tree, and writes nothing. `rstsr_keep_base` is called
//! unconditionally for the same reason: it shuffles the leader's multi-axis offset to the group.
//!
//! # Arithmetic
//!
//! `acc + x * y` as written — NVRTC contracts it to a single-rounding FMA. Complex operands
//! conjugate `a` before multiplying; half and bf16 add/multiply through `__hadd`/`__hmul`, and
//! accumulate in the output type.
//!
//! # Reproducibility
//!
//! The accumulation order is fixed by `LANES`, `con_run`, `split` and `n_contract`, all functions
//! of the shape, so the same input on the same binary gives the same bits. `__activemask()` is used
//! instead of a literal mask because the mask width differs between NVIDIA (32) and CDNA (64).

use crate::backend::BACKEND_LOWER as backend;
use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::Arc;

use super::reduce_plan::{keep_map_struct, map_width, VecDotPlan, BLOCK};
use crate::dtype::CudaDType;
use cudarc::driver::CudaFunction;
use num::Zero;

/// Largest number of warps a block can contain, assuming a warp is at least 32 lanes.
///
/// Only a shared-array bound; the real warp count comes from the `warpSize` builtin.
const MAX_WARPS_PER_BLOCK: usize = BLOCK / 32;

/// Kernel body. `@NAME@` = `rstsr_vecdot`; the plan's geometry is baked in, so `LANES`,
/// `LOG2_LANES` and `OPB` are compile-time constants.
const VECDOT_ENTRY: &str = r#"
@KEEP_MAP@
@SHFL_HELPERS@
#define RSTSR_VADD(A, B) ((A) + (B))
#define RSTSR_VMUL(A, B) ((A) * (B))
#define RSTSR_VCONJ(A) (A)

#define RSTSR_VSTORE(V) do { \
    if (j < n_out) { \
        if (split == 1) { \
            const rstsr_isz co = c_linear ? (rstsr_isz)j : rstsr_keep_offset(j, out_c); \
            c[co] = (V); \
        } else { \
            partial[cta * n_out + j] = (V); \
        } \
    } \
} while (0)

extern "C" __launch_bounds__(@BLOCK@) __global__ void rstsr_vecdot(
    @T@* __restrict__ c,
    @T@* __restrict__ partial,
    const @T@* __restrict__ a,
    const @T@* __restrict__ b,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz con_run,
    rstsr_isz step_a,
    rstsr_isz step_b,
    rstsr_keep_map con_a,
    rstsr_keep_map con_b,
    rstsr_keep_map keep_a,
    rstsr_keep_map keep_b,
    rstsr_keep_map out_c,
    int c_linear,
    rstsr_usz split,
    rstsr_usz chunk)
{
    const rstsr_usz lane = (rstsr_usz)threadIdx.x & (@LANES@ - 1u);
    const rstsr_usz j = (rstsr_usz)blockIdx.x * @OPB@ + ((rstsr_usz)threadIdx.x >> @LOG2_LANES@);
    const rstsr_usz cta = (rstsr_usz)blockIdx.y;

    // Unconditional: keep_base uses a warp shuffle when the output spans several axes.
    const rstsr_isz ca = rstsr_keep_base(j, keep_a, @LANES@);
    const rstsr_isz cb = rstsr_keep_base(j, keep_b, @LANES@);
    const rstsr_usz start = cta * chunk;
    const rstsr_usz end = (start + chunk < n_contract) ? (start + chunk) : n_contract;

    @T@ acc = @ZERO@;
    if (j < n_out) {
        const @T@* ap = a + ca;
        const @T@* bp = b + cb;
#if @FAST@
        {
            // Four independent chains hide load latency on this read-heavy kernel.
            @T@ acc0 = @ZERO@, acc1 = @ZERO@, acc2 = @ZERO@, acc3 = @ZERO@;
            const rstsr_usz stride = @LANES@;
            rstsr_usz m = start + lane;
            for (; m + 3u * stride < end; m += 4u * stride) {
                acc0 = @ADD@(acc0, @MUL@(@CONJ@(ap[(rstsr_isz)m * step_a]), bp[(rstsr_isz)m * step_b]));
                acc1 = @ADD@(acc1, @MUL@(@CONJ@(ap[(rstsr_isz)(m + stride) * step_a]), bp[(rstsr_isz)(m + stride) * step_b]));
                acc2 = @ADD@(
                    acc2,
                    @MUL@(@CONJ@(ap[(rstsr_isz)(m + 2u * stride) * step_a]), bp[(rstsr_isz)(m + 2u * stride) * step_b])
                );
                acc3 = @ADD@(
                    acc3,
                    @MUL@(@CONJ@(ap[(rstsr_isz)(m + 3u * stride) * step_a]), bp[(rstsr_isz)(m + 3u * stride) * step_b])
                );
            }
            if (m < end) { acc0 = @ADD@(acc0, @MUL@(@CONJ@(ap[(rstsr_isz)m * step_a]), bp[(rstsr_isz)m * step_b])); m += stride; }
            if (m < end) { acc1 = @ADD@(acc1, @MUL@(@CONJ@(ap[(rstsr_isz)m * step_a]), bp[(rstsr_isz)m * step_b])); m += stride; }
            if (m < end) { acc2 = @ADD@(acc2, @MUL@(@CONJ@(ap[(rstsr_isz)m * step_a]), bp[(rstsr_isz)m * step_b])); }
            acc = @ADD@(@ADD@(acc0, acc1), @ADD@(acc2, acc3));
        }
#else
        if (con_run >= @LANES@) {
            // Advance the outer map incrementally so the general loop has no division per element.
            rstsr_usz m = start + lane;
            if (m < end) {
                rstsr_usz outer = m / con_run;
                rstsr_usz inner = m - outer * con_run;
                rstsr_isz oa = rstsr_keep_offset(outer, con_a);
                rstsr_isz ob = rstsr_keep_offset(outer, con_b);
                for (;;) {
                    acc = @ADD@(acc, @MUL@(@CONJ@(ap[(rstsr_isz)inner * step_a + oa]), bp[(rstsr_isz)inner * step_b + ob]));
                    m += @LANES@;
                    if (m >= end) break;
                    inner += @LANES@;
                    while (inner >= con_run) {
                        inner -= con_run;
                        ++outer;
                        oa = rstsr_keep_offset(outer, con_a);
                        ob = rstsr_keep_offset(outer, con_b);
                    }
                }
            }
        } else {
            for (rstsr_usz m = start + lane; m < end; m += @LANES@) {
                const rstsr_usz outer = m / con_run;
                const rstsr_usz inner = m - outer * con_run;
                const rstsr_isz oa = (rstsr_isz)inner * step_a + rstsr_keep_offset(outer, con_a);
                const rstsr_isz ob = (rstsr_isz)inner * step_b + rstsr_keep_offset(outer, con_b);
                acc = @ADD@(acc, @MUL@(@CONJ@(ap[oa]), bp[ob]));
            }
        }
#endif
    }

    // Stage 1: within a warp. Offsets never reach the next output's group when LANES < warpSize, and
    // the mask term throws away the cross-group value the shuffle still delivers.
    __syncwarp();
    const int ws = warpSize;
    for (int off = (@LANES@ <= 32 ? (@LANES@ >> 1) : (ws >> 1)); off > 0; off >>= 1) {
        @T@ other = @SHFL@(__activemask(), acc, off);
        acc = (((rstsr_usz)off + lane < @LANES@) ? @ADD@(acc, other) : acc);
    }

    // Stage 2: only when one output spans several warps. Statically dead for LANES <= 32.
    const int nw = @LANES@ / ws;
    if (@LANES@ > 32 && nw > 1) {
        __shared__ @T@ wpart[@MAXW@];
        const int tl = (int)((unsigned)threadIdx.x & (unsigned)(ws - 1));
        const int wid = (int)((unsigned)threadIdx.x / (unsigned)ws);
        if (tl == 0) wpart[wid] = acc;
        __syncthreads();

        if (wid % nw == 0) {
            @T@ v = (tl < nw) ? wpart[(wid / nw) * nw + tl] : @ZERO@;
            for (int off = nw >> 1; off > 0; off >>= 1) {
                @T@ o = @SHFL@(__activemask(), v, off);
                v = (((int)tl + off < nw) ? @ADD@(v, o) : v);
            }
            if (tl == 0) { RSTSR_VSTORE(v); }
        }
        return;
    }

    if (lane == 0) { RSTSR_VSTORE(acc); }
}
"#;

/// Combine the `split` partials of each output with one warp per output.
const VECDOT_COMBINE_WARP: &str = r#"
@KEEP_MAP@
@SHFL_HELPERS@
#define RSTSR_VADD(A, B) ((A) + (B))
#define RSTSR_VCONJ(A) (A)

extern "C" __global__ void @NAME@(
    @T@* __restrict__ c,
    const @T@* __restrict__ partial,
    rstsr_usz n_out,
    rstsr_usz split,
    rstsr_keep_map out_c,
    int c_linear)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x;
    const int lane = (int)((unsigned)threadIdx.x & 31u);
    @T@ acc = @ZERO@;
    for (rstsr_usz cta = (rstsr_usz)lane; cta < split; cta += 32u) {
        acc = @ADD@(acc, partial[cta * n_out + j]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        @T@ o = @SHFL@(RSTSR_WARP_MASK, acc, off);
        acc = ((lane + off < 32) ? @ADD@(acc, o) : acc);
    }
    if (lane == 0) {
        const rstsr_isz co = c_linear ? (rstsr_isz)j : rstsr_keep_offset(j, out_c);
        c[co] = acc;
    }
}
"#;

/// Combine the `split` partials of each output with one thread per output, in CTA order.
const VECDOT_COMBINE_THREAD: &str = r#"
@KEEP_MAP@
#define RSTSR_VADD(A, B) ((A) + (B))
#define RSTSR_VCONJ(A) (A)

extern "C" __global__ void @NAME@(
    @T@* __restrict__ c,
    const @T@* __restrict__ partial,
    rstsr_usz n_out,
    rstsr_usz split,
    rstsr_keep_map out_c,
    int c_linear)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (j >= n_out) return;
    @T@ acc = partial[j];
    for (rstsr_usz cta = 1; cta < split; ++cta) {
        acc = @ADD@(acc, partial[cta * n_out + j]);
    }
    const rstsr_isz co = c_linear ? (rstsr_isz)j : rstsr_keep_offset(j, out_c);
    c[co] = acc;
}
"#;

fn render(template: &str, subs: &[(&str, &str)]) -> String {
    let mut s = template.to_string();
    for (name, text) in subs {
        s = s.replace(name, text);
    }
    s
}

fn assemble(includes: &[&str], body: &str) -> String {
    let mut s = String::from(crate::kernel::CUDA_PRELUDE);
    s.push_str(crate::kernel::WARP_MASK_DEF);
    s.push_str(&super::splice_includes(includes));
    let _ = write!(s, "\n{body}");
    s
}

/// Compile-or-fetch a vecdot entry, interned per ordinal on the specialization discriminator.
pub(crate) fn reduce_function(
    device: &DeviceCuda,
    name: &'static str,
    includes: &[&str],
    disc_extra: &str,
    entries: impl FnOnce() -> String,
) -> Result<Arc<CudaFunction>> {
    let disc = format!("{name}|{}|{disc_extra}", includes.concat());
    let cache = device.ordinal_obj().planned_cache();
    if let Some(f) = cache.entries.lock().unwrap_or_else(|e| e.into_inner()).get(&disc) {
        return Ok(f.clone());
    }
    let src = assemble(includes, &entries());
    let key = crate::kernel::make_key(device.ordinal_obj(), name, &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    cache.entries.lock().unwrap_or_else(|e| e.into_inner()).insert(disc, f.clone());
    Ok(f)
}

/// Launch `vecdot` for a plan produced by [`super::reduce_plan::classify_vecdot`].
///
/// `las` / `lbs` are the contracted parts of the operands; their offsets are the base pointers, and
/// `dim_split_axes` keeps the parent offset on both halves, so one offset serves the whole operand.
/// `lc` supplies the output base and the write layout (via `plan.out_c`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn vecdot_launch<T>(
    device: &DeviceCuda,
    c: &mut CudaBuffer<MaybeUninit<T>>,
    lc: &Layout<IxD>,
    a: &CudaBuffer<T>,
    las: &Layout<IxD>,
    b: &CudaBuffer<T>,
    lbs: &Layout<IxD>,
    plan: &VecDotPlan,
) -> Result<()>
where
    T: CudaDType + Zero + DTypeCastAPI<T>,
{
    let VecDotPlan {
        lanes,
        outputs_per_block,
        block,
        n_contract,
        con_run,
        step_a,
        step_b,
        con_a,
        con_b,
        n_out,
        keep_a,
        keep_b,
        out_c,
        c_linear,
        split,
        chunk,
    } = *plan;

    if n_out == 0 {
        return Ok(());
    }
    if n_contract == 0 {
        // SAFETY: layout-identical `MaybeUninit` transmute; the fill initializes every
        // visible output through the stream-guarded, layout-aware assignment path.
        let c_typed: &mut CudaBuffer<T> = unsafe { crate::assignment::transmute_mut(c) };
        return crate::kernels_ops::fill_dispatch::<T, T, IxD>(device, c_typed, lc, T::zero());
    }

    let grid_blocks = plan.grid_blocks();
    // grid x and y are u32 in the driver API
    if grid_blocks > u32::MAX as usize {
        rstsr_raise!(UnImplemented, "{backend} vecdot: grid exceeds u32")?;
    }
    if !lanes.is_power_of_two() || block % lanes != 0 {
        // A malformed plan is a bug in `classify_vecdot`, not a user error; say so loudly.
        rstsr_raise!(InvalidLayout, "{backend} vecdot: plan has lanes={lanes}, block={block}")?;
    }

    let exec = device.stream();
    let _ga = crate::kernel::order_input(a, exec)?;
    let _gb = crate::kernel::order_input(b, exec)?;
    // An initialized destination may live on another stream; order it before the launch as well.
    let _gc = crate::kernel::order_input(c, exec)?;

    let complex = crate::dtype::is_complex_cname(T::CNAME);
    let half = crate::dtype::is_half_cname(T::CNAME);
    let zero = match T::CNAME {
        "rstsr_c32" => "rstsr_make_complex(0.0f, 0.0f)".to_string(),
        "rstsr_c64" => "rstsr_make_complex(0.0, 0.0)".to_string(),
        "__half" => "__float2half(0.0f)".to_string(),
        "__nv_bfloat16" => "__float2bfloat16(0.0f)".to_string(),
        _ => format!("({})0", T::CNAME),
    };
    let add = if complex {
        "rstsr_cadd"
    } else if half {
        "__hadd"
    } else {
        "RSTSR_VADD"
    };
    let mul = if complex {
        "rstsr_cmul"
    } else if half {
        "__hmul"
    } else {
        "RSTSR_VMUL"
    };
    let conj = if complex { "rstsr_cconj" } else { "RSTSR_VCONJ" };
    let shfl = if complex {
        "rstsr_cshfl_down"
    } else if half {
        "rstsr_shfl_half"
    } else {
        "__shfl_down_sync"
    };
    let shfl_helpers = if T::CNAME == "__half" {
        "__device__ __half rstsr_shfl_half(RSTSR_WARP_MASK_T mask, __half v, unsigned off) { return __ushort_as_half(__shfl_down_sync(mask, __half_as_ushort(v), off)); }"
    } else if T::CNAME == "__nv_bfloat16" {
        "__device__ __nv_bfloat16 rstsr_shfl_half(RSTSR_WARP_MASK_T mask, __nv_bfloat16 v, unsigned off) { return __ushort_as_bfloat16(__shfl_down_sync(mask, __bfloat16_as_ushort(v), off)); }"
    } else {
        ""
    };

    let map_w = map_width(&[&con_a, &con_b, &keep_a, &keep_b, &out_c]);
    let keep_map = keep_map_struct(map_w);
    let fast = con_run == n_contract;
    let disc = format!("{}|L{lanes}|B{block}|conj|W{map_w}|F{}", T::CNAME, if fast { 1 } else { 0 });
    let f = reduce_function(device, "rstsr_vecdot", T::INCLUDES, &disc, || {
        render(VECDOT_ENTRY, &[
            ("@KEEP_MAP@", &keep_map),
            ("@SHFL_HELPERS@", shfl_helpers),
            ("@T@", T::CNAME),
            ("@ZERO@", &zero),
            ("@ADD@", add),
            ("@MUL@", mul),
            ("@CONJ@", conj),
            ("@SHFL@", shfl),
            ("@LANES@", &lanes.to_string()),
            ("@LOG2_LANES@", &lanes.trailing_zeros().to_string()),
            ("@OPB@", &outputs_per_block.to_string()),
            ("@BLOCK@", &block.to_string()),
            ("@FAST@", if fast { "1" } else { "0" }),
            ("@MAXW@", &MAX_WARPS_PER_BLOCK.to_string()),
        ])
    })?;

    // SAFETY: `MaybeUninit<T>` and `T` are layout-identical; the kernel writes every visited
    // element (exactly once per `j < n_out`) and `c` holds `n_out`.
    let c_typed: &mut CudaBuffer<T> = unsafe { &mut *(c as *mut CudaBuffer<MaybeUninit<T>> as *mut CudaBuffer<T>) };

    let partial = if split > 1 {
        let len = split as usize * n_out;
        Some(CudaBuffer::<T>::new_f(exec, len)?)
    } else {
        None
    };

    crate::kernel::FlatLaunch::new(exec, &f, grid_blocks)
        .arg_ptr(c_typed, lc.offset())
        .arg_ptr_opt(partial.as_ref(), 0)
        .arg_ptr(a, las.offset())
        .arg_ptr(b, lbs.offset())
        .arg_usize(n_out)
        .arg_usize(n_contract)
        .arg_usize(con_run)
        .arg_bytes(&step_a.to_ne_bytes())
        .arg_bytes(&step_b.to_ne_bytes())
        .arg_bytes(&con_a.packed(map_w))
        .arg_bytes(&con_b.packed(map_w))
        .arg_bytes(&keep_a.packed(map_w))
        .arg_bytes(&keep_b.packed(map_w))
        .arg_bytes(&out_c.packed(map_w))
        .arg_bytes(&(c_linear as i32).to_ne_bytes())
        .arg_usize(split as usize)
        .arg_usize(chunk)
        // Both dimensions are separate from the default flat geometry.
        .explicit_shape((grid_blocks as u32, split, 1), (block, 1, 1))
        .launch()?;

    if let Some(pbuf) = partial.as_ref() {
        let (combine_blocks, combine_threads, warp_combine) =
            super::reduce_unary::combine_geometry("vecdot", n_out, split)?;
        let name2 = "rstsr_vecdot_combine";
        let combine_w = map_width(&[&out_c]);
        let keep_map_c = keep_map_struct(combine_w);
        let disc2 = format!(
            "{name2}|{}|{}|L{lanes}|B{block}|{}|W{combine_w}",
            T::CNAME,
            if c_linear { "lin" } else { "map" },
            if warp_combine { "W" } else { "T" }
        );
        let f2 = reduce_function(device, name2, T::INCLUDES, &disc2, || {
            let template = if warp_combine { VECDOT_COMBINE_WARP } else { VECDOT_COMBINE_THREAD };
            render(template, &[
                ("@KEEP_MAP@", &keep_map_c),
                ("@SHFL_HELPERS@", shfl_helpers),
                ("@NAME@", name2),
                ("@T@", T::CNAME),
                ("@ZERO@", &zero),
                ("@ADD@", add),
                ("@CONJ@", conj),
                ("@SHFL@", shfl),
            ])
        })?;
        crate::kernel::FlatLaunch::new(exec, &f2, combine_blocks)
            .arg_ptr(c_typed, lc.offset())
            .arg_ptr(pbuf, 0)
            .arg_usize(n_out)
            .arg_usize(split as usize)
            .arg_bytes(&out_c.packed(combine_w))
            .arg_bytes(&(c_linear as i32).to_ne_bytes())
            .explicit_shape((combine_blocks as u32, 1, 1), (combine_threads, 1, 1))
            .launch()?;
    }

    // publish the write to the output buffer's allocation stream
    let _go = crate::kernel::order_output(c, exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::reduce_plan::{classify_vecdot, DeviceTuning, KeepMap, VecDotPlan, MAX_LANES};
    use super::*;

    fn layout(shape: &[usize], stride: &[isize], offset: usize) -> Layout<IxD> {
        Layout::<IxD>::new(shape.to_vec(), stride.to_vec(), offset).unwrap()
    }

    fn plan(la: &Layout<IxD>, lb: &Layout<IxD>, lc: &Layout<IxD>, axes_a: &[isize], axes_b: &[isize]) -> VecDotPlan {
        classify_vecdot(la, lb, lc, axes_a, axes_b, 8, RowMajor, DeviceTuning::test_device()).unwrap()
    }

    /// Mirror of the kernel's `lane` / `j` split, in host arithmetic.
    #[test]
    fn thread_split_matches_block_geometry() {
        for lanes in [1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
            let opb = BLOCK / lanes;
            let log2 = lanes.trailing_zeros();
            for n_out in [1usize, 7, 64, 999, 4096] {
                let grid = n_out.div_ceil(opb);

                let mut hits = vec![0usize; n_out];
                for blk in 0..grid {
                    for tid in 0..BLOCK {
                        let lane = tid & (lanes - 1);
                        let j = blk * opb + (tid >> log2);
                        assert_eq!(lane, tid % lanes, "shift and modulo must agree");
                        assert!(lane < lanes);
                        if j < n_out {
                            hits[j] += 1;
                        }
                    }
                }

                for (j, &h) in hits.iter().enumerate() {
                    assert_eq!(h, lanes, "lanes={lanes} n_out={n_out}: output {j} hit {h} times");
                }
            }
        }
    }

    /// Host mirror of the kernel's address arithmetic, checked against `layout.index_uncheck` for
    /// every operand and output element. Covers multi-axis contraction runs and output maps.
    fn map_product(map: &KeepMap) -> usize {
        (0..map.ndim as usize).map(|i| map.shape[i] as usize).product()
    }

    fn map_offset(map: &KeepMap, mut j: usize) -> isize {
        let mut off = 0;
        for i in 0..map.ndim as usize {
            let s = map.shape[i] as usize;
            off += (j % s) as isize * map.stride[i] as isize;
            j /= s;
        }
        off
    }

    fn norm_axis(ax: isize, ndim: usize) -> usize {
        if ax < 0 {
            (ndim as isize + ax) as usize
        } else {
            ax as usize
        }
    }

    fn check_plan_addresses(
        la: &Layout<IxD>,
        lb: &Layout<IxD>,
        lc: &Layout<IxD>,
        axes_a: &[isize],
        axes_b: &[isize],
        pl: &VecDotPlan,
    ) {
        let (_, lam) = la.dim_split_axes(axes_a).unwrap();
        let (_, lbm) = lb.dim_split_axes(axes_b).unwrap();
        let (lc_a, lam) = broadcast_layout_to_first(lc, &lam, RowMajor).unwrap();
        let (lc_b, lbm) = broadcast_layout_to_first(&lc_a, &lbm, RowMajor).unwrap();
        assert_eq!(lc_b, *lc);

        let mut out_order: Vec<usize> = (0..lc.ndim()).filter(|&k| lc.shape()[k] > 1).collect();
        out_order.sort_by_key(|&k| (lc.stride()[k].unsigned_abs(), k));
        assert_eq!(pl.keep_a.ndim as usize, out_order.len());
        assert_eq!(pl.keep_b.ndim as usize, out_order.len());
        assert_eq!(pl.out_c.ndim as usize, out_order.len());
        assert_eq!(map_product(&pl.keep_a), pl.n_out);
        assert_eq!(map_product(&pl.keep_b), pl.n_out);
        assert_eq!(map_product(&pl.out_c), pl.n_out);
        assert_eq!(pl.con_run * map_product(&pl.con_a), pl.n_contract);
        assert_eq!(pl.con_run * map_product(&pl.con_b), pl.n_contract);

        // Output maps: decode sorted storage order and compare with direct layout offsets.
        for j in 0..pl.n_out {
            let mut rem = j;
            let (mut ta, mut tb, mut tc) = (0isize, 0isize, 0isize);
            for &k in &out_order {
                let sz = lc.shape()[k];
                let coord = rem % sz;
                rem /= sz;
                ta += coord as isize * lam.stride()[k];
                tb += coord as isize * lbm.stride()[k];
                tc += coord as isize * lc.stride()[k];
            }
            assert_eq!(rem, 0);
            assert_eq!(map_offset(&pl.keep_a, j), ta, "output {j} a offset");
            assert_eq!(map_offset(&pl.keep_b, j), tb, "output {j} b offset");
            assert_eq!(map_offset(&pl.out_c, j), tc, "output {j} c offset");
            if pl.c_linear {
                assert_eq!(tc, j as isize, "linear output must be dense");
            }
        }

        // Contracted side: every (`a` offset, `b` offset) pair appears once, paired as the caller's
        // positional axes declare.
        let mut got: Vec<(isize, isize)> = (0..pl.n_contract)
            .map(|m| {
                let (outer, inner) = (m / pl.con_run, m % pl.con_run);
                (
                    inner as isize * pl.step_a + map_offset(&pl.con_a, outer),
                    inner as isize * pl.step_b + map_offset(&pl.con_b, outer),
                )
            })
            .collect();
        got.sort_unstable();
        got.dedup();
        assert_eq!(got.len(), pl.n_contract, "run + outer map must be injective");

        let ax_a: Vec<usize> = axes_a.iter().map(|&ax| norm_axis(ax, la.ndim())).collect();
        let ax_b: Vec<usize> = axes_b.iter().map(|&ax| norm_axis(ax, lb.ndim())).collect();
        assert_eq!(ax_a.len(), ax_b.len());
        let shapes: Vec<usize> = ax_a.iter().map(|&k| la.shape()[k]).collect();
        for (k, &kb) in ax_b.iter().enumerate() {
            assert_eq!(lb.shape()[kb], shapes[k]);
        }
        let total: usize = shapes.iter().product();
        assert_eq!(total, pl.n_contract);
        let mut truth: Vec<(isize, isize)> = Vec::with_capacity(total);
        for m in 0..total {
            let mut rem = m;
            let mut coords = vec![0usize; shapes.len()];
            for k in (0..shapes.len()).rev() {
                coords[k] = rem % shapes[k];
                rem /= shapes[k];
            }
            let mut oa = 0isize;
            let mut ob = 0isize;
            for k in 0..shapes.len() {
                oa += coords[k] as isize * la.stride()[ax_a[k]];
                ob += coords[k] as isize * lb.stride()[ax_b[k]];
            }
            truth.push((oa, ob));
        }
        truth.sort_unstable();
        assert_eq!(got, truth, "contracted offsets must cover the operand pair exactly once");
    }

    /// Every plan the classifier emits must be structurally launchable.
    #[test]
    fn every_plan_the_classifier_emits_is_launchable() {
        type Case = (Layout<IxD>, Layout<IxD>, Layout<IxD>, Vec<isize>, Vec<isize>);
        let cases: Vec<Case> = vec![
            // pi,pi->p
            (layout(&[5, 8], &[8, 1], 0), layout(&[5, 8], &[8, 1], 0), layout(&[5], &[1], 0), vec![1], vec![1]),
            // ip,ip->p
            (layout(&[8, 5], &[5, 1], 0), layout(&[8, 5], &[5, 1], 0), layout(&[5], &[1], 0), vec![0], vec![0]),
            // pi,ip->p
            (layout(&[5, 8], &[8, 1], 0), layout(&[8, 5], &[5, 1], 0), layout(&[5], &[1], 0), vec![1], vec![0]),
            // transposed views, output-coalesced
            (layout(&[5, 8], &[1, 5], 0), layout(&[5, 8], &[1, 5], 0), layout(&[5], &[1], 0), vec![1], vec![1]),
            // step-2 both operands
            (layout(&[5, 8], &[16, 2], 0), layout(&[5, 8], &[16, 2], 0), layout(&[5], &[1], 0), vec![1], vec![1]),
            // tpi,pi->ti
            (
                layout(&[2, 3, 4], &[12, 4, 1], 0),
                layout(&[3, 4], &[4, 1], 0),
                layout(&[2, 4], &[4, 1], 0),
                vec![1],
                vec![0],
            ),
            // tpi,pi->tp
            (
                layout(&[2, 3, 4], &[12, 4, 1], 0),
                layout(&[3, 4], &[4, 1], 0),
                layout(&[2, 3], &[3, 1], 0),
                vec![2],
                vec![1],
            ),
            // tpi,spi->tsi with broadcast output axes
            (
                layout(&[2, 2, 3, 4], &[12, 0, 4, 1], 0),
                layout(&[2, 2, 3, 4], &[0, 12, 4, 1], 0),
                layout(&[2, 2, 4], &[8, 4, 1], 0),
                vec![2],
                vec![2],
            ),
            // mixed multi-axis: a axes (p,i), b shape (i,p) paired by caller axes (p,i)
            (layout(&[2, 3, 5], &[15, 5, 1], 0), layout(&[5, 3], &[3, 1], 0), layout(&[2], &[1], 0), vec![1, 2], vec![
                1, 0,
            ]),
            // gapped output layout: c is not dense
            (
                layout(&[2, 3, 4], &[32, 8, 1], 0),
                layout(&[2, 3, 4], &[32, 8, 1], 0),
                layout(&[2, 3], &[16, 2], 0),
                vec![2],
                vec![2],
            ),
            // full 1-D contraction
            (layout(&[16], &[1], 0), layout(&[16], &[1], 0), layout(&[], &[], 0), vec![0], vec![0]),
            // multi-axis full contraction with a gap
            (
                layout(&[2, 3, 2], &[6, 2, 1], 0),
                layout(&[2, 3, 2], &[6, 2, 1], 0),
                layout(&[3], &[1], 0),
                vec![0, 2],
                vec![0, 2],
            ),
        ];
        for (la, lb, lc, axes_a, axes_b) in cases {
            let pl = plan(&la, &lb, &lc, &axes_a, &axes_b);
            assert!(pl.lanes.is_power_of_two() && pl.lanes <= MAX_LANES);
            assert_eq!(pl.block, BLOCK as u32);
            assert_eq!(pl.block % pl.lanes, 0);
            assert_eq!(pl.lanes * pl.outputs_per_block, pl.block);
            assert!(pl.split >= 1 && pl.chunk > 0);
            check_plan_addresses(&la, &lb, &lc, &axes_a, &axes_b, &pl);
        }
    }
}
