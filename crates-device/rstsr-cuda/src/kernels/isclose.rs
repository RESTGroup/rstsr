//! Fused `allclose` kernel: one planned pass evaluates the promoted
//! `isclose` predicate over arbitrary operand strides (broadcast,
//! transposed, stepped, flipped), AND-reduces within each single-warp
//! block, and writes one partial per block; the host folds the partials.
//! Tolerances ride as kernel arguments, so distinct tolerance values share
//! one compiled program. The rank-generic scratch kernel is the
//! correctness floor for layouts beyond the parameterized 4-axis walk.

use super::elementwise::{plan_bytes, planned_function, subs_disc, PlanBytes};
use super::plan::plan_operand;
use super::reduce_unary::render;
use crate::buffer::CudaBuffer;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, make_key, order_input, FlatLaunch};
use crate::kernels_ops::{FlatLayout, LayoutPack};
use crate::prelude_dev::*;

/// Threads per block: exactly one warp, so the block reduction is a single
/// butterfly shuffle and every block writes one partial. The kernel's tree
/// assumes `blockDim.x == warpSize`; keep them paired.
const BLOCK: u32 = 32;
/// Grid cap; the grid-stride loop covers anything larger.
const MAX_BLOCKS: usize = 1024;

const ISCLOSE_ENTRIES: &str = r#"
extern "C" __global__ void rstsr_isclose_all_p(
    int* parts,
    const @TA@* a, rstsr_plan ap,
    const @TB@* b, rstsr_plan bp,
    @TE@ rtol, @TE@ atol, int equal_nan, rstsr_usz n)
{
    rstsr_usz g = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    rstsr_usz w = (rstsr_usz)gridDim.x * (rstsr_usz)blockDim.x;
    int acc = 1;
    for (rstsr_usz lin = g; lin < n; lin += w) {
        rstsr_usz ia = rstsr_plan_offset(lin, ap, 0);
        rstsr_usz ib = rstsr_plan_offset(lin, bp, 0);
        if (!(@EXPR@)) { acc = 0; break; }
    }
    __syncwarp();
    const int lane = (int)((unsigned)threadIdx.x & (unsigned)(warpSize - 1));
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        int other = __shfl_down_sync(__activemask(), acc, off);
        acc = ((lane + off < warpSize) ? (acc & other) : acc);
    }
    if (lane == 0) { parts[blockIdx.x] = acc; }
}
"#;

fn generic_source(ta: &str, tb: &str, te: &str, expr: &str, includes: &[&str]) -> String {
    let body = format!(
        r#"
extern "C" __global__ void rstsr_isclose_all_generic(
    int* parts,
    const {ta}* a, int rank, const rstsr_usz* shape, const rstsr_usz* astrides, rstsr_usz aoffset,
    const {tb}* b, const rstsr_usz* bstrides, rstsr_usz boffset,
    {te} rtol, {te} atol, int equal_nan, int col_major, rstsr_usz n)
{{
    rstsr_usz g = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    rstsr_usz w = (rstsr_usz)gridDim.x * (rstsr_usz)blockDim.x;
    int acc = 1;
    for (rstsr_usz lin = g; lin < n; lin += w) {{
        rstsr_usz ia = rstsr_iter_offset(lin, rank, shape, astrides, aoffset, col_major);
        rstsr_usz ib = rstsr_iter_offset(lin, rank, shape, bstrides, boffset, col_major);
        if (!({expr})) {{ acc = 0; break; }}
    }}
    __syncwarp();
    const int lane = (int)((unsigned)threadIdx.x & (unsigned)(warpSize - 1));
    for (int off = warpSize >> 1; off > 0; off >>= 1) {{
        int other = __shfl_down_sync(__activemask(), acc, off);
        acc = ((lane + off < warpSize) ? (acc & other) : acc);
    }}
    if (lane == 0) {{ parts[blockIdx.x] = acc; }}
}}
"#
    );
    assemble_source(includes, &body)
}

/// Run the fused isclose reduction; `la`/`lb` are broadcast-padded (equal
/// shape, arbitrary strides). Returns whether every element pair is close.
#[allow(clippy::too_many_arguments)]
pub(crate) fn isclose_all_launch<TA, TB, TP, TE>(
    device: &DeviceCuda,
    a: &CudaBuffer<TA>,
    la: &Layout<IxD>,
    b: &CudaBuffer<TB>,
    lb: &Layout<IxD>,
    rtol: &TE,
    atol: &TE,
    equal_nan: bool,
) -> Result<bool>
where
    TA: CudaDType,
    TB: CudaDType,
    TP: CudaDType,
    TE: CudaDType,
    DeviceCuda: DeviceRawAPI<i32, Raw = CudaBuffer<i32>>
        + DeviceRawAPI<MaybeUninit<i32>, Raw = CudaBuffer<MaybeUninit<i32>>>
        + DeviceCreationAnyAPI<i32>
        + DeviceToCpuAPI<i32>,
{
    let n = la.size();
    rstsr_assert_eq!(n, lb.size(), InvalidLayout, "cuda allclose: operand layouts have different sizes")?;
    let order = device.default_order();
    let pa = plan_operand(la, order, n);
    let pb = plan_operand(lb, order, n);

    let mut rtol_bytes = vec![0u8; core::mem::size_of::<TE>()];
    let mut atol_bytes = vec![0u8; core::mem::size_of::<TE>()];
    // SAFETY: TE is a plain scalar; its bytes are its on-device representation
    unsafe {
        core::ptr::copy_nonoverlapping(
            core::ptr::addr_of!(*rtol) as *const u8,
            rtol_bytes.as_mut_ptr(),
            rtol_bytes.len(),
        );
        core::ptr::copy_nonoverlapping(
            core::ptr::addr_of!(*atol) as *const u8,
            atol_bytes.as_mut_ptr(),
            atol_bytes.len(),
        );
    }

    let blocks = n.div_ceil(BLOCK as usize).clamp(1, MAX_BLOCKS) as u32;
    // SAFETY: the kernel writes one partial per block before the host read below
    let mut parts = unsafe { DeviceCreationAnyAPI::<i32>::empty_impl(device, blocks as usize)? };
    let parts_buf: &mut CudaBuffer<i32> = parts.raw_mut();

    let exec = device.stream();
    let _ga = order_input(a, exec)?;
    let _gb = order_input(b, exec)?;

    if pa.is_generic() || pb.is_generic() {
        let expr = crate::kernels::exprs::isclose_all_expr(
            TA::CNAME,
            TB::CNAME,
            TP::CNAME,
            TE::CNAME,
            "a[ia]",
            "b[ib]",
            "rtol",
            "atol",
        )?;
        let includes = [TA::INCLUDES, TB::INCLUDES, TE::INCLUDES].concat();
        let src = generic_source(TA::CNAME, TB::CNAME, TE::CNAME, &expr, &includes);
        let key = make_key(device.ordinal_obj(), "rstsr_isclose_all_generic", &src, &[])?;
        let f = device.ordinal_obj().kernel_function(&key)?;
        // one shape (operands share it) plus both stride arrays
        let shape = FlatLayout::of(la);
        let sa = FlatLayout::of(la);
        let sb = FlatLayout::of(lb);
        let pack = LayoutPack::new(exec, &[(&shape, true), (&sa, false), (&sb, false)])?;
        let col_major = (order == ColMajor) as i32;
        FlatLaunch::new(exec, &f, n)
            .explicit_shape((blocks, 1, 1), (BLOCK, 1, 1))
            .arg_buf(parts_buf)
            .arg_buf(a)
            .arg_i32(shape.shape.len() as i32)
            .arg_u64(pack.shapes[0])
            .arg_u64(pack.strides[1])
            .arg_usize(la.offset())
            .arg_buf(b)
            .arg_u64(pack.strides[2])
            .arg_usize(lb.offset())
            .arg_bytes(&rtol_bytes)
            .arg_bytes(&atol_bytes)
            .arg_i32(equal_nan as i32)
            .arg_i32(col_major)
            .arg_usize(n)
            .launch()?;
    } else {
        let expr = crate::kernels::exprs::isclose_all_expr(
            TA::CNAME,
            TB::CNAME,
            TP::CNAME,
            TE::CNAME,
            "a[ia]",
            "b[ib]",
            "rtol",
            "atol",
        )?;
        let includes = [TA::INCLUDES, TB::INCLUDES, TE::INCLUDES].concat();
        let subs = [("@TA@", TA::CNAME), ("@TB@", TB::CNAME), ("@TE@", TE::CNAME), ("@EXPR@", expr.as_str())];
        let f = planned_function(device, "rstsr_isclose_all_p", &includes, &subs_disc(&subs), || {
            render(ISCLOSE_ENTRIES, &subs)
        })?;
        // Flat plans marshal as the rank-0 zero struct; narrow packs widen
        let za = plan_bytes(&pa);
        let zb = plan_bytes(&pb);
        let zero = PlanBytes::zeroed();
        let ba = za.as_ref().unwrap_or(&zero).bytes();
        let bb = zb.as_ref().unwrap_or(&zero).bytes();
        FlatLaunch::new(exec, &f, n)
            .explicit_shape((blocks, 1, 1), (BLOCK, 1, 1))
            .arg_buf(parts_buf)
            .arg_ptr(a, la.offset())
            .arg_bytes(ba)
            .arg_ptr(b, lb.offset())
            .arg_bytes(bb)
            .arg_bytes(&rtol_bytes)
            .arg_bytes(&atol_bytes)
            .arg_i32(equal_nan as i32)
            .arg_usize(n)
            .launch()?;
    }
    let host: Vec<i32> = DeviceToCpuAPI::<i32>::to_cpu_vec::<DataOwned<CudaBuffer<i32>>>(&parts)?;
    Ok(host.into_iter().all(|v| v != 0))
}
