//! Gather/scatter along one axis: `index_select`, `index_put`, `take_along_axis` and
//! `put_along_axis`.
//!
//! # What this is
//!
//! ```text
//! gather   c[..., k, ...] = a[..., indices[k], ...]      (index_select, take_along_axis)
//! scatter  a[..., indices[k], ...] = v[..., k, ...]      (index_put, put_along_axis)
//! ```
//!
//! Both address one axis indirectly and copy every other axis verbatim. `index_select` launches
//! one thread per output element. `index_put` resolves duplicate destinations on the host first
//! (last occurrence in `indices` wins), then launches one paired scatter kernel over unique
//! destinations; unique and duplicate inputs use the same race-free path.
//!
//! # Why the index vector is a host slice, and why the winner plan is on the host
//!
//! The trait takes `indices: &[usize]` — the indices are already on the host when the call arrives.
//! That makes two properties cheap to establish before a single thread runs:
//!
//! - **range**: `max(indices) < a.shape[axis]`. Without it, an out-of-range index is an
//!   out-of-bounds read (gather) or write (scatter), and a GPU has no trap for that — it reads
//!   whatever is next in the pool. The CPU raises `IndexError` here; so do we, before launching
//!   anything.
//! - **duplicates**: the CPU writes `index_put` slices sequentially over `k`, so a repeated index
//!   means *last write wins*. The host builds a deterministic pair table `[dest, src_k, ...]` with
//!   only the last `k` for each destination, sorted by destination. The paired kernel writes each
//!   destination slot from exactly one thread, so stores do not race and no atomics or ordered
//!   launch are needed. `index_select` is exempt from the plan: gathering the same element twice is
//!   well defined.
//!
//! The winner plan costs one hash pass and a sort over distinct destinations, `O(n log n)` host
//! work per put; `index_select` does not pay it.
//!
//! `take_along_axis` and `put_along_axis` accept an index buffer that already lives on the device.
//! The tensor layer reads the index tensor back once, resolves negatives and validates range on the
//! host, then uploads the resolved indices for a nonempty selection; the direct traits treat range
//! as a caller precondition. Their kernels accept arbitrary injective output/destination layouts
//! and arbitrary read layouts, with rest extents of size 1 clamped to coordinate 0.
//!
//! # Addressing
//!
//! Gather uses one thread per output element. The linear index is decomposed against the output
//! shape and the per-axis strides of both operands, with the indirect axis read from the index
//! vector:
//!
//! ```text
//! for ax in (0..rank).rev():
//!     i  = lin % shape[ax]; lin /= shape[ax]
//!     off_out += i * out_stride[ax]
//!     if ax != axis: off_in += i * in_stride[ax]
//!     else:          k = i
//! off_in += indices[k] * axis_stride
//! ```
//!
//! Scatter launches one thread per `(unique destination, rest position)`: `u = lin / n_rest` picks
//! `sel = pairs[2 * u]`, `src_k = pairs[2 * u + 1]`, and `rest = lin % n_rest` is decomposed over
//! every axis except `axis`. The axis coordinate is `sel` on the destination and `src_k` on the
//! value, so the last occurrence's whole rest slice is written once:
//!
//! ```text
//! oa = aoff; ov = voff
//! for ax in (0..rank).rev():
//!     if ax == axis: oa += sel * astride[ax]; ov += src_k * vstride[ax]
//!     else:          i = rest % shape[ax]; rest /= shape[ax]
//!                    oa += i * astride[ax]; ov += i * vstride[ax]
//! a[oa] = cast(v[ov])
//! ```
//!
//! That is `O(rank)` per element, against `O(1)` for a contiguous fast path. The elementwise
//! kernels in this crate make the same trade in their rank-generic fallback
//! (`rstsr_index_to_offset`), and here it is the only path: the axis being indirect means the
//! "contiguous" case still has to split the index into outer/axis/inner. A blocked fast path is a
//! later optimisation, not a correctness question.
//!
//! `take_along_axis` runs one thread per logical output element and decomposes the output layout's
//! shape, clamping size-1 source/index rest axes; the target is read from the resolved index
//! layout. `put_along_axis` runs one thread per rest position and visits the indexed axis serially
//! in ascending order, so duplicate targets keep the last occurrence along the axis without races.

use crate::dtype::CudaDType;
use crate::prelude_dev::*;

use super::reduce_unary::render;

/// `@TO@` is the element type; the index vector is `usize`, which `CudaDType` spells
/// `unsigned long long` — the same width as `rstsr_usz`, so no conversion is needed on device.
const GATHER_ENTRY: &str = r#"
extern "C" __global__ void @NAME@(
    @TO@* __restrict__ c,
    const @TO@* __restrict__ a,
    const unsigned long long* __restrict__ idx,
    int rank,
    const rstsr_usz* shape,
    const rstsr_usz* cstrides,   // output strides, one per axis
    rstsr_usz coff,
    const rstsr_usz* astrides,   // input strides, one per axis
    rstsr_usz aoff,
    int axis,                    // the indirectly addressed axis
    rstsr_isz axis_step,         // input element step along that axis
    rstsr_usz n)                 // number of output elements
{
    const rstsr_usz lin = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (lin >= n) { return; }

    rstsr_usz rest = lin, oc = coff, oa = aoff;
    rstsr_usz k = 0;
    for (int ax = rank - 1; ax >= 0; --ax) {
        const rstsr_usz i = rest % shape[ax];
        rest /= shape[ax];
        oc += i * (rstsr_usz)cstrides[ax];
        if (ax == axis) {
            k = i;                    // the axis position indexes the index vector
        } else {
            oa += i * (rstsr_usz)astrides[ax];
        }
    }
    oa += (rstsr_usz)idx[k] * (rstsr_usz)axis_step;
    c[oc] = a[oa];
}
"#;

/// Winner-pair scatter: one thread per `(unique destination, rest position)`. Every destination
/// slot has exactly one writer; duplicates were folded to their last `src_k` on the host.
const SCATTER_PAIRS_ENTRY: &str = r#"
extern "C" __global__ void @NAME@(
    @TC@* __restrict__ a,
    const @TV@* __restrict__ v,
    rstsr_usz tbl,
    int rank,
    const rstsr_usz* shape,
    const rstsr_usz* vstrides,
    rstsr_usz voff,
    const rstsr_usz* astrides,
    rstsr_usz aoff,
    int axis,
    rstsr_usz n_rest,
    rstsr_usz n)
{
    const rstsr_usz lin = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (lin >= n) { return; }

    const rstsr_usz* pairs = reinterpret_cast<const rstsr_usz*>(tbl);
    const rstsr_usz u = lin / n_rest;
    rstsr_usz rest = lin % n_rest;
    const rstsr_usz sel = pairs[2 * u];
    const rstsr_usz src_k = pairs[2 * u + 1];
    rstsr_usz oa = aoff, ov = voff;
    for (int ax = rank - 1; ax >= 0; --ax) {
        if (ax == axis) {
            oa += sel * (rstsr_usz)astrides[ax];
            ov += src_k * (rstsr_usz)vstrides[ax];
        } else {
            const rstsr_usz i = rest % shape[ax];
            rest /= shape[ax];
            oa += i * (rstsr_usz)astrides[ax];
            ov += i * (rstsr_usz)vstrides[ax];
        }
    }
    a[oa] = @CAST@;
}
"#;

/// Upload a host index vector. Stream-ordered, so the kernel that follows sees it.
pub(crate) fn upload_indices(device: &DeviceCuda, indices: &[usize]) -> Result<CudaBuffer<usize>> {
    crate::transfer::h2d_full(device, indices.to_vec())
}

/// Along-axis gather: one thread per logical output element. The output layout
/// may be any injective layout; source and resolved-index layouts are arbitrary
/// read layouts (rest extents of size 1 clamp to coordinate 0).
const TAKE_ALONG_ENTRY: &str = r#"
extern "C" __global__ void @NAME@(
    @TO@* __restrict__ c,
    const @TO@* __restrict__ a,
    const unsigned long long* __restrict__ idx,
    int rank,
    const rstsr_usz* oshape,
    const rstsr_usz* ostrides,
    rstsr_usz ooff,
    const rstsr_usz* ashape,
    const rstsr_usz* astrides,
    rstsr_usz aoff,
    const rstsr_usz* ishape,
    const rstsr_usz* istrides,
    rstsr_usz ioff,
    int axis,
    rstsr_usz n)
{
    const rstsr_usz lin = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (lin >= n) { return; }

    rstsr_usz rest = lin, oc = ooff, oa = aoff, oi = ioff;
    for (int ax = rank - 1; ax >= 0; --ax) {
        const rstsr_usz coord = rest % oshape[ax];
        rest /= oshape[ax];
        oc += coord * ostrides[ax];
        if (ax == axis) {
            oi += coord * istrides[ax];
        } else {
            if (ashape[ax] != 1) { oa += coord * astrides[ax]; }
            if (ishape[ax] != 1) { oi += coord * istrides[ax]; }
        }
    }
    const rstsr_usz target = (rstsr_usz)idx[oi];
    oa += target * astrides[axis];
    c[oc] = a[oa];
}
"#;

/// Along-axis scatter: one thread per rest position, visiting the indexed axis in
/// ascending order. Duplicate targets therefore keep the last axis occurrence;
/// distinct rest lines are disjoint because the destination layout is injective.
const PUT_ALONG_ENTRY: &str = r#"
extern "C" __global__ void @NAME@(
    @TC@* __restrict__ a,
    const unsigned long long* __restrict__ idx,
    const @TV@* __restrict__ v,
    int rank,
    const rstsr_usz* dstrides,
    rstsr_usz doff,
    const rstsr_usz* ishape,
    const rstsr_usz* istrides,
    rstsr_usz ioff,
    const rstsr_usz* vstrides,
    rstsr_usz voff,
    int axis,
    rstsr_usz n_rest)
{
    const rstsr_usz lin = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (lin >= n_rest) { return; }

    rstsr_usz rest = lin, oa = doff, oi = ioff, ov = voff;
    for (int ax = rank - 1; ax >= 0; --ax) {
        if (ax == axis) { continue; }
        const rstsr_usz coord = rest % ishape[ax];
        rest /= ishape[ax];
        oa += coord * dstrides[ax];
        oi += coord * istrides[ax];
        ov += coord * vstrides[ax];
    }
    const rstsr_usz n_axis = ishape[axis];
    for (rstsr_usz j = 0; j < n_axis; ++j) {
        const rstsr_usz target = (rstsr_usz)idx[oi + j * istrides[axis]];
        const rstsr_usz ovj = ov + j * vstrides[axis];
        a[oa + target * dstrides[axis]] = @CAST@;
    }
}
"#;

/// Copy `n` elements of `a` into `c`, addressing `axis` through `indices`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_launch<T>(
    device: &DeviceCuda,
    c: &mut CudaBuffer<MaybeUninit<T>>,
    lc: &Layout<IxD>,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    axis: usize,
    indices: &CudaBuffer<usize>,
    n: usize,
) -> Result<()>
where
    T: CudaDType,
{
    use crate::kernels_ops::{FlatLayout, LayoutPack};

    if n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let _ga = crate::kernel::order_input(a, exec)?;

    let body = render(GATHER_ENTRY, &[("@NAME@", "rstsr_index_select"), ("@TO@", T::CNAME)]);
    let src = crate::kernel::assemble_source(T::INCLUDES, &body);
    let f = device.ordinal_obj().kernel_function(&crate::kernel::make_key(
        device.ordinal_obj(),
        "rstsr_index_select",
        &src,
        &[],
    )?)?;

    let lc_f = FlatLayout::of(lc);
    let la_f = FlatLayout::of(la);
    let pack = LayoutPack::new(exec, &[(&lc_f, true), (&la_f, false)])?;

    // SAFETY: layout-identical `MaybeUninit` transmute; each output element is written once.
    let c_typed: &mut CudaBuffer<T> = unsafe { &mut *(c as *mut CudaBuffer<MaybeUninit<T>> as *mut CudaBuffer<T>) };

    crate::kernel::FlatLaunch::new(exec, &f, n)
        .arg_buf(c_typed)
        .arg_buf(a)
        .arg_ptr(indices, 0)
        .arg_i32(lc.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(lc_f.offset)
        .arg_u64(pack.strides[1])
        .arg_usize(la_f.offset)
        .arg_i32(axis as i32)
        .arg_bytes(&la.stride()[axis].to_ne_bytes())
        .arg_usize(n)
        .launch()?;
    let _go = crate::kernel::order_output(c, exec)?;
    Ok(())
}

/// Write the winning value slice for every unique destination in `pairs`.
///
/// `pairs` is the host winner table `[dest, src_k, ...]` sorted by destination; `n_rest` is the
/// product of the non-axis extents and `n = (pairs.len() / 2) * n_rest`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scatter_launch<TC, TV>(
    device: &DeviceCuda,
    a: &mut CudaBuffer<TC>,
    la: &Layout<IxD>,
    axis: usize,
    pairs: &[usize],
    n_rest: usize,
    v: &CudaBuffer<TV>,
    lv: &Layout<IxD>,
    n: usize,
) -> Result<()>
where
    TC: CudaDType,
    TV: CudaDType + DTypeCastAPI<TC>,
{
    use crate::kernels_ops::{FlatLayout, KernelScratch, LayoutPack};

    if n == 0 {
        return Ok(());
    }
    // Guard before ordering, scratch allocation or launch.
    crate::kernel::checked_grid(n)?;
    let exec = device.stream();
    // The destination is written in place, so it needs both markers: `order_input` before, in case
    // the buffer came from another stream, and `order_output` after, so a later read knows it was
    // produced here (the convention `binary_assign_generic` follows).
    let _ga = crate::kernel::order_input(a, exec)?;
    let _gv = crate::kernel::order_input(v, exec)?;

    let cast = crate::kernels_ops::cast_expr_c(TV::CNAME, TC::CNAME, "v[ov]")?;
    let body = render(SCATTER_PAIRS_ENTRY, &[
        ("@NAME@", "rstsr_index_put"),
        ("@TC@", TC::CNAME),
        ("@TV@", TV::CNAME),
        ("@CAST@", cast.as_str()),
    ]);
    let mut includes: Vec<&'static str> = TV::INCLUDES.to_vec();
    for inc in TC::INCLUDES.iter().copied() {
        if !includes.contains(&inc) {
            includes.push(inc);
        }
    }
    let src = crate::kernel::assemble_source(&includes, &body);
    let f = device.ordinal_obj().kernel_function(&crate::kernel::make_key(
        device.ordinal_obj(),
        "rstsr_index_put",
        &src,
        &[],
    )?)?;

    // Async pair-table upload on the execution stream; same-stream ordering makes it visible to the
    // launch, and `_table` lives until the launch is enqueued.
    let mut pair_bytes = Vec::with_capacity(pairs.len() * core::mem::size_of::<u64>());
    for &pair in pairs {
        pair_bytes.extend_from_slice(&(pair as u64).to_ne_bytes());
    }
    let _table = KernelScratch::new(exec, &pair_bytes)?;

    let lv_f = FlatLayout::of(lv);
    let la_f = FlatLayout::of(la);
    // `shape` comes from `la`; the kernel skips `axis`, so that extent is never read.
    let pack = LayoutPack::new(exec, &[(&la_f, true), (&lv_f, false)])?;

    crate::kernel::FlatLaunch::new(exec, &f, n)
        .arg_buf(a)
        .arg_buf(v)
        .arg_u64(_table.ptr_at(0))
        .arg_i32(la.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[1])
        .arg_usize(lv_f.offset)
        .arg_u64(pack.strides[0])
        .arg_usize(la_f.offset)
        .arg_i32(axis as i32)
        .arg_usize(n_rest)
        .arg_usize(n)
        .launch()?;
    let _go = crate::kernel::order_output(a, exec)?;
    Ok(())
}

/// Copy `n` logical output elements along `axis` through resolved device indices.
///
/// The caller has validated the broadcast output shape, injectivity, offsets,
/// bounds and grid size. This function adds the stream guards and enqueues the
/// kernel; `c` may be a gapped/negative-stride caller layout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn take_along_axis_launch<T>(
    device: &DeviceCuda,
    c: &mut CudaBuffer<MaybeUninit<T>>,
    layout_c: &Layout<IxD>,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    idx: &CudaBuffer<usize>,
    lidx: &Layout<IxD>,
    axis: usize,
    n: usize,
) -> Result<()>
where
    T: CudaDType,
{
    use crate::kernels_ops::{FlatLayout, LayoutPack};

    if n == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let _ga = crate::kernel::order_input(a, exec)?;
    let _gi = crate::kernel::order_input(idx, exec)?;
    let _gc = crate::kernel::order_input(&*c, exec)?;

    let body = render(TAKE_ALONG_ENTRY, &[("@NAME@", "rstsr_take_along_axis"), ("@TO@", T::CNAME)]);
    let src = crate::kernel::assemble_source(T::INCLUDES, &body);
    let f = device.ordinal_obj().kernel_function(&crate::kernel::make_key(
        device.ordinal_obj(),
        "rstsr_take_along_axis",
        &src,
        &[],
    )?)?;

    let lc_f = FlatLayout::of(layout_c);
    let la_f = FlatLayout::of(la);
    let li_f = FlatLayout::of(lidx);
    let pack = LayoutPack::new(exec, &[(&lc_f, true), (&la_f, true), (&li_f, true)])?;

    // SAFETY: layout-identical `MaybeUninit` transmute; every logical output
    // position is written once (the output layout is injective).
    let c_typed: &mut CudaBuffer<T> = unsafe { &mut *(c as *mut CudaBuffer<MaybeUninit<T>> as *mut CudaBuffer<T>) };

    crate::kernel::FlatLaunch::new(exec, &f, n)
        .arg_buf(c_typed)
        .arg_buf(a)
        .arg_ptr(idx, 0)
        .arg_i32(layout_c.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(lc_f.offset)
        .arg_u64(pack.shapes[1])
        .arg_u64(pack.strides[1])
        .arg_usize(la_f.offset)
        .arg_u64(pack.shapes[2])
        .arg_u64(pack.strides[2])
        .arg_usize(li_f.offset)
        .arg_i32(axis as i32)
        .arg_usize(n)
        .launch()?;
    let _go = crate::kernel::order_output(&*c, exec)?;
    Ok(())
}

/// Write values along `axis` through resolved device indices, with destination
/// rest lines in parallel and the indexed axis visited serially per line.
///
/// The caller has validated destination injectivity, exact rest shapes, strict
/// value shape, offsets, bounds, grid size and the cast expression.
#[allow(clippy::too_many_arguments)]
pub(crate) fn put_along_axis_launch<TC, TV>(
    device: &DeviceCuda,
    a: &mut CudaBuffer<TC>,
    la: &Layout<IxD>,
    idx: &CudaBuffer<usize>,
    lidx: &Layout<IxD>,
    values: &CudaBuffer<TV>,
    lvalues: &Layout<IxD>,
    axis: usize,
    n_rest: usize,
    cast: &str,
) -> Result<()>
where
    TC: CudaDType,
    TV: CudaDType,
{
    use crate::kernels_ops::{FlatLayout, LayoutPack};

    if n_rest == 0 {
        return Ok(());
    }
    let exec = device.stream();
    let _ga = crate::kernel::order_input(&*a, exec)?;
    let _gi = crate::kernel::order_input(idx, exec)?;
    let _gv = crate::kernel::order_input(values, exec)?;

    let body = render(PUT_ALONG_ENTRY, &[
        ("@NAME@", "rstsr_put_along_axis"),
        ("@TC@", TC::CNAME),
        ("@TV@", TV::CNAME),
        ("@CAST@", cast),
    ]);
    let mut includes: Vec<&'static str> = TV::INCLUDES.to_vec();
    for inc in TC::INCLUDES.iter().copied() {
        if !includes.contains(&inc) {
            includes.push(inc);
        }
    }
    let src = crate::kernel::assemble_source(&includes, &body);
    let f = device.ordinal_obj().kernel_function(&crate::kernel::make_key(
        device.ordinal_obj(),
        "rstsr_put_along_axis",
        &src,
        &[],
    )?)?;

    // `ishape` (== `lvalues` shape) enumerates rest lines and the axis extent;
    // destination and value layouts only need their stride/offset arrays.
    let la_f = FlatLayout::of(la);
    let li_f = FlatLayout::of(lidx);
    let lv_f = FlatLayout::of(lvalues);
    let pack = LayoutPack::new(exec, &[(&la_f, false), (&li_f, true), (&lv_f, false)])?;

    crate::kernel::FlatLaunch::new(exec, &f, n_rest)
        .arg_buf(a)
        .arg_ptr(idx, 0)
        .arg_buf(values)
        .arg_i32(la.ndim() as i32)
        .arg_u64(pack.strides[0])
        .arg_usize(la_f.offset)
        .arg_u64(pack.shapes[1])
        .arg_u64(pack.strides[1])
        .arg_usize(li_f.offset)
        .arg_u64(pack.strides[2])
        .arg_usize(lv_f.offset)
        .arg_i32(axis as i32)
        .arg_usize(n_rest)
        .launch()?;
    let _go = crate::kernel::order_output(&*a, exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rendered(template: &str, subs: &[(&str, &str)]) -> String {
        render(template, subs)
    }

    /// Render both kernels and read them: no unsubstituted token, and the indirect axis must be
    /// handled where the addressing requires it.
    #[test]
    fn kernels_render_completely() {
        let g = rendered(GATHER_ENTRY, &[("@NAME@", "rstsr_index_select"), ("@TO@", "double")]);
        assert!(!g.contains('@'), "gather: unsubstituted token");
        // `make_key` checks this at launch; asserting it here means the check is verified without a
        // GPU.
        assert!(g.contains("void rstsr_index_select("), "gather: entry symbol missing");
        assert_eq!(g.matches("k = i;").count(), 1, "gather: axis capture");
        assert_eq!(g.matches("idx[k]").count(), 1, "gather: index read");

        let s = rendered(SCATTER_PAIRS_ENTRY, &[
            ("@NAME@", "rstsr_index_put"),
            ("@TC@", "double"),
            ("@TV@", "float"),
            ("@CAST@", "(double)(v[ov])"),
        ]);
        assert!(!s.contains('@'), "scatter: unsubstituted token");
        assert!(s.contains("void rstsr_index_put("), "scatter: entry symbol missing");
        assert_eq!(s.matches("pairs[2 * u]").count(), 1, "scatter: destination table read");
        assert_eq!(s.matches("pairs[2 * u + 1]").count(), 1, "scatter: source table read");
        assert_eq!(s.matches("ax == axis").count(), 1, "scatter: indirect-axis branch");
        assert!(s.contains("lin % n_rest"), "scatter: rest extraction");
        assert!(s.contains("(double)(v[ov])"), "scatter: the value cast must be the emitted one");
    }

    #[test]
    fn take_along_axis_kernel_renders_completely() {
        let t = rendered(TAKE_ALONG_ENTRY, &[("@NAME@", "rstsr_take_along_axis"), ("@TO@", "double")]);
        assert!(!t.contains('@'), "take_along_axis: unsubstituted token");
        assert!(t.contains("void rstsr_take_along_axis("), "take_along_axis: entry symbol missing");
        assert!(t.contains("const rstsr_usz* oshape"), "take_along_axis: output shape parameter");
        assert!(t.contains("const rstsr_usz* ashape"), "take_along_axis: source shape parameter");
        assert!(t.contains("const rstsr_usz* ishape"), "take_along_axis: index shape parameter");
        assert!(t.contains("if (ashape[ax] != 1)"), "take_along_axis: source broadcast clamp");
        assert!(t.contains("if (ishape[ax] != 1)"), "take_along_axis: index broadcast clamp");
        assert!(t.contains("rest = lin, oc = ooff, oa = aoff, oi = ioff;"), "take_along_axis: offset init");
        assert_eq!(t.matches("oc += coord * ostrides[ax];").count(), 1, "take_along_axis: output step");
        assert_eq!(t.matches("oa += coord * astrides[ax];").count(), 1, "take_along_axis: source rest step");
        assert_eq!(t.matches("oi += coord * istrides[ax];").count(), 2, "take_along_axis: index rest and axis steps");
        assert!(t.contains("const rstsr_usz target = (rstsr_usz)idx[oi];"), "take_along_axis: target decode");
        assert_eq!(t.matches("oa += target * astrides[axis];").count(), 1, "take_along_axis: axis step");
        assert_eq!(t.matches("idx[oi]").count(), 1, "take_along_axis: index read");
        assert_eq!(t.matches("c[oc] = a[oa];").count(), 1, "take_along_axis: output write");
    }

    #[test]
    fn put_along_axis_kernel_renders_completely() {
        let cast = crate::kernels_ops::cast_expr_c("float", "double", "v[ovj]").unwrap();
        assert_eq!(cast, "((double)(v[ovj]))", "put_along_axis: float->double cast expression");
        let p = rendered(PUT_ALONG_ENTRY, &[
            ("@NAME@", "rstsr_put_along_axis"),
            ("@TC@", "double"),
            ("@TV@", "float"),
            ("@CAST@", cast.as_str()),
        ]);
        assert!(!p.contains('@'), "put_along_axis: unsubstituted token");
        assert!(p.contains("void rstsr_put_along_axis("), "put_along_axis: entry symbol missing");
        assert!(p.contains("const rstsr_usz* dstrides"), "put_along_axis: destination stride parameter");
        assert!(p.contains("const rstsr_usz* ishape"), "put_along_axis: index shape parameter");
        assert!(p.contains("const rstsr_usz* vstrides"), "put_along_axis: value stride parameter");
        assert!(p.contains("rest = lin, oa = doff, oi = ioff, ov = voff;"), "put_along_axis: offset init");
        assert!(p.contains("if (ax == axis) { continue; }"), "put_along_axis: axis skip");
        assert_eq!(p.matches("rest /= ishape[ax];").count(), 1, "put_along_axis: rest decode");
        assert_eq!(p.matches("oa += coord * dstrides[ax];").count(), 1, "put_along_axis: dest rest step");
        assert_eq!(p.matches("oi += coord * istrides[ax];").count(), 1, "put_along_axis: index rest step");
        assert_eq!(p.matches("ov += coord * vstrides[ax];").count(), 1, "put_along_axis: value rest step");
        assert!(p.contains("const rstsr_usz n_axis = ishape[axis];"), "put_along_axis: axis extent");
        assert!(p.contains("j < n_axis"), "put_along_axis: serial axis loop");
        assert!(p.contains("const rstsr_usz target = (rstsr_usz)idx[oi + j * istrides[axis]];"));
        assert!(p.contains("const rstsr_usz ovj = ov + j * vstrides[axis];"));
        assert!(
            p.contains(&format!("a[oa + target * dstrides[axis]] = {cast};")),
            "put_along_axis: destination write with shared cast expression"
        );
        assert_eq!(p.matches("idx[oi + j * istrides[axis]]").count(), 1, "put_along_axis: index read");

        let identity = crate::kernels_ops::cast_expr_c("double", "double", "v[ovj]").unwrap();
        assert_eq!(identity, "v[ovj]", "put_along_axis: same-dtype identity cast");
        let pi = rendered(PUT_ALONG_ENTRY, &[
            ("@NAME@", "rstsr_put_along_axis"),
            ("@TC@", "double"),
            ("@TV@", "double"),
            ("@CAST@", identity.as_str()),
        ]);
        assert!(
            pi.contains("a[oa + target * dstrides[axis]] = v[ovj];"),
            "put_along_axis: identity cast must render without a wrapper cast"
        );
    }

    /// The scatter's cast must come from `cast_expr_c`, not a bare C cast — the two disagree on
    /// float→int and on complex, and the crate already made that choice in one place.
    #[test]
    fn scatter_casts_through_the_shared_expression() {
        let cast = crate::kernels_ops::cast_expr_c("double", "float", "v[ov]").unwrap();
        assert!(cast.contains("v[ov]"), "{cast}");
        assert!(cast.contains("float"), "{cast}");
        let identity = crate::kernels_ops::cast_expr_c("double", "double", "v[ov]").unwrap();
        assert_eq!(identity, "v[ov]", "same-dtype cast must be the identity expression");
        let half = crate::kernels_ops::cast_expr_c("__half", "double", "v[ovj]").unwrap();
        assert_eq!(half, "((double)(__half2float(v[ovj])))", "f16 source loads through float");
        let bf16 = crate::kernels_ops::cast_expr_c("__nv_bfloat16", "double", "v[ovj]").unwrap();
        assert_eq!(bf16, "((double)(__bfloat162float(v[ovj])))", "bf16 source loads through float");
    }
}
