//! Gather/scatter along one axis: `index_select` and `index_put`.
//!
//! # What this is
//!
//! ```text
//! gather   c[..., k, ...] = a[..., indices[k], ...]      (index_select)
//! scatter  a[..., indices[k], ...] = v[..., k, ...]      (index_put)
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
//! `take_along_axis` is *not* here, and the reason is the same checks: its index buffer lives on
//! the device, so validating range would need a full read-back on every call. That belongs with a
//! caller that needs it; nothing in the current programs does.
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

    /// The scatter's cast must come from `cast_expr_c`, not a bare C cast — the two disagree on
    /// float→int and on complex, and the crate already made that choice in one place.
    #[test]
    fn scatter_casts_through_the_shared_expression() {
        let cast = crate::kernels_ops::cast_expr_c("double", "float", "v[ov]").unwrap();
        assert!(cast.contains("v[ov]"), "{cast}");
        assert!(cast.contains("float"), "{cast}");
    }
}
