//! The triangular kernels: the `tril`/`triu` zeroing forms, and the
//! `pack_tri`/`unpack_tri` pair.
//!
//! The zeroing kernels write only; with a unit stride along one matrix axis,
//! the not-kept part of every line (row or column) of every slice is **one
//! contiguous run**: one block per line of the whole stack zeroes the run
//! coalesced, in a single launch over all slices (the per-slice offsets ride in
//! a tiny scratch upload; a batch of 1000 slices of a 1024² f64 factor is 8 MB
//! of scratch-free zeroing at the write limit). A view with neither unit stride
//! falls back to the rank-generic zero-only walk (one thread per element, the
//! predicate decides) — the correctness floor of the line form.
//!
//! The pack/unpack kernels read the matrix and packed operands and write every
//! output element exactly once: one thread per matrix coordinate walks the
//! canonical trailing matrix/packed axes, so no coordinate is visited twice.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::{is_complex_cname, CudaDType};
use crate::kernel::{assemble_source, make_key, order_input, order_output, FlatLaunch};
use crate::kernels_ops::{FlatLayout, KernelScratch, LayoutPack};
use crate::prelude_dev::*;

/// Threads per block of the line form.
const BLOCK: u32 = 256;
/// Grid cap; the grid-stride loop over lines covers anything larger.
const MAX_BLOCKS: usize = 1 << 20;

const LINE_BODY: &str = r#"
extern "C" __global__ void rstsr_tri_line(@T@* dst, const @T@ zero,
    const rstsr_usz* offsets,
    rstsr_usz nline, rstsr_usz ncoord, rstsr_usz stride_line,
    int head, long long kk, rstsr_usz total)
{
    for (rstsr_usz g = blockIdx.x; g < total; g += gridDim.x) {
        rstsr_usz b = g / nline;
        rstsr_usz l = g - b * nline;
        long long e = (long long)l + kk;
        rstsr_usz lo, len;
        if (head) {
            lo = 0;
            len = e < 0 ? (rstsr_usz)0 : ((long long)ncoord < e ? ncoord : (rstsr_usz)e);
        } else {
            long long st = e + 1;
            lo = st < 0 ? (rstsr_usz)0 : ((long long)ncoord < st ? ncoord : (rstsr_usz)st);
            len = ncoord > lo ? ncoord - lo : (rstsr_usz)0;
        }
        @T@* line = dst + offsets[b] + l * stride_line;
        // stride the run, not the coordinate span: empty runs cost no iterations
        for (rstsr_usz c = threadIdx.x; c < len; c += blockDim.x) {
            line[lo + c] = zero;
        }
    }
}
"#;

const GENERIC_BODY: &str = r#"
extern "C" __global__ void rstsr_tri_generic(@T@* dst, const @T@ zero,
    int rank, const rstsr_usz* shape, const rstsr_usz* strides, rstsr_usz offset,
    rstsr_usz nrow, rstsr_usz ncol, int col_major, long long kk, int keep_lower, rstsr_usz total)
{
    rstsr_usz mn = nrow * ncol;
    // the batch axes are `total / mn` positions: under the column walk the
    // matrix axes are the slowest two, under the row walk the fastest two
    rstsr_usz batch = total / mn;
    for (rstsr_usz lin = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; lin < total;
         lin += (rstsr_usz)gridDim.x * blockDim.x) {
        rstsr_usz off = rstsr_iter_offset(lin, rank, shape, strides, offset, col_major);
        // (i, j) decoded in the walk's own order, the one `off` was computed in
        rstsr_usz i, j;
        if (col_major) {
            rstsr_usz q = lin / batch;
            i = q % nrow;
            j = q / nrow;
        } else {
            rstsr_usz r = lin % mn;
            i = r / ncol;
            j = r - i * ncol;
        }
        // the CPU's predicate: tril keeps j - i <= k, triu keeps j - i >= k
        long long d = (long long)j - (long long)i - kk;
        int keep = keep_lower ? (d <= 0) : (d >= 0);
        if (!keep) { dst[off] = zero; }
    }
}
"#;

/// Zero the not-kept part of every matrix slice of `layout` inside `raw`
/// (the `tril`/`triu` write-back of [`DeviceCreationTriAPI`]).
fn tri_zero<T: CudaDType, D: DimAPI>(
    device: &DeviceCuda,
    raw: &mut CudaBuffer<T>,
    layout: &Layout<D>,
    k: isize,
    keep_lower: bool,
) -> Result<()> {
    rstsr_assert!(layout.ndim() >= 2, InvalidLayout, "tril/triu requires at least 2 dimensions")?;
    let (rest, ix2) = layout.dim_split_at(-2)?;
    let ix2 = ix2.into_dim::<Ix2>()?;
    let [nrow, ncol] = *ix2.shape();
    // saturating like the CPU: `k` may sit near `isize::MAX` (a Python `int`),
    // where the kernel's `long long` sums would overflow; outside `[-n, n]`
    // every element is kept or zeroed alike, so the clamp changes no element
    let n = nrow.max(ncol) as isize;
    let k = k.clamp(-n, n);
    let batch = rest.shape().shape_size();
    if batch == 0 || nrow == 0 || ncol == 0 {
        return Ok(());
    }
    let total = batch * nrow * ncol;
    let exec = device.stream();
    // all-zero bytes are the zero value of every supported dtype (IEEE +0,
    // complex pairs, integers)
    let zero_bytes = vec![0u8; core::mem::size_of::<T>()];
    let tname = T::CNAME;
    let includes: &[&str] = T::INCLUDES;

    let (stride_row, stride_col) = (ix2.stride()[0], ix2.stride()[1]);
    if stride_col == 1 || stride_row == 1 {
        // line form: one contiguous run per line of every slice
        let (nline, ncoord, stride_line, head, kk) = if stride_col == 1 {
            // lines are the rows: tril zeroes the tail [l + k + 1, ncol)
            (nrow as u64, ncol as u64, stride_row as u64, !keep_lower, k as i64)
        } else {
            // lines are the columns: tril zeroes the head [0, l - k) — the head
            // form of `triu` with the negated offset
            (ncol as u64, nrow as u64, stride_col as u64, keep_lower, -(k as i64))
        };
        let offsets: Vec<u64> = IterLayoutColMajor::new(&rest)?.map(|o| o as u64).collect();
        let scratch = KernelScratch::new(exec, unsafe {
            // SAFETY: reading the offsets as their `u64` bytes for the upload
            std::slice::from_raw_parts(offsets.as_ptr() as *const u8, offsets.len() * 8)
        })?;
        let src = LINE_BODY.replace("@T@", tname);
        let src = assemble_source(includes, &src);
        let key = make_key(device.ordinal_obj(), "rstsr_tri_line", &src, &[])?;
        let f = device.ordinal_obj().kernel_function(&key)?;
        let lines_total = batch as u64 * nline;
        let grid = lines_total.min(MAX_BLOCKS as u64) as u32;
        // the kernel writes only through `layout`'s covered elements; the launch's
        // read guard orders the allocation stream behind it
        FlatLaunch::new(exec, &f, 0)
            .explicit_shape((grid.max(1), 1, 1), (BLOCK, 1, 1))
            .arg_buf(raw)
            .arg_bytes(&zero_bytes)
            .arg_u64(scratch.ptr_at(0))
            .arg_u64(nline)
            .arg_u64(ncoord)
            .arg_u64(stride_line)
            .arg_i32(head as i32)
            .arg_bytes(&kk.to_ne_bytes())
            .arg_u64(lines_total)
            .launch()?;
        return Ok(());
    }

    // generic floor: neither matrix axis carries a unit stride
    // walk the axis with the smaller stride (the operand's own storage order, not
    // the device order): consecutive threads then write the densest addresses
    let col_major = (stride_row < stride_col) as i32;
    let src = GENERIC_BODY.replace("@T@", tname);
    let src = assemble_source(includes, &src);
    let key = make_key(device.ordinal_obj(), "rstsr_tri_generic", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let fl = FlatLayout::of(layout);
    let pack = LayoutPack::new(exec, &[(&fl, true)])?;
    FlatLaunch::new(exec, &f, total)
        .arg_buf(raw)
        .arg_bytes(&zero_bytes)
        .arg_i32(fl.shape.len() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(layout.offset())
        .arg_u64(nrow as u64)
        .arg_u64(ncol as u64)
        .arg_i32(col_major)
        .arg_bytes(&(k as i64).to_ne_bytes())
        .arg_i32(keep_lower as i32)
        .arg_u64(total as u64)
        .launch()
}

impl<T> DeviceCreationTriAPI<T> for DeviceCuda
where
    T: CudaDType,
{
    fn tril_impl<D>(&self, raw: &mut Self::Raw, layout: &Layout<D>, k: isize) -> Result<()>
    where
        D: DimAPI,
    {
        tri_zero(self, raw, layout, k, true)
    }

    fn triu_impl<D>(&self, raw: &mut Self::Raw, layout: &Layout<D>, k: isize) -> Result<()>
    where
        D: DimAPI,
    {
        tri_zero(self, raw, layout, k, false)
    }
}

/* #region pack/unpack tri */

/// Row-major walk of one batch coordinate: the rest axes both operands of a
/// pack/unpack pair share (same shape), each through its own strides.
const TRI_REST_HELPER: &str = r#"
__device__ rstsr_usz rstsr_tri_rest_offset(rstsr_usz rest_lin, int rank_rest,
    const rstsr_usz* shape, const rstsr_usz* strides)
{
    rstsr_usz off = 0;
    for (int ax = rank_rest - 1; ax >= 0; --ax) {
        off += (rest_lin % shape[ax]) * strides[ax];
        rest_lin /= shape[ax];
    }
    return off;
}
"#;

/// Pack: one thread per matrix coordinate; kept coordinates copy their
/// element into the packed slot `@P@`, so every packed element has exactly
/// one writer. The matrix operand carries the full layout (its trailing two
/// axes are the matrix); the packed output contributes strides only.
const TRI_PACK_BODY: &str = r#"
extern "C" __global__ void rstsr_tri_pack(
    @T@* pa, int rank, const rstsr_usz* bshape, const rstsr_usz* astrides,
    const @T@* b, const rstsr_usz* bstrides, rstsr_usz aoffset, rstsr_usz boffset,
    rstsr_usz n, rstsr_usz total)
{
    rstsr_usz nn = n * n;
    int rank_rest = rank - 2;
    for (rstsr_usz lin = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; lin < total;
         lin += (rstsr_usz)gridDim.x * blockDim.x) {
        rstsr_usz m = lin % nn;
        rstsr_usz j = m % n;
        rstsr_usz i = m / n;
        if (!(@KEPT@)) continue;
        rstsr_usz rest = lin / nn;
        rstsr_usz p = @P@;
        rstsr_usz ib = boffset + rstsr_tri_rest_offset(rest, rank_rest, bshape, bstrides)
            + i * bstrides[rank - 2] + j * bstrides[rank - 1];
        // the packed operand holds one fewer axis: its trailing stride is
        // `astrides[rank - 2]`
        rstsr_usz oa = aoffset + rstsr_tri_rest_offset(rest, rank_rest, bshape, astrides)
            + p * astrides[rank - 2];
        pa[oa] = b[ib];
    }
}
"#;

/// Unpack: one thread per output matrix coordinate. The kept triangle reads
/// its own slot; the opposite triangle reads the transposed source slot
/// `@POPP@` and stores the `@OPP@`-transformed value; the diagonal stores
/// `@DIAG@`. Every output element has exactly one writer.
const TRI_UNPACK_BODY: &str = r#"
extern "C" __global__ void rstsr_tri_unpack(
    @T@* ma, int rank, const rstsr_usz* ashape, const rstsr_usz* astrides,
    const @T@* b, const rstsr_usz* bstrides, rstsr_usz aoffset, rstsr_usz boffset,
    rstsr_usz n, rstsr_usz total)
{
    rstsr_usz nn = n * n;
    int rank_rest = rank - 2;
    for (rstsr_usz lin = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; lin < total;
         lin += (rstsr_usz)gridDim.x * blockDim.x) {
        rstsr_usz m = lin % nn;
        rstsr_usz j = m % n;
        rstsr_usz i = m / n;
        rstsr_usz rest = lin / nn;
        rstsr_usz p;
        if (@KEPT@) { p = @P@; } else { p = @POPP@; }
        // the packed operand holds one fewer axis: its trailing stride is
        // `bstrides[rank - 2]`
        @T@ v = b[boffset + rstsr_tri_rest_offset(rest, rank_rest, ashape, bstrides)
            + p * bstrides[rank - 2]];
        @T@ o;
        if (i == j) { o = @DIAG@; }
        else if (@KEPT@) { o = v; }
        else { o = @OPP@; }
        rstsr_usz oa = aoffset + rstsr_tri_rest_offset(rest, rank_rest, ashape, astrides)
            + i * astrides[rank - 2] + j * astrides[rank - 1];
        ma[oa] = o;
    }
}
"#;

/// Length of the packed axis, `n * (n + 1) / 2`, checked.
fn tri_packed_len(n: usize) -> Result<usize> {
    n.checked_add(1)
        .and_then(|np1| n.checked_mul(np1))
        .map(|v| v / 2)
        .ok_or_else(|| rstsr_error!(MemoryError, "pack/unpack tri: n * (n + 1) overflows usize (n = {n})"))
}

/// Total matrix-coordinate count `batch * n * n`, checked; `None` on overflow.
fn tri_total(batch: usize, n: usize) -> Option<usize> {
    batch.checked_mul(n).and_then(|v| v.checked_mul(n))
}

/// Kept-triangle predicate and packed-index formulas of one `uplo`, as
/// generated C expressions in `(i, j, n)`; the third entry is the same
/// formula at the transposed source coordinate `(j, i)`.
fn tri_index_exprs(uplo: FlagUpLo) -> (&'static str, &'static str, &'static str) {
    match uplo {
        FlagUpLo::L => ("(j <= i)", "((i * (i + 1)) / 2 + j)", "((j * (j + 1)) / 2 + i)"),
        FlagUpLo::U => ("(j >= i)", "(i * n - (i * (i - 1)) / 2 + (j - i))", "(j * n - (j * (j - 1)) / 2 + (i - j))"),
    }
}

/// Explicit zero of one C type (complex pairs spell both components).
fn tri_zero_expr(cname: &str) -> String {
    if is_complex_cname(cname) {
        let r = crate::kernels::exprs::t_real(cname);
        format!("{cname}(({r})0, ({r})0)")
    } else {
        format!("({cname})0")
    }
}

/// Opposite-triangle and diagonal value expressions of one `symm`, in terms
/// of the loaded value `v`; `conj` is the identity on real dtypes.
fn tri_value_exprs(symm: FlagSymm, cname: &str) -> (String, String) {
    let zero = tri_zero_expr(cname);
    let conj = |v: &str| {
        if is_complex_cname(cname) {
            format!("rstsr_cconj({v})")
        } else {
            v.to_string()
        }
    };
    match symm {
        FlagSymm::Sy => ("v".to_string(), "v".to_string()),
        FlagSymm::He => (conj("v"), "v".to_string()),
        FlagSymm::Ay => ("(-v)".to_string(), zero.clone()),
        FlagSymm::Ah => (format!("(-{})", conj("v")), zero.clone()),
        FlagSymm::N => (zero.clone(), "v".to_string()),
    }
}

/// Split the packed/output and matrix/input layouts of one pack call and
/// check the shape contract (`rest` equal, square block, triangular packed
/// axis); returns `(packed rest, packed len, matrix rest, n)`.
fn tri_split_pack(la: &Layout<IxD>, lb: &Layout<IxD>) -> Result<(Layout<IxD>, usize, Layout<IxD>, usize)> {
    let (la_rest, la_inner) = la.dim_split_at(-1)?;
    let (lb_rest, lb_inner) = lb.dim_split_at(-2)?;
    let n = lb_inner.shape()[0];
    rstsr_assert_eq!(lb_inner.shape()[1], n, InvalidLayout, "the matrix block should be square")?;
    let n_tp = tri_packed_len(n)?;
    rstsr_assert_eq!(la_inner.shape()[0], n_tp, InvalidLayout, "the packed axis should hold n * (n + 1) / 2 elements")?;
    rstsr_assert_eq!(
        la_rest.shape().as_slice(),
        lb_rest.shape().as_slice(),
        InvalidLayout,
        "rest shapes should match"
    )?;
    Ok((la_rest, n_tp, lb_rest, n))
}

/// Split the matrix/output and packed/input layouts of one unpack call and
/// check the shape contract; same return convention as [`tri_split_pack`].
fn tri_split_unpack(la: &Layout<IxD>, lb: &Layout<IxD>) -> Result<(Layout<IxD>, usize, Layout<IxD>, usize)> {
    let (la_rest, la_inner) = la.dim_split_at(-2)?;
    let (lb_rest, lb_inner) = lb.dim_split_at(-1)?;
    let n = la_inner.shape()[0];
    rstsr_assert_eq!(la_inner.shape()[1], n, InvalidLayout, "the matrix block should be square")?;
    let n_tp = tri_packed_len(n)?;
    rstsr_assert_eq!(lb_inner.shape()[0], n_tp, InvalidLayout, "the packed axis should hold n * (n + 1) / 2 elements")?;
    rstsr_assert_eq!(
        la_rest.shape().as_slice(),
        lb_rest.shape().as_slice(),
        InvalidLayout,
        "rest shapes should match"
    )?;
    Ok((la_rest, n_tp, lb_rest, n))
}

/// Pack one stack of square matrices into packed vectors (`OpPackTriAPI`,
/// post-canonicalization: the matrix block is the trailing two axes of `lb`,
/// the packed axis the last of `la`).
fn tri_pack<T: CudaDType>(
    device: &DeviceCuda,
    a: &mut CudaBuffer<MaybeUninit<T>>,
    la: &Layout<IxD>,
    b: &CudaBuffer<T>,
    lb: &Layout<IxD>,
    uplo: FlagUpLo,
) -> Result<()> {
    let (_, _, lb_rest, n) = tri_split_pack(la, lb)?;
    let total = tri_total(lb_rest.shape().shape_size(), n)
        .ok_or_else(|| rstsr_error!(MemoryError, "pack_tri: total element count overflows usize"))?;
    if total == 0 {
        return Ok(());
    }

    let exec = device.stream();
    let _ga = order_input(a, exec)?;
    let _gb = order_input(b, exec)?;

    let (kept, p_expr, _) = tri_index_exprs(uplo);
    let body = TRI_PACK_BODY.replace("@T@", T::CNAME).replace("@KEPT@", kept).replace("@P@", p_expr);
    let src = assemble_source(T::INCLUDES, &format!("{TRI_REST_HELPER}\n{body}"));
    let key = make_key(device.ordinal_obj(), "rstsr_tri_pack", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;

    let laf = FlatLayout::of(la);
    let lbf = FlatLayout::of(lb);
    let pack = LayoutPack::new(exec, &[(&lbf, true), (&laf, false)])?;
    let grid = ((total as u64).div_ceil(BLOCK as u64).min(MAX_BLOCKS as u64)).max(1) as u32;
    FlatLaunch::new(exec, &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK, 1, 1))
        .arg_buf(a)
        .arg_i32(lb.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[1])
        .arg_buf(b)
        .arg_u64(pack.strides[0])
        .arg_usize(la.offset())
        .arg_usize(lb.offset())
        .arg_u64(n as u64)
        .arg_u64(total as u64)
        .launch()?;
    let _go = order_output(a, exec)?;
    Ok(())
}

/// Unpack packed vectors into one stack of square matrices
/// (`OpUnpackTriAPI`, post-canonicalization, as [`tri_pack`]).
fn tri_unpack<T: CudaDType + num::complex::ComplexFloat>(
    device: &DeviceCuda,
    a: &mut CudaBuffer<MaybeUninit<T>>,
    la: &Layout<IxD>,
    b: &CudaBuffer<T>,
    lb: &Layout<IxD>,
    uplo: FlagUpLo,
    symm: FlagSymm,
) -> Result<()> {
    let (_, _, lb_rest, n) = tri_split_unpack(la, lb)?;
    let total = tri_total(lb_rest.shape().shape_size(), n)
        .ok_or_else(|| rstsr_error!(MemoryError, "unpack_tri: total element count overflows usize"))?;
    if total == 0 {
        return Ok(());
    }

    let exec = device.stream();
    let _ga = order_input(a, exec)?;
    let _gb = order_input(b, exec)?;

    let (kept, p_expr, popp_expr) = tri_index_exprs(uplo);
    let (opp_expr, diag_expr) = tri_value_exprs(symm, T::CNAME);
    let body = TRI_UNPACK_BODY
        .replace("@T@", T::CNAME)
        .replace("@KEPT@", kept)
        .replace("@POPP@", popp_expr)
        .replace("@P@", p_expr)
        .replace("@OPP@", &opp_expr)
        .replace("@DIAG@", &diag_expr);
    let src = assemble_source(T::INCLUDES, &format!("{TRI_REST_HELPER}\n{body}"));
    let key = make_key(device.ordinal_obj(), "rstsr_tri_unpack", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;

    let laf = FlatLayout::of(la);
    let lbf = FlatLayout::of(lb);
    let pack = LayoutPack::new(exec, &[(&laf, true), (&lbf, false)])?;
    let grid = ((total as u64).div_ceil(BLOCK as u64).min(MAX_BLOCKS as u64)).max(1) as u32;
    FlatLaunch::new(exec, &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK, 1, 1))
        .arg_buf(a)
        .arg_i32(la.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_buf(b)
        .arg_u64(pack.strides[1])
        .arg_usize(la.offset())
        .arg_usize(lb.offset())
        .arg_u64(n as u64)
        .arg_u64(total as u64)
        .launch()?;
    let _go = order_output(a, exec)?;
    Ok(())
}

impl<T> OpPackTriAPI<T> for DeviceCuda
where
    T: CudaDType,
{
    fn pack_tri(
        &self,
        a: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
        la: &Layout<IxD>,
        b: &<Self as DeviceRawAPI<T>>::Raw,
        lb: &Layout<IxD>,
        uplo: FlagUpLo,
    ) -> Result<()> {
        let default_order = self.default_order();
        match default_order {
            RowMajor => tri_pack(self, a, la, b, lb, uplo),
            ColMajor => {
                let la = la.reverse_axes();
                let lb = lb.reverse_axes();
                let uplo = uplo.flip();
                tri_pack(self, a, &la, b, &lb, uplo)
            },
        }
    }
}

impl<T> OpUnpackTriAPI<T> for DeviceCuda
where
    T: CudaDType + num::complex::ComplexFloat,
{
    fn unpack_tri(
        &self,
        a: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
        la: &Layout<IxD>,
        b: &<Self as DeviceRawAPI<T>>::Raw,
        lb: &Layout<IxD>,
        uplo: FlagUpLo,
        symm: FlagSymm,
    ) -> Result<()> {
        let default_order = self.default_order();
        match default_order {
            RowMajor => tri_unpack(self, a, la, b, lb, uplo, symm),
            ColMajor => {
                let la = la.reverse_axes();
                let lb = lb.reverse_axes();
                let uplo = uplo.flip();
                tri_unpack(self, a, &la, b, &lb, uplo, symm)
            },
        }
    }
}

/* #endregion */
