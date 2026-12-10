//! The pivot kit's kernels: the device twins of the CPU's host pivot work
//! (`lu_ipiv_to_perm`, `lu_swap_rows`, `slogdet`'s factor sum). One launch per
//! matrix, no host read; the pivot buffer keeps the called library's width
//! (`int` for the legacy calls, `long long` for the 64-bit ones) and the
//! permutation is `usize`, as on the CPU.

use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, make_key, FlatLaunch};
use crate::linalg::pivots::PivotWidth;
use crate::prelude_dev::*;

const MAX_BLOCKS: usize = 1 << 20;
/// 256 threads per block, as the other flat kernels.
const BLOCK: usize = 256;

const SHIFT_BODY: &str = r#"
extern "C" __global__ void rstsr_pivots_shift(@PIV@* ipiv, rstsr_usz n, rstsr_usz stride, int delta)
{
    for (rstsr_usz k = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; k < n;
         k += (rstsr_usz)gridDim.x * blockDim.x) {
        ipiv[k * stride] += (@PIV@)delta;
    }
}
"#;

const TO_PERM_BODY: &str = r#"
extern "C" __global__ void rstsr_pivots_to_perm(
    const @PIV@* ipiv, rstsr_usz* perm, rstsr_usz m, rstsr_usz npiv,
    rstsr_usz ipiv_stride, rstsr_usz perm_stride)
{
    // one thread: the swap order of `lu_ipiv_to_perm` is sequential
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (rstsr_usz j = 0; j < m; ++j) perm[j * perm_stride] = j;
    for (rstsr_usz k = npiv; k-- > 0;) {
        rstsr_usz p = (rstsr_usz)ipiv[k * ipiv_stride];
        rstsr_usz t = perm[k * perm_stride];
        perm[k * perm_stride] = perm[p * perm_stride];
        perm[p * perm_stride] = t;
    }
}
"#;

const PERM_TO_IPIV_BODY: &str = r#"
extern "C" __global__ void rstsr_pivots_perm_to_ipiv(
    const rstsr_usz* perm, rstsr_usz* ipiv, rstsr_usz* arr, rstsr_usz* pos, rstsr_usz n,
    rstsr_usz perm_stride, rstsr_usz ipiv_stride)
{
    // one thread: the scan of `lu_perm_to_ipiv` is sequential
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (rstsr_usz i = 0; i < n; ++i) {
        rstsr_usz v = perm[i * perm_stride];
        arr[i] = v;
        pos[v] = i;
    }
    for (rstsr_usz i = 0; i < n; ++i) {
        rstsr_usz j = pos[i];
        ipiv[i * ipiv_stride] = j;
        rstsr_usz t = arr[i];
        arr[i] = arr[j];
        arr[j] = t;
        pos[arr[i]] = i;
        pos[arr[j]] = j;
    }
}
"#;

const APPLY_ROW_PERM_BODY: &str = r#"
extern "C" __global__ void rstsr_pivots_apply_row_perm(
    const @PIV@* ipiv, @T@* b, rstsr_usz nrhs, rstsr_usz npiv, int forward,
    rstsr_usz srow, rstsr_usz scol, rstsr_usz ipiv_stride)
{
    // one thread per column: within a column the swaps are sequential
    for (rstsr_usz j = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; j < nrhs;
         j += (rstsr_usz)gridDim.x * blockDim.x) {
        for (rstsr_usz k = 0; k < npiv; ++k) {
            rstsr_usz i = forward ? k : (npiv - 1 - k);
            rstsr_usz p = (rstsr_usz)ipiv[i * ipiv_stride];
            if (p != i) {
                rstsr_usz ia = i * srow + j * scol;
                rstsr_usz ib = p * srow + j * scol;
                @T@ t = b[ia];
                b[ia] = b[ib];
                b[ib] = t;
            }
        }
    }
}
"#;

const SLOGDET_BODY: &str = r#"
extern "C" __global__ void rstsr_pivots_slogdet(
    const @T@* lu, rstsr_usz n, rstsr_usz srow, rstsr_usz scol,
    const @PIV@* ipiv, rstsr_usz npiv, rstsr_usz ipiv_stride,
    @T@* sign_out, @R@* log_out, @T@* det_out)
{
    // one thread: the diagonal sum and the sign product are sequential
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int flip = 0;
    for (rstsr_usz k = 0; k < npiv; ++k) {
        if ((rstsr_usz)ipiv[k * ipiv_stride] != k) flip ^= 1;
    }
    @T@ sgn = @ONE@;
    @R@ acc = (@R@)0;
    for (rstsr_usz i = 0; i < n; ++i) {
        @T@ d = lu[i * srow + i * scol];
        @R@ mag = @ABS@;
        acc += @LOG@;
        sgn *= @SIGN@;
    }
    if (flip) sgn = -sgn;
    if (sign_out) sign_out[0] = sgn;
    if (log_out) log_out[0] = acc;
    if (det_out) det_out[0] = sgn * @EXP@;
}
"#;

const LDL_SANITIZE_BODY: &str = r#"
extern "C" __global__ void rstsr_ldl_sanitize(
    const @PIV@* ipiv, rstsr_usz n, rstsr_usz ipiv_stride, int lower,
    rstsr_usz* swap, int* pivots, rstsr_usz* perm, rstsr_usz perm_stride)
{
    // one thread: the scan of `ldl_sanitize_ipiv` is sequential, and so is
    // the swap sequence it feeds
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (rstsr_usz k = 0; k < n; ++k) {
        swap[k] = k;
        pivots[k] = 0;
        perm[k * perm_stride] = k;
    }
    int skip = 0;
    for (rstsr_usz step = 0; step < n; ++step) {
        rstsr_usz ind = lower ? step : (n - 1 - step);
        if (skip) {
            skip = 0;
            continue;
        }
        @PIV@ cur = ipiv[ind * ipiv_stride];
        if (cur > 0) {
            // a 1x1 block; a malformed index is clamped (the CPU raises)
            rstsr_usz p = (rstsr_usz)(cur - 1);
            if (p >= n) p = 0;
            if (p != ind) swap[ind] = swap[p];
            pivots[ind] = 1;
        } else if (cur < 0) {
            // a 2x2 block: the partner row repeats the sign
            long partner_ind = (long)ind + (lower ? 1 : -1);
            int start = lower ? 0 : -1;
            int paired = partner_ind >= 0 && partner_ind < (long)n
                && cur == ipiv[(rstsr_usz)partner_ind * ipiv_stride];
            if (!paired) {
                pivots[ind] = -1;
                continue;
            }
            rstsr_usz p = (rstsr_usz)(-(cur + 1));
            if (p >= n) p = 0;
            if (-cur != (@PIV@)(ind + 2)) swap[(rstsr_usz)partner_ind] = swap[p];
            pivots[(rstsr_usz)((long)ind + start)] = 2;
            skip = 1;
        } else {
            pivots[ind] = -1;
        }
    }
    // the row-interchange sequence in the order the CPU applies it: the
    // transpositions do not commute, so the direction matters
    for (rstsr_usz step = 0; step < n; ++step) {
        rstsr_usz ind = lower ? (n - 1 - step) : step;
        rstsr_usz s_ind = swap[ind];
        if (s_ind != ind) {
            rstsr_usz t = perm[ind * perm_stride];
            perm[ind * perm_stride] = perm[s_ind * perm_stride];
            perm[s_ind * perm_stride] = t;
        }
    }
}
"#;

const LDL_SPLIT_BODY: &str = r#"
extern "C" __global__ void rstsr_ldl_split(
    const @T@* ldu, rstsr_usz n, rstsr_usz lsr, rstsr_usz lsc,
    const int* pivots, int lower, int hermitian,
    @T@* lu, rstsr_usz lur, rstsr_usz luc,
    @T@* d, rstsr_usz dr, rstsr_usz dc)
{
    rstsr_usz i = (rstsr_usz)blockIdx.y * blockDim.y + threadIdx.y;
    rstsr_usz j = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    // the diagonal of `d` and the unit diagonal of `lu`
    if (i == j) {
        d[i * dr + j * dc] = ldu[i * lsr + j * lsc];
        lu[i * lur + j * luc] = @ONE@;
        return;
    }
    if (lower ? (i < j) : (i > j)) return;
    @T@ v = ldu[i * lsr + j * lsc];
    // a 2x2 block's off-diagonal entry belongs to `d`, not to `lu`
    int pair = lower ? (i == j + 1 && pivots[j] == 2) : (j == i + 1 && pivots[i] == 2);
    if (pair) {
        d[i * dr + j * dc] = v;
        d[j * dr + i * dc] = @MIRROR@;
        lu[i * lur + j * luc] = @ZERO@;
    } else {
        lu[i * lur + j * luc] = v;
    }
}
"#;

const LDL_INTERCHANGE_BODY: &str = r#"
extern "C" __global__ void rstsr_ldl_interchange(
    const rstsr_usz* swap, const int* pivots, rstsr_usz n, int lower,
    @T@* lu, rstsr_usz srow, rstsr_usz scol)
{
    // one thread per column: within a column the swaps are sequential
    for (rstsr_usz j = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; j < n;
         j += (rstsr_usz)gridDim.x * blockDim.x) {
        for (rstsr_usz step = 0; step < n; ++step) {
            rstsr_usz ind = lower ? (n - 1 - step) : step;
            rstsr_usz s_ind = swap[ind];
            if (s_ind == ind) continue;
            if (lower) {
                rstsr_usz lo = (pivots[ind] == 0 && ind > 0) ? ind - 1 : ind;
                if (j < lo) continue;
            } else {
                rstsr_usz hi = (pivots[ind] == 2) ? ind + 2 : ind + 1;
                if (j >= hi) continue;
            }
            rstsr_usz ia = s_ind * srow + j * scol;
            rstsr_usz ib = ind * srow + j * scol;
            @T@ t = lu[ia];
            lu[ia] = lu[ib];
            lu[ib] = t;
        }
    }
}
"#;

const LDL_PERM_INVERT_BODY: &str = r#"
extern "C" __global__ void rstsr_ldl_perm_invert(
    rstsr_usz* perm, rstsr_usz perm_stride, rstsr_usz* scratch, rstsr_usz n)
{
    // one thread: a permutation of `n` is its own inverse's transpose
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (rstsr_usz k = 0; k < n; ++k) scratch[perm[k * perm_stride]] = k;
    for (rstsr_usz k = 0; k < n; ++k) perm[k * perm_stride] = scratch[k];
}
"#;

/// `ipiv -= 1` in place (the CPU's `ipiv -= 1;` after the library call).
/// `ipiv += delta` in place: the CPU's `ipiv -= 1` / `ipiv += 1`.
pub(crate) fn shift<P: PivotWidth>(
    device: &DeviceCuda,
    mut ipiv: TensorViewMut<'_, P, DeviceCuda, Ix1>,
    delta: i32,
) -> Result<()> {
    let n = ipiv.shape()[0];
    if n == 0 {
        return Ok(());
    }
    let stride = ipiv.layout().stride()[0] as usize;
    let src = assemble_source(&[], &SHIFT_BODY.replace("@PIV@", P::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_pivots_shift", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let grid = (n.div_ceil(BLOCK)).min(MAX_BLOCKS) as u32;
    // SAFETY: `ipiv` is a live view on this device; the launch orders on
    // the stream only
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK as u32, 1, 1))
        .arg_u64(ipiv.as_mut_ptr() as u64)
        .arg_u64(n as u64)
        .arg_u64(stride as u64)
        .arg_i32(delta)
        .launch()
}

/// The permutation of an LU factor: the CPU's `lu_ipiv_to_perm(ipiv, m)`.
pub(crate) fn to_perm<P: PivotWidth>(
    device: &DeviceCuda,
    ipiv: TensorView<'_, P, DeviceCuda, Ix1>,
    m: usize,
    mut perm: TensorViewMut<'_, usize, DeviceCuda, Ix1>,
) -> Result<()> {
    let npiv = ipiv.shape()[0];
    rstsr_assert!(perm.shape()[0] >= m, InvalidLayout, "the permutation buffer is shorter than the matrix")?;
    let src = assemble_source(&[], &TO_PERM_BODY.replace("@PIV@", P::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_pivots_to_perm", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    // SAFETY: both views are live on this device; one thread plays the
    // sequential swap loop
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((1, 1, 1), (1, 1, 1))
        .arg_u64(ipiv.as_ptr() as u64)
        .arg_u64(perm.as_mut_ptr() as u64)
        .arg_u64(m as u64)
        .arg_u64(npiv as u64)
        .arg_u64(ipiv.layout().stride()[0] as usize as u64)
        .arg_u64(perm.layout().stride()[0] as usize as u64)
        .launch()
}

/// The inverse of [`to_perm`]: the CPU's `lu_perm_to_ipiv(p)`, the 0-based
/// `?getrf` swap sequence that produces the row indices `p`.
pub(crate) fn perm_to_ipiv(
    device: &DeviceCuda,
    perm: TensorView<'_, usize, DeviceCuda, Ix1>,
    mut ipiv: TensorViewMut<'_, usize, DeviceCuda, Ix1>,
) -> Result<()> {
    let n = perm.shape()[0];
    if n == 0 {
        return Ok(());
    }
    // SAFETY: the kernel initializes both scratches before reading them
    let mut arr: Tensor<usize, DeviceCuda, Ix1> = unsafe { empty_f(([n], device))?.into_dim::<Ix1>() };
    let mut pos: Tensor<usize, DeviceCuda, Ix1> = unsafe { empty_f(([n], device))?.into_dim::<Ix1>() };
    let src = assemble_source(&[], PERM_TO_IPIV_BODY);
    let key = make_key(device.ordinal_obj(), "rstsr_pivots_perm_to_ipiv", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let perm_stride = perm.layout().stride()[0] as usize;
    let ipiv_stride = ipiv.layout().stride()[0] as usize;
    // SAFETY: the views and both scratches are live on this device; one thread
    // plays the sequential scan
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((1, 1, 1), (1, 1, 1))
        .arg_u64(perm.as_ptr() as u64)
        .arg_u64(ipiv.as_mut_ptr() as u64)
        .arg_u64(arr.as_mut_ptr() as u64)
        .arg_u64(pos.as_mut_ptr() as u64)
        .arg_u64(n as u64)
        .arg_u64(perm_stride as u64)
        .arg_u64(ipiv_stride as u64)
        .launch()
}

const LU_PL_INTO_BODY: &str = r#"
extern "C" __global__ void rstsr_pivots_lu_pl_into(
    const @T@* src, const rstsr_usz* perm, @T@* dst,
    rstsr_usz nrow, rstsr_usz ncol, int permute,
    rstsr_usz sr, rstsr_usz sc, rstsr_usz dr, rstsr_usz dc, rstsr_usz sp,
    rstsr_usz total)
{
    for (rstsr_usz g = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; g < total;
         g += (rstsr_usz)gridDim.x * blockDim.x) {
        rstsr_usz i = g / ncol;
        rstsr_usz j = g - i * ncol;
        rstsr_usz r = permute ? perm[i * sp] : i;
        @T@ v = (j < r) ? src[r * sr + j * sc] : ((j == r) ? @ONE@ : @ZERO@);
        dst[i * dr + j * dc] = v;
    }
}
"#;

/// The unit-lower factor of one slice written from its LU factor: the
/// multipliers below the diagonal, one on it, zeros above — the rows gathered
/// by `perm` when it is given (`P L`, the CPU `ref_impl_lu_into_f`'s `l`
/// writes).
pub(crate) fn lu_pl_into<T: CudaDType>(
    device: &DeviceCuda,
    src: TensorView<'_, T, DeviceCuda, Ix2>,
    perm: Option<TensorView<'_, usize, DeviceCuda, Ix1>>,
    mut dst: TensorViewMut<'_, T, DeviceCuda, Ix2>,
) -> Result<()> {
    let [m, k] = *dst.shape();
    if m == 0 || k == 0 {
        return Ok(());
    }
    let t = T::CNAME;
    let r = crate::kernels::exprs::t_real(t);
    let complex = crate::dtype::is_complex_cname(t);
    let body = LU_PL_INTO_BODY
        .replace("@T@", t)
        .replace("@ONE@", &if complex { format!("{t}(({r})1, ({r})0)") } else { format!("({t})1") })
        .replace("@ZERO@", &if complex { format!("{t}(({r})0, ({r})0)") } else { format!("({t})0") });
    let fsrc = assemble_source(T::INCLUDES, &body);
    let key = make_key(device.ordinal_obj(), "rstsr_pivots_lu_pl_into", &fsrc, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let total = m * k;
    let grid = total.div_ceil(BLOCK).min(MAX_BLOCKS) as u32;
    let (sr, sc) = (src.layout().stride()[0] as usize as u64, src.layout().stride()[1] as usize as u64);
    let (dr, dc) = (dst.layout().stride()[0] as usize as u64, dst.layout().stride()[1] as usize as u64);
    let (perm_ptr, sp, permute) = match perm {
        Some(p) => (p.as_ptr() as u64, p.layout().stride()[0] as usize as u64, 1),
        None => (0, 1, 0),
    };
    // SAFETY: both views are live on this device; `perm`, when given, is live
    // and its rows are unmasked by `permute`
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK as u32, 1, 1))
        .arg_u64(src.as_ptr() as u64)
        .arg_u64(perm_ptr)
        .arg_u64(dst.as_mut_ptr() as u64)
        .arg_u64(m as u64)
        .arg_u64(k as u64)
        .arg_i32(permute)
        .arg_u64(sr)
        .arg_u64(sc)
        .arg_u64(dr)
        .arg_u64(dc)
        .arg_u64(sp)
        .arg_u64(total as u64)
        .launch()
}

/// The row swaps of a solve: the CPU's `lu_swap_rows(b, ipiv, forward)`.
pub(crate) fn apply_row_perm<P: PivotWidth, T: CudaDType>(
    device: &DeviceCuda,
    ipiv: TensorView<'_, P, DeviceCuda, Ix1>,
    mut b: TensorViewMut<'_, T, DeviceCuda, Ix2>,
    forward: bool,
) -> Result<()> {
    let [m, nrhs] = *b.shape();
    let npiv = ipiv.shape()[0];
    rstsr_assert!(npiv <= m, InvalidLayout, "more pivots than rows")?;
    if nrhs == 0 || npiv == 0 {
        return Ok(());
    }
    let (srow, scol) = (b.layout().stride()[0] as usize, b.layout().stride()[1] as usize);
    let src = assemble_source(T::INCLUDES, &APPLY_ROW_PERM_BODY.replace("@PIV@", P::CNAME).replace("@T@", T::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_pivots_apply_row_perm", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let grid = (nrhs.div_ceil(BLOCK)).min(MAX_BLOCKS) as u32;
    // SAFETY: both views are live on this device; each column is owned by
    // one thread
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK as u32, 1, 1))
        .arg_u64(ipiv.as_ptr() as u64)
        .arg_u64(b.as_mut_ptr() as u64)
        .arg_u64(nrhs as u64)
        .arg_u64(npiv as u64)
        .arg_i32(forward as i32)
        .arg_u64(srow as u64)
        .arg_u64(scol as u64)
        .arg_u64(ipiv.layout().stride()[0] as usize as u64)
        .launch()
}

/// The pivot kit of `ldl`: `ldl_sanitize_ipiv`'s scan (the row-interchange
/// sequence into `swap`, the block sizes into `pivots`) and the swap sequence
/// read in block order (into `perm`, its inverse to be taken by
/// [`ldl_perm_invert`]). One thread; a malformed pivot index is clamped
/// because a kernel cannot raise the CPU's `InvalidValue` (a successful
/// factorization never produces one).
pub(crate) fn ldl_sanitize<P: PivotWidth>(
    device: &DeviceCuda,
    ipiv: TensorView<'_, P, DeviceCuda, Ix1>,
    swap: &CudaBuffer<usize>,
    pivots: &CudaBuffer<i32>,
    mut perm: TensorViewMut<'_, usize, DeviceCuda, Ix1>,
    lower: bool,
) -> Result<()> {
    let n = ipiv.shape()[0];
    if n == 0 {
        return Ok(());
    }
    let src = assemble_source(&[], &LDL_SANITIZE_BODY.replace("@PIV@", P::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_ldl_sanitize", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    // SAFETY: the views and the two scratch buffers are live on this device;
    // one thread plays the sequential scan
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((1, 1, 1), (1, 1, 1))
        .arg_u64(ipiv.as_ptr() as u64)
        .arg_u64(n as u64)
        .arg_u64(ipiv.layout().stride()[0] as usize as u64)
        .arg_i32(lower as i32)
        .arg_ptr(swap, 0)
        .arg_ptr(pivots, 0)
        .arg_u64(perm.as_mut_ptr() as u64)
        .arg_u64(perm.layout().stride()[0] as usize as u64)
        .launch()
}

/// The compact `?sytrf` output expanded to the explicit `d` and the permuted
/// unit triangular `lu` (one thread per entry): the CPU's diagonal, strict
/// triangle and 2x2 block loop of `ref_impl_ldl_into_f`.
pub(crate) fn ldl_split<T: CudaBlasFloat>(
    device: &DeviceCuda,
    ldu: TensorView<'_, T, DeviceCuda, Ix2>,
    pivots: &CudaBuffer<i32>,
    mut lu: TensorViewMut<'_, T, DeviceCuda, Ix2>,
    mut d: TensorViewMut<'_, T, DeviceCuda, Ix2>,
    lower: bool,
    hermitian: bool,
) -> Result<()> {
    let n = ldu.shape()[0];
    if n == 0 {
        return Ok(());
    }
    let t = T::CNAME;
    let r = crate::kernels::exprs::t_real(t);
    let complex = crate::dtype::is_complex_cname(t);
    let body = LDL_SPLIT_BODY
        .replace("@T@", t)
        .replace("@ONE@", &if complex { format!("{t}(({r})1, ({r})0)") } else { format!("({t})1") })
        .replace("@ZERO@", &if complex { format!("{t}(({r})0, ({r})0)") } else { format!("({t})0") })
        .replace("@MIRROR@", if complex { "(hermitian ? rstsr_cconj(v) : v)" } else { "v" });
    let src = assemble_source(T::INCLUDES, &body);
    let key = make_key(device.ordinal_obj(), "rstsr_ldl_split", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let (lsr, lsc) = (ldu.layout().stride()[0] as usize, ldu.layout().stride()[1] as usize);
    let (lur, luc) = (lu.layout().stride()[0] as usize, lu.layout().stride()[1] as usize);
    let (dr, dc) = (d.layout().stride()[0] as usize, d.layout().stride()[1] as usize);
    let tile = 16u32;
    let grid = (n.div_ceil(tile as usize).min(MAX_BLOCKS) as u32, n.div_ceil(tile as usize).min(MAX_BLOCKS) as u32);
    // SAFETY: the three views and the pivot buffer are live on this device
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((grid.0, grid.1, 1), (tile, tile, 1))
        .arg_u64(ldu.as_ptr() as u64)
        .arg_u64(n as u64)
        .arg_u64(lsr as u64)
        .arg_u64(lsc as u64)
        .arg_ptr(pivots, 0)
        .arg_i32(lower as i32)
        .arg_i32(hermitian as i32)
        .arg_u64(lu.as_mut_ptr() as u64)
        .arg_u64(lur as u64)
        .arg_u64(luc as u64)
        .arg_u64(d.as_mut_ptr() as u64)
        .arg_u64(dr as u64)
        .arg_u64(dc as u64)
        .launch()
}

/// The row interchanges of the outer factor (one thread per column): the
/// CPU's `_ldl_construct_tri_factor` swap loop of `ref_impl_ldl_into_f`.
pub(crate) fn ldl_interchange<T: CudaBlasFloat>(
    device: &DeviceCuda,
    swap: &CudaBuffer<usize>,
    pivots: &CudaBuffer<i32>,
    mut lu: TensorViewMut<'_, T, DeviceCuda, Ix2>,
    lower: bool,
) -> Result<()> {
    let n = lu.shape()[0];
    if n == 0 {
        return Ok(());
    }
    let src = assemble_source(T::INCLUDES, &LDL_INTERCHANGE_BODY.replace("@T@", T::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_ldl_interchange", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let (srow, scol) = (lu.layout().stride()[0] as usize, lu.layout().stride()[1] as usize);
    let grid = (n.div_ceil(BLOCK)).min(MAX_BLOCKS) as u32;
    // SAFETY: the view and the two scratch buffers are live on this device;
    // each column is owned by one thread
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK as u32, 1, 1))
        .arg_ptr(swap, 0)
        .arg_ptr(pivots, 0)
        .arg_u64(n as u64)
        .arg_i32(lower as i32)
        .arg_u64(lu.as_mut_ptr() as u64)
        .arg_u64(srow as u64)
        .arg_u64(scol as u64)
        .launch()
}

/// `perm` (the applied swap sequence) → its inverse, the CPU's `argsort`
/// (one thread; `scratch` is free to be reused by the caller afterwards).
pub(crate) fn ldl_perm_invert(
    device: &DeviceCuda,
    mut perm: TensorViewMut<'_, usize, DeviceCuda, Ix1>,
    scratch: &CudaBuffer<usize>,
    n: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let src = assemble_source(&[], LDL_PERM_INVERT_BODY);
    let key = make_key(device.ordinal_obj(), "rstsr_ldl_perm_invert", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    // SAFETY: the view and the scratch buffer are live on this device
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((1, 1, 1), (1, 1, 1))
        .arg_u64(perm.as_mut_ptr() as u64)
        .arg_u64(perm.layout().stride()[0] as usize as u64)
        .arg_ptr(scratch, 0)
        .arg_u64(n as u64)
        .launch()
}

/// `slogdet` of one LU factor: `(sign, log|det|)`, and `det` when asked (the
/// CPU's `sign * exp(logabsdet)`), written to the given scalars.
///
/// # Safety
/// Every output pointer, when not null, must be a live device scalar; `lu`
/// and `ipiv` must be live views of the same stream.
pub(crate) unsafe fn slogdet_from_factors<P: PivotWidth, T>(
    device: &DeviceCuda,
    lu: TensorView<'_, T, DeviceCuda, Ix2>,
    ipiv: TensorView<'_, P, DeviceCuda, Ix1>,
    sign: Option<*mut T>,
    logabs: Option<*mut T::Real>,
    det: Option<*mut T>,
) -> Result<()>
where
    T: CudaBlasFloat,
    T::Real: CudaDType,
{
    let [n, m] = *lu.shape();
    rstsr_assert!(n <= m, InvalidLayout, "the factor is not square")?;
    if n == 0 {
        return Ok(());
    }
    let t = T::CNAME;
    let r = crate::kernels::exprs::t_real(t);
    let complex = crate::dtype::is_complex_cname(t);
    let body = SLOGDET_BODY
        .replace("@PIV@", P::CNAME)
        .replace("@T@", t)
        .replace("@R@", r)
        .replace("@ONE@", &if complex { format!("{t}(({r})1, ({r})0)") } else { format!("({t})1") });
    let zero = if complex { format!("{t}(({r})0, ({r})0)") } else { format!("({t})0") };
    // the `rstsr_r*` overload surface rides the complex header only; a real
    // dtype calls libdevice directly
    let (abs, log, exp) = if complex {
        ("rstsr_cabs(d)", "rstsr_rlog(mag)", "rstsr_rexp(acc)")
    } else if t == "float" {
        ("fabsf(d)", "logf(mag)", "expf(acc)")
    } else {
        ("fabs(d)", "log(mag)", "exp(acc)")
    };
    let sign_expr = if complex {
        format!("((mag == ({r})0) ? {zero} : (d / mag))")
    } else {
        // a NaN diagonal must give a NaN sign, as the CPU's `sign()` product
        // does; only an exact zero takes the singular-value branch
        format!("((d > ({t})0) ? ({t})1 : ((d < ({t})0) ? ({t})-1 : ((d == ({t})0) ? {zero} : (d - d))))")
    };
    let body = body.replace("@ABS@", abs).replace("@LOG@", log).replace("@EXP@", exp).replace("@SIGN@", &sign_expr);
    let src = assemble_source(T::INCLUDES, &body);
    let key = make_key(device.ordinal_obj(), "rstsr_pivots_slogdet", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let (srow, scol) = (lu.layout().stride()[0] as usize, lu.layout().stride()[1] as usize);
    // SAFETY: the caller vouches for the output scalars; `lu` and `ipiv`
    // are live views
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((1, 1, 1), (1, 1, 1))
        .arg_u64(lu.as_ptr() as u64)
        .arg_u64(n as u64)
        .arg_u64(srow as u64)
        .arg_u64(scol as u64)
        .arg_u64(ipiv.as_ptr() as u64)
        .arg_u64(ipiv.shape()[0] as u64)
        .arg_u64(ipiv.layout().stride()[0] as usize as u64)
        .arg_u64(sign.map_or(0, |p| p as u64))
        .arg_u64(logabs.map_or(0, |p| p as u64))
        .arg_u64(det.map_or(0, |p| p as u64))
        .launch()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstsr::prelude::*;

    /// A NaN factor diagonal keeps `sign` NaN (the CPU's `sign()` product),
    /// instead of collapsing it to the singular value 0.
    #[test]
    fn slogdet_sign_of_a_nan_diagonal_is_nan() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let lu = rt::asarray((vec![f64::NAN], [1, 1].c(), &device)).into_dim::<Ix2>();
        let ipiv = rt::asarray((vec![0i32], [1].c(), &device)).into_dim::<Ix1>();
        let mut sign: Tensor<f64, DeviceCuda, Ix0> = zeros_f(([], &device)).unwrap().into_dim::<Ix0>();
        let mut logabs: Tensor<f64, DeviceCuda, Ix0> = zeros_f(([], &device)).unwrap().into_dim::<Ix0>();
        let mut det: Tensor<f64, DeviceCuda, Ix0> = zeros_f(([], &device)).unwrap().into_dim::<Ix0>();
        // SAFETY: the three outputs are live device scalars of this stream,
        // and `lu`/`ipiv` are live views
        unsafe {
            slogdet_from_factors(
                &device,
                lu.view(),
                ipiv.view(),
                Some(sign.view_mut().as_mut_ptr()),
                Some(logabs.view_mut().as_mut_ptr()),
                Some(det.view_mut().as_mut_ptr()),
            )
        }
        .unwrap();
        let sign_h = crate::transfer::d2h_full(sign.view().raw()).unwrap();
        let log_h = crate::transfer::d2h_full(logabs.view().raw()).unwrap();
        let det_h = crate::transfer::d2h_full(det.view().raw()).unwrap();
        assert!(sign_h[0].is_nan(), "sign {} is not NaN", sign_h[0]);
        assert!(log_h[0].is_nan(), "log|det| {} is not NaN", log_h[0]);
        assert!(det_h[0].is_nan(), "det {} is not NaN", det_h[0]);
    }
}
