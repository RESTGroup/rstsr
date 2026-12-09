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

const ZERO_BASED_BODY: &str = r#"
extern "C" __global__ void rstsr_pivots_zero_based(@PIV@* ipiv, rstsr_usz n, rstsr_usz stride)
{
    for (rstsr_usz k = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; k < n;
         k += (rstsr_usz)gridDim.x * blockDim.x) {
        ipiv[k * stride] -= (@PIV@)1;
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

/// `ipiv -= 1` in place (the CPU's `ipiv -= 1;` after the library call).
pub(crate) fn zero_based<P: PivotWidth>(
    device: &DeviceCuda,
    mut ipiv: TensorViewMut<'_, P, DeviceCuda, Ix1>,
) -> Result<()> {
    let n = ipiv.shape()[0];
    if n == 0 {
        return Ok(());
    }
    let stride = ipiv.layout().stride()[0] as usize;
    let src = assemble_source(&[], &ZERO_BASED_BODY.replace("@PIV@", P::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_pivots_zero_based", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let grid = (n.div_ceil(BLOCK)).min(MAX_BLOCKS) as u32;
    // SAFETY: `ipiv` is a live view on this device; the launch orders on
    // the stream only
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK as u32, 1, 1))
        .arg_u64(ipiv.as_mut_ptr() as u64)
        .arg_u64(n as u64)
        .arg_u64(stride as u64)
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
        format!("((d > ({t})0) ? ({t})1 : ((d < ({t})0) ? ({t})-1 : {zero}))")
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
