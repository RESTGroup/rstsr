//! The naive driver: a universal elementwise GEMM kernel.
//!
//! One thread per output element, a loop over the contraction, full layout addressing (signed and
//! zero strides, per-axis batch strides). It serves every type triple that passes
//! [`validate_triple`] and every layout the rule table admits, and it is the last driver of the
//! chain: whatever the accelerated drivers decline lands here. It is also the on-device oracle for
//! them.
//!
//! The arithmetic is deliberately simple. Each operand is cast to the accumulator type `@TACC@`
//! (`f32` for a half output, the output type otherwise), the `k` products are added in `@TACC@`,
//! and the sum is rounded to the output type once. A mixed triple is therefore a "cast each
//! operand to the output type" promotion, with no materialized copy. The result is exact for
//! integer triples and within one rounding of the CPU serial kernel for the real ones; it is
//! DRAM-bound, which is why it runs last.
//!
//! There is no batch-rank cap. The templated kernel covers the common case (raw batch rank at most
//! [`RANK_MAX`], batch extents that fit its `int` shape fields, and a flat grid within
//! [`MAX_GRID`]); every other geometry takes the runtime-rank grid-stride fallback in the same
//! driver. The fallback shares [`validate_triple`], [`term`] and [`epilogue`] with the fast path.
//!
//! Nothing is declined here. An empty output returns before any driver is asked; only
//! unrepresentable products (batch shape or element-count overflow) are errors.

use super::super::geom::{BatchPart, CallerGeom, GemmGeom};
use super::{Problem, RunInfo, Verdict};
use crate::dtype::{is_complex_cname, is_half_cname, CudaDType};
use crate::kernel::{order_input, order_output, FlatLaunch};
use crate::kernels::elementwise::planned_function;
use crate::kernels_ops::{cast_expr_c, FlatLayout, LayoutPack};
use crate::prelude_dev::*;

/// Largest batch rank (number of axes in front of the two matrix axes) the templated kernel is
/// generated for; the batch shape and stride arrays of all three operands are padded to this rank.
/// Geometries above it, or outside the templated kernel's `int`/grid fields, use the runtime-rank
/// fallback.
const RANK_MAX: usize = 16;

/// Largest launch grid the naive kernels use: `u32::MAX / BLOCK` blocks, so `grid * BLOCK` stays
/// below `2^32` (the HIP per-dimension dispatch limit; CUDA's `gridDim.x <= 2^31 - 1` also holds).
/// Geometries whose flat grid exceeds this take the generic kernel, whose grid-stride loop covers
/// the remaining outputs.
const MAX_GRID: usize = u32::MAX as usize / crate::kernel::BLOCK as usize;

/// Types the naive kernel is instantiated for: everything with CUDA C arithmetic and a zero.
pub(crate) trait NaiveScalar: CudaDType + num::Zero {
    /// C type the products are accumulated in: `float` for a half output, else the type itself.
    fn acc() -> &'static str {
        if is_half_cname(Self::CNAME) {
            "float"
        } else {
            Self::CNAME
        }
    }
}

impl<T: CudaDType + num::Zero> NaiveScalar for T {}

/// C expression of the zero value of C type `t`.
fn zero_expr(t: &str) -> String {
    if is_complex_cname(t) {
        format!("{t}(0.0f, 0.0f)")
    } else if is_half_cname(t) {
        // the half conversion helper: `( __half )0` is not a valid half zero
        crate::kernels::exprs::store(t, "0.0f")
    } else {
        format!("({t})0")
    }
}

/// The inner detail of a cast refusal (the message after `cast_expr_c`'s error prefix).
fn cast_detail(err: &Error) -> String {
    match &err.inner {
        RSTSRError::InvalidValue(msg) => {
            msg.rsplit_once("Error::InvalidValue : ").map_or(msg.as_str(), |(_, d)| d).to_string()
        },
        _ => format!("{:?}", err.inner),
    }
}

/// Validate a matmul storage triple against the naive kernel's casts.
///
/// `bool` is refused first (checked on all three roles), then each operand must cast to the
/// accumulator type `tacc` (`float` for a half output, the output type otherwise) via
/// [`cast_expr_c`]. This one CNAME-based validator is shared by execution and resolution.
pub(crate) fn validate_triple(ta: &str, tb: &str, tc: &str) -> Result<()> {
    let backend = crate::backend::BACKEND_LOWER;
    let tacc = if is_half_cname(tc) { "float" } else { tc };
    if ta == "bool" || tb == "bool" || tc == "bool" {
        return rstsr_raise!(
            InvalidValue,
            "{backend} matmul: no kernel for triple {ta} x {tb} -> {tc} (bool is not supported by the naive matmul kernel)"
        );
    }
    for (role, t) in [("a", ta), ("b", tb)] {
        if let Err(err) = cast_expr_c(t, tacc, "x") {
            let detail = cast_detail(&err);
            return rstsr_raise!(
                InvalidValue,
                "{backend} matmul: no kernel for triple {ta} x {tb} -> {tc} ({role}: {t} -> {tacc}: {detail})"
            );
        }
    }
    Ok(())
}

/// The C expression of one product term, in the accumulator type.
fn term(ta: &str, tb: &str, tacc: &str, a: &str, b: &str) -> Result<String> {
    let av = cast_expr_c(ta, tacc, a)?;
    let bv = cast_expr_c(tb, tacc, b)?;
    Ok(format!("{av} * {bv}"))
}

/// The C expression of the scaled sum, and of the epilogue `v + beta * *p`.
fn epilogue(tc: &str) -> (String, String) {
    use crate::kernels::exprs::{load, store};
    if is_half_cname(tc) {
        // `alpha`, `beta` and `v` are half, `acc` is float: compute the epilogue in float, store
        // once
        (
            store(tc, &format!("{} * acc", load(tc, "alpha"))),
            store(tc, &format!("{} + {} * {}", load(tc, "v"), load(tc, "beta"), load(tc, "*p"))),
        )
    } else {
        ("alpha * acc".to_string(), "v + beta * (*p)".to_string())
    }
}

const NAIVE_ENTRY: &str = r#"
typedef struct { int n[@R@]; } rstsr_bsh;
typedef struct { rstsr_isz s[@R@]; } rstsr_bst;

extern "C" __global__ void rstsr_matmul_naive(
    @TC@* c, const @TA@* a, const @TB@* b,
    rstsr_isz scm, rstsr_isz scn, rstsr_isz sam, rstsr_isz sak, rstsr_isz sbk, rstsr_isz sbn,
    rstsr_usz total, rstsr_isz M, rstsr_isz N, rstsr_isz K,
    rstsr_bsh bsh_a, rstsr_bst bst_a,
    rstsr_bsh bsh_b, rstsr_bst bst_b,
    rstsr_bsh bsh_c, rstsr_bst bst_c,
    int read_c, @TC@ alpha, @TC@ beta)
{
    rstsr_usz t = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    rstsr_usz r = t / (rstsr_usz)N;
    rstsr_isz j = (rstsr_isz)(t - r * (rstsr_usz)N);
    rstsr_usz bi = r / (rstsr_usz)M;
    rstsr_isz i = (rstsr_isz)(r - bi * (rstsr_usz)M);

    // batch offset of this slice, decomposed against each operand's own batch shape
    rstsr_isz oa = 0, ob = 0, oc = 0;
    rstsr_usz ia = bi, ib = bi, ic = bi;
    #pragma unroll
    for (int d = @R@ - 1; d >= 0; --d) {
        oc += (rstsr_isz)(ic % (rstsr_usz)bsh_c.n[d]) * bst_c.s[d]; ic /= (rstsr_usz)bsh_c.n[d];
        oa += (rstsr_isz)(ia % (rstsr_usz)bsh_a.n[d]) * bst_a.s[d]; ia /= (rstsr_usz)bsh_a.n[d];
        ob += (rstsr_isz)(ib % (rstsr_usz)bsh_b.n[d]) * bst_b.s[d]; ib /= (rstsr_usz)bsh_b.n[d];
    }

    const @TA@* ap = a + oa;
    const @TB@* bp = b + ob;
    @TACC@ acc = @ZERO@;
    for (rstsr_isz kk = 0; kk < K; ++kk) {
        acc += @TERM@;
    }
    @TC@* p = c + oc + i * scm + j * scn;
    const @TC@ v = @VALUE@;
    *p = read_c ? (@ADD_C@) : v;
}
"#;

/// Runtime-rank fallback kernel: identical arithmetic and addressing, but the batch rank and the
/// batch shape/stride arrays are runtime values and a grid-stride loop covers `total`.
const NAIVE_GENERIC_ENTRY: &str = r#"
extern "C" __global__ void rstsr_matmul_naive_g(
    @TC@* c, const @TA@* a, const @TB@* b,
    rstsr_isz scm, rstsr_isz scn, rstsr_isz sam, rstsr_isz sak, rstsr_isz sbk, rstsr_isz sbn,
    rstsr_usz total, rstsr_isz M, rstsr_isz N, rstsr_isz K,
    rstsr_usz rank,
    const rstsr_usz* bsh_a, const rstsr_usz* bst_a,
    const rstsr_usz* bsh_b, const rstsr_usz* bst_b,
    const rstsr_usz* bsh_c, const rstsr_usz* bst_c,
    int read_c, @TC@ alpha, @TC@ beta)
{
    rstsr_usz step = (rstsr_usz)gridDim.x * (rstsr_usz)blockDim.x;
    for (rstsr_usz t = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
         t < total; t += step) {
        rstsr_usz r = t / (rstsr_usz)N;
        rstsr_isz j = (rstsr_isz)(t - r * (rstsr_usz)N);
        rstsr_usz bi = r / (rstsr_usz)M;
        rstsr_isz i = (rstsr_isz)(r - bi * (rstsr_usz)M);

        rstsr_isz oa = 0, ob = 0, oc = 0;
        rstsr_usz ia = bi, ib = bi, ic = bi;
        for (rstsr_usz dd = rank; dd > 0; --dd) {
            rstsr_usz d = dd - 1;
            oc += (rstsr_isz)(ic % bsh_c[d]) * (rstsr_isz)bst_c[d]; ic /= bsh_c[d];
            oa += (rstsr_isz)(ia % bsh_a[d]) * (rstsr_isz)bst_a[d]; ia /= bsh_a[d];
            ob += (rstsr_isz)(ib % bsh_b[d]) * (rstsr_isz)bst_b[d]; ib /= bsh_b[d];
        }

        const @TA@* ap = a + oa;
        const @TB@* bp = b + ob;
        @TACC@ acc = @ZERO@;
        for (rstsr_isz kk = 0; kk < K; ++kk) {
            acc += @TERM@;
        }
        @TC@* p = c + oc + i * scm + j * scn;
        const @TC@ v = @VALUE@;
        *p = read_c ? (@ADD_C@) : v;
    }
}
"#;

/// Batch shape and stride arrays of one operand, padded with leading unit extents.
fn batch_arrays(part: &BatchPart, rank: usize) -> (Vec<i32>, Vec<isize>) {
    let pad = rank - part.shape.len();
    let shape = part.shape.iter().map(|&n| n as i32);
    let stride = part.stride.iter().copied();
    let ones = std::iter::repeat_n(1i32, pad);
    let zeros = std::iter::repeat_n(0isize, pad);
    (ones.chain(shape).collect(), zeros.chain(stride).collect())
}

/// Batch shape and stride arrays for the runtime-rank fallback: leading-unit padded, `u64` shapes
/// and two's-complement `u64` strides (the device reads them back as `rstsr_isz`).
fn generic_batch_arrays(part: &BatchPart, rank: usize) -> (Vec<u64>, Vec<u64>) {
    let pad = rank - part.shape.len();
    let shape = part.shape.iter().map(|&n| n as u64);
    let stride = part.stride.iter().map(|&s| s as u64);
    let ones = std::iter::repeat_n(1u64, pad);
    let zeros = std::iter::repeat_n(0u64, pad);
    (ones.chain(shape).collect(), zeros.chain(stride).collect())
}

fn bytes_i32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn bytes_isize(v: &[isize]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// Raw batch rank: the caller's batch axes, without any compression.
fn raw_rank(geom: &GemmGeom) -> usize {
    geom.caller().batch.iter().map(|part| part.shape.len()).max().unwrap_or(0)
}

/// The output batch shape product, with checked overflow.
fn checked_n_batch(geom: &GemmGeom) -> Option<usize> {
    geom.caller().batch[2].shape.iter().try_fold(1usize, |acc, &n| acc.checked_mul(n))
}

/// Whether the templated kernel can serve this geometry: raw batch rank over [`RANK_MAX`], a batch
/// extent that does not fit its `int` shape fields, or a flat launch grid above [`MAX_GRID`] (it
/// has no grid-stride loop) route the problem to the runtime-rank fallback instead.
fn fast_path_fits(geom: &GemmGeom) -> bool {
    if raw_rank(geom) > RANK_MAX {
        return false;
    }
    if geom.caller().batch.iter().any(|part| part.shape.iter().any(|&n| n > i32::MAX as usize)) {
        return false;
    }
    let Some(n_batch) = checked_n_batch(geom) else { return false };
    let Some(total) = n_batch.checked_mul(geom.m).and_then(|t| t.checked_mul(geom.n)) else { return false };
    total.div_ceil(crate::kernel::BLOCK as usize) <= MAX_GRID
}

/// Blocks the runtime-rank grid-stride kernel launches for `total` outputs: one block per
/// [`crate::kernel::BLOCK`] outputs, capped at [`MAX_GRID`]. Any outputs beyond the first
/// `MAX_GRID * BLOCK` are covered by the kernel's grid-stride loop.
fn grid_stride_blocks(total: usize) -> u32 {
    total.div_ceil(crate::kernel::BLOCK as usize).min(MAX_GRID) as u32
}

/// Resolve (without launching or allocating) whether the naive kernel can serve this problem.
///
/// It serves every geometry: the templated kernel or the runtime-rank fallback, both under this
/// driver. The workspace is always zero.
pub(super) fn resolve(_geom: &GemmGeom) -> Result<super::cublas::Served<RunInfo>> {
    Ok(Ok(RunInfo { workspace_bytes: 0, workspace_sizing: crate::compute_mode::WorkspaceSizing::None, verified: None }))
}

/// Run the problem on the naive kernel (templated fast path or runtime-rank fallback).
pub(super) fn run<TA, TB, TC, TBuf>(p: &Problem<'_, TA, TB, TC, TBuf>) -> Result<Verdict>
where
    TA: NaiveScalar,
    TB: NaiveScalar,
    TC: NaiveScalar,
    TBuf: 'static,
{
    if fast_path_fits(&p.geom) {
        run_fast(p)
    } else {
        run_generic(p)
    }
}

/// Run the problem on the templated kernel (raw batch rank at most [`RANK_MAX`], batch extents
/// fitting `int`, flat grid within [`MAX_GRID`]).
fn run_fast<TA, TB, TC, TBuf>(p: &Problem<'_, TA, TB, TC, TBuf>) -> Result<Verdict>
where
    TA: NaiveScalar,
    TB: NaiveScalar,
    TC: NaiveScalar,
    TBuf: 'static,
{
    // The caller's roles, not the row-major ones: the kernel is templated on the caller's types.
    let CallerGeom { mnk, a, b, c, batch } = p.geom.caller();
    let (a_off, sam, sak) = a;
    let (b_off, sbk, sbn) = b;
    let (c_off, scm, scn) = c;
    let rank = raw_rank(&p.geom).max(1);
    let (sh_a, st_a) = batch_arrays(batch[0], rank);
    let (sh_b, st_b) = batch_arrays(batch[1], rank);
    let (sh_c, st_c) = batch_arrays(batch[2], rank);

    let ta = TA::CNAME;
    let tb = TB::CNAME;
    let tc = TC::CNAME;
    let tacc = TC::acc();
    let (value, add_c) = epilogue(tc);
    let term_expr = term(ta, tb, tacc, "ap[i * sam + kk * sak]", "bp[kk * sbk + j * sbn]")?;
    let subs: Vec<(&str, String)> = vec![
        ("@TA@", ta.to_string()),
        ("@TB@", tb.to_string()),
        ("@TC@", tc.to_string()),
        ("@TACC@", tacc.to_string()),
        ("@R@", rank.to_string()),
        ("@ZERO@", zero_expr(tacc)),
        ("@TERM@", term_expr),
        ("@VALUE@", value),
        ("@ADD_C@", add_c),
    ];
    let source = subs.iter().fold(NAIVE_ENTRY.to_string(), |s, (k, v)| s.replace(k, v));
    let mut includes: Vec<&'static str> = Vec::new();
    for inc in TA::INCLUDES.iter().chain(TB::INCLUDES).chain(TC::INCLUDES) {
        includes.push(inc);
    }
    let disc = format!("{ta}|{tb}|{tc}|{tacc}|R{rank}");
    let f = planned_function(p.device, "rstsr_matmul_naive", &includes, &disc, || source)?;

    let exec = p.device.stream();
    let (_ga, _gb, _gc) = (order_input(p.a, exec)?, order_input(p.b, exec)?, order_input(p.c, exec)?);
    let total = p.geom.n_batch as u64 * p.geom.m as u64 * p.geom.n as u64;
    let abytes = super::scalar_bytes(&p.alpha);
    let bbytes = super::scalar_bytes(&p.beta);
    let nb = core::mem::size_of::<TC>();

    FlatLaunch::new(exec, &f, total as usize)
        .arg_ptr(p.c, c_off)
        .arg_ptr(p.a, a_off)
        .arg_ptr(p.b, b_off)
        .arg_bytes(&scm.to_ne_bytes())
        .arg_bytes(&scn.to_ne_bytes())
        .arg_bytes(&sam.to_ne_bytes())
        .arg_bytes(&sak.to_ne_bytes())
        .arg_bytes(&sbk.to_ne_bytes())
        .arg_bytes(&sbn.to_ne_bytes())
        .arg_u64(total)
        .arg_bytes(&(mnk.0 as isize).to_ne_bytes())
        .arg_bytes(&(mnk.2 as isize).to_ne_bytes())
        .arg_bytes(&(mnk.1 as isize).to_ne_bytes())
        .arg_bytes(&bytes_i32(&sh_a))
        .arg_bytes(&bytes_isize(&st_a))
        .arg_bytes(&bytes_i32(&sh_b))
        .arg_bytes(&bytes_isize(&st_b))
        .arg_bytes(&bytes_i32(&sh_c))
        .arg_bytes(&bytes_isize(&st_c))
        .arg_i32(p.read_c as i32)
        .arg_bytes(&abytes[..nb])
        .arg_bytes(&bbytes[..nb])
        .launch()?;
    // the product is enqueued: order the output's allocation stream behind it
    let _gc = order_output(p.c, exec)?;

    Ok(Verdict::Ran(RunInfo { workspace_bytes: 0, workspace_sizing: WorkspaceSizing::None, verified: None }))
}

/// Run the problem on the runtime-rank grid-stride fallback. The kernel is compiled per type
/// triple (no rank in the key); the batch arrays are uploaded through one [`LayoutPack`] scratch.
fn run_generic<TA, TB, TC, TBuf>(p: &Problem<'_, TA, TB, TC, TBuf>) -> Result<Verdict>
where
    TA: NaiveScalar,
    TB: NaiveScalar,
    TC: NaiveScalar,
    TBuf: 'static,
{
    let CallerGeom { mnk, a, b, c, batch } = p.geom.caller();
    let (a_off, sam, sak) = a;
    let (b_off, sbk, sbn) = b;
    let (c_off, scm, scn) = c;
    let (m, k, n) = mnk;
    let rank = raw_rank(&p.geom);
    let backend = crate::backend::BACKEND_LOWER;
    let Some(n_batch) = checked_n_batch(&p.geom) else {
        return rstsr_raise!(InvalidLayout, "{backend} matmul: the batch shape product overflows usize");
    };
    let Some(total) = n_batch.checked_mul(m).and_then(|t| t.checked_mul(n)) else {
        return rstsr_raise!(
            InvalidLayout,
            "{backend} matmul: the output element count {n_batch} x {m} x {n} overflows usize"
        );
    };

    let ta = TA::CNAME;
    let tb = TB::CNAME;
    let tc = TC::CNAME;
    let tacc = TC::acc();
    let (value, add_c) = epilogue(tc);
    let term_expr = term(ta, tb, tacc, "ap[i * sam + kk * sak]", "bp[kk * sbk + j * sbn]")?;
    let subs: Vec<(&str, String)> = vec![
        ("@TA@", ta.to_string()),
        ("@TB@", tb.to_string()),
        ("@TC@", tc.to_string()),
        ("@TACC@", tacc.to_string()),
        ("@ZERO@", zero_expr(tacc)),
        ("@TERM@", term_expr),
        ("@VALUE@", value),
        ("@ADD_C@", add_c),
    ];
    let source = subs.iter().fold(NAIVE_GENERIC_ENTRY.to_string(), |s, (k, v)| s.replace(k, v));
    let mut includes: Vec<&'static str> = Vec::new();
    for inc in TA::INCLUDES.iter().chain(TB::INCLUDES).chain(TC::INCLUDES) {
        includes.push(inc);
    }
    let disc = format!("{ta}|{tb}|{tc}|{tacc}|G");
    let f = planned_function(p.device, "rstsr_matmul_naive_g", &includes, &disc, || source)?;

    let exec = p.device.stream();
    let (_ga, _gb, _gc) = (order_input(p.a, exec)?, order_input(p.b, exec)?, order_input(p.c, exec)?);
    let (sh_a, st_a) = generic_batch_arrays(batch[0], rank);
    let (sh_b, st_b) = generic_batch_arrays(batch[1], rank);
    let (sh_c, st_c) = generic_batch_arrays(batch[2], rank);
    let fa = FlatLayout { offset: 0, shape: sh_a, strides: st_a };
    let fb = FlatLayout { offset: 0, shape: sh_b, strides: st_b };
    let fc = FlatLayout { offset: 0, shape: sh_c, strides: st_c };
    let pack = LayoutPack::new(exec, &[(&fa, true), (&fb, true), (&fc, true)])?;
    let abytes = super::scalar_bytes(&p.alpha);
    let bbytes = super::scalar_bytes(&p.beta);
    let nb = core::mem::size_of::<TC>();
    let grid = grid_stride_blocks(total);

    FlatLaunch::new(exec, &f, total)
        .arg_ptr(p.c, c_off)
        .arg_ptr(p.a, a_off)
        .arg_ptr(p.b, b_off)
        .arg_bytes(&scm.to_ne_bytes())
        .arg_bytes(&scn.to_ne_bytes())
        .arg_bytes(&sam.to_ne_bytes())
        .arg_bytes(&sak.to_ne_bytes())
        .arg_bytes(&sbk.to_ne_bytes())
        .arg_bytes(&sbn.to_ne_bytes())
        .arg_u64(total as u64)
        .arg_bytes(&(m as isize).to_ne_bytes())
        .arg_bytes(&(n as isize).to_ne_bytes())
        .arg_bytes(&(k as isize).to_ne_bytes())
        .arg_u64(rank as u64)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_u64(pack.shapes[1])
        .arg_u64(pack.strides[1])
        .arg_u64(pack.shapes[2])
        .arg_u64(pack.strides[2])
        .arg_i32(p.read_c as i32)
        .arg_bytes(&abytes[..nb])
        .arg_bytes(&bbytes[..nb])
        .explicit_shape((grid, 1, 1), (crate::kernel::BLOCK, 1, 1))
        .launch()?;
    // the product is enqueued: order the output's allocation stream behind it
    let _gc = order_output(p.c, exec)?;
    drop(pack);

    Ok(Verdict::Ran(RunInfo { workspace_bytes: 0, workspace_sizing: WorkspaceSizing::None, verified: None }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The accumulator is the output type, except for half outputs which accumulate in `f32`.
    #[test]
    fn accumulator_type() {
        assert_eq!(f32::acc(), "float");
        assert_eq!(f64::acc(), "double");
        assert_eq!(i32::acc(), "int");
        assert_eq!(num::Complex::<f64>::acc(), "rstsr_c64");
        assert_eq!(half::f16::acc(), "float");
        assert_eq!(half::bf16::acc(), "float");
    }

    /// `term` delegates every operand cast to `cast_expr_c`: identity, width changes, half loads,
    /// real-to-complex, and mixed/narrowing complex widths (component casts, imaginary part kept).
    #[test]
    fn terms_use_cast_expr_c() {
        assert_eq!(term("float", "float", "float", "a0", "b0").unwrap(), "a0 * b0");
        assert_eq!(term("float", "double", "double", "a0", "b0").unwrap(), "((double)(a0)) * b0");
        assert_eq!(term("double", "float", "float", "a0", "b0").unwrap(), "((float)(a0)) * b0");
        // half operands are loaded through float; half outputs accumulate in float
        assert_eq!(term("__half", "float", "float", "a0", "b0").unwrap(), "((float)(__half2float(a0))) * b0");
        assert_eq!(
            term("__half", "float", "double", "a0", "b0").unwrap(),
            "((double)(__half2float(a0))) * ((double)(b0))"
        );
        assert_eq!(
            term("__half", "__half", "float", "a0", "b0").unwrap(),
            "((float)(__half2float(a0))) * ((float)(__half2float(b0)))"
        );
        // real -> complex widens with a zero imaginary part; complex -> real is refused
        assert_eq!(
            term("float", "int", "rstsr_c64", "a0", "b0").unwrap(),
            "rstsr_make_complex((double)(a0), 0.0) * rstsr_make_complex((double)(b0), 0.0)"
        );
        // mixed complex widths and complex narrowing keep both components
        assert_eq!(
            term("rstsr_c32", "rstsr_c64", "rstsr_c64", "a0", "b0").unwrap(),
            "rstsr_make_complex((double)(a0.re), (double)(a0.im)) * b0"
        );
        assert_eq!(
            term("rstsr_c64", "rstsr_c64", "rstsr_c32", "a0", "b0").unwrap(),
            "rstsr_make_complex((float)(a0.re), (float)(a0.im)) * rstsr_make_complex((float)(b0.re), (float)(b0.im))"
        );
        let err = term("rstsr_c32", "float", "float", "a0", "b0").unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
    }

    /// The zero value of the accumulator type per dtype.
    #[test]
    fn zero_values() {
        assert_eq!(zero_expr("int"), "(int)0");
        assert_eq!(zero_expr("rstsr_c32"), "rstsr_c32(0.0f, 0.0f)");
        assert_eq!(zero_expr("__nv_bfloat16"), "__float2bfloat16(0.0f)");
    }

    /// The single validator matrix: valid classes, bool refusal (all roles, checked first), and
    /// complex-to-non-complex refusal on `a` and `b` with the accumulator width in the message.
    #[test]
    fn validate_triple_matrix() {
        let backend = crate::backend::BACKEND_LOWER;
        for (ta, tb, tc) in [
            ("float", "float", "float"),
            ("double", "double", "double"),
            ("float", "double", "double"),
            ("double", "float", "float"),
            ("int", "int", "int"),
            ("unsigned char", "short", "int"),
            ("int", "float", "double"),
            ("float", "int", "float"),
            ("__half", "__half", "float"),
            ("__half", "__nv_bfloat16", "float"),
            ("float", "float", "__half"),
            ("double", "double", "__half"),
            ("int", "int", "__nv_bfloat16"),
            ("rstsr_c32", "rstsr_c32", "rstsr_c32"),
            ("rstsr_c64", "rstsr_c64", "rstsr_c64"),
            ("rstsr_c32", "rstsr_c64", "rstsr_c64"),
            ("rstsr_c64", "rstsr_c32", "rstsr_c32"),
            ("rstsr_c32", "rstsr_c32", "rstsr_c64"),
            ("rstsr_c64", "rstsr_c64", "rstsr_c32"),
            ("float", "rstsr_c64", "rstsr_c64"),
            ("rstsr_c32", "double", "rstsr_c64"),
            ("int", "rstsr_c32", "rstsr_c32"),
            ("__half", "float", "rstsr_c32"),
        ] {
            validate_triple(ta, tb, tc).unwrap_or_else(|e| panic!("expected {ta} x {tb} -> {tc} valid: {e:?}"));
        }
        let msg = |ta, tb, tc| -> String {
            let err = validate_triple(ta, tb, tc).unwrap_err();
            match err.inner {
                RSTSRError::InvalidValue(m) => m,
                other => panic!("expected InvalidValue, got {other:?}"),
            }
        };
        for (ta, tb, tc) in [
            ("bool", "float", "float"),
            ("float", "bool", "float"),
            ("float", "float", "bool"),
            ("bool", "bool", "bool"),
            ("int", "int", "bool"),
            ("rstsr_c64", "rstsr_c64", "bool"),
        ] {
            let m = msg(ta, tb, tc);
            assert!(
                m.ends_with(&format!(
                    "{backend} matmul: no kernel for triple {ta} x {tb} -> {tc} (bool is not supported by the naive matmul kernel)"
                )),
                "{m}"
            );
        }
        for (ta, tb, tc, role, from, tacc) in [
            ("rstsr_c32", "float", "float", "a", "rstsr_c32", "float"),
            ("double", "rstsr_c64", "float", "b", "rstsr_c64", "float"),
            ("rstsr_c32", "rstsr_c32", "int", "a", "rstsr_c32", "int"),
            ("rstsr_c32", "float", "__half", "a", "rstsr_c32", "float"),
            ("float", "rstsr_c64", "__nv_bfloat16", "b", "rstsr_c64", "float"),
        ] {
            let m = msg(ta, tb, tc);
            assert!(
                m.ends_with(&format!(
                    "{backend} matmul: no kernel for triple {ta} x {tb} -> {tc} ({role}: {from} -> {tacc}: complex-to-real cast has no kernel)"
                )),
                "{m}"
            );
        }
    }

    /// The batch arrays are padded with leading unit extents, so a lower-rank operand decomposes
    /// its slice index against its own trailing axes.
    #[test]
    fn batch_arrays_pad_leading() {
        let part = crate::matmul::geom::BatchPart { shape: vec![2, 3], stride: vec![30, 10] };
        assert_eq!(batch_arrays(&part, 2), (vec![2, 3], vec![30, 10]));
        assert_eq!(batch_arrays(&part, 4), (vec![1, 1, 2, 3], vec![0, 0, 30, 10]));
        let none = crate::matmul::geom::BatchPart::default();
        assert_eq!(batch_arrays(&none, 2), (vec![1, 1], vec![0, 0]));
        // the runtime-rank fallback carries the same leading-unit padding as u64 shape/stride words
        assert_eq!(generic_batch_arrays(&part, 4), (vec![1, 1, 2, 3], vec![0, 0, 30, 10]));
        assert_eq!(generic_batch_arrays(&none, 2), (vec![1, 1], vec![0, 0]));
    }

    /// Fast-path eligibility: raw rank over `RANK_MAX`, a batch extent over `i32::MAX`, an
    /// overflowing product, or a flat grid above `MAX_GRID` route to the runtime-rank fallback.
    #[test]
    fn fast_path_limits_route_to_generic() {
        let part = |shape: Vec<usize>, stride: Vec<isize>| BatchPart { shape, stride };
        let none = || part(vec![], vec![]);
        let geom = |batch: [BatchPart; 3], m: usize, n: usize, k: usize| GemmGeom {
            m,
            n,
            k,
            n_batch: 1,
            a: (0, 0, 0),
            b: (0, 0, 0),
            c: (0, 0, 0),
            batch,
            swapped: false,
        };
        let same =
            |n: usize| [part(vec![1; n], vec![0; n]), part(vec![1; n], vec![0; n]), part(vec![1; n], vec![0; n])];
        let batch23 = |stride: isize| {
            [
                part(vec![2, 3], vec![3 * stride, stride]),
                part(vec![2, 3], vec![3 * stride, stride]),
                part(vec![2, 3], vec![3 * stride, stride]),
            ]
        };
        let extent = |v: usize| [part(vec![v], vec![0]), part(vec![v], vec![0]), part(vec![v], vec![0])];
        assert!(fast_path_fits(&geom([none(), none(), none()], 8, 7, 6)), "unbatched");
        assert!(fast_path_fits(&geom(batch23(10), 8, 7, 6)), "rank 2");
        assert!(fast_path_fits(&geom(same(RANK_MAX), 8, 7, 6)), "rank 16");
        assert!(!fast_path_fits(&geom(same(RANK_MAX + 1), 8, 7, 6)), "rank 17");
        // one operand batch extent over the templated kernel's `int` shape field
        let wide = i32::MAX as usize + 1;
        assert!(!fast_path_fits(&geom([part(vec![wide], vec![0]), none(), none()], 8, 7, 6)), "batch extent");
        assert!(!fast_path_fits(&geom([none(), part(vec![wide], vec![0]), none()], 8, 7, 6)), "batch extent in b");
        assert!(fast_path_fits(&geom(extent(i32::MAX as usize), 1, 1, 1)), "extent exactly i32::MAX fits");
        // batch product overflow (checked product: no fast path)
        assert!(
            !fast_path_fits(&geom([none(), none(), part(vec![usize::MAX, 2], vec![0, 0])], 8, 7, 6)),
            "batch product overflow"
        );
        // flat grid above the shared CUDA/HIP block-count cap
        let cap_elements = MAX_GRID * crate::kernel::BLOCK as usize;
        assert!(cap_elements <= u32::MAX as usize, "the cap fits the u32 index fields");
        assert!(!fast_path_fits(&geom([none(), none(), none()], cap_elements + 1, 1, 1)), "grid over cap");
        assert!(fast_path_fits(&geom([none(), none(), none()], cap_elements, 1, 1)), "largest grid fits");
    }

    /// The generic grid-stride launch cap is valid on both CUDA (`gridDim.x <= 2^31 - 1`) and HIP
    /// (per-dimension `grid * block < 2^32`), and larger totals stay at the cap so the kernel's
    /// stride loop covers them.
    #[test]
    fn generic_grid_cap_is_valid_on_cuda_and_hip() {
        let block = crate::kernel::BLOCK as u64;
        let cap = MAX_GRID as u64;
        assert_eq!(MAX_GRID, (u32::MAX as usize) / crate::kernel::BLOCK as usize);
        assert!(cap * block < (1u64 << 32), "HIP per-dimension grid * block limit");
        assert!(cap <= i32::MAX as u64, "CUDA gridDim.x limit");
        assert_eq!(grid_stride_blocks(1), 1);
        assert_eq!(grid_stride_blocks(crate::kernel::BLOCK as usize), 1);
        assert_eq!(grid_stride_blocks(crate::kernel::BLOCK as usize + 1), 2);
        assert_eq!(grid_stride_blocks(MAX_GRID * crate::kernel::BLOCK as usize), MAX_GRID as u32);
        assert_eq!(grid_stride_blocks(MAX_GRID * crate::kernel::BLOCK as usize + 1), MAX_GRID as u32);
        assert_eq!(grid_stride_blocks(usize::MAX), MAX_GRID as u32);
    }

    /// Every type the driver claims is covered by the trait.
    #[test]
    fn naive_scalar_coverage() {
        fn is_naive<T: NaiveScalar>() {}
        is_naive::<f32>();
        is_naive::<f64>();
        is_naive::<i8>();
        is_naive::<u64>();
        is_naive::<num::Complex<f32>>();
        is_naive::<num::Complex<f64>>();
        is_naive::<half::f16>();
        is_naive::<half::bf16>();
    }
}
