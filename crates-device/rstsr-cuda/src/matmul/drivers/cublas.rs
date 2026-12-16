//! The classic cuBLAS driver: the typed `gemm` / `gemmStridedBatched` entries.
//!
//! The fast path for every layout it can express: on an A100 `dgemm` reaches the FP64 tensor-core
//! pipe (19.5 TFLOPS) where a SIMT tile tops out at 9.7, and on every other shape it is at least
//! as fast for a hundredth of the engineering. What it cannot express is derived in
//! [`super::super::cublas_args`] and handed to the next driver.
//!
//! The entries cover `f32`, `f64` and the complex pairs; half and mixed-storage triples come
//! with the `cublasGemmEx` and cuBLASLt drivers. The compute mode is a math mode of the handle here
//! (the typed entries have no compute-type argument), set inside the handle lock and restored
//! before it is released; [`with_gemm_call`] is the preparation the `cublasGemmEx` driver shares.
//!
//! # Thread safety
//!
//! A `cublasHandle_t` is not thread-safe, and this crate shares one per ordinal (see
//! [`CudaStreamObj`][crate::stream::CudaStreamObj]). [`launch`] therefore takes the handle's lock
//! itself. That is a requirement of cuBLAS, not a precaution: two host threads entering a `gemm` on
//! one handle at the same time is undefined.

use cudarc::cublas::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

use super::{scale, verify_readback, AlignedScale, Buffers, CublasPlan, Problem, Refusal, RunInfo, Verdict};
use crate::compute_mode::{ComputeMode, WorkspaceSizing};
use crate::cublas_wrap::gate;
use crate::cublas_wrap::{symbols, with_compute_scope, CublasHandle, CublasScalar, HandleComputeScope, ScopeOutcome};
use crate::flags::CudaRuntimeFlags;
use crate::kernel::{order_input, order_output};
use crate::matmul::cublas_args;
use crate::matmul::geom::GemmGeom;
use crate::prelude_dev::*;
use num::Complex;
use std::sync::Arc;

// the gate is the single source of truth; the drivers keep their local spellings
pub(crate) use crate::cublas_wrap::gate::CublasRuntime as Runtime;
pub(crate) use crate::cublas_wrap::gate::{classic_workspace_plan, ClassicAsk, ClassicWorkspace};

/// The GEMM-specific entries over the shared scalar facts
/// ([`CublasScalar`], from [`crate::cublas_wrap`]): the typed `gemm`,
/// `gemmStridedBatched` and `syrk` of the classic driver.
pub(crate) trait CublasGemmScalar: CublasScalar {
    /// # Safety
    /// `a`, `b`, `c` must be device pointers of at least the extents implied by
    /// `m, n, k, lda, ldb, ldc`, on the stream the handle is bound to.
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm(
        handle: sys::cublasHandle_t,
        transa: sys::cublasOperation_t,
        transb: sys::cublasOperation_t,
        m: i32,
        n: i32,
        k: i32,
        alpha: &Self,
        a: u64,
        lda: i32,
        b: u64,
        ldb: i32,
        beta: &Self,
        c: u64,
        ldc: i32,
    ) -> sys::cublasStatus_t;

    /// `c = alpha * op(a) op(a)^T + beta * c` over one triangle of the `n x n` output.
    ///
    /// # Safety
    /// `a`, `c` must be device pointers of at least the extents implied by `n, k, lda, ldc`, on
    /// the stream the handle is bound to.
    unsafe fn syrk(
        handle: sys::cublasHandle_t,
        uplo: sys::cublasFillMode_t,
        trans: sys::cublasOperation_t,
        n: i32,
        k: i32,
        alpha: &Self,
        a: u64,
        lda: i32,
        beta: &Self,
        c: u64,
        ldc: i32,
    ) -> sys::cublasStatus_t;

    /// Same contract, plus `batch` matrices spaced `stride_*` elements apart.
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_strided_batched(
        handle: sys::cublasHandle_t,
        transa: sys::cublasOperation_t,
        transb: sys::cublasOperation_t,
        m: i32,
        n: i32,
        k: i32,
        alpha: &Self,
        a: u64,
        lda: i32,
        stride_a: i64,
        b: u64,
        ldb: i32,
        stride_b: i64,
        beta: &Self,
        c: u64,
        ldc: i32,
        stride_c: i64,
        batch: i32,
    ) -> sys::cublasStatus_t;
}

macro_rules! impl_cublas_gemm_scalar {
    ($t:ty, $gemm:ident, $gemm_sb:ident, $syrk:ident) => {
        impl_cublas_gemm_scalar!($t, $gemm, $gemm_sb, $syrk, $t);
    };
    ($t:ty, $gemm:ident, $gemm_sb:ident, $syrk:ident, $cx:path) => {
        impl CublasGemmScalar for $t {
            unsafe fn gemm(
                handle: sys::cublasHandle_t,
                transa: sys::cublasOperation_t,
                transb: sys::cublasOperation_t,
                m: i32,
                n: i32,
                k: i32,
                alpha: &Self,
                a: u64,
                lda: i32,
                b: u64,
                ldb: i32,
                beta: &Self,
                c: u64,
                ldc: i32,
            ) -> sys::cublasStatus_t {
                unsafe {
                    sys::$gemm(
                        handle,
                        transa,
                        transb,
                        m,
                        n,
                        k,
                        alpha as *const $t as *const $cx,
                        a as *const $t as *const $cx,
                        lda,
                        b as *const $t as *const $cx,
                        ldb,
                        beta as *const $t as *const $cx,
                        c as *mut $t as *mut $cx,
                        ldc,
                    )
                }
            }

            unsafe fn syrk(
                handle: sys::cublasHandle_t,
                uplo: sys::cublasFillMode_t,
                trans: sys::cublasOperation_t,
                n: i32,
                k: i32,
                alpha: &Self,
                a: u64,
                lda: i32,
                beta: &Self,
                c: u64,
                ldc: i32,
            ) -> sys::cublasStatus_t {
                unsafe {
                    sys::$syrk(
                        handle,
                        uplo,
                        trans,
                        n,
                        k,
                        alpha as *const $t as *const $cx,
                        a as *const $t as *const $cx,
                        lda,
                        beta as *const $t as *const $cx,
                        c as *mut $t as *mut $cx,
                        ldc,
                    )
                }
            }

            unsafe fn gemm_strided_batched(
                handle: sys::cublasHandle_t,
                transa: sys::cublasOperation_t,
                transb: sys::cublasOperation_t,
                m: i32,
                n: i32,
                k: i32,
                alpha: &Self,
                a: u64,
                lda: i32,
                stride_a: i64,
                b: u64,
                ldb: i32,
                stride_b: i64,
                beta: &Self,
                c: u64,
                ldc: i32,
                stride_c: i64,
                batch: i32,
            ) -> sys::cublasStatus_t {
                unsafe {
                    sys::$gemm_sb(
                        handle,
                        transa,
                        transb,
                        m,
                        n,
                        k,
                        alpha as *const $t as *const $cx,
                        a as *const $t as *const $cx,
                        lda,
                        stride_a,
                        b as *const $t as *const $cx,
                        ldb,
                        stride_b,
                        beta as *const $t as *const $cx,
                        c as *mut $t as *mut $cx,
                        ldc,
                        stride_c,
                        batch,
                    )
                }
            }
        }
    };
}

impl_cublas_gemm_scalar!(f32, cublasSgemm_v2, cublasSgemmStridedBatched, cublasSsyrk_v2);
impl_cublas_gemm_scalar!(f64, cublasDgemm_v2, cublasDgemmStridedBatched, cublasDsyrk_v2);
impl_cublas_gemm_scalar!(Complex<f32>, cublasCgemm_v2, cublasCgemmStridedBatched, cublasCsyrk_v2, sys::cuFloatComplex);
impl_cublas_gemm_scalar!(Complex<f64>, cublasZgemm_v2, cublasZgemmStridedBatched, cublasZsyrk_v2, sys::cuDoubleComplex);

pub(super) fn op(t: bool) -> sys::cublasOperation_t {
    if t {
        sys::cublasOperation_t::CUBLAS_OP_T
    } else {
        sys::cublasOperation_t::CUBLAS_OP_N
    }
}

/// The controls of `plan`, from the loaded library and the device's capability.
///
/// Delegates to the shared gate ([`crate::cublas_wrap::gate::classic_gemm_controls`]); the gate is
/// the single source of truth for the vendor capability checks.
pub(super) fn controls(plan: CublasPlan, flags: &CudaRuntimeFlags, rt: Runtime) -> ClassicAsk {
    let output = match plan {
        CublasPlan::F32(_) => OutputType::F32,
        CublasPlan::C32(_) => OutputType::C32,
        CublasPlan::F64(_) => OutputType::F64,
        CublasPlan::C64(_) => OutputType::C64,
        _ => return ClassicAsk::No("the typed gemm entries cover f32, f64 and complex only"),
    };
    let Some(mode) = plan.mode() else {
        return ClassicAsk::No("the typed gemm entries cover f32, f64 and complex only");
    };
    gate::classic_gemm_controls(output, mode, flags, rt)
}

/// Acquire the workspace of one classic/`cublasGemmEx`/`?syrk` attempt.
///
/// Delegates to the shared gate; a refusal becomes [`Refusal::Cannot`], a device error propagates.
pub(crate) fn classic_workspace(
    exec: &Arc<CudaStreamObj>,
    plan: CublasPlan,
    flags: &CudaRuntimeFlags,
) -> Result<Served<ClassicWorkspace>> {
    let mode = plan.mode().expect("the plan carries its compute mode");
    gate::acquire_cublas_workspace(exec, mode.policy, flags).map(|r| r.map_err(Refusal::Cannot))
}

/// Issue the `gemm` under a compute scope. Returns the scope outcome; the caller hands the problem
/// to the next driver on any non-success, because a returned status is a launch-time validation
/// failure and nothing has been enqueued. The only [`Err`] is a control that could not be put back
/// after the product was enqueued.
///
/// The pointers are named after the **geom** operands; the slot swap happens here, once, and is the
/// same swap `cublas_args::args` assumes.
///
/// # The strides are element counts
///
/// `strideA/B/C` are passed straight through from `CublasArgs`, which holds them in elements
/// because that is what cuBLAS's strided-batched API takes — "the offset in number of elements
/// between `A[i]` and `A[i+1]`". Multiplying by `size_of::<T>()` here is the obvious-looking
/// mistake and it does not fail loudly: `batchCount == 1` ignores the strides entirely, and for a
/// batch the first slice is still correct while every later slice is read and written eight times
/// too far along for `f64`. On hardware that showed up as a batched matmul whose first `m*n`
/// outputs were exact and whose remaining slices were untouched, plus *other* tests failing at
/// random with values larger than the operands could produce — the stray writes landing in whatever
/// the caching allocator had placed next.
///
/// # Safety
/// The three pointers must be valid for `geom`'s extents on the handle's stream, including the
/// batch range `batchCount * stride` reaches.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch<T: CublasGemmScalar>(
    blas: &CublasHandle,
    a: &cublas_args::CublasArgs,
    scope: HandleComputeScope,
    alpha: &T,
    beta: &T,
    ptrs: [u64; 3],
) -> Result<ScopeOutcome> {
    // SAFETY: `launch` promises pointers valid for `a`'s extents on the handle's stream; the
    // handle is live, its lock taken inside `with_compute_scope`.
    with_compute_scope(blas, scope, |handle| unsafe { gemm_unchecked::<T>(handle, a, alpha, beta, ptrs) })
}

/// The `gemm` call proper, on a handle whose lock is held.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_unchecked<T: CublasGemmScalar>(
    handle: sys::cublasHandle_t,
    a: &cublas_args::CublasArgs,
    alpha: &T,
    beta: &T,
    ptrs: [u64; 3],
) -> sys::cublasStatus_t {
    let [ptr_a, ptr_b, ptr_c] = ptrs;
    let (stride_a, stride_b, stride_c) = cublas_args::batch_strides(a);
    unsafe {
        if a.batch > 1 {
            T::gemm_strided_batched(
                handle,
                op(a.transa),
                op(a.transb),
                a.mo,
                a.no,
                a.ko,
                alpha,
                // slot A holds `geom.b`, slot B holds `geom.a`; the strides follow the buffer.
                ptr_b,
                a.lda,
                stride_a,
                ptr_a,
                a.ldb,
                stride_b,
                beta,
                ptr_c,
                a.ldc,
                stride_c,
                a.batch,
            )
        } else {
            T::gemm(
                handle,
                op(a.transa),
                op(a.transb),
                a.mo,
                a.no,
                a.ko,
                alpha,
                ptr_b,
                a.lda,
                ptr_a,
                a.ldb,
                beta,
                ptr_c,
                a.ldc,
            )
        }
    }
}

/// One `gemm` call prepared for the cuBLAS drivers.
pub(crate) struct GemmCall<'a> {
    /// The stream the call is enqueued on.
    pub exec: &'a Arc<CudaStreamObj>,
    /// The arguments, in cuBLAS's terms.
    pub args: cublas_args::CublasArgs,
    /// `[a, b, c]` named after the **geom** operands: each the buffer's base folded with its
    /// layout's own offset in bytes.
    pub ptrs: [u64; 3],
    /// Cross-stream ordering events of the three buffers (all are read, `c` also written) and
    /// the read-event guards; held until the enqueue is done. The write ordering of `c` happens
    /// after the enqueue, in [`with_gemm_call`].
    #[allow(dead_code)]
    orders: [Option<crate::kernel::Event>; 3],
    #[allow(dead_code)]
    reads: [cudarc::driver::SyncOnDrop<'a>; 3],
}

/// A value, or the refusal of the problem.
pub(crate) type Served<T> = core::result::Result<T, Refusal>;
/// Derive the arguments and the pointers of a `gemm` on this problem.
///
/// Refuses the problems cuBLAS cannot express (the rule table in [`cublas_args`]). The read-event
/// guards of the three buffers live in the returned call, so they are held until the caller drops
/// it, after the enqueue.
pub(crate) fn prepare<'a, A, B, C, TA, TB, TC, TBuf>(
    u: &Buffers<'a, A, B, C>,
    p: &Problem<'a, TA, TB, TC, TBuf>,
) -> Result<Served<GemmCall<'a>>>
where
    A: 'static,
    B: 'static,
    C: 'static,
    TA: 'static,
    TB: 'static,
    TC: 'static,
    TBuf: 'static,
{
    let geom = &p.geom;
    let Some(args) = cublas_args::args(geom) else {
        return Ok(Err(Refusal::Cannot(
            "no column-major expression (stepped or reversed layout, no unit-stride operand axis, \
             non-affine batch, or a dimension over i32)",
        )));
    };
    let exec = p.device.stream();
    // The pointers are named after the **geom** operands: `geom.a` is the caller's `b` under
    // `ColMajor`, so each operand's buffer, element size and input order follow the swap. `c` is
    // an input too (read when `beta != 0`, written in place either way): ordered before, like
    // the operands; its write ordering follows the enqueue, in [`with_gemm_call`].
    let (ord_a, ord_b, ord_c) = (order_input(u.a, exec)?, order_input(u.b, exec)?, order_input(u.c, exec)?);
    let (ua, ra) = u.a.read_ptr_on(exec);
    let (ub, rb) = u.b.read_ptr_on(exec);
    let (uc, rc) = u.c.read_ptr_on(exec);
    let sa = core::mem::size_of::<A>() as u64;
    let sb = core::mem::size_of::<B>() as u64;
    let (orders, pa, ea, pb, eb) = if geom.swapped {
        ([ord_b, ord_a, ord_c], ub as usize, sb, ua as usize, sa)
    } else {
        ([ord_a, ord_b, ord_c], ua as usize, sa, ub as usize, sb)
    };
    let ec = core::mem::size_of::<C>() as u64;
    let ptr = |base: u64, off: u64, esz: u64| base.wrapping_add(off.wrapping_mul(esz));
    Ok(Ok(GemmCall {
        exec,
        args,
        ptrs: [
            ptr(pa as u64, geom.a.0 as u64, ea),
            ptr(pb as u64, geom.b.0 as u64, eb),
            ptr(uc as u64, geom.c.0 as u64, ec),
        ],
        orders,
        reads: [ra, rb, rc],
    }))
}

/// Prepare one `gemm` call and run `f` with what a cuBLAS driver needs.
///
/// Declines with [`Refusal::NoCublas`] when `libcublas` is not loadable; otherwise `f` gets the
/// handle (unlocked: `f` calls it through `cublas_wrap::with_compute_scope`, which takes the lock),
/// the execution stream, the arguments and the pointers of [`prepare`].
pub(crate) fn with_gemm_call<A, B, C, TA, TB, TC, TBuf, F>(
    u: &Buffers<'_, A, B, C>,
    p: &Problem<'_, TA, TB, TC, TBuf>,
    f: F,
) -> Result<Verdict>
where
    A: 'static,
    B: 'static,
    C: 'static,
    TA: 'static,
    TB: 'static,
    TC: 'static,
    TBuf: 'static,
    F: FnOnce(&Arc<CublasHandle>, &Arc<CudaStreamObj>, &cublas_args::CublasArgs, [u64; 3]) -> Result<Verdict>,
{
    let call = match prepare(u, p)? {
        Ok(call) => call,
        Err(r) => return Ok(Verdict::Declined(r)),
    };
    let Some(blas) = call.exec.cublas() else {
        return Ok(Verdict::Declined(Refusal::NoCublas));
    };
    let verdict = f(blas, call.exec, &call.args, call.ptrs)?;
    // the product is enqueued by now (a refusal enqueues nothing): order the output's
    // allocation stream behind it, so a later read of `c` sees the product
    if let Verdict::Ran(_) = verdict {
        order_output(u.c, call.exec)?;
    }
    Ok(verdict)
}

/// Map a compute-scope outcome to a verdict, checking the mantissa readback when one was wired.
pub(crate) fn scope_verdict(
    outcome: ScopeOutcome,
    workspace_bytes: usize,
    workspace_sizing: WorkspaceSizing,
    readback: Option<crate::stream::MantissaReadbackGuard<'_>>,
    mode: ComputeMode,
) -> Result<Verdict> {
    match outcome {
        ScopeOutcome::Called(sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS) => {
            let verified = match &readback {
                Some(guard) => verify_readback(mode, guard.sync_and_read()?)?,
                None => None,
            };
            Ok(Verdict::Ran(RunInfo { workspace_bytes, workspace_sizing, verified }))
        },
        ScopeOutcome::Called(status) | ScopeOutcome::CublasStatus(status) => {
            Ok(Verdict::Declined(Refusal::CublasStatus(status)))
        },
        ScopeOutcome::MissingSymbol(_) => Ok(Verdict::Declined(Refusal::Cannot(
            "the loaded libcublas does not export a compute-scope entry the policy needs",
        ))),
    }
}

/// One attempt of the classic driver.
///
/// The compute mode is a math mode of the handle here: the typed entries have no compute-type
/// argument. `Effective` leaves the handle's arithmetic alone.
pub(super) fn run<TA, TB, TC, TBuf>(
    p: &Problem<'_, TA, TB, TC, TBuf>,
    plan: CublasPlan,
    flags: &CudaRuntimeFlags,
) -> Result<Verdict>
where
    TA: 'static,
    TB: 'static,
    TC: Copy + 'static,
    TBuf: 'static,
{
    match plan {
        CublasPlan::F32(_) => typed::<f32, TA, TB, TC, TBuf>(p, plan, flags),
        CublasPlan::F64(_) => typed::<f64, TA, TB, TC, TBuf>(p, plan, flags),
        CublasPlan::C32(_) => typed::<Complex<f32>, TA, TB, TC, TBuf>(p, plan, flags),
        CublasPlan::C64(_) => typed::<Complex<f64>, TA, TB, TC, TBuf>(p, plan, flags),
        CublasPlan::None
        | CublasPlan::F16(_)
        | CublasPlan::F16F32(_)
        | CublasPlan::BF16(_)
        | CublasPlan::BF16F32(_) => {
            Ok(Verdict::Declined(Refusal::Cannot("the typed gemm entries cover f32, f64 and complex only")))
        },
    }
}

/// Derive the arguments, decline on anything the runtime cannot serve, launch.
fn typed<T: CublasGemmScalar, TA, TB, TC, TBuf>(
    p: &Problem<'_, TA, TB, TC, TBuf>,
    plan: CublasPlan,
    flags: &CudaRuntimeFlags,
) -> Result<Verdict>
where
    TA: 'static,
    TB: 'static,
    TC: Copy + 'static,
    TBuf: 'static,
{
    let Some(u) = p.uniform::<T>() else {
        return Ok(Verdict::Declined(Refusal::Cannot("the operands and the output must share one dtype")));
    };
    let (Some(alpha), Some(beta)) = (scale::<T, TC>(p.alpha), scale::<T, TC>(p.beta)) else {
        return Ok(Verdict::Declined(Refusal::Cannot("the output type is not of the plan's family")));
    };
    let (alpha, beta) = (AlignedScale(alpha), AlignedScale(beta));
    let cc = p.device.compute_capability_f()?;
    let mode = plan.mode().expect("the plan carries its compute mode");
    with_gemm_call(&u, p, |blas, exec, args, ptrs| {
        let rt = Runtime { cc, version: symbols::cublas_version(blas.raw_handle()) };
        let controls = match controls(plan, flags, rt) {
            ClassicAsk::Run(controls) => controls,
            ClassicAsk::No(why) => return Ok(Verdict::Declined(Refusal::Cannot(why))),
        };
        // The readback slot is locked before the workspace and the handle (lock order: readback ->
        // workspace -> handle).
        let readback = if flags.verify_compute && controls.fixedpoint_emulated {
            Some(exec.lock_mantissa_readback()?)
        } else {
            None
        };
        // HIP: classic typed gemm leaves the workspace to hipBLAS (a user workspace can corrupt a
        // later GemmEx call).
        #[cfg(rstsr_hip)]
        let ws: ClassicWorkspace = ClassicWorkspace { buffer: None, bytes: 0, sizing: WorkspaceSizing::None };
        #[cfg(not(rstsr_hip))]
        let ws: ClassicWorkspace = match classic_workspace(exec, plan, flags)? {
            Ok(ws) => ws,
            Err(r) => return Ok(Verdict::Declined(r)),
        };
        let (ws_ptr, ws_guard) = match ws.buffer.as_ref() {
            Some(buffer) => {
                let (ptr, guard) = buffer.read_ptr_on(exec);
                (ptr as *mut core::ffi::c_void, Some(guard))
            },
            None => (core::ptr::null_mut(), None),
        };
        let scope = HandleComputeScope {
            math: controls.math,
            emulation_strategy: controls.emulation_strategy,
            fixedpoint_mantissa: controls.fixedpoint_mantissa,
            mantissa_count_ptr: readback.as_ref().map(|guard| guard.device_ptr_on()),
            workspace: if ws.bytes == 0 { None } else { Some((ws_ptr, ws.bytes)) },
        };
        // SAFETY: the pointers are the buffers' bases folded with the layouts' own offsets, and
        // `args` was derived from the same `geom` those offsets came from; the workspace guard
        // keeps the scratch buffer alive past the enqueue.
        let outcome = unsafe { launch::<T>(blas, args, scope, &alpha.0, &beta.0, ptrs)? };
        drop(ws_guard);
        scope_verdict(outcome, ws.bytes, ws.sizing, readback, mode)
    })
}

/// Resolve (without launching or allocating) whether the classic entries can serve this problem.
pub(super) fn resolve(
    device: &DeviceCuda,
    geom: &GemmGeom,
    plan: CublasPlan,
    flags: &CudaRuntimeFlags,
) -> Result<Served<RunInfo>> {
    let mode = plan.mode().expect("the plan carries its compute mode");
    if !matches!(plan, CublasPlan::F32(_) | CublasPlan::F64(_) | CublasPlan::C32(_) | CublasPlan::C64(_)) {
        return Ok(Err(Refusal::Cannot("the typed gemm entries cover f32, f64 and complex only")));
    }
    if cublas_args::args(geom).is_none() {
        return Ok(Err(Refusal::Cannot(
            "no column-major expression (stepped or reversed layout, no unit-stride operand axis, \
             non-affine batch, or a dimension over i32)",
        )));
    }
    let Some(blas) = device.stream().cublas() else {
        return Ok(Err(Refusal::NoCublas));
    };
    let rt = Runtime { cc: device.compute_capability_f()?, version: symbols::cublas_version(blas.raw_handle()) };
    if let ClassicAsk::No(why) = controls(plan, flags, rt) {
        return Ok(Err(Refusal::Cannot(why)));
    }
    #[cfg(not(rstsr_hip))]
    let emulated_policy = matches!(mode.policy, ComputePolicy::Emulated | ComputePolicy::Performant);
    #[cfg(rstsr_hip)]
    let (bytes, sizing) = (0, WorkspaceSizing::None);
    #[cfg(not(rstsr_hip))]
    let (bytes, sizing) = classic_workspace_plan(flags.workspace_policy, emulated_policy);
    if mode.policy == ComputePolicy::Emulated && bytes == 0 {
        return Ok(Err(Refusal::Cannot(
            "emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes",
        )));
    }
    Ok(Ok(RunInfo { workspace_bytes: bytes, workspace_sizing: sizing, verified: None }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(rstsr_hip))]
    use crate::cublas_wrap::MathMode;

    fn rt(cc: (i32, i32), version: Option<i32>) -> Runtime {
        Runtime { cc, version }
    }

    /// `Emulated` on an `f32` output is the documented BF16x9 hardware only: a Blackwell device
    /// with a 12.9-or-newer library. Anything else is a refusal, never a silent native product.
    #[test]
    fn emulated_32f_needs_blackwell() {
        let flags = CudaRuntimeFlags::default();
        let plan = CublasPlan::F32(ComputeMode::emulated());
        #[cfg(rstsr_hip)]
        {
            assert!(matches!(
                controls(plan, &flags, rt((12, 0), Some(130_800))),
                ClassicAsk::No(why) if why.contains("emulation controls")
            ));
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            assert!(matches!(
                controls(plan, &flags, rt((12, 0), Some(130_800))),
                ClassicAsk::No(why) if why.contains("10.0")
            ));
            assert!(matches!(controls(plan, &flags, rt((10, 0), Some(120_800))), ClassicAsk::No(_)));
        }
    }

    /// `Emulated` on a 64-bit output needs compute capability 8.x or newer and a 13.0-or-newer
    /// library.
    #[test]
    fn emulated_64f_needs_sm80_and_13_0() {
        let flags = CudaRuntimeFlags::default();
        // the version gate is observable only when the loaded library exports the emulation
        // entries; without them every synthetic runtime refuses
        let capable = symbols::has_emulation_strategy() && symbols::has_math_mode();
        for plan in [CublasPlan::F64(ComputeMode::emulated()), CublasPlan::C64(ComputeMode::emulated())] {
            assert!(matches!(controls(plan, &flags, rt((7, 5), Some(130_800))), ClassicAsk::No(_)));
            assert!(matches!(controls(plan, &flags, rt((8, 0), Some(120_900))), ClassicAsk::No(_)));
            if capable {
                assert!(matches!(controls(plan, &flags, rt((9, 0), Some(130_800))), ClassicAsk::Run(_)));
            } else {
                assert!(matches!(controls(plan, &flags, rt((9, 0), Some(130_800))), ClassicAsk::No(_)));
            }
        }
    }

    /// `Performant` accepts non-emulation arithmetic, so it never declines on an available plan.
    #[test]
    fn performant_never_declines() {
        let flags = CudaRuntimeFlags::default();
        for plan in [
            CublasPlan::F32(ComputeMode::new(ComputePolicy::Performant)),
            CublasPlan::F64(ComputeMode::new(ComputePolicy::Performant)),
            CublasPlan::C32(ComputeMode::new(ComputePolicy::Performant)),
            CublasPlan::C64(ComputeMode::new(ComputePolicy::Performant)),
        ] {
            assert!(matches!(controls(plan, &flags, rt((12, 0), None)), ClassicAsk::Run(_)));
        }
    }

    /// A math-mode policy reflects the loaded library: applied when it exports the entry, refused
    /// otherwise.
    #[test]
    fn math_mode_policies_follow_the_loaded_library() {
        let flags = CudaRuntimeFlags::default();
        for plan in [CublasPlan::F32(ComputeMode::pedantic()), CublasPlan::F64(ComputeMode::pedantic())] {
            let ask = controls(plan, &flags, rt((12, 0), Some(130_800)));
            assert_eq!(matches!(ask, ClassicAsk::Run(_)), symbols::has_math_mode());
        }
        let tf32 = CublasPlan::F32(ComputeMode::new(ComputePolicy::Reduced(Reduction::Tf32)));
        let ask = controls(tf32, &flags, rt((12, 0), Some(130_800)));
        #[cfg(rstsr_hip)]
        {
            let ClassicAsk::No(why) = ask else { panic!("hipBLAS Reduced must be refused") };
            assert!(why.contains("reduced-precision"), "{why}");
        }
        #[cfg(not(rstsr_hip))]
        match ask {
            ClassicAsk::Run(controls) => assert_eq!(controls.math, Some(MathMode::Tf32TensorOp.raw())),
            ClassicAsk::No(why) => assert!(!symbols::has_math_mode(), "{why}"),
        }
    }

    /// The typed complex entry runs `Reduced(Tf32)` through the TF32 math mode, when the library
    /// exports it.
    #[test]
    fn c32_tf32_runs_through_the_math_mode() {
        let flags = CudaRuntimeFlags::default();
        let plan = CublasPlan::C32(ComputeMode::reduced(Reduction::Tf32));
        let ask = controls(plan, &flags, rt((12, 0), Some(130_800)));
        #[cfg(rstsr_hip)]
        {
            let ClassicAsk::No(why) = ask else { panic!("hipBLAS Reduced must be refused") };
            assert!(why.contains("reduced-precision"), "{why}");
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            match ask {
                ClassicAsk::Run(c) => {
                    assert!(symbols::has_math_mode());
                    assert_eq!(c.math, Some(MathMode::Tf32TensorOp.raw()));
                    assert_eq!(c.emulation_strategy, None);
                },
                ClassicAsk::No(why) => assert!(!symbols::has_math_mode(), "{why}"),
            }
        }
    }

    /// No `bf16` input conversion and no 16-bit accumulation are expressed by a handle math mode.
    #[test]
    fn unsupported_32f_policies_are_declined() {
        let flags = CudaRuntimeFlags::default();
        for policy in [ComputePolicy::Reduced(Reduction::Bf16), ComputePolicy::Reduced(Reduction::Acc16F)] {
            let ask = controls(CublasPlan::F32(ComputeMode::new(policy)), &flags, rt((12, 0), Some(130_800)));
            assert!(matches!(ask, ClassicAsk::No(_)), "{policy:?}");
        }
    }

    /// The typed entries do not cover a half output.
    #[test]
    fn half_outputs_are_declined() {
        let flags = CudaRuntimeFlags::default();
        for plan in [CublasPlan::F16(ComputeMode::effective()), CublasPlan::BF16(ComputeMode::effective())] {
            assert!(matches!(controls(plan, &flags, rt((12, 0), Some(130_800))), ClassicAsk::No(_)));
        }
    }
}
