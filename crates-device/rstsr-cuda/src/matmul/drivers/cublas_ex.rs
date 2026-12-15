//! The `cublasGemmEx` driver: `cublasGemmEx` / `cublasGemmStridedBatchedEx`.
//!
//! The same column-major mapping as the classic entries (it shares [`cublas::with_gemm_call`]),
//! with the compute type as an argument instead of a handle math mode, so no math mode is touched.
//! The storage type of all three matrices and the type of `alpha`/`beta` is the output type
//! (`CUDA_R_32F` for the 32F family, `CUDA_R_64F` for the 64F family).
//!
//! The entries are called through the runtime probe ([`crate::cublas_wrap::symbols`]), with the
//! compute type as the ABI-stable header number: a build pinned to an older CUDA still compiles,
//! and the loaded library decides whether it can run the number.
//!
//! The emulation controls (strategy, fixed-point mantissa) are handle state, set and restored
//! around the call by [`crate::cublas_wrap::with_compute_scope`].

use crate::dtype::CudaDType;
use core::ffi::c_void;
use cudarc::cublas::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

#[cfg(not(rstsr_hip))]
use super::cublas::{classic_workspace, classic_workspace_plan};
use super::cublas::{scope_verdict, with_gemm_call, ClassicWorkspace, Runtime, Served};
use super::{scale, AlignedScale, CublasGemmTypes, CublasPlan, Problem, Refusal, RunInfo, Verdict};
use crate::compute_mode::ComputePolicy;
use crate::cublas_wrap::{symbols, with_compute_scope, HandleComputeScope};
use crate::flags::CudaRuntimeFlags;
use crate::matmul::cublas_args::{self, CublasArgs};
use crate::matmul::geom::GemmGeom;
use crate::prelude_dev::*;

/// The Rust type of `alpha`/`beta` for a family of storage types.
pub(crate) trait ExScalar: CudaDType {
    /// The `cudaDataType_t` of the scales, hence of the matmul descriptor.
    const SCALE: sys::cudaDataType_t;
}

/// The `gemm` call proper, on a handle whose lock is held.
///
/// # Safety
/// `ptrs` must be valid for `args`' extents on the handle's stream; the handle's lock must be
/// held.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_ex_unchecked<T: ExScalar>(
    handle: sys::cublasHandle_t,
    a: &CublasArgs,
    st: CublasGemmTypes,
    compute: u32,
    alpha: &T,
    beta: &T,
    ptrs: [u64; 3],
) -> sys::cublasStatus_t {
    let [ptr_a, ptr_b, ptr_c] = ptrs;
    let (stride_a, stride_b, stride_c) = cublas_args::batch_strides(a);
    let op = |t: bool| if t { sys::cublasOperation_t::CUBLAS_OP_T } else { sys::cublasOperation_t::CUBLAS_OP_N };
    // slot A holds `geom.b`, slot B holds `geom.a`; the strides follow the buffer.
    let (a_ptr, b_ptr) = (ptr_b as *const c_void, ptr_a as *const c_void);
    let c_ptr = ptr_c as *mut c_void;
    let (alpha, beta) = (alpha as *const T as *const c_void, beta as *const T as *const c_void);
    let algo = symbols::CUBLAS_GEMM_DEFAULT;
    unsafe {
        if a.batch > 1 {
            let Some(gemm) = symbols::gemm_strided_batched_ex() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED;
            };
            gemm(
                handle,
                op(a.transa),
                op(a.transb),
                a.mo,
                a.no,
                a.ko,
                alpha,
                a_ptr,
                st.a,
                a.lda,
                stride_a,
                b_ptr,
                st.b,
                a.ldb,
                stride_b,
                beta,
                c_ptr,
                st.c,
                a.ldc,
                stride_c,
                a.batch,
                compute,
                algo,
            )
        } else {
            let Some(gemm) = symbols::gemm_ex() else {
                return sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED;
            };
            gemm(
                handle,
                op(a.transa),
                op(a.transb),
                a.mo,
                a.no,
                a.ko,
                alpha,
                a_ptr,
                st.a,
                a.lda,
                b_ptr,
                st.b,
                a.ldb,
                beta,
                c_ptr,
                st.c,
                a.ldc,
                compute,
                algo,
            )
        }
    }
}

macro_rules! impl_ex_scalar {
    ($t:ty, $data:ident) => {
        impl ExScalar for $t {
            const SCALE: sys::cudaDataType_t = sys::cudaDataType_t::$data;
        }
    };
}

impl_ex_scalar!(f32, CUDA_R_32F);
impl_ex_scalar!(f64, CUDA_R_64F);
impl_ex_scalar!(half::f16, CUDA_R_16F);
impl_ex_scalar!(num::Complex<f32>, CUDA_C_32F);
impl_ex_scalar!(num::Complex<f64>, CUDA_C_64F);

/// The `cublasGemmEx` argument state of one plan.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ExControls {
    /// The compute type, as the ABI-stable header number.
    pub compute: u32,
    /// Emulation strategy (raw `cublasEmulationStrategy_t`).
    pub emulation_strategy: Option<u32>,
    /// Fixed-point mantissa control.
    pub fixedpoint_mantissa: Option<Option<u32>>,
    /// Whether a fixed-point emulated product runs, so the mantissa readback is meaningful.
    pub fixedpoint_emulated: bool,
}

/// What the `cublasGemmEx` driver does with a plan.
#[derive(Clone, Copy, Debug)]
pub(super) enum ExAsk {
    /// Run with these controls.
    Run(ExControls),
    /// Decline, for this reason.
    No(&'static str),
}

/// The controls of `plan`, from the loaded library and the device's capability.
pub(super) fn controls(plan: CublasPlan, flags: &CudaRuntimeFlags, rt: Runtime) -> ExAsk {
    let Some(mode) = plan.mode() else {
        return ExAsk::No(crate::backend::NO_GEMM_PROBLEM);
    };
    #[cfg(rstsr_hip)]
    {
        let _ = (flags, rt);
        return match mode.policy {
            ComputePolicy::Effective | ComputePolicy::Pedantic | ComputePolicy::Performant => match plan.compute() {
                Ok(compute) => ExAsk::Run(ExControls { compute, ..Default::default() }),
                Err(why) => ExAsk::No(why),
            },
            ComputePolicy::Reduced(_) => {
                ExAsk::No("hipBLAS initial support declines reduced-precision compute policies")
            },
            ComputePolicy::Emulated => ExAsk::No("hipBLAS has no floating-point emulation controls"),
        };
    }
    #[cfg(not(rstsr_hip))]
    {
        let Ok(plain) = plan.compute() else {
            return ExAsk::No(crate::backend::NO_GEMM_COMPUTE);
        };
        let no_workspace = classic_workspace_plan(flags.workspace_policy, true).0 == 0;
        match mode.policy {
            ComputePolicy::Effective | ComputePolicy::Pedantic | ComputePolicy::Reduced(_) => {
                ExAsk::Run(ExControls { compute: plain, ..Default::default() })
            },
            ComputePolicy::Emulated => match plan {
                CublasPlan::F64(_) | CublasPlan::C64(_) => {
                    if let Err(why) = crate::compute_mode::cc_serves_fixedpoint(rt.cc) {
                        return ExAsk::No(why);
                    }
                    if !symbols::at_least(rt.version, symbols::CUBLAS_VERSION_FIXEDPOINT) {
                        return ExAsk::No(
                            "the loaded libcublas has no fixed-point FP64 emulation (13.0 or newer needed)",
                        );
                    }
                    if !symbols::has_emulation_strategy() {
                        return ExAsk::No("the loaded libcublas does not export cublasSetEmulationStrategy");
                    }
                    if mode.precision.is_some() && !symbols::has_fixedpoint_mantissa_control() {
                        return ExAsk::No(
                            "the loaded libcublas has no fixed-point mantissa control (13.0 or newer needed)",
                        );
                    }
                    if flags.verify_compute && !symbols::has_fixedpoint_mantissa_pointer() {
                        return ExAsk::No("the loaded libcublas cannot read the retained mantissa bit count back");
                    }
                    if no_workspace {
                        return ExAsk::No(
                            "emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes",
                        );
                    }
                    ExAsk::Run(ExControls {
                        compute: symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                        emulation_strategy: Some(symbols::STRATEGY_EAGER),
                        fixedpoint_mantissa: fixedpoint_control(mode),
                        fixedpoint_emulated: true,
                    })
                },
                CublasPlan::F32(_) => {
                    if let Err(why) = crate::compute_mode::cc_serves_bf16x9(rt.cc) {
                        return ExAsk::No(why);
                    }
                    if !symbols::at_least(rt.version, symbols::CUBLAS_VERSION_BF16X9) {
                        return ExAsk::No("the loaded libcublas has no BF16x9 emulation (12.9 or newer needed)");
                    }
                    if !symbols::has_emulation_strategy() {
                        return ExAsk::No("the loaded libcublas does not export cublasSetEmulationStrategy");
                    }
                    if no_workspace {
                        return ExAsk::No(
                            "emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes",
                        );
                    }
                    ExAsk::Run(ExControls {
                        compute: symbols::CUBLAS_COMPUTE_32F_EMULATED_16BFX9,
                        emulation_strategy: Some(symbols::STRATEGY_EAGER),
                        ..Default::default()
                    })
                },
                _ => ExAsk::No("floating-point emulation is not available for this type triple"),
            },
            ComputePolicy::Performant => match plan {
                CublasPlan::F64(_) | CublasPlan::C64(_)
                    if symbols::at_least(rt.version, symbols::CUBLAS_VERSION_FIXEDPOINT)
                        && symbols::has_emulation_strategy() =>
                {
                    ExAsk::Run(ExControls {
                        compute: symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                        emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                        fixedpoint_mantissa: if symbols::has_fixedpoint_mantissa_control() { Some(None) } else { None },
                        fixedpoint_emulated: true,
                    })
                },
                CublasPlan::F32(_)
                    if symbols::at_least(rt.version, symbols::CUBLAS_VERSION_BF16X9)
                        && symbols::has_emulation_strategy() =>
                {
                    ExAsk::Run(ExControls {
                        compute: symbols::CUBLAS_COMPUTE_32F_EMULATED_16BFX9,
                        emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                        ..Default::default()
                    })
                },
                // a non-emulation product is acceptable for `Performant`
                _ => ExAsk::Run(ExControls { compute: plain, ..Default::default() }),
            },
        }
    }
}

/// `FIXED(bits)` when a fixed count was asked for, else `DYNAMIC`, when the library has the
/// control.
#[cfg(not(rstsr_hip))]
fn fixedpoint_control(mode: crate::compute_mode::ComputeMode) -> Option<Option<u32>> {
    match mode.precision {
        Some(bits) => Some(Some(bits.bits())),
        None => symbols::has_fixedpoint_mantissa_control().then_some(None),
    }
}

/// One attempt of the `cublasGemmEx` driver: the scale type and the storage types follow the
/// plan, and the buffers are re-typed accordingly.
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
    if plan.gemm_types().is_none() {
        return Ok(Verdict::Declined(Refusal::Cannot("no cuBLAS problem for this type triple")));
    }
    if let Err(why) = plan.compute() {
        return Ok(Verdict::Declined(Refusal::Cannot(why)));
    }
    /// `typed` with the plan's scale type `S` and storage types `A`, `B`, `C`.
    macro_rules! serve {
        ($s:ty, $a:ty, $b:ty, $c:ty) => {
            typed::<$s, $a, $b, $c, TA, TB, TC, TBuf>(p, plan, flags)
        };
    }
    match plan {
        CublasPlan::F32(_) => serve!(f32, f32, f32, f32),
        CublasPlan::F64(_) => serve!(f64, f64, f64, f64),
        CublasPlan::C32(_) => serve!(num::Complex<f32>, num::Complex<f32>, num::Complex<f32>, num::Complex<f32>),
        CublasPlan::C64(_) => serve!(num::Complex<f64>, num::Complex<f64>, num::Complex<f64>, num::Complex<f64>),
        // 16-bit accumulation takes half scales
        CublasPlan::F16(_) if plan.half_scales() => serve!(half::f16, half::f16, half::f16, half::f16),
        CublasPlan::F16(_) => serve!(f32, half::f16, half::f16, half::f16),
        CublasPlan::F16F32(_) => serve!(f32, half::f16, half::f16, f32),
        CublasPlan::BF16(_) => serve!(f32, half::bf16, half::bf16, half::bf16),
        CublasPlan::BF16F32(_) => serve!(f32, half::bf16, half::bf16, f32),
        CublasPlan::None => unreachable!("declined above"),
    }
}

/// Derive the arguments, decline on anything the runtime cannot serve, launch.
fn typed<S: ExScalar, A, B, C, TA, TB, TC, TBuf>(
    p: &Problem<'_, TA, TB, TC, TBuf>,
    plan: CublasPlan,
    flags: &CudaRuntimeFlags,
) -> Result<Verdict>
where
    A: 'static,
    B: 'static,
    C: 'static,
    TA: 'static,
    TB: 'static,
    TC: Copy + 'static,
    TBuf: 'static,
{
    let Some(u) = p.retyped::<A, B, C>() else {
        return Ok(Verdict::Declined(Refusal::Cannot("the buffers are not of the plan's storage types")));
    };
    let (Some(alpha), Some(beta)) = (scale::<S, TC>(p.alpha), scale::<S, TC>(p.beta)) else {
        return Ok(Verdict::Declined(Refusal::Cannot("the output type is not of the plan's family")));
    };
    let Some(st) = plan.gemm_types() else {
        return Ok(Verdict::Declined(Refusal::Cannot("no cuBLAS problem for this type triple")));
    };
    let cc = p.device.compute_capability_f()?;
    let mode = plan.mode().expect("the plan carries its compute mode");
    with_gemm_call(&u, p, |blas, exec, args, ptrs| {
        let rt = Runtime { cc, version: symbols::cublas_version(blas.raw_handle()) };
        let controls = match controls(plan, flags, rt) {
            ExAsk::No(why) => return Ok(Verdict::Declined(Refusal::Cannot(why))),
            ExAsk::Run(controls) => controls,
        };
        // The readback slot is locked before the workspace and the handle (lock order: readback ->
        // workspace -> handle).
        let readback =
            if flags.verify_compute && controls.fixedpoint_emulated && symbols::has_fixedpoint_mantissa_pointer() {
                Some(exec.lock_mantissa_readback()?)
            } else {
                None
            };
        // HIP: hipBLAS gemm_ex with a user workspace can drop the last K term after an earlier 1D
        // call; leave gemm_ex on hipBLAS-managed memory.
        #[cfg(rstsr_hip)]
        let ws: Served<ClassicWorkspace> =
            Ok(ClassicWorkspace { buffer: None, bytes: 0, sizing: WorkspaceSizing::None });
        #[cfg(not(rstsr_hip))]
        let ws: Served<ClassicWorkspace> = classic_workspace(exec, plan, flags)?;
        let ws = match ws {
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
        let (alpha, beta) = (AlignedScale(alpha), AlignedScale(beta));
        let scope = HandleComputeScope {
            // the compute type is an argument here: no math mode
            math: None,
            emulation_strategy: controls.emulation_strategy,
            fixedpoint_mantissa: controls.fixedpoint_mantissa,
            mantissa_count_ptr: readback.as_ref().map(|guard| guard.device_ptr_on()),
            workspace: if ws.bytes == 0 { None } else { Some((ws_ptr, ws.bytes)) },
        };
        // SAFETY: the pointers are the buffers' bases folded with the layouts' own offsets, and
        // `args` was derived from the same `geom` those offsets came from; the workspace guard
        // keeps the scratch buffer alive past the enqueue.
        let outcome = with_compute_scope(blas, scope, |h| unsafe {
            gemm_ex_unchecked::<S>(h, args, st, controls.compute, &alpha.0, &beta.0, ptrs)
        })?;
        drop(ws_guard);
        scope_verdict(outcome, ws.bytes, ws.sizing, readback, mode)
    })
}

/// Resolve (without launching or allocating) whether `cublasGemmEx` can serve this problem.
pub(super) fn resolve(
    device: &DeviceCuda,
    geom: &GemmGeom,
    plan: CublasPlan,
    flags: &CudaRuntimeFlags,
) -> Result<Served<RunInfo>> {
    let mode = plan.mode().expect("the plan carries its compute mode");
    if plan.gemm_types().is_none() {
        return Ok(Err(Refusal::Cannot("no cuBLAS problem for this type triple")));
    }
    if plan.compute().is_err() {
        return Ok(Err(Refusal::Cannot("no cuBLAS compute type for this type triple")));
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
    if let ExAsk::No(why) = controls(plan, flags, rt) {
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
    use crate::compute_mode::ComputeMode;

    fn rt(cc: (i32, i32), version: Option<i32>) -> Runtime {
        Runtime { cc, version }
    }

    /// The compute type of a non-emulated plan is the one the plan names, with no strategy.
    #[test]
    fn plain_policies_have_no_emulation_controls() {
        let flags = CudaRuntimeFlags::default();
        for plan in [
            CublasPlan::F32(ComputeMode::effective()),
            CublasPlan::F32(ComputeMode::pedantic()),
            CublasPlan::F64(ComputeMode::pedantic()),
            CublasPlan::F16(ComputeMode::effective()),
            CublasPlan::BF16F32(ComputeMode::effective()),
        ] {
            let ExAsk::Run(controls) = controls(plan, &flags, rt((12, 0), Some(130_800))) else {
                panic!("{plan:?} should run");
            };
            assert_eq!(controls.emulation_strategy, None, "{plan:?}");
            assert_eq!(controls.compute, plan.compute().unwrap(), "{plan:?}");
        }
    }

    /// `Emulated` on `f32` is declined off the documented BF16x9 hardware, before anything runs.
    #[test]
    fn emulated_32f_needs_blackwell() {
        let flags = CudaRuntimeFlags::default();
        let plan = CublasPlan::F32(ComputeMode::emulated());
        assert!(matches!(controls(plan, &flags, rt((12, 0), Some(130_800))), ExAsk::No(_)));
    }

    /// `Emulated` on the 64-bit family names the emulated compute type and the eager strategy.
    #[test]
    fn emulated_64f_sets_the_emulated_compute_type() {
        let flags = CudaRuntimeFlags::default();
        // a library without the emulation entries can only refuse
        let capable = symbols::has_emulation_strategy();
        for plan in [CublasPlan::F64(ComputeMode::emulated()), CublasPlan::C64(ComputeMode::emulated())] {
            let ExAsk::Run(controls) = controls(plan, &flags, rt((12, 0), Some(130_800))) else {
                assert!(!capable, "{plan:?} should run on this library");
                continue;
            };
            assert_eq!(controls.compute, symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT);
            assert_eq!(controls.emulation_strategy, Some(symbols::STRATEGY_EAGER));
            assert!(controls.fixedpoint_emulated);
        }
    }

    /// `Performant` accepts non-emulation arithmetic and never declines an available plan.
    #[test]
    fn performant_never_declines() {
        let flags = CudaRuntimeFlags::default();
        for plan in [
            CublasPlan::F32(ComputeMode::new(ComputePolicy::Performant)),
            CublasPlan::F64(ComputeMode::new(ComputePolicy::Performant)),
            CublasPlan::C32(ComputeMode::new(ComputePolicy::Performant)),
            CublasPlan::C64(ComputeMode::new(ComputePolicy::Performant)),
        ] {
            assert!(matches!(controls(plan, &flags, rt((12, 0), None)), ExAsk::Run(_)));
        }
    }
}
