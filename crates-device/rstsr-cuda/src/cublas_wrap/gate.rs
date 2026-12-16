//! The shared cuBLAS capability gate: one source of truth for the vendor capability checks, the
//! handle controls, the workspace acquisition and the mantissa-readback verification of the
//! handle-controlled entry families (classic GEMM and the typed BLAS-3 entries).

use crate::backend::BACKEND_LOWER as backend;
use std::sync::Arc;

use super::symbols;
use super::MathMode;
#[cfg_attr(rstsr_hip, allow(unused_imports))]
use crate::compute_mode::{
    is_oom, shrink_ladder, workspace_oom_error, ComputeMode, ComputePolicy, OutputType, Reduction, WorkspaceOom,
    WorkspacePolicy, WorkspaceSizing, MODEST_GEMM_WORKSPACE_BYTES,
};
use crate::flags::CudaRuntimeFlags;
use crate::prelude_dev::*;

/// The device and loaded-library facts a runtime capability check needs.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) struct CublasRuntime {
    /// Compute capability, `(major, minor)`.
    pub cc: (i32, i32),
    /// `cublasGetVersion_v2` of the loaded library, or `None` when it cannot be read.
    pub version: Option<i32>,
}

/// The handle state the gated entries need for one attempt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClassicControls {
    /// Handle math mode (raw `cublasMath_t`).
    pub math: Option<u32>,
    /// Emulation strategy (raw `cublasEmulationStrategy_t`).
    pub emulation_strategy: Option<u32>,
    /// Fixed-point mantissa control: `Some(Some(bits))` is `FIXED`, `Some(None)` is `DYNAMIC`.
    pub fixedpoint_mantissa: Option<Option<u32>>,
    /// Whether a fixed-point emulated product runs, so the mantissa readback is meaningful.
    pub fixedpoint_emulated: bool,
}

/// What a gated entry family does with one rule.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ClassicAsk {
    /// Run with these controls.
    Run(ClassicControls),
    /// Decline, for this reason.
    No(&'static str),
}

/// Whether the typed complex entry (`cublasZgemm`) emulates the fixed-point math mode.
///
/// Measured on this toolkit: it does. Keeping the answer here (rather than assuming it) is what
/// makes the complex route a decision with a reason.
#[cfg(not(rstsr_hip))]
pub(crate) const C64_EMULATES_FIXEDPOINT: bool = true;

/// Whether the loaded library can run BF16x9 `f32` emulation: Blackwell hardware with a
/// 12.9-or-newer libcublas exporting the emulation and math-mode entries.
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) fn check_bf16x9_capability(rt: CublasRuntime) -> core::result::Result<(), &'static str> {
    #[cfg(rstsr_hip)]
    {
        let _ = rt;
        Err("hipBLAS has no BF16x9 emulation controls")
    }
    #[cfg(not(rstsr_hip))]
    {
        crate::compute_mode::cc_serves_bf16x9(rt.cc)?;
        if !symbols::at_least(rt.version, symbols::CUBLAS_VERSION_BF16X9) {
            return Err("the loaded libcublas has no BF16x9 emulation (12.9 or newer needed)");
        }
        if !symbols::has_emulation_strategy() {
            return Err("the loaded libcublas does not export cublasSetEmulationStrategy");
        }
        if !symbols::has_math_mode() {
            return Err("the loaded libcublas does not export cublasSetMathMode");
        }
        Ok(())
    }
}

/// Whether the loaded library can run fixed-point `f64` emulation: compute capability 8.0 or
/// newer with a 13.0-or-newer libcublas exporting the emulation and math-mode entries.
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) fn check_fixedpoint_capability(rt: CublasRuntime) -> core::result::Result<(), &'static str> {
    #[cfg(rstsr_hip)]
    {
        let _ = rt;
        Err("hipBLAS has no fixed-point FP64 emulation controls")
    }
    #[cfg(not(rstsr_hip))]
    {
        crate::compute_mode::cc_serves_fixedpoint(rt.cc)?;
        if !symbols::at_least(rt.version, symbols::CUBLAS_VERSION_FIXEDPOINT) {
            return Err("the loaded libcublas has no fixed-point FP64 emulation (13.0 or newer needed)");
        }
        if !symbols::has_emulation_strategy() {
            return Err("the loaded libcublas does not export cublasSetEmulationStrategy");
        }
        if !symbols::has_math_mode() {
            return Err("the loaded libcublas does not export cublasSetMathMode");
        }
        Ok(())
    }
}

/// `FIXED(bits)` when a fixed count was asked for, else `DYNAMIC`, when the library has the
/// control.
#[cfg(not(rstsr_hip))]
pub(crate) fn fixedpoint_control(mode: ComputeMode) -> Option<Option<u32>> {
    match mode.precision {
        Some(bits) => Some(Some(bits.bits())),
        None => symbols::has_fixedpoint_mantissa_control().then_some(None),
    }
}

fn math_only(mode: MathMode) -> ClassicAsk {
    if !symbols::has_math_mode() {
        return ClassicAsk::No(crate::backend::NO_BLAS_SET_MATH_MODE);
    }
    ClassicAsk::Run(ClassicControls { math: Some(mode.raw()), ..Default::default() })
}

/// The controls of one classic-GEMM rule, from the loaded library and the device's capability.
///
/// An arithmetic policy the loaded library cannot honour is a refusal for `Emulated` (the rule
/// must not run native arithmetic silently); `Performant` is procedural, so it falls back to
/// plain arithmetic when emulation is unavailable.
pub(crate) fn classic_gemm_controls(
    output: OutputType,
    mode: ComputeMode,
    flags: &CudaRuntimeFlags,
    rt: CublasRuntime,
) -> ClassicAsk {
    #[cfg(rstsr_hip)]
    {
        let _ = (flags, rt);
        if matches!(output, OutputType::F16 | OutputType::BF16) {
            return ClassicAsk::No("the typed gemm entries cover f32, f64 and complex only");
        }
        return match mode.policy {
            ComputePolicy::Effective => ClassicAsk::Run(ClassicControls::default()),
            ComputePolicy::Pedantic => math_only(MathMode::Pedantic),
            ComputePolicy::Performant => ClassicAsk::Run(ClassicControls::default()),
            ComputePolicy::Reduced(_) => {
                ClassicAsk::No("hipBLAS initial support declines reduced-precision compute policies")
            },
            ComputePolicy::Emulated => ClassicAsk::No("hipBLAS has no floating-point emulation controls"),
        };
    }
    #[cfg(not(rstsr_hip))]
    {
        let no_workspace = classic_workspace_plan(flags.workspace_policy, true).0 == 0;
        match output {
            OutputType::F32 => gemm_controls_32f(mode, true, rt, no_workspace),
            OutputType::C32 => gemm_controls_32f(mode, false, rt, no_workspace),
            OutputType::F64 => gemm_controls_64f(mode, flags, rt, false, no_workspace),
            OutputType::C64 => gemm_controls_64f(mode, flags, rt, true, no_workspace),
            OutputType::F16 | OutputType::BF16 => {
                ClassicAsk::No("the typed gemm entries cover f32, f64 and complex only")
            },
        }
    }
}

#[cfg(not(rstsr_hip))]
fn gemm_controls_32f(mode: ComputeMode, bf16x9: bool, rt: CublasRuntime, no_workspace: bool) -> ClassicAsk {
    match mode.policy {
        ComputePolicy::Effective => ClassicAsk::Run(ClassicControls::default()),
        ComputePolicy::Pedantic => math_only(MathMode::Pedantic),
        ComputePolicy::Reduced(Reduction::Tf32) => math_only(MathMode::Tf32TensorOp),
        ComputePolicy::Reduced(Reduction::Fp16) => {
            if bf16x9 {
                math_only(MathMode::TensorOp)
            } else {
                ClassicAsk::No("FP16 down-conversion applies to an f32 output only")
            }
        },
        ComputePolicy::Reduced(Reduction::Bf16) => {
            ClassicAsk::No("no math mode of the classic entries converts the inputs to bf16")
        },
        ComputePolicy::Reduced(Reduction::Acc16F) => {
            ClassicAsk::No("the typed gemm entries do not accumulate an f16 output in 16 bits")
        },
        ComputePolicy::Emulated => {
            if !bf16x9 {
                return ClassicAsk::No("BF16x9 emulation applies to an f32 output only");
            }
            if mode.precision.is_some() {
                return ClassicAsk::No("the BF16x9 emulation has no fixed mantissa control");
            }
            if let Err(why) = check_bf16x9_capability(rt) {
                return ClassicAsk::No(why);
            }
            if no_workspace {
                return ClassicAsk::No(
                    "emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes",
                );
            }
            ClassicAsk::Run(ClassicControls {
                math: Some(MathMode::Fp32EmulatedBf16x9.raw()),
                emulation_strategy: Some(symbols::STRATEGY_EAGER),
                ..Default::default()
            })
        },
        ComputePolicy::Performant => {
            let emulates = bf16x9 && check_bf16x9_capability(rt).is_ok();
            if emulates {
                ClassicAsk::Run(ClassicControls {
                    math: Some(MathMode::Fp32EmulatedBf16x9.raw()),
                    emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                    ..Default::default()
                })
            } else {
                // a non-emulation product is acceptable for `Performant`
                ClassicAsk::Run(ClassicControls::default())
            }
        },
    }
}

#[cfg(not(rstsr_hip))]
fn gemm_controls_64f(
    mode: ComputeMode,
    flags: &CudaRuntimeFlags,
    rt: CublasRuntime,
    complex: bool,
    no_workspace: bool,
) -> ClassicAsk {
    match mode.policy {
        ComputePolicy::Effective => ClassicAsk::Run(ClassicControls::default()),
        ComputePolicy::Pedantic => math_only(MathMode::Pedantic),
        ComputePolicy::Emulated => {
            if complex && !C64_EMULATES_FIXEDPOINT {
                return ClassicAsk::No("the typed complex entry does not emulate the fixed-point math mode");
            }
            if let Err(why) = check_fixedpoint_capability(rt) {
                return ClassicAsk::No(why);
            }
            if mode.precision.is_some() && !symbols::has_fixedpoint_mantissa_control() {
                return ClassicAsk::No(
                    "the loaded libcublas has no fixed-point mantissa control (13.0 or newer needed)",
                );
            }
            if flags.verify_compute && !symbols::has_fixedpoint_mantissa_pointer() {
                return ClassicAsk::No("the loaded libcublas cannot read the retained mantissa bit count back");
            }
            if no_workspace {
                return ClassicAsk::No(
                    "emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes",
                );
            }
            ClassicAsk::Run(ClassicControls {
                math: Some(MathMode::Fp64EmulatedFixedPoint.raw()),
                emulation_strategy: Some(symbols::STRATEGY_EAGER),
                fixedpoint_mantissa: fixedpoint_control(mode),
                fixedpoint_emulated: true,
            })
        },
        ComputePolicy::Performant => {
            let emulates = (!complex || C64_EMULATES_FIXEDPOINT) && check_fixedpoint_capability(rt).is_ok();
            if emulates {
                ClassicAsk::Run(ClassicControls {
                    math: Some(MathMode::Fp64EmulatedFixedPoint.raw()),
                    emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                    fixedpoint_mantissa: if symbols::has_fixedpoint_mantissa_control() { Some(None) } else { None },
                    fixedpoint_emulated: true,
                })
            } else {
                // a non-emulation product is acceptable for `Performant`
                ClassicAsk::Run(ClassicControls::default())
            }
        },
        _ => ClassicAsk::No("the classic entries do not apply this compute policy to a 64-bit output"),
    }
}

/// The controls of one typed-BLAS-3 rule (`trsm`, `trmm`, `symm`, ...), from the loaded library
/// and the device's capability.
///
/// These entries carry no per-call compute descriptor: their arithmetic is the handle math mode,
/// which the vendor engages per routine and per toolkit. An arithmetic policy whose outcome no
/// math mode names is a refusal, never a silent native product.
pub(crate) fn blas3_controls(
    output: OutputType,
    mode: ComputeMode,
    flags: &CudaRuntimeFlags,
    rt: CublasRuntime,
) -> ClassicAsk {
    #[cfg(rstsr_hip)]
    {
        let _ = (flags, rt);
        if matches!(output, OutputType::F16 | OutputType::BF16) {
            return ClassicAsk::No("typed BLAS-3 entries cover f32, f64, c32, and c64 only");
        }
        return match mode.policy {
            ComputePolicy::Effective => ClassicAsk::Run(ClassicControls::default()),
            ComputePolicy::Pedantic => math_only(MathMode::Pedantic),
            ComputePolicy::Performant => ClassicAsk::No(
                "hipBLAS has no emulation strategy; Performant does not fit the handle-mode BLAS-3 family",
            ),
            ComputePolicy::Reduced(_) => {
                ClassicAsk::No("hipBLAS initial support declines reduced-precision compute policies")
            },
            ComputePolicy::Emulated => ClassicAsk::No("hipBLAS has no floating-point emulation controls"),
        };
    }
    #[cfg(not(rstsr_hip))]
    {
        // the typed BLAS-3 entries cover the full-precision and complex outputs only
        if matches!(output, OutputType::F16 | OutputType::BF16) {
            return ClassicAsk::No("typed BLAS-3 entries cover f32, f64, c32, and c64 only");
        }
        match mode.policy {
            // `Effective` leaves vendor defaults alone; `Pedantic` takes the typed-call pedantic
            // mode
            ComputePolicy::Effective => ClassicAsk::Run(ClassicControls::default()),
            ComputePolicy::Pedantic => math_only(MathMode::Pedantic),
            ComputePolicy::Reduced(Reduction::Tf32) => match output {
                OutputType::F32 | OutputType::C32 => math_only(MathMode::Tf32TensorOp),
                OutputType::F64 | OutputType::C64 => {
                    ClassicAsk::No("TF32 reduced precision applies to f32 and c32 outputs only")
                },
                // unreachable through the output guard above, but the match stays exhaustive
                OutputType::F16 | OutputType::BF16 => {
                    ClassicAsk::No("typed BLAS-3 entries cover f32, f64, c32, and c64 only")
                },
            },
            ComputePolicy::Reduced(Reduction::Fp16 | Reduction::Bf16 | Reduction::Acc16F) => {
                ClassicAsk::No("no handle math mode of the typed BLAS-3 entries serves this reduction")
            },
            ComputePolicy::Emulated => match output {
                OutputType::F32 => {
                    if mode.precision.is_some() {
                        return ClassicAsk::No("the BF16x9 emulation has no fixed mantissa control");
                    }
                    if let Err(why) = check_bf16x9_capability(rt) {
                        return ClassicAsk::No(why);
                    }
                    if classic_workspace_plan(flags.workspace_policy, true).0 == 0 {
                        return ClassicAsk::No(
                            "emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes",
                        );
                    }
                    ClassicAsk::Run(ClassicControls {
                        math: Some(MathMode::Fp32EmulatedBf16x9.raw()),
                        emulation_strategy: Some(symbols::STRATEGY_EAGER),
                        ..Default::default()
                    })
                },
                OutputType::C32 => ClassicAsk::No("BF16x9 emulation applies to an f32 output only"),
                OutputType::F64 | OutputType::C64 => {
                    if let Err(why) = check_fixedpoint_capability(rt) {
                        return ClassicAsk::No(why);
                    }
                    if mode.precision.is_some() && !symbols::has_fixedpoint_mantissa_control() {
                        return ClassicAsk::No(
                            "the loaded libcublas has no fixed-point mantissa control (13.0 or newer needed)",
                        );
                    }
                    if flags.verify_compute && !symbols::has_fixedpoint_mantissa_pointer() {
                        return ClassicAsk::No("the loaded libcublas cannot read the retained mantissa bit count back");
                    }
                    if classic_workspace_plan(flags.workspace_policy, true).0 == 0 {
                        return ClassicAsk::No(
                            "emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes",
                        );
                    }
                    ClassicAsk::Run(ClassicControls {
                        math: Some(MathMode::Fp64EmulatedFixedPoint.raw()),
                        emulation_strategy: Some(symbols::STRATEGY_EAGER),
                        fixedpoint_mantissa: fixedpoint_control(mode),
                        fixedpoint_emulated: true,
                    })
                },
                OutputType::F16 | OutputType::BF16 => {
                    ClassicAsk::No("typed BLAS-3 entries cover f32, f64, c32, and c64 only")
                },
            },
            ComputePolicy::Performant => match output {
                OutputType::F32 => match check_bf16x9_capability(rt) {
                    Ok(()) => ClassicAsk::Run(ClassicControls {
                        math: Some(MathMode::Fp32EmulatedBf16x9.raw()),
                        emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                        ..Default::default()
                    }),
                    Err(why) => ClassicAsk::No(why),
                },
                OutputType::C32 => ClassicAsk::No("BF16x9 emulation applies to an f32 output only"),
                OutputType::F64 | OutputType::C64 => match check_fixedpoint_capability(rt) {
                    Ok(()) => ClassicAsk::Run(ClassicControls {
                        math: Some(MathMode::Fp64EmulatedFixedPoint.raw()),
                        emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                        fixedpoint_mantissa: if symbols::has_fixedpoint_mantissa_control() { Some(None) } else { None },
                        fixedpoint_emulated: false,
                    }),
                    Err(why) => ClassicAsk::No(why),
                },
                OutputType::F16 | OutputType::BF16 => {
                    ClassicAsk::No("typed BLAS-3 entries cover f32, f64, c32, and c64 only")
                },
            },
        }
    }
}

/// How the classic/`cublasGemmEx`/`?syrk` routes size their per-call workspace.
///
/// An emulated policy must provide a real workspace: the vendor emulation is budget-driven, so it
/// gets the whole cap. The other policies get the same modest tier the cuBLASLt route asks for; a
/// `0` cap provides nothing.
pub(crate) fn classic_workspace_plan(policy: WorkspacePolicy, emulated_policy: bool) -> (usize, WorkspaceSizing) {
    match policy {
        WorkspacePolicy::Auto { cap } => {
            if cap == 0 {
                (0, WorkspaceSizing::None)
            } else if emulated_policy {
                (cap, WorkspaceSizing::Cap)
            } else {
                (MODEST_GEMM_WORKSPACE_BYTES.min(cap), WorkspaceSizing::Modest)
            }
        },
        WorkspacePolicy::Fixed(bytes) => {
            (bytes, if bytes > 0 { WorkspaceSizing::Fixed } else { WorkspaceSizing::None })
        },
        WorkspacePolicy::None => (0, WorkspaceSizing::None),
    }
}

/// The workspace one gated attempt hands to the handle.
pub(crate) struct ClassicWorkspace {
    /// The buffer, or `None` when no workspace is provided.
    pub buffer: Option<Arc<CudaBuffer<u8>>>,
    /// The budget handed to the handle, in bytes.
    pub bytes: usize,
    /// How the budget was sized.
    pub sizing: WorkspaceSizing,
}

/// Acquire the workspace of one gated attempt under `policy`.
///
/// Retries on an allocation failure only, and only along the shrink ladder when the device asks
/// for it; a cuBLAS status error is never retried. An emulated policy with no workspace budget is
/// a refusal (the emulation was measured to run native arithmetic on a 0-byte workspace), never a
/// silent downgrade.
pub(crate) fn acquire_cublas_workspace(
    exec: &Arc<CudaStreamObj>,
    policy: ComputePolicy,
    flags: &CudaRuntimeFlags,
) -> Result<core::result::Result<ClassicWorkspace, &'static str>> {
    let emulated_policy = matches!(policy, ComputePolicy::Emulated | ComputePolicy::Performant);
    let (target, sizing) = classic_workspace_plan(flags.workspace_policy, emulated_policy);
    // `cublasGemmEx` with a 0-byte workspace was measured to run native arithmetic, not emulation
    if policy == ComputePolicy::Emulated && target == 0 {
        return Ok(Err("emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes"));
    }
    if target == 0 {
        return Ok(Ok(ClassicWorkspace { buffer: None, bytes: 0, sizing }));
    }
    let mut last = match exec.acquire_gemm_workspace(target, target, emulated_policy) {
        Ok(buffer) => return Ok(Ok(ClassicWorkspace { buffer, bytes: target, sizing })),
        Err(err) if is_oom(&err) => err,
        Err(err) => return Err(err),
    };
    let WorkspaceOom::Shrink { floor, steps } = flags.workspace_oom else {
        return Err(workspace_oom_error(target, flags.workspace_policy, flags.workspace_oom, last));
    };
    for budget in shrink_ladder(target, floor, steps) {
        // an emulated rule must never launch with an empty workspace
        if budget == 0 && policy == ComputePolicy::Emulated {
            continue;
        }
        match exec.acquire_gemm_workspace(budget, budget, false) {
            Ok(buffer) => return Ok(Ok(ClassicWorkspace { buffer, bytes: budget, sizing })),
            Err(err) if is_oom(&err) => last = err,
            Err(err) => return Err(err),
        }
    }
    Err(workspace_oom_error(target, flags.workspace_policy, flags.workspace_oom, last))
}

/// Check a verified emulated product's retained mantissa bit count against the rule.
///
/// `Emulated` requires the emulation to have run (a positive readback, not the sentinel) and, when
/// a fixed count was requested, exactly that count. `Performant` accepts a non-emulation product:
/// its readback is recorded when one ran and dropped otherwise.
pub(crate) fn verify_readback_for(op: &str, mode: ComputeMode, readback: i32) -> Result<Option<u32>> {
    match mode.policy {
        ComputePolicy::Emulated => {
            if readback == crate::stream::MANTISSA_SENTINEL || readback <= 0 {
                rstsr_raise!(
                    RuntimeError,
                    "{backend} {op}: fixed-point emulation did not run (the mantissa readback is {readback}; the \
                     emulation was asked for eagerly, but the launched product left the slot untouched)"
                )?;
            }
            if let Some(expected) = mode.precision {
                if readback as u32 != expected.bits() {
                    rstsr_raise!(
                        RuntimeError,
                        "{backend} {op}: fixed-point emulation retained {readback} mantissa bits, but {} were \
                         requested",
                        expected.bits()
                    )?;
                }
            }
            Ok(Some(readback as u32))
        },
        ComputePolicy::Performant => {
            if readback != crate::stream::MANTISSA_SENTINEL && readback > 0 {
                Ok(Some(readback as u32))
            } else {
                Ok(None)
            }
        },
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt(cc: (i32, i32), version: Option<i32>) -> CublasRuntime {
        CublasRuntime { cc, version }
    }

    fn flags() -> CudaRuntimeFlags {
        CudaRuntimeFlags::default()
    }

    fn flags_verify() -> CudaRuntimeFlags {
        CudaRuntimeFlags { verify_compute: true, ..Default::default() }
    }

    fn flags_no_ws() -> CudaRuntimeFlags {
        CudaRuntimeFlags { workspace_policy: WorkspacePolicy::None, ..Default::default() }
    }

    #[cfg(not(rstsr_hip))]
    fn math_of(ask: &ClassicAsk) -> Option<u32> {
        match ask {
            ClassicAsk::Run(c) => c.math,
            ClassicAsk::No(_) => None,
        }
    }

    /// Half outputs are refused under every policy: the typed BLAS-3 entries do not cover them.
    #[test]
    fn blas3_half_outputs_are_refused() {
        let f = flags();
        for policy in [
            ComputePolicy::Effective,
            ComputePolicy::Performant,
            ComputePolicy::Pedantic,
            ComputePolicy::Reduced(Reduction::Tf32),
            ComputePolicy::Emulated,
        ] {
            for output in [OutputType::F16, OutputType::BF16] {
                let ask = blas3_controls(output, ComputeMode::new(policy), &f, rt((10, 0), Some(130_800)));
                match &ask {
                    ClassicAsk::No(why) => assert!(why.contains("f32, f64, c32, and c64"), "{policy:?} {why}"),
                    _ => panic!("{policy:?} on {output:?} must be refused: {ask:?}"),
                }
            }
        }
    }

    /// `Effective` runs with default controls (the handle is untouched); `Pedantic` takes the
    /// typed-call pedantic math mode, and is refused where the loaded library cannot set it.
    #[test]
    fn blas3_effective_runs_default_and_pedantic_takes_the_pedantic_mode() {
        let f = flags();
        for output in [OutputType::F32, OutputType::F64, OutputType::C32, OutputType::C64] {
            let ask = blas3_controls(output, ComputeMode::new(ComputePolicy::Effective), &f, rt((7, 0), None));
            let ClassicAsk::Run(c) = ask else { panic!("effective on {output:?} must run: {ask:?}") };
            assert_eq!(c, ClassicControls::default(), "effective on {output:?}");

            let ask = blas3_controls(output, ComputeMode::new(ComputePolicy::Pedantic), &f, rt((7, 0), None));
            if symbols::has_math_mode() {
                let ClassicAsk::Run(c) = ask else { panic!("pedantic on {output:?} must run: {ask:?}") };
                assert_eq!(c.math, Some(MathMode::Pedantic.raw()), "pedantic on {output:?}");
            } else {
                let ClassicAsk::No(why) = ask else { panic!("pedantic without the math mode must be refused") };
                assert_eq!(why, crate::backend::NO_BLAS_SET_MATH_MODE, "pedantic on {output:?}");
            }
        }
    }

    /// `Reduced(Tf32)` serves `f32` and `c32` through the TF32 math mode, when the library
    /// exports it, and never a 64-bit output.
    #[test]
    fn blas3_reduced_tf32() {
        let f = flags();
        #[cfg(rstsr_hip)]
        {
            for output in [OutputType::F32, OutputType::C32, OutputType::F64, OutputType::C64] {
                let ask = blas3_controls(output, ComputeMode::reduced(Reduction::Tf32), &f, rt((9, 0), None));
                let ClassicAsk::No(why) = ask else { panic!("{output:?} must be refused") };
                assert!(why.contains("reduced-precision"), "{why}");
            }
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            for output in [OutputType::F32, OutputType::C32] {
                let ask = blas3_controls(output, ComputeMode::reduced(Reduction::Tf32), &f, rt((9, 0), None));
                match ask {
                    ClassicAsk::Run(c) => {
                        assert!(symbols::has_math_mode());
                        assert_eq!(c.math, Some(MathMode::Tf32TensorOp.raw()));
                        assert_eq!(c.emulation_strategy, None);
                    },
                    ClassicAsk::No(why) => assert!(!symbols::has_math_mode(), "{why}"),
                }
            }
            for output in [OutputType::F64, OutputType::C64] {
                let ask = blas3_controls(output, ComputeMode::reduced(Reduction::Tf32), &f, rt((9, 0), None));
                let ClassicAsk::No(why) = ask else { panic!("{output:?} must be refused") };
                assert!(why.contains("f32 and c32"), "{why}");
            }
        }
    }

    /// No handle math mode serves `Fp16`, `Bf16` or `Acc16F` on any BLAS-3 output.
    #[test]
    fn blas3_other_reductions_are_refused() {
        let f = flags();
        for reduction in [Reduction::Fp16, Reduction::Bf16, Reduction::Acc16F] {
            for output in [OutputType::F32, OutputType::F64, OutputType::C32, OutputType::C64] {
                let ask = blas3_controls(output, ComputeMode::reduced(reduction), &f, rt((10, 0), Some(130_800)));
                let ClassicAsk::No(why) = ask else { panic!("{reduction:?} on {output:?} must be refused") };
                #[cfg(rstsr_hip)]
                assert!(why.contains("reduced-precision"), "{why}");
                #[cfg(not(rstsr_hip))]
                assert!(why.contains("reduction"), "{why}");
            }
        }
    }

    /// `Emulated` on an `f32` output is the documented BF16x9 hardware only, needs a workspace,
    /// and has no fixed mantissa control.
    #[test]
    fn blas3_emulated_f32() {
        let f = flags();
        let mode = ComputeMode::emulated();
        #[cfg(rstsr_hip)]
        {
            let ask = blas3_controls(OutputType::F32, mode, &f, rt((9, 0), Some(130_800)));
            let ClassicAsk::No(why) = ask else { panic!("hipBLAS emulation must be refused") };
            assert!(why.contains("emulation"), "{why}");
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            // wrong hardware
            let ask = blas3_controls(OutputType::F32, mode, &f, rt((9, 0), Some(130_800)));
            let ClassicAsk::No(why) = ask else { panic!("sm90 must be refused") };
            assert!(why.contains("10.0"), "{why}");
            // old library
            let ask = blas3_controls(OutputType::F32, mode, &f, rt((10, 0), Some(120_800)));
            assert!(matches!(ask, ClassicAsk::No(_)));
            // a fixed mantissa count is refused before anything else is checked
            let ask = blas3_controls(
                OutputType::F32,
                mode.with_precision(FixedMantissaBits(40)),
                &f,
                rt((10, 0), Some(130_800)),
            );
            let ClassicAsk::No(why) = ask else { panic!("fixed mantissa must be refused") };
            assert!(why.contains("fixed mantissa"), "{why}");
            // a zero-workspace policy is a refusal, never a native product
            let ask = blas3_controls(OutputType::F32, mode, &flags_no_ws(), rt((10, 0), Some(130_800)));
            if check_bf16x9_capability(rt((10, 0), Some(130_800))).is_ok() {
                let ClassicAsk::No(why) = ask else { panic!("zero workspace must be refused") };
                assert!(why.contains("workspace"), "{why}");
            } else {
                assert!(matches!(ask, ClassicAsk::No(_)));
            }
            // capable runtime: eager BF16x9
            if check_bf16x9_capability(rt((10, 0), Some(130_800))).is_ok() {
                let ask = blas3_controls(OutputType::F32, mode, &f, rt((10, 0), Some(130_800)));
                let ClassicAsk::Run(c) = ask else { panic!("capable runtime must run") };
                assert_eq!(c.math, Some(MathMode::Fp32EmulatedBf16x9.raw()));
                assert_eq!(c.emulation_strategy, Some(symbols::STRATEGY_EAGER));
                assert_eq!(c.fixedpoint_mantissa, None);
                assert!(!c.fixedpoint_emulated);
            }
        }
    }

    /// `Emulated` on a `c32` output is refused: BF16x9 serves an `f32` output only.
    #[test]
    fn blas3_emulated_c32_is_refused() {
        let f = flags();
        let ask = blas3_controls(OutputType::C32, ComputeMode::emulated(), &f, rt((10, 0), Some(130_800)));
        let ClassicAsk::No(why) = ask else { panic!("c32 emulation must be refused") };
        #[cfg(rstsr_hip)]
        assert!(why.contains("emulation"), "{why}");
        #[cfg(not(rstsr_hip))]
        assert!(why.contains("f32 output"), "{why}");
    }

    /// `Emulated` on a 64-bit output needs sm80 and a 13.0-or-newer library, honours the mantissa
    /// controls, and requires a workspace.
    #[test]
    fn blas3_emulated_64f() {
        let f = flags();
        let capable = check_fixedpoint_capability(rt((9, 0), Some(130_800))).is_ok();
        let mantissa = symbols::has_fixedpoint_mantissa_control();
        let pointer = symbols::has_fixedpoint_mantissa_pointer();
        for output in [OutputType::F64, OutputType::C64] {
            // too-old hardware
            let ask = blas3_controls(output, ComputeMode::emulated(), &f, rt((7, 5), Some(130_800)));
            assert!(matches!(ask, ClassicAsk::No(_)), "{output:?}");
            // too-old library
            let ask = blas3_controls(output, ComputeMode::emulated(), &f, rt((9, 0), Some(120_900)));
            assert!(matches!(ask, ClassicAsk::No(_)), "{output:?}");
            // zero-workspace policy is a refusal when everything else fits
            let ask = blas3_controls(output, ComputeMode::emulated(), &flags_no_ws(), rt((9, 0), Some(130_800)));
            if capable && (!flags_no_ws().verify_compute || symbols::has_fixedpoint_mantissa_pointer()) {
                let ClassicAsk::No(why) = ask else { panic!("{output:?} zero workspace must be refused") };
                assert!(why.contains("workspace"), "{why}");
            } else {
                assert!(matches!(ask, ClassicAsk::No(_)));
            }
            // a fixed mantissa count without the control is a refusal
            let ask = blas3_controls(output, ComputeMode::emulated_fixed(55), &f, rt((9, 0), Some(130_800)));
            if capable && !mantissa {
                let ClassicAsk::No(why) = ask else { panic!("fixed mantissa must be refused") };
                assert!(why.contains("mantissa control"), "{why}");
            }
            // verify_compute without the readback pointer is a refusal
            let vf = flags_verify();
            let ask = blas3_controls(output, ComputeMode::emulated(), &vf, rt((9, 0), Some(130_800)));
            if capable && !pointer {
                let ClassicAsk::No(why) = ask else { panic!("verify without pointer must be refused") };
                assert!(why.contains("mantissa bit count"), "{why}");
            }
            // capable runtime: eager fixed-point emulation
            if capable && (!vf.verify_compute || pointer) {
                let ask = blas3_controls(output, ComputeMode::emulated(), &f, rt((9, 0), Some(130_800)));
                let ClassicAsk::Run(c) = ask else { panic!("{output:?} capable runtime must run") };
                assert_eq!(c.math, Some(MathMode::Fp64EmulatedFixedPoint.raw()));
                assert_eq!(c.emulation_strategy, Some(symbols::STRATEGY_EAGER));
                assert!(c.fixedpoint_emulated);
                assert_eq!(c.fixedpoint_mantissa, if mantissa { Some(None) } else { None });
            }
        }
    }

    /// `Performant` sets the `PERFORMANT` strategy where the backend offers emulation, and never
    /// engages the mantissa readback or refuses a zero-workspace policy.
    #[test]
    fn blas3_performant() {
        let f = flags();
        #[cfg(rstsr_hip)]
        {
            for output in [OutputType::F32, OutputType::C32, OutputType::F64, OutputType::C64] {
                let ask = blas3_controls(output, ComputeMode::performant(), &f, rt((10, 0), Some(130_800)));
                let ClassicAsk::No(why) = ask else { panic!("{output:?} Performant must be refused") };
                assert!(why.contains("Performant"), "{why}");
            }
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            let bf16x9 = check_bf16x9_capability(rt((10, 0), Some(130_800))).is_ok();
            let fixedpoint = check_fixedpoint_capability(rt((9, 0), Some(130_800))).is_ok();
            let mantissa = symbols::has_fixedpoint_mantissa_control();

            // f32: PERFORMANT emulation when capable, refusal otherwise (never a silent native run)
            let ask = blas3_controls(OutputType::F32, ComputeMode::performant(), &f, rt((10, 0), Some(130_800)));
            if bf16x9 {
                let ClassicAsk::Run(c) = ask else { panic!("capable runtime must run") };
                assert_eq!(c.math, Some(MathMode::Fp32EmulatedBf16x9.raw()));
                assert_eq!(c.emulation_strategy, Some(symbols::STRATEGY_PERFORMANT));
            } else {
                assert!(matches!(ask, ClassicAsk::No(_)));
            }

            // c32 is refused
            let ask = blas3_controls(OutputType::C32, ComputeMode::performant(), &f, rt((10, 0), Some(130_800)));
            let ClassicAsk::No(why) = ask else { panic!("c32 performant must be refused") };
            assert!(why.contains("f32 output"), "{why}");

            // 64-bit outputs: PERFORMANT strategy when capable, `fixedpoint_emulated` false, and no
            // refusal for `verify_compute` or `WorkspacePolicy::None`
            let vf = flags_verify();
            for flags_set in [&f, &vf, &flags_no_ws()] {
                for output in [OutputType::F64, OutputType::C64] {
                    let ask = blas3_controls(output, ComputeMode::performant(), flags_set, rt((9, 0), Some(130_800)));
                    if fixedpoint {
                        let ClassicAsk::Run(c) = ask else { panic!("{output:?} capable runtime must run") };
                        assert_eq!(c.math, Some(MathMode::Fp64EmulatedFixedPoint.raw()));
                        assert_eq!(c.emulation_strategy, Some(symbols::STRATEGY_PERFORMANT));
                        assert!(!c.fixedpoint_emulated);
                        assert_eq!(c.fixedpoint_mantissa, if mantissa { Some(None) } else { None });
                    } else {
                        assert!(matches!(ask, ClassicAsk::No(_)));
                    }
                }
            }
            // not capable: refusal with the capability reason
            let ask = blas3_controls(OutputType::F64, ComputeMode::performant(), &f, rt((7, 5), None));
            assert!(matches!(ask, ClassicAsk::No(_)));
        }
    }

    /// Every math-mode ask of the gate carries the vendor's `PERFORMANT`/`EAGER` distinction
    /// faithfully between the two families.
    #[test]
    fn gemm_and_blas3_share_capability_checks() {
        let f = flags();
        let runtime = rt((12, 0), Some(130_800));
        // classic GEMM keeps its plain-arithmetic fallback for `Performant`
        let ask = classic_gemm_controls(OutputType::F64, ComputeMode::performant(), &f, runtime);
        assert!(matches!(ask, ClassicAsk::Run(c) if c.math.is_none() || c.emulation_strategy.is_some()));
        // the shared capability checks refuse non-Blackwell BF16x9 identically for both families
        assert!(matches!(
            classic_gemm_controls(OutputType::F32, ComputeMode::emulated(), &f, rt((9, 0), Some(130_800))),
            ClassicAsk::No(_)
        ));
        assert!(matches!(
            blas3_controls(OutputType::F32, ComputeMode::emulated(), &f, rt((9, 0), Some(130_800))),
            ClassicAsk::No(_)
        ));
        assert!(matches!(
            classic_gemm_controls(OutputType::C32, ComputeMode::reduced(Reduction::Fp16), &f, runtime),
            ClassicAsk::No(_)
        ));
        // math-mode reductions on the classic GEMM: TF32 runs, BF16/Acc16F are refused
        let ask = classic_gemm_controls(OutputType::F32, ComputeMode::reduced(Reduction::Tf32), &f, runtime);
        #[cfg(rstsr_hip)]
        {
            let ClassicAsk::No(why) = ask else { panic!("HIP Reduced(Tf32) must be refused") };
            assert!(why.contains("reduced-precision"), "{why}");
        }
        #[cfg(not(rstsr_hip))]
        if symbols::has_math_mode() {
            assert_eq!(math_of(&ask), Some(MathMode::Tf32TensorOp.raw()));
        } else {
            assert!(matches!(ask, ClassicAsk::No(_)));
        }
        for reduction in [Reduction::Bf16, Reduction::Acc16F] {
            let ask = classic_gemm_controls(OutputType::F32, ComputeMode::reduced(reduction), &f, runtime);
            assert!(matches!(ask, ClassicAsk::No(_)), "{reduction:?}");
        }
        // half outputs are refused on the classic GEMM too
        let ask = classic_gemm_controls(OutputType::F16, ComputeMode::effective(), &f, runtime);
        let ClassicAsk::No(why) = ask else { panic!("f16 gemm must be refused") };
        assert!(why.contains("f32, f64 and complex"), "{why}");
    }

    /// `Emulated` GEMM keeps its exact refusals on a 64-bit output, the mantissa controls
    /// included.
    #[test]
    fn gemm_emulated_64f_keeps_mantissa_gates() {
        let f = flags();
        let capable = check_fixedpoint_capability(rt((9, 0), Some(130_800))).is_ok();
        let mantissa = symbols::has_fixedpoint_mantissa_control();
        let pointer = symbols::has_fixedpoint_mantissa_pointer();
        let vf = flags_verify();
        // verify_compute without the readback pointer is a refusal
        let ask = classic_gemm_controls(OutputType::F64, ComputeMode::emulated(), &vf, rt((9, 0), Some(130_800)));
        if capable && !pointer {
            let ClassicAsk::No(why) = ask else { panic!("verify without pointer must be refused") };
            assert!(why.contains("mantissa bit count"), "{why}");
        }
        // fixed mantissa without the control is a refusal
        let ask =
            classic_gemm_controls(OutputType::C64, ComputeMode::emulated_fixed(55), &f, rt((9, 0), Some(130_800)));
        if capable && !mantissa {
            let ClassicAsk::No(why) = ask else { panic!("fixed mantissa must be refused") };
            assert!(why.contains("mantissa control"), "{why}");
        }
        // zero-workspace policy is a refusal
        let ask =
            classic_gemm_controls(OutputType::F64, ComputeMode::emulated(), &flags_no_ws(), rt((9, 0), Some(130_800)));
        if capable && (!vf.verify_compute || pointer) {
            let ClassicAsk::No(why) = ask else { panic!("zero workspace must be refused") };
            assert!(why.contains("workspace"), "{why}");
        }
    }

    /// The workspace plan maps the policy onto the same budgets the cuBLASLt route documents.
    #[test]
    fn workspace_plan_matches_the_policy() {
        let modest = MODEST_GEMM_WORKSPACE_BYTES;
        assert_eq!(classic_workspace_plan(WorkspacePolicy::default(), true), (512 << 20, WorkspaceSizing::Cap));
        assert_eq!(classic_workspace_plan(WorkspacePolicy::default(), false), (modest, WorkspaceSizing::Modest));
        assert_eq!(classic_workspace_plan(WorkspacePolicy::Auto { cap: 0 }, true), (0, WorkspaceSizing::None));
        assert_eq!(classic_workspace_plan(WorkspacePolicy::None, false), (0, WorkspaceSizing::None));
        assert_eq!(classic_workspace_plan(WorkspacePolicy::Fixed(4 << 20), true), (4 << 20, WorkspaceSizing::Fixed));
    }

    /// The readback verification names the operation in its errors.
    #[test]
    fn readback_verification_names_the_operation() {
        let emulated = ComputeMode::emulated();
        assert_eq!(verify_readback_for("trsm", ComputeMode::effective(), 55).unwrap(), None);
        assert_eq!(verify_readback_for("trsm", ComputeMode::performant(), 55).unwrap(), Some(55));
        assert_eq!(
            verify_readback_for("trsm", ComputeMode::performant(), crate::stream::MANTISSA_SENTINEL).unwrap(),
            None
        );
        let err = verify_readback_for("trsm", emulated, 0).unwrap_err();
        assert!(format!("{err:?}").contains(&format!("{backend} trsm:")), "{err:?}");
        let err = verify_readback_for("matmul", emulated, 0).unwrap_err();
        assert!(format!("{err:?}").contains(&format!("{backend} matmul:")), "{err:?}");
        // a fixed count must match exactly
        let err = verify_readback_for("trsm", emulated.with_precision(FixedMantissaBits(50)), 55).unwrap_err();
        assert!(format!("{err:?}").contains(&format!("{backend} trsm:")), "{err:?}");
        assert_eq!(verify_readback_for("trsm", emulated.with_precision(FixedMantissaBits(55)), 55).unwrap(), Some(55));
    }
}
