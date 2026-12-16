//! The shared cuSOLVER capability gate: one source of truth for the vendor capability checks and
//! the handle controls the linalg drivers need, keyed by the same [`ComputePolicy`] vocabulary the
//! GEMM routes use.

use super::math::{with_compute_scope, CusolverHandleScope, CusolverScopeOutcome};
use super::symbols;
use crate::compute_mode::{resolve_rules_for_output, rule_label, trace_linalg_line, ComputeMode, OutputType};
use crate::flags::CudaRuntimeFlags;
use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// The device and loaded-library facts a runtime capability check needs.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) struct CusolverRuntime {
    /// Compute capability, `(major, minor)`.
    pub cc: (i32, i32),
    /// `cusolverGetVersion` of the loaded library, or `None` when it cannot be read.
    pub version: Option<i32>,
}

/// What a gated linalg rule does with one policy.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CusolverAsk {
    /// Run with these handle controls.
    Run(CusolverHandleScope),
    /// Decline, for this reason.
    No(&'static str),
}

/// The verdict of one gated driver body: it ran, or the library declined the
/// call with a status the fallback rule list may advance past.
#[derive(Debug, PartialEq)]
pub(crate) enum CusolverCallOutcome {
    /// The call ran to completion.
    Ran,
    /// The library declined the call (`NOT_SUPPORTED` or `ARCH_MISMATCH`).
    Declined(cudarc::cusolver::sys::cusolverStatus_t),
}

/// Map one cuSOLVER status of a gated call: `None` on success, `Some` for the
/// statuses the rule list advances past, an error for anything else.
pub(crate) fn check_or_decline(
    routine: &'static str,
    status: cudarc::cusolver::sys::cusolverStatus_t,
) -> Result<Option<cudarc::cusolver::sys::cusolverStatus_t>> {
    use cudarc::cusolver::sys::cusolverStatus_t as S;
    match status {
        S::CUSOLVER_STATUS_SUCCESS => Ok(None),
        S::CUSOLVER_STATUS_NOT_SUPPORTED | S::CUSOLVER_STATUS_ARCH_MISMATCH => Ok(Some(status)),
        _ => super::error::check(routine, status).map(|()| None),
    }
}

/// Attempt the device's compute rules in order, running `body` under each
/// rule's handle scope, then raise naming every reason. The `body` sees the
/// raw handle with the scope applied and spans the whole call (workspace query,
/// workspace allocation, compute).
pub(crate) fn run_cusolver_with_rules<T: super::scalar::CusolverScalar>(
    device: &crate::device::DeviceCuda,
    routine: &'static str,
    mut body: impl FnMut(cudarc::cusolver::sys::cusolverDnHandle_t) -> Result<CusolverCallOutcome>,
) -> Result<()> {
    let solver = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "{}", crate::backend::SOLVER_UNAVAILABLE))?;
    let flags = device.flags();
    let output = T::OUTPUT_TYPE;
    let rules = resolve_rules_for_output(Some(output), &flags.compute_fallback, None, output.name())?;
    let cc = device.compute_capability_f()?;
    let rt = CusolverRuntime { cc, version: symbols::cusolver_version() };
    let mut reasons: Vec<String> = Vec::new();
    for rule in &rules {
        let label = rule_label(rule.rule_index);
        let scope = match cusolver_controls(output, rule.mode, &flags, rt) {
            CusolverAsk::Run(scope) => scope,
            CusolverAsk::No(why) => {
                if flags.trace_linalg {
                    trace_linalg_line(
                        routine,
                        crate::backend::SOLVER,
                        output,
                        &label,
                        rule.mode,
                        &format!("declined ({why})"),
                    );
                }
                reasons.push(format!("{label}: {why}"));
                continue;
            },
        };
        let outcome = with_compute_scope(solver, scope, &mut body)?;
        let declined = match outcome {
            CusolverScopeOutcome::Called(CusolverCallOutcome::Ran) => {
                if flags.trace_linalg {
                    trace_linalg_line(routine, crate::backend::SOLVER, output, &label, rule.mode, "ran");
                }
                return Ok(());
            },
            CusolverScopeOutcome::Called(CusolverCallOutcome::Declined(status))
            | CusolverScopeOutcome::CusolverStatus(status) => {
                format!("{} status {status:?}", crate::backend::SOLVER)
            },
            CusolverScopeOutcome::MissingSymbol(sym) => {
                format!("the loaded {} does not export {sym}", crate::backend::LIBSOLVER)
            },
        };
        if flags.trace_linalg {
            trace_linalg_line(routine, "cusolver", output, &label, rule.mode, &format!("declined ({declined})"));
        }
        reasons.push(format!("{label}: {declined}"));
    }
    rstsr_raise!(
        UnImplemented,
        "{} {routine}: no compute rule serves the output type {} (verify_compute {}); attempted: {}; \
         append ComputePolicy::Effective to the compute_fallback rules to run with library-default arithmetic",
        crate::backend::BACKEND_LOWER,
        output.name(),
        flags.verify_compute,
        reasons.join("; ")
    )?
}

/// Whether the loaded library can run BF16x9 `f32` emulation: Blackwell hardware with a
/// 12.0.7-or-newer libcusolver exporting the math-mode and emulation-strategy entries.
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) fn check_bf16x9_capability(rt: CusolverRuntime) -> core::result::Result<(), &'static str> {
    #[cfg(rstsr_hip)]
    {
        let _ = rt;
        Err("hipSOLVER has no BF16x9 emulation controls")
    }
    #[cfg(not(rstsr_hip))]
    {
        crate::compute_mode::cc_serves_bf16x9(rt.cc)?;
        if !symbols::at_least(rt.version, symbols::CUSOLVER_VERSION_BF16X9) {
            return Err("the loaded libcusolver has no BF16x9 emulation (cuSOLVER 12.0.7, CUDA 13.1, or newer)");
        }
        if !symbols::has_emulation_strategy() {
            return Err("the loaded libcusolver does not export cusolverDnSetEmulationStrategy");
        }
        if !symbols::has_math_mode() {
            return Err("the loaded libcusolver does not export cusolverDnSetMathMode");
        }
        Ok(())
    }
}

/// Whether the loaded library can run fixed-point `f64` emulation: compute capability 8.0 or
/// newer with a 12.2.0-or-newer libcusolver exporting the math-mode and emulation-strategy entries.
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) fn check_fixedpoint_capability(rt: CusolverRuntime) -> core::result::Result<(), &'static str> {
    #[cfg(rstsr_hip)]
    {
        let _ = rt;
        Err("hipSOLVER has no fixed-point FP64 emulation controls")
    }
    #[cfg(not(rstsr_hip))]
    {
        crate::compute_mode::cc_serves_fixedpoint(rt.cc)?;
        if !symbols::at_least(rt.version, symbols::CUSOLVER_VERSION_FIXEDPOINT) {
            return Err(
                "the loaded libcusolver has no fixed-point FP64 emulation (cuSOLVER 12.2.0, CUDA 13.2, or newer)",
            );
        }
        if !symbols::has_emulation_strategy() {
            return Err("the loaded libcusolver does not export cusolverDnSetEmulationStrategy");
        }
        if !symbols::has_math_mode() {
            return Err("the loaded libcusolver does not export cusolverDnSetMathMode");
        }
        Ok(())
    }
}

/// The controls of one linalg rule, from the loaded library and the device's capability.
///
/// An arithmetic policy the loaded library cannot honour is a refusal for `Emulated` (the rule
/// must not run plain arithmetic silently). `Performant` is procedural: it requests the vendor's
/// `PERFORMANT` strategy where the emulation capability gate passes and is never refused by
/// `verify_compute`. `Effective` leaves handle controls untouched.
pub(crate) fn cusolver_controls(
    output: OutputType,
    mode: ComputeMode,
    flags: &CudaRuntimeFlags,
    rt: CusolverRuntime,
) -> CusolverAsk {
    if matches!(output, OutputType::F16 | OutputType::BF16) {
        return CusolverAsk::No(match crate::backend::SOLVER_LOWER {
            "hipsolver" => "hipSOLVER drivers cover f32, f64, c32, and c64 only",
            _ => "cuSOLVER drivers cover f32, f64, c32, and c64 only",
        });
    }
    #[cfg(rstsr_hip)]
    {
        let _ = (flags, rt);
        return match mode.policy {
            crate::compute_mode::ComputePolicy::Effective => CusolverAsk::Run(CusolverHandleScope::default()),
            crate::compute_mode::ComputePolicy::Pedantic => {
                CusolverAsk::No("hipSOLVER has no math-mode controls, so Pedantic does not fit")
            },
            crate::compute_mode::ComputePolicy::Reduced(_) => {
                CusolverAsk::No("hipSOLVER has no reduced-precision math mode")
            },
            crate::compute_mode::ComputePolicy::Performant => CusolverAsk::No(
                "hipSOLVER has no emulation strategy; Performant does not fit the handle-mode linalg family",
            ),
            crate::compute_mode::ComputePolicy::Emulated => {
                CusolverAsk::No("hipSOLVER has no floating-point emulation controls")
            },
        };
    }
    #[cfg(not(rstsr_hip))]
    {
        match mode.policy {
            crate::compute_mode::ComputePolicy::Effective => CusolverAsk::Run(CusolverHandleScope::default()),
            crate::compute_mode::ComputePolicy::Pedantic => {
                if !symbols::has_math_mode() {
                    CusolverAsk::No("the loaded libcusolver does not export cusolverDnSetMathMode")
                } else {
                    CusolverAsk::Run(CusolverHandleScope {
                        math: Some(symbols::CUSOLVER_DEFAULT_MATH),
                        ..Default::default()
                    })
                }
            },
            crate::compute_mode::ComputePolicy::Reduced(_) => {
                CusolverAsk::No("cuSOLVER has no reduced-precision math mode")
            },
            crate::compute_mode::ComputePolicy::Performant => match output {
                OutputType::F32 | OutputType::C32 => match check_bf16x9_capability(rt) {
                    Ok(()) => CusolverAsk::Run(CusolverHandleScope {
                        math: Some(symbols::CUSOLVER_FP32_EMULATED_BF16X9_MATH),
                        emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                        fixedpoint_mantissa: None,
                    }),
                    Err(why) => CusolverAsk::No(why),
                },
                OutputType::F64 | OutputType::C64 => match check_fixedpoint_capability(rt) {
                    Ok(()) => CusolverAsk::Run(CusolverHandleScope {
                        math: Some(symbols::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH),
                        emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                        fixedpoint_mantissa: symbols::has_fixedpoint_mantissa_control().then_some(None),
                    }),
                    Err(why) => CusolverAsk::No(why),
                },
                OutputType::F16 | OutputType::BF16 => unreachable!("guarded above"),
            },
            crate::compute_mode::ComputePolicy::Emulated => {
                if flags.verify_compute {
                    return CusolverAsk::No(
                    "cuSOLVER provides no emulation verification readback or capability bit; disable verify_compute or append ComputePolicy::Effective",
                );
                }
                match output {
                    OutputType::F32 | OutputType::C32 => {
                        if mode.precision.is_some() {
                            return CusolverAsk::No("the BF16x9 emulation has no fixed mantissa control");
                        }
                        if let Err(why) = check_bf16x9_capability(rt) {
                            return CusolverAsk::No(why);
                        }
                        CusolverAsk::Run(CusolverHandleScope {
                            math: Some(symbols::CUSOLVER_FP32_EMULATED_BF16X9_MATH),
                            emulation_strategy: Some(symbols::STRATEGY_EAGER),
                            fixedpoint_mantissa: None,
                        })
                    },
                    OutputType::F64 | OutputType::C64 => {
                        if let Err(why) = check_fixedpoint_capability(rt) {
                            return CusolverAsk::No(why);
                        }
                        if mode.precision.is_some() && !symbols::has_fixedpoint_mantissa_control() {
                            return CusolverAsk::No(
                            "the loaded libcusolver has no fixed-point mantissa control (cuSOLVER 12.2.0, CUDA 13.2, or newer)",
                        );
                        }
                        let fixedpoint_mantissa = match mode.precision {
                            Some(bits) => Some(Some(bits.bits())),
                            None => symbols::has_fixedpoint_mantissa_control().then_some(None),
                        };
                        CusolverAsk::Run(CusolverHandleScope {
                            math: Some(symbols::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH),
                            emulation_strategy: Some(symbols::STRATEGY_EAGER),
                            fixedpoint_mantissa,
                        })
                    },
                    OutputType::F16 | OutputType::BF16 => unreachable!("guarded above"),
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_mode::{FixedMantissaBits, Reduction, WorkspacePolicy};
    use crate::flags::CudaRuntimeFlags;

    fn flags() -> CudaRuntimeFlags {
        CudaRuntimeFlags::default()
    }

    fn flags_verify() -> CudaRuntimeFlags {
        CudaRuntimeFlags { verify_compute: true, ..CudaRuntimeFlags::default() }
    }

    fn flags_no_ws() -> CudaRuntimeFlags {
        CudaRuntimeFlags { workspace_policy: WorkspacePolicy::None, ..CudaRuntimeFlags::default() }
    }

    fn rt(cc: (i32, i32), version: Option<i32>) -> CusolverRuntime {
        CusolverRuntime { cc, version }
    }

    fn capable_bf16x9(version: Option<i32>) -> bool {
        check_bf16x9_capability(rt((10, 0), version)).is_ok()
    }

    fn capable_fixedpoint(version: Option<i32>) -> bool {
        check_fixedpoint_capability(rt((9, 0), version)).is_ok()
    }

    /// Whether this machine actually exposes the entries, so the gate's answers on a capable
    /// runtime are known.
    #[cfg(not(rstsr_hip))]
    fn math_mode() -> bool {
        symbols::has_math_mode()
    }

    fn strategy() -> bool {
        symbols::has_emulation_strategy()
    }

    fn mantissa() -> bool {
        symbols::has_fixedpoint_mantissa_control()
    }

    fn mode_of(ask: &CusolverAsk) -> Option<u32> {
        match ask {
            CusolverAsk::Run(scope) => scope.math,
            CusolverAsk::No(_) => None,
        }
    }

    fn strategy_of(ask: &CusolverAsk) -> Option<u32> {
        match ask {
            CusolverAsk::Run(scope) => scope.emulation_strategy,
            CusolverAsk::No(_) => None,
        }
    }

    fn mantissa_of(ask: &CusolverAsk) -> Option<Option<u32>> {
        match ask {
            CusolverAsk::Run(scope) => scope.fixedpoint_mantissa,
            CusolverAsk::No(_) => None,
        }
    }

    /// Half outputs are refused for every policy, the default flags included.
    #[test]
    fn half_outputs_are_refused() {
        let f = flags();
        for output in [OutputType::F16, OutputType::BF16] {
            for mode in [
                ComputeMode::effective(),
                ComputeMode::performant(),
                ComputeMode::pedantic(),
                ComputeMode::emulated(),
                ComputeMode::reduced(Reduction::Tf32),
            ] {
                let ask = cusolver_controls(output, mode, &f, rt((10, 0), Some(12_200)));
                let CusolverAsk::No(why) = ask else { panic!("{output:?} must be refused") };
                assert!(why.contains("f32, f64, c32, and c64"), "{why}");
            }
        }
    }

    /// `Effective` always runs the empty scope, whatever the runtime can do.
    #[test]
    fn effective_always_runs() {
        let f = flags();
        for output in [OutputType::F32, OutputType::F64, OutputType::C32, OutputType::C64] {
            for runtime in [rt((7, 5), None), rt((10, 0), Some(12_007)), rt((9, 0), Some(12_200))] {
                let ask = cusolver_controls(output, ComputeMode::effective(), &f, runtime);
                match ask {
                    CusolverAsk::Run(scope) => {
                        assert_eq!(scope, CusolverHandleScope::default());
                    },
                    CusolverAsk::No(why) => panic!("{output:?} effective must run, got: {why}"),
                }
            }
        }
    }

    /// `Pedantic` restores the default math mode when the library has the entry, and is refused
    /// when it does not.
    #[test]
    fn pedantic_is_default_math_or_refused() {
        let f = flags();
        let ask = cusolver_controls(OutputType::F64, ComputeMode::pedantic(), &f, rt((9, 0), None));
        #[cfg(rstsr_hip)]
        {
            let CusolverAsk::No(why) = ask else { panic!("hipSOLVER Pedantic must be refused") };
            assert!(why.contains("math-mode controls"), "{why}");
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            if math_mode() {
                assert_eq!(mode_of(&ask), Some(symbols::CUSOLVER_DEFAULT_MATH));
                assert_eq!(strategy_of(&ask), None);
            } else {
                let CusolverAsk::No(why) = ask else { panic!("pedantic without math mode must be refused") };
                assert!(why.contains("cusolverDnSetMathMode"), "{why}");
            }
        }
    }

    /// Every `Reduced` flavor is refused: cuSOLVER names no reduced-precision math mode.
    #[test]
    fn reduced_is_refused() {
        let f = flags();
        for output in [OutputType::F32, OutputType::F64, OutputType::C32, OutputType::C64] {
            for reduction in [Reduction::Tf32, Reduction::Fp16, Reduction::Bf16, Reduction::Acc16F] {
                let ask = cusolver_controls(output, ComputeMode::reduced(reduction), &f, rt((10, 0), Some(12_200)));
                let CusolverAsk::No(why) = ask else { panic!("{output:?}/{reduction:?} must be refused") };
                assert!(why.contains("reduced-precision"), "{why}");
            }
        }
    }

    /// `Performant` sets the `PERFORMANT` strategy where the backend offers emulation and names
    /// the capability reason where it does not.
    #[test]
    fn performant_tracks_capability() {
        let f = flags();
        let bf16x9 = capable_bf16x9(Some(12_200)) && strategy();
        let fixedpoint = capable_fixedpoint(Some(12_200)) && strategy();

        let ask = cusolver_controls(OutputType::F32, ComputeMode::performant(), &f, rt((10, 0), Some(12_200)));
        if bf16x9 {
            assert_eq!(mode_of(&ask), Some(symbols::CUSOLVER_FP32_EMULATED_BF16X9_MATH));
            assert_eq!(strategy_of(&ask), Some(symbols::STRATEGY_PERFORMANT));
            assert_eq!(mantissa_of(&ask), None);
        } else {
            assert!(matches!(ask, CusolverAsk::No(_)), "incapable runtime must be refused");
        }

        // c32 follows the same BF16x9 emulation as f32
        let ask = cusolver_controls(OutputType::C32, ComputeMode::performant(), &f, rt((10, 0), Some(12_200)));
        if bf16x9 {
            assert_eq!(mode_of(&ask), Some(symbols::CUSOLVER_FP32_EMULATED_BF16X9_MATH));
        } else {
            assert!(matches!(ask, CusolverAsk::No(_)));
        }

        for output in [OutputType::F64, OutputType::C64] {
            let ask = cusolver_controls(output, ComputeMode::performant(), &f, rt((9, 0), Some(12_200)));
            if fixedpoint {
                assert_eq!(mode_of(&ask), Some(symbols::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH));
                assert_eq!(strategy_of(&ask), Some(symbols::STRATEGY_PERFORMANT));
                assert_eq!(mantissa_of(&ask), if mantissa() { Some(None) } else { None });
            } else {
                assert!(matches!(ask, CusolverAsk::No(_)));
            }
        }

        // not capable: the capability reason is named
        let ask = cusolver_controls(OutputType::F64, ComputeMode::performant(), &f, rt((7, 5), None));
        assert!(matches!(ask, CusolverAsk::No(_)));
    }

    /// `Performant` is never refused by `verify_compute` or `WorkspacePolicy::None`.
    #[test]
    fn performant_ignores_verify_and_workspace() {
        let bf16x9 = capable_bf16x9(Some(12_200)) && strategy();
        let fixedpoint = capable_fixedpoint(Some(12_200)) && strategy();
        for flags_set in [flags_verify(), flags_no_ws()] {
            let ask =
                cusolver_controls(OutputType::F32, ComputeMode::performant(), &flags_set, rt((10, 0), Some(12_200)));
            assert_eq!(bf16x9, matches!(ask, CusolverAsk::Run(_)));
            let ask =
                cusolver_controls(OutputType::F64, ComputeMode::performant(), &flags_set, rt((9, 0), Some(12_200)));
            assert_eq!(fixedpoint, matches!(ask, CusolverAsk::Run(_)));
        }
    }

    /// `Emulated` on a 32-bit output: eager BF16x9 where capable, exact refusals otherwise.
    #[test]
    fn emulated_32f() {
        let f = flags();
        #[cfg(rstsr_hip)]
        {
            for output in [OutputType::F32, OutputType::C32] {
                let ask = cusolver_controls(output, ComputeMode::emulated(), &f, rt((10, 0), Some(12_200)));
                let CusolverAsk::No(why) = ask else { panic!("hipSOLVER emulation must be refused") };
                assert!(why.contains("emulation"), "{why}");
            }
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            let bf16x9 = capable_bf16x9(Some(12_200)) && strategy();
            // fixed mantissa has no control in the BF16x9 emulation
            let ask =
                cusolver_controls(OutputType::F32, ComputeMode::emulated_fixed(52), &f, rt((10, 0), Some(12_200)));
            let CusolverAsk::No(why) = ask else { panic!("fixed mantissa must be refused") };
            assert!(why.contains("no fixed mantissa control"), "{why}");

            // c32 follows f32
            let ask = cusolver_controls(OutputType::C32, ComputeMode::emulated(), &f, rt((10, 0), Some(12_200)));
            if bf16x9 {
                assert_eq!(mode_of(&ask), Some(symbols::CUSOLVER_FP32_EMULATED_BF16X9_MATH));
                assert_eq!(strategy_of(&ask), Some(symbols::STRATEGY_EAGER));
            } else {
                assert!(matches!(ask, CusolverAsk::No(_)));
            }

            // not Blackwell, or too old a library: refused with the capability reason
            let ask = cusolver_controls(OutputType::F32, ComputeMode::emulated(), &f, rt((9, 0), Some(12_200)));
            assert!(matches!(ask, CusolverAsk::No(_)));
            let ask = cusolver_controls(OutputType::F32, ComputeMode::emulated(), &f, rt((10, 0), Some(12_000)));
            assert!(matches!(ask, CusolverAsk::No(_)));
        }
    }

    /// `Emulated` on a 64-bit output: eager fixed-point emulation with the mantissa controls the
    /// library has, and `verify_compute` is an unconditional refusal.
    #[test]
    fn emulated_64f() {
        let f = flags();
        #[cfg(rstsr_hip)]
        {
            for output in [OutputType::F64, OutputType::C64] {
                let ask = cusolver_controls(output, ComputeMode::emulated(), &f, rt((9, 0), Some(12_200)));
                let CusolverAsk::No(why) = ask else { panic!("hipSOLVER emulation must be refused") };
                assert!(why.contains("emulation"), "{why}");
            }
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            let vf = flags_verify();
            let fixedpoint = capable_fixedpoint(Some(12_200)) && strategy();

            // verify_compute refuses even on a capable runtime, but not `Performant`
            let ask = cusolver_controls(OutputType::F64, ComputeMode::emulated(), &vf, rt((9, 0), Some(12_200)));
            let CusolverAsk::No(why) = ask else { panic!("verify_compute must refuse emulated") };
            assert!(why.contains("verification readback"), "{why}");
            let ask = cusolver_controls(OutputType::F64, ComputeMode::performant(), &vf, rt((9, 0), Some(12_200)));
            assert_eq!(fixedpoint, matches!(ask, CusolverAsk::Run(_)));

            // eager fixed-point emulation with DYNAMIC mantissa when the control exists
            let ask = cusolver_controls(OutputType::F64, ComputeMode::emulated(), &f, rt((9, 0), Some(12_200)));
            if fixedpoint {
                assert_eq!(mode_of(&ask), Some(symbols::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH));
                assert_eq!(strategy_of(&ask), Some(symbols::STRATEGY_EAGER));
                assert_eq!(mantissa_of(&ask), if mantissa() { Some(None) } else { None });
            } else {
                assert!(matches!(ask, CusolverAsk::No(_)));
            }

            // a fixed mantissa count is honoured when the control exists, refused when it does not
            let ask = cusolver_controls(OutputType::C64, ComputeMode::emulated_fixed(55), &f, rt((9, 0), Some(12_200)));
            if fixedpoint {
                if mantissa() {
                    assert_eq!(mantissa_of(&ask), Some(Some(55)));
                } else {
                    let CusolverAsk::No(why) = ask else { panic!("fixed mantissa must be refused") };
                    assert!(why.contains("mantissa control"), "{why}");
                }
            } else {
                assert!(matches!(ask, CusolverAsk::No(_)));
            }

            // pre-12.2.0 libraries are refused by the version check
            let ask = cusolver_controls(OutputType::F64, ComputeMode::emulated(), &f, rt((9, 0), Some(12_007)));
            assert!(matches!(ask, CusolverAsk::No(_)));
        }
    }

    /// `WorkspacePolicy::None` does not refuse any cuSOLVER `Emulated` or `Performant` rule:
    /// unlike the GEMM routes, the linalg drivers acquire their workspace per call.
    #[test]
    fn workspace_none_never_refuses() {
        let no_ws = flags_no_ws();
        let f = flags();
        let bf16x9 = capable_bf16x9(Some(12_200)) && strategy();
        let fixedpoint = capable_fixedpoint(Some(12_200)) && strategy();
        for output in [OutputType::F32, OutputType::F64, OutputType::C32, OutputType::C64] {
            for mode in [ComputeMode::emulated(), ComputeMode::performant()] {
                let ask = cusolver_controls(output, mode, &no_ws, rt((10, 0), Some(12_200)));
                let capable = if matches!(output, OutputType::F32 | OutputType::C32) { bf16x9 } else { fixedpoint };
                assert_eq!(capable, matches!(ask, CusolverAsk::Run(_)), "{output:?}/{:?}", mode.policy);
            }
            // and the refusal reasons are identical with and without the workspace policy
            let ask_default = cusolver_controls(output, ComputeMode::emulated(), &f, rt((10, 0), Some(12_200)));
            let ask_no_ws = cusolver_controls(output, ComputeMode::emulated(), &no_ws, rt((10, 0), Some(12_200)));
            assert_eq!(mode_of(&ask_default), mode_of(&ask_no_ws));
            assert_eq!(strategy_of(&ask_default), strategy_of(&ask_no_ws));
        }
    }

    /// The capability predicates themselves: the CC gates, the version gates and the symbol
    /// conjunctions each refuse with their own reason.
    #[test]
    fn capability_checks_are_conjunctions() {
        #[cfg(rstsr_hip)]
        {
            type Check = fn(CusolverRuntime) -> core::result::Result<(), &'static str>;
            let checks: [Check; 2] = [check_bf16x9_capability, check_fixedpoint_capability];
            for check in checks {
                let err = check(rt((10, 3), Some(i32::MAX))).unwrap_err();
                assert!(err.contains("no ") && err.contains("emulation controls"), "{err}");
            }
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            // CC gate: only (10,0) and (10,3) serve BF16x9
            for cc in [(9, 0), (10, 1), (11, 0), (12, 0)] {
                let err = check_bf16x9_capability(rt(cc, Some(i32::MAX))).unwrap_err();
                assert!(err.contains("compute capability"), "{err}");
            }
            assert!(check_bf16x9_capability(rt((10, 3), Some(i32::MAX))).is_ok() || !strategy() || !math_mode());
            // version gate
            let err = check_bf16x9_capability(rt((10, 0), Some(12_006))).unwrap_err();
            assert!(err.contains("12.0.7"), "{err}");
            let err = check_fixedpoint_capability(rt((10, 0), Some(12_199))).unwrap_err();
            assert!(err.contains("12.2.0"), "{err}");
            // fixed-point CC gate: 8.0 or newer
            let err = check_fixedpoint_capability(rt((7, 5), Some(i32::MAX))).unwrap_err();
            assert!(err.contains("compute capability"), "{err}");
            assert!(check_fixedpoint_capability(rt((8, 0), Some(i32::MAX))).is_ok() || !strategy() || !math_mode());
            assert!(check_fixedpoint_capability(rt((9, 0), Some(i32::MAX))).is_ok() || !strategy() || !math_mode());
        }
    }

    /// A fixed `FixedMantissaBits` reaches the scope as `FIXED(bits)` only through `Emulated` on a
    /// 64-bit output; every other policy ignores it at resolution.
    #[test]
    fn fixed_mantissa_bits_route_correctly() {
        let f = flags();
        let bits = FixedMantissaBits::new(48);
        #[cfg(rstsr_hip)]
        {
            let ask = cusolver_controls(
                OutputType::F32,
                ComputeMode::emulated().with_precision(bits),
                &f,
                rt((10, 0), Some(12_200)),
            );
            let CusolverAsk::No(why) = ask else { panic!("hipSOLVER emulation must be refused") };
            assert!(why.contains("emulation"), "{why}");
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            // `Emulated` on f32 refuses it
            let ask = cusolver_controls(
                OutputType::F32,
                ComputeMode::emulated().with_precision(bits),
                &f,
                rt((10, 0), Some(12_200)),
            );
            assert!(matches!(ask, CusolverAsk::No(why) if why.contains("no fixed mantissa control")));
            // `Emulated` on f64 carries it when the control exists
            if capable_fixedpoint(Some(12_200)) && mantissa() {
                let ask = cusolver_controls(
                    OutputType::F64,
                    ComputeMode::emulated().with_precision(bits),
                    &f,
                    rt((9, 0), Some(12_200)),
                );
                assert_eq!(mantissa_of(&ask), Some(Some(48)));
            }
        }
    }
}
