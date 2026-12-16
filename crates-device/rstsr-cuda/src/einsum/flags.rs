//! The cuTENSOR compute policy gate: the sibling of
//! `cublas_wrap::gate::blas3_controls` and `cusolver_wrap::gate::cusolver_controls`,
//! mapping one [`ComputePolicy`] onto a cuTENSOR compute descriptor per output type.
//!
//! The gate is pure: it names the descriptor by its kind, and the executor resolves the actual
//! `cutensorComputeDescriptor_t` symbol. A descriptor symbol the loaded `libcutensor` lacks (an
//! older library) is a "does not fit", so the rule list advances — never a silent downgrade to
//! the strict descriptor.
//!
//! The descriptor is the *minimum* accuracy guarantee of the internal arithmetic. A descriptor
//! the *hardware* still declines at plan time is likewise a "does not fit": the executor records
//! the decline and the rule list advances.

#[cfg_attr(rstsr_hip, allow(unused_imports))]
use crate::compute_mode::{ComputeMode, ComputePolicy, OutputType, Reduction};
use crate::cutensor_wrap::compute_desc;
use crate::flags::CudaRuntimeFlags;
use cudarc::cutensor::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use rstsr_core::prelude_dev::*;

/// The reason `Performant` never fits the tensor backend.
pub(crate) const PERFORMANT_WHY: &str = crate::backend::TENSOR_PERFORMANT_WHY;

/// A cuTENSOR compute descriptor by kind; [`Self::resolve`] fetches the symbol from the loaded
/// library (an error, not a downgrade, when the symbol is missing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) enum CutensorDesc {
    /// Plain fp32 (`32F`).
    D32F,
    /// Plain fp64 (`64F`).
    D64F,
    /// TensorFloat-32 products, fp32 accumulate (`TF32`).
    DTf32,
    /// Half products per fp32 multiply (`16F`).
    D16F,
    /// Bfloat16 products per fp32 multiply (`16BF`).
    D16BF,
    /// INT8-based fp64 emulation (`8XINT8`, Hopper and newer).
    D8XInt8,
}

impl CutensorDesc {
    /// The descriptor symbol of the loaded `libcutensor`.
    pub(crate) fn resolve(self) -> Result<sys::cutensorComputeDescriptor_t> {
        match self {
            Self::D32F => compute_desc::desc_32f(),
            Self::D64F => compute_desc::desc_64f(),
            Self::DTf32 => compute_desc::desc_tf32(),
            Self::D16F => compute_desc::desc_16f(),
            Self::D16BF => compute_desc::desc_16bf(),
            Self::D8XInt8 => compute_desc::desc_8xint8(),
        }
    }
}

/// What a gated contraction rule does with one policy.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CutensorAsk {
    /// Run with this descriptor.
    Run(CutensorDesc),
    /// Decline, for this reason.
    No(&'static str),
}

/// HIP: hipTensor spells descriptors as enum values and lacks the
/// TF32/3XTF32/9X16BF/8XINT8/4X16F family: the trace line names only the
/// descriptors it has.
#[cfg(rstsr_hip)]
pub(crate) fn descriptor_name(compute: sys::cutensorComputeDescriptor_t) -> &'static str {
    use crate::cutensor_wrap::compute_desc as cd;
    let same = |f: fn() -> Result<sys::cutensorComputeDescriptor_t>| f().map(|d| d == compute).unwrap_or(false);
    if same(cd::desc_32f) {
        "32F"
    } else if same(cd::desc_16f) {
        "16F"
    } else if same(cd::desc_16bf) {
        "16BF"
    } else if same(cd::desc_64f) {
        "64F"
    } else {
        "unknown"
    }
}

/// The short name of a resolved descriptor, for the einsum trace line:
/// resolved against the loaded library's own exports; "unknown" when none of
/// the known descriptors matches (or the library cannot resolve any).
#[cfg(not(rstsr_hip))]
pub(crate) fn descriptor_name(compute: sys::cutensorComputeDescriptor_t) -> &'static str {
    let same =
        |f: fn() -> Result<sys::cutensorComputeDescriptor_t>| f().map(|d| std::ptr::eq(d, compute)).unwrap_or(false);
    if same(compute_desc::desc_32f) {
        "32F"
    } else if same(compute_desc::desc_tf32) {
        "TF32"
    } else if same(compute_desc::desc_3xtf32) {
        "3XTF32"
    } else if same(compute_desc::desc_16f) {
        "16F"
    } else if same(compute_desc::desc_16bf) {
        "16BF"
    } else if same(compute_desc::desc_4x16f) {
        "4X16F"
    } else if same(compute_desc::desc_9x16bf) {
        "9X16BF"
    } else if same(compute_desc::desc_8xint8) {
        "8XINT8"
    } else if same(compute_desc::desc_64f) {
        "64F"
    } else {
        "unknown"
    }
}

/// The descriptor one contraction rule asks for, per output type and policy.
///
/// Pure: no descriptor symbol is resolved here; the executor resolves it and treats a missing
/// symbol as "does not fit", so the rule list advances.
pub(crate) fn cutensor_controls(
    output: OutputType,
    mode: ComputeMode,
    flags: &CudaRuntimeFlags,
    cc: (i32, i32),
) -> CutensorAsk {
    if mode.policy == ComputePolicy::Performant {
        return CutensorAsk::No(PERFORMANT_WHY);
    }
    #[cfg(rstsr_hip)]
    {
        let _ = (flags, cc);
        return match mode.policy {
            ComputePolicy::Effective | ComputePolicy::Pedantic => match output {
                OutputType::F16 | OutputType::BF16 => CutensorAsk::Run(CutensorDesc::D32F),
                OutputType::F32 | OutputType::C32 => CutensorAsk::Run(CutensorDesc::D32F),
                OutputType::F64 | OutputType::C64 => CutensorAsk::Run(CutensorDesc::D64F),
            },
            ComputePolicy::Reduced(_) => {
                CutensorAsk::No("hipTensor initial support declines reduced-precision compute policies")
            },
            ComputePolicy::Emulated => CutensorAsk::No("hipTensor has no floating-point emulation controls"),
            ComputePolicy::Performant => unreachable!("handled by the caller"),
        };
    }
    #[cfg(not(rstsr_hip))]
    {
        match output {
            OutputType::F16 | OutputType::BF16 => cutensor_controls_half(output, mode),
            OutputType::F32 | OutputType::C32 => cutensor_controls_32f(output, mode),
            OutputType::F64 | OutputType::C64 => cutensor_controls_64f(mode, flags, cc),
        }
    }
}

/// 16-bit storage: `32F` is the only descriptor the vendor's table lists for
/// the output's own format; 16-bit accumulation runs in the storage format.
#[cfg(not(rstsr_hip))]
fn cutensor_controls_half(output: OutputType, mode: ComputeMode) -> CutensorAsk {
    match mode.policy {
        // the strict descriptor is the same `32F`; a documented same-descriptor policy
        ComputePolicy::Effective | ComputePolicy::Pedantic => CutensorAsk::Run(CutensorDesc::D32F),
        ComputePolicy::Reduced(Reduction::Acc16F) => CutensorAsk::Run(match output {
            OutputType::F16 => CutensorDesc::D16F,
            _ => CutensorDesc::D16BF,
        }),
        ComputePolicy::Reduced(_) => CutensorAsk::No("16-bit storage takes a 16-bit product or 32F only"),
        ComputePolicy::Emulated => CutensorAsk::No("cuTENSOR has no emulation for 16-bit storage"),
        ComputePolicy::Performant => unreachable!("handled by the caller"),
    }
}

/// `f32` / `c32` storage: TF32 and the half-width products, complex inputs
/// only where the vendor's table lists them.
#[cfg(not(rstsr_hip))]
fn cutensor_controls_32f(output: OutputType, mode: ComputeMode) -> CutensorAsk {
    match mode.policy {
        ComputePolicy::Effective | ComputePolicy::Pedantic => CutensorAsk::Run(CutensorDesc::D32F),
        ComputePolicy::Reduced(Reduction::Tf32) => CutensorAsk::Run(CutensorDesc::DTf32),
        ComputePolicy::Reduced(Reduction::Fp16) => match output {
            OutputType::F32 => CutensorAsk::Run(CutensorDesc::D16F),
            _ => CutensorAsk::No("the cuTENSOR table has no 16F row for complex inputs"),
        },
        ComputePolicy::Reduced(Reduction::Bf16) => match output {
            OutputType::F32 => CutensorAsk::Run(CutensorDesc::D16BF),
            _ => CutensorAsk::No("the cuTENSOR table has no 16BF row for complex inputs"),
        },
        ComputePolicy::Reduced(Reduction::Acc16F) => {
            CutensorAsk::No("16-bit accumulation applies to f16 and bf16 outputs only")
        },
        ComputePolicy::Emulated => CutensorAsk::No(
            "cuTENSOR has no descriptor that provably preserves f32 accuracy (9X16BF and 4X16F execute TF32 on \
             hardware without the feature)",
        ),
        ComputePolicy::Performant => unreachable!("handled by the caller"),
    }
}

/// `f64` / `c64` storage: no reduced-precision descriptor; the emulation is
/// the INT8 fixed-point one.
#[cfg(not(rstsr_hip))]
fn cutensor_controls_64f(mode: ComputeMode, flags: &CudaRuntimeFlags, cc: (i32, i32)) -> CutensorAsk {
    match mode.policy {
        ComputePolicy::Effective | ComputePolicy::Pedantic => CutensorAsk::Run(CutensorDesc::D64F),
        ComputePolicy::Reduced(_) => {
            CutensorAsk::No("the cuTENSOR table lists no reduced-precision descriptor for f64 storage")
        },
        ComputePolicy::Emulated => {
            if mode.precision.is_some() {
                return CutensorAsk::No("cuTENSOR has no fixed mantissa control");
            }
            if flags.verify_compute {
                return CutensorAsk::No(
                    "cuTENSOR provides no mantissa readback; disable verify_compute or append ComputePolicy::Effective",
                );
            }
            if flags.workspace_policy.cap_bytes() == 0 {
                return CutensorAsk::No(
                    "emulated policy requires a non-zero workspace; workspace_policy permits 0 bytes",
                );
            }
            // vendor-documented architecture requirement; no runtime verification exists
            if cc.0 < 9 {
                return CutensorAsk::No(
                    "8XINT8 FP64 emulation requires compute capability 9.0 or newer (Hopper; the vendor's \
                     documented requirement, no runtime query exists)",
                );
            }
            CutensorAsk::Run(CutensorDesc::D8XInt8)
        },
        ComputePolicy::Performant => unreachable!("handled by the caller"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg_attr(rstsr_hip, allow(unused_imports))]
    use crate::compute_mode::{ComputeMode, WorkspacePolicy};

    fn default_flags() -> CudaRuntimeFlags {
        CudaRuntimeFlags::default()
    }

    /// The descriptor a policy resolves to, or `None` when it is refused.
    fn run(output: OutputType, mode: ComputeMode, cc: (i32, i32)) -> Option<CutensorDesc> {
        match cutensor_controls(output, mode, &default_flags(), cc) {
            CutensorAsk::Run(desc) => Some(desc),
            CutensorAsk::No(_) => None,
        }
    }

    /// The refusal reason of a policy that must be refused.
    fn why(output: OutputType, mode: ComputeMode, cc: (i32, i32)) -> &'static str {
        match cutensor_controls(output, mode, &default_flags(), cc) {
            CutensorAsk::Run(desc) => panic!("{output:?}/{:?} must be refused, got {desc:?}", mode.policy),
            CutensorAsk::No(why) => why,
        }
    }

    /// `Effective` and `Pedantic` run the strict descriptor on every output
    /// family; 16-bit storage shares `32F` (the only row the table lists).
    #[test]
    fn effective_and_pedantic_are_strict() {
        for policy in [ComputePolicy::Effective, ComputePolicy::Pedantic] {
            let mode = ComputeMode::new(policy);
            for output in [OutputType::F32, OutputType::C32] {
                assert_eq!(run(output, mode, (9, 0)), Some(CutensorDesc::D32F));
            }
            for output in [OutputType::F64, OutputType::C64] {
                assert_eq!(run(output, mode, (7, 5)), Some(CutensorDesc::D64F));
            }
            for output in [OutputType::F16, OutputType::BF16] {
                assert_eq!(run(output, mode, (7, 5)), Some(CutensorDesc::D32F));
            }
        }
    }

    /// `Performant` never fits, on every output; the reason names the next
    /// policy to try.
    #[test]
    fn performant_never_fits() {
        for output in OutputType::ALL {
            let reason = why(output, ComputeMode::performant(), (10, 0));
            assert_eq!(reason, PERFORMANT_WHY);
            #[cfg(not(rstsr_hip))]
            assert!(reason.contains("[Emulated, Effective]"), "{reason}");
            #[cfg(rstsr_hip)]
            assert!(
                reason.contains("Effective") && !reason.contains("[Emulated, Effective]"),
                "HIP must not recommend the Emulated route: {reason}"
            );
        }
    }

    /// The `f32`/`c32` reduction table: TF32 for both, half-width products
    /// for `f32` only, everything else refused with its own reason.
    #[test]
    fn reduced_32f_table() {
        #[cfg(rstsr_hip)]
        {
            for output in [OutputType::F32, OutputType::C32] {
                for reduction in [Reduction::Tf32, Reduction::Fp16, Reduction::Bf16, Reduction::Acc16F] {
                    let reason = why(output, ComputeMode::reduced(reduction), (7, 5));
                    assert!(reason.contains("reduced-precision"), "{reason}");
                }
            }
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            assert_eq!(run(OutputType::F32, ComputeMode::reduced(Reduction::Tf32), (7, 5)), Some(CutensorDesc::DTf32));
            assert_eq!(run(OutputType::C32, ComputeMode::reduced(Reduction::Tf32), (7, 5)), Some(CutensorDesc::DTf32));
            assert_eq!(run(OutputType::F32, ComputeMode::reduced(Reduction::Fp16), (7, 5)), Some(CutensorDesc::D16F));
            assert_eq!(run(OutputType::F32, ComputeMode::reduced(Reduction::Bf16), (7, 5)), Some(CutensorDesc::D16BF));
            assert_eq!(
                why(OutputType::C32, ComputeMode::reduced(Reduction::Fp16), (7, 5)),
                "the cuTENSOR table has no 16F row for complex inputs"
            );
            assert_eq!(
                why(OutputType::C32, ComputeMode::reduced(Reduction::Bf16), (7, 5)),
                "the cuTENSOR table has no 16BF row for complex inputs"
            );
            assert_eq!(
                why(OutputType::F32, ComputeMode::reduced(Reduction::Acc16F), (7, 5)),
                "16-bit accumulation applies to f16 and bf16 outputs only"
            );
        }
    }

    /// The 64-bit reduction table: every reduction is refused.
    #[test]
    fn reduced_64f_table() {
        for reduction in [Reduction::Tf32, Reduction::Fp16, Reduction::Bf16, Reduction::Acc16F] {
            for output in [OutputType::F64, OutputType::C64] {
                let reason = why(output, ComputeMode::reduced(reduction), (9, 0));
                #[cfg(rstsr_hip)]
                assert!(reason.contains("reduced-precision"), "{reason}");
                #[cfg(not(rstsr_hip))]
                assert_eq!(reason, "the cuTENSOR table lists no reduced-precision descriptor for f64 storage");
            }
        }
    }

    /// The 16-bit reduction table: 16-bit accumulation in the storage format,
    /// the product reductions refused.
    #[test]
    fn reduced_half_table() {
        #[cfg(rstsr_hip)]
        {
            for reduction in [Reduction::Tf32, Reduction::Fp16, Reduction::Bf16, Reduction::Acc16F] {
                for output in [OutputType::F16, OutputType::BF16] {
                    let reason = why(output, ComputeMode::reduced(reduction), (7, 5));
                    assert!(reason.contains("reduced-precision"), "{reason}");
                }
            }
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            assert_eq!(run(OutputType::F16, ComputeMode::reduced(Reduction::Acc16F), (7, 5)), Some(CutensorDesc::D16F));
            assert_eq!(
                run(OutputType::BF16, ComputeMode::reduced(Reduction::Acc16F), (7, 5)),
                Some(CutensorDesc::D16BF)
            );
            for reduction in [Reduction::Tf32, Reduction::Fp16, Reduction::Bf16] {
                for output in [OutputType::F16, OutputType::BF16] {
                    assert_eq!(
                        why(output, ComputeMode::reduced(reduction), (7, 5)),
                        "16-bit storage takes a 16-bit product or 32F only"
                    );
                }
            }
            assert_eq!(
                why(OutputType::F32, ComputeMode::reduced(Reduction::Acc16F), (7, 5)),
                "16-bit accumulation applies to f16 and bf16 outputs only"
            );
        }
    }

    /// `Emulated` on `f32`/`c32` is refused: no descriptor provably preserves
    /// the accuracy.
    #[test]
    fn emulated_32f_is_refused() {
        for output in [OutputType::F32, OutputType::C32] {
            let reason = why(output, ComputeMode::emulated(), (10, 0));
            #[cfg(rstsr_hip)]
            assert!(reason.contains("emulation controls"), "{reason}");
            #[cfg(not(rstsr_hip))]
            assert!(reason.contains("provably preserves f32 accuracy"), "{reason}");
        }
    }

    /// `Emulated` on 16-bit storage is refused.
    #[test]
    fn emulated_half_is_refused() {
        for output in [OutputType::F16, OutputType::BF16] {
            let reason = why(output, ComputeMode::emulated(), (10, 0));
            #[cfg(rstsr_hip)]
            assert!(reason.contains("emulation controls"), "{reason}");
            #[cfg(not(rstsr_hip))]
            assert_eq!(reason, "cuTENSOR has no emulation for 16-bit storage");
        }
    }

    /// `Emulated` on 64-bit storage: `8XINT8` on Hopper and newer, a fixed
    /// mantissa count refused, pre-Hopper refused by the vendor's documented
    /// requirement.
    #[test]
    fn emulated_64f_table() {
        #[cfg(rstsr_hip)]
        {
            for output in [OutputType::F64, OutputType::C64] {
                let reason = why(output, ComputeMode::emulated(), (9, 0));
                assert!(reason.contains("emulation controls"), "{reason}");
            }
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            assert_eq!(run(OutputType::F64, ComputeMode::emulated(), (9, 0)), Some(CutensorDesc::D8XInt8));
            assert_eq!(run(OutputType::C64, ComputeMode::emulated(), (12, 0)), Some(CutensorDesc::D8XInt8));
            let reason = why(OutputType::F64, ComputeMode::emulated_fixed(52), (9, 0));
            assert_eq!(reason, "cuTENSOR has no fixed mantissa control");
            let reason = why(OutputType::C64, ComputeMode::emulated(), (8, 7));
            assert!(reason.contains("compute capability 9.0 or newer"), "{reason}");
            let reason = why(OutputType::F64, ComputeMode::emulated_fixed(52), (8, 0));
            // the mantissa refusal precedes the architecture check
            assert_eq!(reason, "cuTENSOR has no fixed mantissa control");

            // `verify_compute` refuses `Emulated` (no readback on cuTENSOR)
            let mut verified = default_flags();
            verified.verify_compute = true;
            for output in [OutputType::F64, OutputType::C64] {
                match cutensor_controls(output, ComputeMode::emulated(), &verified, (10, 0)) {
                    CutensorAsk::No(reason) => assert!(reason.contains("verify_compute"), "{reason}"),
                    CutensorAsk::Run(desc) => panic!("verify_compute must refuse {output:?} Emulated, got {desc:?}"),
                }
            }

            // `WorkspacePolicy::None` refuses `Emulated` (0-byte cap always falls back to native
            // 64F)
            let mut no_ws = default_flags();
            no_ws.workspace_policy = WorkspacePolicy::None;
            for output in [OutputType::F64, OutputType::C64] {
                match cutensor_controls(output, ComputeMode::emulated(), &no_ws, (10, 0)) {
                    CutensorAsk::No(reason) => assert!(reason.contains("workspace_policy"), "{reason}"),
                    CutensorAsk::Run(desc) => {
                        panic!("WorkspacePolicy::None must refuse {output:?} Emulated, got {desc:?}")
                    },
                }
            }
        }
    }

    /// `CutensorDesc::resolve` never panics: an error without the library,
    /// the descriptor with it.
    #[test]
    fn resolve_never_panics() {
        for desc in [
            CutensorDesc::D32F,
            CutensorDesc::D64F,
            CutensorDesc::DTf32,
            CutensorDesc::D16F,
            CutensorDesc::D16BF,
            CutensorDesc::D8XInt8,
        ] {
            let _ = desc.resolve();
        }
    }
}
