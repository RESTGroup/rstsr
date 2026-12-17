//! The matmul drivers: the candidate table and the ordered dispatch.
//!
//! A driver takes a resolved [`Problem`] and answers with a [`Verdict`]: it ran, or it declined
//! with the reason. Selection is the candidate table of the plan ([`candidates`]), in the chain
//! order, filtered by the enabled set ([`MatMulDrivers`]); every driver that can serve the
//! triple is tried in turn until one runs. An error is returned only when nothing ran.
//!
//! A driver that declines never enqueues anything, so fall-through cannot change the answer.
//!
//! The three cuBLAS drivers share the argument derivation ([`cublas::prepare`]): which layouts
//! they can express is one rule, whatever entry is called.

#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::any::TypeId;

use super::flags::{MatMulDrivers, MatMulUseSyrk};
use super::geom::GemmGeom;
use crate::compute_mode::{
    dtype_name, format_ws, resolve_rules_for_output, triple_name, ComputeMode, ComputePolicy, MatMulResolution,
    MatMulRoute, OutputType, Reduction, ResolutionVerdict, ResolvedRule, WorkspaceSizing,
};
use crate::dtype::CudaDType;
use crate::prelude_dev::*;
use cudarc::cublas::sys;
pub(crate) use naive::NaiveScalar;

pub(crate) mod cublas;
pub(crate) mod cublas_ex;
pub(crate) mod cublas_lt;
pub(crate) mod naive;
pub(crate) mod syrk;
pub(crate) mod tiled;

/// One matmul driver of the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GemmDriver {
    /// cuBLASLt.
    CublasLt,
    /// `cublasGemmEx` / `cublasGemmStridedBatchedEx`.
    CublasEx,
    /// The typed classic entries (`cublasSgemm`, `cublasDgemm`, ...).
    Cublas,
    /// The tiled SIMT kernel (`drivers/tiled.rs`).
    Tiled,
    /// The universal elementwise kernel (`drivers/naive.rs`).
    Naive,
}

impl GemmDriver {
    /// Every driver, in the chain order.
    pub const ALL: [Self; 5] = [Self::CublasLt, Self::CublasEx, Self::Cublas, Self::Tiled, Self::Naive];

    /// Lower-case name, for messages.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CublasLt => "cublasLt",
            Self::CublasEx => "cublasEx",
            Self::Cublas => "cublas",
            Self::Tiled => "tiled",
            Self::Naive => "naive",
        }
    }

    /// The enable-set bit of this driver.
    pub const fn flag(self) -> MatMulDrivers {
        let bit = match self {
            Self::CublasLt => 0,
            Self::CublasEx => 1,
            Self::Cublas => 2,
            Self::Tiled => 3,
            Self::Naive => 4,
        };
        MatMulDrivers::from_bits(1 << bit)
    }
}

/// Why a driver did not take the problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The layout or the type triple is outside what the driver can express.
    Cannot(&'static str),
    /// cuBLAS answered with this status; nothing was enqueued.
    CublasStatus(cudarc::cublas::sys::cublasStatus_t),
    /// cuBLASLt answered with this status; nothing was enqueued.
    CublasLtStatus(cudarc::cublaslt::sys::cublasStatus_t),
    /// `libcublas` is not loadable on this machine.
    NoCublas,
    /// `libcublasLt` is not loadable on this machine.
    NoCublasLt,
    /// cuBLASLt offered no emulation-capable algorithm within this workspace cap.
    NoEmulationAlgo { cap: usize },
}

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cannot(what) => write!(f, "cannot serve: {what}"),
            Self::CublasStatus(status) => write!(f, "{} status {status:?}", crate::backend::BLAS),
            Self::CublasLtStatus(status) => write!(f, "{} status {status:?}", crate::backend::BLASLT),
            Self::NoCublas => write!(f, "{} is not loadable", crate::backend::LIBBLAS),
            Self::NoCublasLt => write!(f, "{} is not loadable", crate::backend::LIBBLASLT),
            Self::NoEmulationAlgo { cap: 0 } => write!(f, "no emulation-capable algorithm (0 B workspace cap)"),
            Self::NoEmulationAlgo { cap } => {
                write!(f, "no emulation-capable algorithm within {} workspace cap", format_ws(*cap))
            },
        }
    }
}

/// What a run reports about the workspace it used and the arithmetic it verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RunInfo {
    /// The workspace bytes the route provided or required (`0` when none).
    pub workspace_bytes: usize,
    /// How the workspace budget was sized.
    pub workspace_sizing: WorkspaceSizing,
    /// Retained mantissa bits read back from the device under `verify_compute` (`None` otherwise).
    pub verified: Option<u32>,
}

/// What a driver did with a problem.
pub(crate) enum Verdict {
    /// The product is enqueued.
    Ran(RunInfo),
    /// Nothing was enqueued; the next driver is asked.
    Declined(Refusal),
}

/// One resolved GEMM problem, ready for a driver.
pub(crate) struct Problem<'a, TA, TB, TC, TBuf> {
    pub device: &'a DeviceCuda,
    pub geom: GemmGeom,
    /// The output: `TC` or `MaybeUninit<TC>`. Never read when `read_c` is false.
    pub c: &'a CudaBuffer<TBuf>,
    pub a: &'a CudaBuffer<TA>,
    pub b: &'a CudaBuffer<TB>,
    pub alpha: TC,
    pub beta: TC,
    /// Whether the driver must add `beta * c`; false means `c` holds nothing to read.
    pub read_c: bool,
}

/// The problem's three buffers read as `A`, `B`, `C`.
pub(crate) struct Buffers<'a, A, B, C> {
    pub c: &'a CudaBuffer<C>,
    pub a: &'a CudaBuffer<A>,
    pub b: &'a CudaBuffer<B>,
}

impl<TA, TB, TC, TBuf> Problem<'_, TA, TB, TC, TBuf> {
    /// The buffers read as `A`, `B`, `C`, or `None` unless `TA == A`, `TB == B` and `TC == C`.
    ///
    /// The cuBLAS drivers check the triple at run time and re-type the buffers, instead of
    /// widening their bounds to every dtype.
    pub fn retyped<'a, A: 'static, B: 'static, C: 'static>(&'a self) -> Option<Buffers<'a, A, B, C>>
    where
        TA: 'static,
        TB: 'static,
        TC: 'static,
        TBuf: 'static,
    {
        if !(same::<TA, A>() && same::<TB, B>() && same::<TC, C>()) {
            return None;
        }
        Some(Buffers { c: self.c.view_as::<C>()?, a: self.a.view_as::<A>()?, b: self.b.view_as::<B>()? })
    }

    /// [`Self::retyped`] with one type for the three buffers.
    pub fn uniform<'a, T: Copy + 'static>(&'a self) -> Option<Buffers<'a, T, T, T>>
    where
        TA: 'static,
        TB: 'static,
        TC: 'static,
        TBuf: 'static,
    {
        self.retyped::<T, T, T>()
    }
}

/// `x` of the output type `TC`, as the scale type `S` of its family (the type itself, or `f32`
/// from a half output); `None` if `TC` is not of `S`'s family.
pub(crate) fn scale<S: Copy + 'static, TC: Copy + 'static>(x: TC) -> Option<S> {
    /// `x`, read as `U`: valid only when `TC` is known to be `U` (checked by `TypeId`).
    macro_rules! read {
        ($u:ty) => {
            unsafe { *(&x as *const TC as *const $u) }
        };
    }
    if same::<S, TC>() {
        return Some(read!(S));
    }
    // a half output takes `f32` scales: convert the value, then name it `S`
    let f = if same::<TC, half::f16>() {
        f32::from(read!(half::f16))
    } else if same::<TC, half::bf16>() {
        f32::from(read!(half::bf16))
    } else {
        return None;
    };
    if !same::<S, f32>() {
        return None;
    }
    Some(unsafe { *(&f as *const f32 as *const S) })
}

pub(crate) use crate::dtype::AlignedScale;

fn same<T: 'static, U: 'static>() -> bool {
    TypeId::of::<T>() == TypeId::of::<U>()
}

/// The `cudaDataType_t` of the three matrices, named after the **geom** operands (cuBLAS's slot
/// `A` holds `geom.b`; see [`cublas::prepare`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CublasGemmTypes {
    pub a: sys::cudaDataType_t,
    pub b: sys::cudaDataType_t,
    pub c: sys::cudaDataType_t,
}

/// The storage triple of one call, with the compute mode it was resolved to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CublasPlan {
    /// `f32 x f32 -> f32`.
    F32(ComputeMode),
    /// `f64 x f64 -> f64`.
    F64(ComputeMode),
    /// `Complex<f32>` throughout.
    C32(ComputeMode),
    /// `Complex<f64>` throughout.
    C64(ComputeMode),
    /// `f16 x f16 -> f16`.
    F16(ComputeMode),
    /// `f16 x f16 -> f32`.
    F16F32(ComputeMode),
    /// `bf16 x bf16 -> bf16`.
    BF16(ComputeMode),
    /// `bf16 x bf16 -> f32`.
    BF16F32(ComputeMode),
    /// No cuBLAS problem: integers, or operands of different dtypes.
    None,
}

impl CublasPlan {
    /// The compute mode of the plan, or `None` without a cuBLAS problem.
    pub fn mode(self) -> Option<ComputeMode> {
        match self {
            Self::F32(m)
            | Self::F64(m)
            | Self::C32(m)
            | Self::C64(m)
            | Self::F16(m)
            | Self::F16F32(m)
            | Self::BF16(m)
            | Self::BF16F32(m) => Some(m),
            Self::None => None,
        }
    }

    /// The `cudaDataType_t` of the three matrices, in **geom** operand order (`a`, `b`, output);
    /// `None` without a cuBLAS problem.
    pub fn gemm_types(self) -> Option<CublasGemmTypes> {
        use sys::cudaDataType_t as D;
        let (a, b, c) = match self {
            Self::F32(_) => (D::CUDA_R_32F, D::CUDA_R_32F, D::CUDA_R_32F),
            Self::F64(_) => (D::CUDA_R_64F, D::CUDA_R_64F, D::CUDA_R_64F),
            Self::C32(_) => (D::CUDA_C_32F, D::CUDA_C_32F, D::CUDA_C_32F),
            Self::C64(_) => (D::CUDA_C_64F, D::CUDA_C_64F, D::CUDA_C_64F),
            Self::F16(_) => (D::CUDA_R_16F, D::CUDA_R_16F, D::CUDA_R_16F),
            Self::F16F32(_) => (D::CUDA_R_16F, D::CUDA_R_16F, D::CUDA_R_32F),
            Self::BF16(_) => (D::CUDA_R_16BF, D::CUDA_R_16BF, D::CUDA_R_16BF),
            Self::BF16F32(_) => (D::CUDA_R_16BF, D::CUDA_R_16BF, D::CUDA_R_32F),
            Self::None => return None,
        };
        Some(CublasGemmTypes { a, b, c })
    }

    /// The `half` scales of a 16-bit accumulation, as opposed to the `f32` scales of the other
    /// half-output plans.
    pub fn half_scales(self) -> bool {
        matches!(self, Self::F16(mode) if mode.policy == ComputePolicy::Reduced(Reduction::Acc16F))
    }

    /// The `cublasGemmEx`/cuBLASLt compute type, or the reason the policy does not apply.
    ///
    /// The value is the ABI-stable header number, so the loaded library decides whether it can run
    /// it; a runtime capability check (not this function) refuses a policy the library cannot.
    pub fn compute(self) -> core::result::Result<u32, &'static str> {
        match self {
            Self::F32(m) | Self::C32(m) | Self::F16F32(m) | Self::BF16F32(m) => compute_32f(m.policy),
            Self::F64(m) | Self::C64(m) => compute_64f(m.policy),
            Self::F16(m) => compute_16f(m.policy),
            Self::BF16(m) => compute_bf16(m.policy),
            Self::None => Err(crate::backend::NO_GEMM_PROBLEM),
        }
    }
}

/// The compute type of a 32F-family storage triple.
fn compute_32f(policy: ComputePolicy) -> core::result::Result<u32, &'static str> {
    use crate::cublas_wrap::symbols as s;
    match policy {
        ComputePolicy::Effective => Ok(s::CUBLAS_COMPUTE_32F),
        ComputePolicy::Pedantic => Ok(s::CUBLAS_COMPUTE_32F_PEDANTIC),
        ComputePolicy::Reduced(Reduction::Tf32) => Ok(s::CUBLAS_COMPUTE_32F_FAST_TF32),
        ComputePolicy::Reduced(Reduction::Fp16) => Ok(s::CUBLAS_COMPUTE_32F_FAST_16F),
        ComputePolicy::Reduced(Reduction::Bf16) => Ok(s::CUBLAS_COMPUTE_32F_FAST_16BF),
        ComputePolicy::Emulated => Ok(s::CUBLAS_COMPUTE_32F_EMULATED_16BFX9),
        // non-emulation is acceptable: fall back to plain arithmetic when the library has no
        // emulation strategy to ask for
        ComputePolicy::Performant => {
            if s::has_emulation_strategy() {
                Ok(s::CUBLAS_COMPUTE_32F_EMULATED_16BFX9)
            } else {
                Ok(s::CUBLAS_COMPUTE_32F)
            }
        },
        ComputePolicy::Reduced(Reduction::Acc16F) => Err("16-bit accumulation applies to f16 x f16 -> f16 only"),
    }
}

/// The compute type of a 64F-family storage triple.
fn compute_64f(policy: ComputePolicy) -> core::result::Result<u32, &'static str> {
    use crate::cublas_wrap::symbols as s;
    match policy {
        ComputePolicy::Effective => Ok(s::CUBLAS_COMPUTE_64F),
        ComputePolicy::Pedantic => Ok(s::CUBLAS_COMPUTE_64F_PEDANTIC),
        ComputePolicy::Emulated => Ok(s::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT),
        ComputePolicy::Performant => {
            if s::has_emulation_strategy() && s::has_fixedpoint_mantissa_control() {
                Ok(s::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT)
            } else {
                Ok(s::CUBLAS_COMPUTE_64F)
            }
        },
        _ => Err("this compute policy does not apply to a 64-bit output"),
    }
}

/// The compute type of an `f16` output.
fn compute_16f(policy: ComputePolicy) -> core::result::Result<u32, &'static str> {
    use crate::cublas_wrap::symbols as s;
    match policy {
        ComputePolicy::Effective => Ok(s::CUBLAS_COMPUTE_32F),
        ComputePolicy::Pedantic => Ok(s::CUBLAS_COMPUTE_32F_PEDANTIC),
        ComputePolicy::Reduced(Reduction::Acc16F) => Ok(s::CUBLAS_COMPUTE_16F),
        _ => Err("this compute policy does not apply to an f16 output"),
    }
}

/// The compute type of a `bf16` output.
fn compute_bf16(policy: ComputePolicy) -> core::result::Result<u32, &'static str> {
    use crate::cublas_wrap::symbols as s;
    match policy {
        ComputePolicy::Effective => Ok(s::CUBLAS_COMPUTE_32F),
        ComputePolicy::Pedantic => Ok(s::CUBLAS_COMPUTE_32F_PEDANTIC),
        _ => Err("bf16 has no 16-bit accumulation"),
    }
}

/// The storage triple of one call, apart from the compute mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TripleKind {
    F32,
    F64,
    C32,
    C64,
    F16,
    F16F32,
    BF16,
    BF16F32,
    None,
}

fn triple_kind<TA: 'static, TB: 'static, TC: 'static>() -> TripleKind {
    use num::Complex;
    if same::<TC, f32>() {
        if same::<TA, f32>() && same::<TB, f32>() {
            TripleKind::F32
        } else if same::<TA, half::f16>() && same::<TB, half::f16>() {
            TripleKind::F16F32
        } else if same::<TA, half::bf16>() && same::<TB, half::bf16>() {
            TripleKind::BF16F32
        } else {
            TripleKind::None
        }
    } else if same::<TC, f64>() {
        if same::<TA, f64>() && same::<TB, f64>() {
            TripleKind::F64
        } else {
            TripleKind::None
        }
    } else if same::<TC, Complex<f32>>() {
        if same::<TA, Complex<f32>>() && same::<TB, Complex<f32>>() {
            TripleKind::C32
        } else {
            TripleKind::None
        }
    } else if same::<TC, Complex<f64>>() {
        if same::<TA, Complex<f64>>() && same::<TB, Complex<f64>>() {
            TripleKind::C64
        } else {
            TripleKind::None
        }
    } else if same::<TC, half::f16>() {
        if same::<TA, half::f16>() && same::<TB, half::f16>() {
            TripleKind::F16
        } else {
            TripleKind::None
        }
    } else if same::<TC, half::bf16>() {
        if same::<TA, half::bf16>() && same::<TB, half::bf16>() {
            TripleKind::BF16
        } else {
            TripleKind::None
        }
    } else {
        TripleKind::None
    }
}

/// The plan of one call: the storage triple with the mode it serves, or the reason the mode does
/// not fit that triple.
///
/// Applicability (a mismatch is "does not fit", never a silent downgrade):
/// - `Effective` and `Pedantic` serve every triple.
/// - `Reduced(Tf32)` serves `f32 x f32 -> f32` and `Complex<f32>` throughout.
/// - `Reduced(Fp16 | Bf16)` serves `f32 x f32 -> f32` only.
/// - `Reduced(Acc16F)` serves `f16 x f16 -> f16` only (`bf16` has no 16-bit accumulation).
/// - `Emulated` serves `f32 x f32 -> f32`, `f64 x f64 -> f64` and `Complex<f64>` throughout.
/// - `Performant` serves every floating-point and complex output: a non-emulation algorithm is
///   acceptable, so the half triples and the mixed triples (which run on the naive kernel) fit too.
/// - A fixed mantissa count fits `f64`/`c64` and no `f32` output (BF16x9 has no mantissa control).
pub(crate) fn plan<TA: 'static, TB: 'static, TC: 'static>(
    mode: ComputeMode,
) -> core::result::Result<CublasPlan, &'static str> {
    let kind = triple_kind::<TA, TB, TC>();
    let floating_output = OutputType::of_type::<TC>().is_some();
    let fits = match mode.policy {
        ComputePolicy::Effective | ComputePolicy::Pedantic => true,
        ComputePolicy::Reduced(Reduction::Tf32) => matches!(kind, TripleKind::F32 | TripleKind::C32),
        ComputePolicy::Reduced(Reduction::Fp16 | Reduction::Bf16) => matches!(kind, TripleKind::F32),
        ComputePolicy::Reduced(Reduction::Acc16F) => matches!(kind, TripleKind::F16),
        ComputePolicy::Emulated => matches!(kind, TripleKind::F32 | TripleKind::F64 | TripleKind::C64),
        ComputePolicy::Performant => floating_output,
    };
    if !fits {
        return Err(match mode.policy {
            ComputePolicy::Reduced(_) => "the reduced-precision policy does not apply to this type triple",
            ComputePolicy::Emulated => "floating-point emulation is not available for this type triple",
            ComputePolicy::Performant => "the performant policy applies to floating-point and complex outputs only",
            _ => "the policy does not apply to this type triple",
        });
    }
    if mode.precision.is_some() {
        if matches!(kind, TripleKind::F32 | TripleKind::F16F32 | TripleKind::BF16F32) {
            return Err("the BF16x9 emulation has no fixed mantissa control");
        }
        if !matches!(kind, TripleKind::F64 | TripleKind::C64) {
            return Err("a fixed mantissa bit count applies to f64 and c64 outputs only");
        }
    }
    Ok(match kind {
        TripleKind::F32 => CublasPlan::F32(mode),
        TripleKind::F64 => CublasPlan::F64(mode),
        TripleKind::C32 => CublasPlan::C32(mode),
        TripleKind::C64 => CublasPlan::C64(mode),
        TripleKind::F16 => CublasPlan::F16(mode),
        TripleKind::F16F32 => CublasPlan::F16F32(mode),
        TripleKind::BF16 => CublasPlan::BF16(mode),
        TripleKind::BF16F32 => CublasPlan::BF16F32(mode),
        TripleKind::None => CublasPlan::None,
    })
}

/// An ordered candidate list: at most one entry per driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Chain {
    list: [GemmDriver; N],
    len: u8,
}

/// The number of drivers.
const N: usize = GemmDriver::ALL.len();

impl Chain {
    const EMPTY: [GemmDriver; N] = [GemmDriver::Naive; N];

    fn new(list: &[GemmDriver]) -> Self {
        let mut out = Self { list: Self::EMPTY, len: list.len() as u8 };
        out.list[..list.len()].copy_from_slice(list);
        out
    }

    pub fn iter(&self) -> impl Iterator<Item = GemmDriver> + '_ {
        self.list[..self.len as usize].iter().copied()
    }
}

/// The rows of the table with the tiled kernel: every driver, in the chain order.
const ACCELERATED: [GemmDriver; 5] = GemmDriver::ALL;

/// The drivers that can serve `plan`, in the chain order.
///
/// Pure: a table lookup on the plan, with no layout input. (Layout decides whether a listed driver
/// *can*; that is the run-time fall-through.)
///
/// | plan | policy | candidates in order |
/// |---|---|---|
/// | `f32 -> f32` | `Effective`, `Pedantic`, `Performant`, `Reduced(..)` | cuBLASLt, `cublasEx`, cuBLAS, tiled, naive |
/// | `f64 -> f64` | `Effective`, `Pedantic`, `Performant` | cuBLASLt, `cublasEx`, cuBLAS, tiled, naive |
/// | `c32`, `c64` | `Effective`, `Pedantic`, `Performant` | cuBLASLt, `cublasEx`, cuBLAS, naive |
/// | half triples | `Effective`, `Pedantic`, `Performant`, `Reduced(Acc16F)` | cuBLASLt, `cublasEx`, naive |
/// | `f32`/`f64`/`c64` | `Emulated` | cuBLASLt, `cublasEx`, cuBLAS |
/// | anything else | any | naive |
///
/// The tiled and naive kernels keep serving the accuracy they meet or exceed (`Effective`,
/// `Pedantic`, `Performant`, `Reduced`); they cannot emulate, so an `Emulated` rule has the cuBLAS
/// drivers only.
pub(crate) fn candidates(plan: CublasPlan) -> Chain {
    let Some(mode) = plan.mode() else {
        return Chain::new(&[GemmDriver::Naive]);
    };
    if mode.policy == ComputePolicy::Emulated {
        return Chain::new(&[GemmDriver::CublasLt, GemmDriver::CublasEx, GemmDriver::Cublas]);
    }
    match plan {
        CublasPlan::None => Chain::new(&[GemmDriver::Naive]),
        CublasPlan::F32(_) | CublasPlan::F64(_) => Chain::new(&ACCELERATED),
        CublasPlan::C32(_) | CublasPlan::C64(_) => {
            Chain::new(&[GemmDriver::CublasLt, GemmDriver::CublasEx, GemmDriver::Cublas, GemmDriver::Naive])
        },
        CublasPlan::F16(_) | CublasPlan::F16F32(_) | CublasPlan::BF16(_) | CublasPlan::BF16F32(_) => {
            Chain::new(&[GemmDriver::CublasLt, GemmDriver::CublasEx, GemmDriver::Naive])
        },
    }
}

/// The serving note of one driver, for the capability report.
fn driver_note(driver: GemmDriver) -> &'static str {
    match driver {
        GemmDriver::CublasLt => crate::backend::DRIVER_NOTE_LT,
        GemmDriver::CublasEx => crate::backend::DRIVER_NOTE_EX,
        GemmDriver::Cublas => crate::backend::DRIVER_NOTE_CLASSIC,
        GemmDriver::Tiled => "served by the in-house tiled kernel",
        GemmDriver::Naive => "served by the in-house naive kernel",
    }
}

/// Whether one GEMM `(output, policy)` triple passes the shared capability gates, without
/// launching anything, querying heuristics or allocating workspace.
///
/// Pure host evaluation of the same gates the drivers run: [`plan`] on the same-dtype
/// `(output, output -> output)` triple, [`candidates`], and the per-driver controls
/// ([`cublas_lt::controls`], [`cublas_ex::controls`],
/// [`crate::cublas_wrap::gate::classic_gemm_controls`]). Returns whether at least one
/// enabled candidate serves the policy, and the first refusal reason otherwise.
pub(crate) fn gemm_capability(
    output: OutputType,
    policy: ComputePolicy,
    flags: &CudaRuntimeFlags,
    cc: (i32, i32),
    cublas_version: Option<i32>,
    cublaslt_version: Option<usize>,
) -> (bool, &'static str) {
    use self::cublas_ex::ExAsk;
    use crate::cublas_wrap::gate::{classic_gemm_controls, ClassicAsk, CublasRuntime};
    use num::Complex;

    let mode = ComputeMode::new(policy);
    let plan = match output {
        OutputType::F32 => plan::<f32, f32, f32>(mode),
        OutputType::F64 => plan::<f64, f64, f64>(mode),
        OutputType::C32 => plan::<Complex<f32>, Complex<f32>, Complex<f32>>(mode),
        OutputType::C64 => plan::<Complex<f64>, Complex<f64>, Complex<f64>>(mode),
        OutputType::F16 => plan::<half::f16, half::f16, half::f16>(mode),
        OutputType::BF16 => plan::<half::bf16, half::bf16, half::bf16>(mode),
    };
    let plan = match plan {
        Ok(plan) => plan,
        Err(why) => return (false, why),
    };
    let cublas_rt = CublasRuntime { cc, version: cublas_version };
    // the cuBLASLt route carries no gate of its own for the emulation workspace: it lives in the
    // build step, so mirror it here for `Emulated`. The mantissa readback needs no mirror: the
    // route wires it through the emulation descriptor, which `cublas_lt::controls` already
    // requires
    let lt_emulation_ready = policy != ComputePolicy::Emulated || flags.workspace_policy.cap_bytes() > 0;
    let mut first_refusal: Option<&'static str> = None;
    for driver in candidates(plan).iter() {
        if !flags.matmul_drivers.contains(driver.flag()) {
            continue;
        }
        let served = match driver {
            GemmDriver::CublasLt => {
                lt_emulation_ready && cublaslt_version.is_some() && cublas_lt::controls(plan, cc).is_ok()
            },
            GemmDriver::CublasEx => {
                cublas_version.is_some() && matches!(cublas_ex::controls(plan, flags, cublas_rt), ExAsk::Run(_))
            },
            GemmDriver::Cublas => {
                cublas_version.is_some()
                    && matches!(classic_gemm_controls(output, mode, flags, cublas_rt), ClassicAsk::Run(_))
            },
            GemmDriver::Tiled | GemmDriver::Naive => true,
        };
        if served {
            return (true, driver_note(driver));
        }
        if first_refusal.is_none() {
            first_refusal = Some(match driver {
                GemmDriver::CublasLt => match cublas_lt::controls(plan, cc) {
                    Err(Refusal::Cannot(why)) => why,
                    _ => "the cublasLt driver declined this policy",
                },
                GemmDriver::CublasEx => match cublas_ex::controls(plan, flags, cublas_rt) {
                    ExAsk::No(why) => why,
                    _ => "the cublasGemmEx driver declined this policy",
                },
                GemmDriver::Cublas => match classic_gemm_controls(output, mode, flags, cublas_rt) {
                    ClassicAsk::No(why) => why,
                    _ => "the classic gemm entries declined this policy",
                },
                GemmDriver::Tiled | GemmDriver::Naive => "the in-house kernels declined this policy",
            });
        }
    }
    (false, first_refusal.unwrap_or("every matmul driver is disabled by the `matmul_drivers` flag"))
}

/// Whether the symmetric form is tried before the chain: the layout condition of the BLAS devices
/// ([`CallerGeom::is_syrk`]), the same buffer for both operands, `beta` zero, one type, the output
/// type allowed by [`MatMulUseSyrk`], and the classic driver enabled (which owns the routine).
fn syrk_applies<TA: 'static, TB: 'static, TC: 'static, TBuf>(
    p: &Problem<'_, TA, TB, TC, TBuf>,
    enabled: MatMulDrivers,
    use_syrk: MatMulUseSyrk,
) -> bool {
    syrk_applies_layout::<TA, TB, TC>(
        &p.geom,
        std::ptr::eq(p.a.device_ptr() as *const u8, p.b.device_ptr() as *const u8),
        p.read_c,
        enabled,
        use_syrk,
    )
}

/// [`syrk_applies`] on the geometry alone (the resolution path has no buffers).
fn syrk_applies_layout<TA: 'static, TB: 'static, TC: 'static>(
    geom: &GemmGeom,
    same_ab_buf: bool,
    read_c: bool,
    enabled: MatMulDrivers,
    use_syrk: MatMulUseSyrk,
) -> bool {
    same::<TA, TB>()
        && same::<TB, TC>()
        && !read_c
        && geom.n_batch == 1
        && geom.caller().is_syrk()
        && same_ab_buf
        && use_syrk.takes::<TC>()
        && enabled.contains(GemmDriver::Cublas.flag())
}

/// One dispatch attempt: a rule, the route, and why it did or did not run.
struct Attempt {
    /// Index among the matching declared rules (or per-call modes); `None` for the built-in.
    rule_index: Option<usize>,
    /// The rule's compute mode.
    mode: ComputeMode,
    /// The route attempted; `None` when no route was reached for this rule.
    route: Option<MatMulRoute>,
    outcome: AttemptOutcome,
}

/// What one dispatch attempt did.
enum AttemptOutcome {
    /// The route enqueued the product, with the workspace it used.
    Ran(RunInfo),
    /// The route declined; the next one is asked.
    Declined(Refusal),
    /// The rule does not fit the type triple.
    DoesNotFit(&'static str),
    /// The rule fits, but none of its candidate drivers is enabled.
    NoEnabledRoute(Chain),
}

impl Attempt {
    fn ran(rule: &ResolvedRule, route: MatMulRoute, info: RunInfo) -> Self {
        Self { rule_index: rule.rule_index, mode: rule.mode, route: Some(route), outcome: AttemptOutcome::Ran(info) }
    }

    fn declined(rule: &ResolvedRule, route: MatMulRoute, refusal: Refusal) -> Self {
        Self {
            rule_index: rule.rule_index,
            mode: rule.mode,
            route: Some(route),
            outcome: AttemptOutcome::Declined(refusal),
        }
    }

    fn does_not_fit(rule: &ResolvedRule, reason: &'static str) -> Self {
        Self { rule_index: rule.rule_index, mode: rule.mode, route: None, outcome: AttemptOutcome::DoesNotFit(reason) }
    }

    fn no_enabled_route(rule: &ResolvedRule, chain: Chain) -> Self {
        Self {
            rule_index: rule.rule_index,
            mode: rule.mode,
            route: None,
            outcome: AttemptOutcome::NoEnabledRoute(chain),
        }
    }
}

/// Format one trace line for an attempt that reached a route.
fn trace_attempt<TA, TB, TC, TBuf>(
    p: &Problem<'_, TA, TB, TC, TBuf>,
    flags: &crate::flags::CudaRuntimeFlags,
    attempt: &Attempt,
) where
    TA: CudaDType,
    TB: CudaDType,
    TC: CudaDType,
{
    if !flags.trace_matmul {
        return;
    }
    let Some(route) = attempt.route else {
        return;
    };
    let (workspace_bytes, workspace_sizing, verified, verdict) = match &attempt.outcome {
        AttemptOutcome::Ran(info) => {
            (info.workspace_bytes, info.workspace_sizing, info.verified, ResolutionVerdict::Ran)
        },
        AttemptOutcome::Declined(reason) => {
            (0, WorkspaceSizing::None, None, ResolutionVerdict::Declined(reason.to_string()))
        },
        AttemptOutcome::DoesNotFit(_) | AttemptOutcome::NoEnabledRoute(_) => return,
    };
    let resolution = MatMulResolution {
        triple: triple_name::<TA, TB, TC>(),
        output: OutputType::of_type::<TC>(),
        rule_index: attempt.rule_index,
        policy: attempt.mode.policy,
        precision: attempt.mode.precision,
        driver: Some(route),
        workspace_bytes,
        workspace_sizing,
        verdict,
        verified,
    };
    let g = &p.geom;
    eprintln!("{}", resolution.trace_line(g.m, g.k, g.n, g.n_batch));
}

/// The failure of an exhausted rule list: the triple, the shape, the rules and every reason.
fn exhaustion_message(
    geom: &GemmGeom,
    triple: &str,
    output_name: &str,
    attempts: &[Attempt],
    flags: &crate::flags::CudaRuntimeFlags,
) -> String {
    let g = geom;
    let mut groups: Vec<(Option<usize>, ComputeMode, Vec<&Attempt>)> = Vec::new();
    for attempt in attempts {
        match groups.last_mut() {
            Some((rule_index, mode, list)) if *rule_index == attempt.rule_index && *mode == attempt.mode => {
                list.push(attempt)
            },
            _ => groups.push((attempt.rule_index, attempt.mode, vec![attempt])),
        }
    }
    let tried: Vec<String> = groups
        .iter()
        .map(|(rule_index, mode, list)| {
            let label = match rule_index {
                Some(i) => {
                    let prec = match mode.precision {
                        Some(bits) => format!(" prec={bits}"),
                        None => String::new(),
                    };
                    format!("rule#{i} {}{prec}", mode.policy)
                },
                None => "built-in [Effective]".to_string(),
            };
            let body = list
                .iter()
                .map(|attempt| match &attempt.outcome {
                    AttemptOutcome::Ran(info) => {
                        format!("ran (ws {}, {})", format_ws(info.workspace_bytes), info.workspace_sizing)
                    },
                    AttemptOutcome::Declined(r) => {
                        format!("{}: {r}", attempt.route.map(|route| route.name()).unwrap_or("none"))
                    },
                    AttemptOutcome::DoesNotFit(reason) => format!("does not fit ({reason})"),
                    AttemptOutcome::NoEnabledRoute(chain) => format!(
                        "no enabled driver is a candidate (candidates: {})",
                        chain.iter().map(|d| d.name()).collect::<Vec<_>>().join(", ")
                    ),
                })
                .collect::<Vec<_>>()
                .join("; ");
            format!("{label}: {body}")
        })
        .collect();
    format!(
        "{} matmul: no route can serve {triple} ({}x{} @ {}x{}, batch {}); output type {}; tried: {}; \
         matmul_drivers {:?}; workspace_policy {:?}; append a rule that accepts another arithmetic (such as \
         ComputePolicy::Effective) to `compute_fallback`, or pass one in the per-call policy list",
        crate::backend::BACKEND_LOWER,
        g.m,
        g.k,
        g.k,
        g.n,
        g.n_batch,
        output_name,
        tried.join(" | "),
        flags.matmul_drivers,
        flags.workspace_policy
    )
}

/// What one route attempt answered: the launch path enqueues and the resolve path queries.
pub(crate) type RouteAttempt = core::result::Result<RunInfo, Refusal>;

/// Whether a served route should trigger the mixed-dtype naive notice.
fn serves_mixed_naive_notice<TA: 'static, TB: 'static, TC: 'static>(route: MatMulRoute) -> bool {
    route == MatMulRoute::Naive && rstsr_blas_traits::matmul_notice::is_mixed_dtype_triple::<TA, TB, TC>()
}

/// The rule and route that served a problem.
struct ServedRoute {
    rule: ResolvedRule,
    route: MatMulRoute,
    info: RunInfo,
}

/// Walk the rules in order, trying each one's candidate routes until a route serves the problem.
///
/// This is the single copy of the selection control flow: a rule that does not fit the triple
/// advances, a fitting rule asks the symmetric form first (exact policies only) and then its
/// candidate chain, `NoEmulationAlgo` under `Emulated` ends the rule instead of falling through to
/// native arithmetic, and an exhausted list returns every attempt in order. `on_attempt` sees each
/// attempt as it completes, so a hard error from a later route does not lose the earlier ones.
fn walk_rules(
    rules: &[ResolvedRule],
    enabled: MatMulDrivers,
    syrk_applies: bool,
    plan_of: impl Fn(ComputeMode) -> core::result::Result<CublasPlan, &'static str>,
    mut attempt: impl FnMut(MatMulRoute, CublasPlan) -> Result<RouteAttempt>,
    mut on_attempt: impl FnMut(&Attempt),
) -> Result<(Vec<Attempt>, Option<ServedRoute>)> {
    let mut attempts: Vec<Attempt> = Vec::new();
    // report an attempt as it completes, then keep it for the exhaustion message
    macro_rules! record {
        ($attempt:expr) => {{
            let attempt = $attempt;
            on_attempt(&attempt);
            attempts.push(attempt);
        }};
    }
    for rule in rules {
        let plan = match plan_of(rule.mode) {
            Ok(plan) => plan,
            Err(reason) => {
                record!(Attempt::does_not_fit(rule, reason));
                continue;
            },
        };
        let mut reached_a_route = false;
        // the symmetric form first: `a @ a^T` with a fresh output is half the work of the gemm
        if syrk_applies && matches!(rule.mode.policy, ComputePolicy::Effective | ComputePolicy::Pedantic) {
            reached_a_route = true;
            let route = MatMulRoute::Syrk;
            match attempt(route, plan)? {
                Ok(info) => {
                    record!(Attempt::ran(rule, route, info));
                    return Ok((attempts, Some(ServedRoute { rule: *rule, route, info })));
                },
                Err(refusal) => record!(Attempt::declined(rule, route, refusal)),
            }
        }
        for driver in candidates(plan).iter() {
            if !enabled.contains(driver.flag()) {
                continue;
            }
            reached_a_route = true;
            let route = MatMulRoute::from(driver);
            match attempt(route, plan)? {
                Ok(info) => {
                    record!(Attempt::ran(rule, route, info));
                    return Ok((attempts, Some(ServedRoute { rule: *rule, route, info })));
                },
                Err(refusal) => {
                    let no_emulation_algo = matches!(refusal, Refusal::NoEmulationAlgo { .. });
                    record!(Attempt::declined(rule, route, refusal));
                    // cuBLASLt has definitively confirmed that no emulation-capable algorithm fits
                    // this GPU/toolkit/shape/cap: falling through to the other cuBLAS entries would
                    // silently answer native arithmetic where the rule asked for emulation.
                    if no_emulation_algo && rule.mode.policy == ComputePolicy::Emulated {
                        break;
                    }
                },
            }
        }
        if !reached_a_route {
            record!(Attempt::no_enabled_route(rule, candidates(plan)));
        }
    }
    Ok((attempts, None))
}

/// Run the problem under the first rule and route that takes it.
///
/// The rule list is the per-call list when `override_modes` is `Some`, else the device's
/// `compute_fallback` entries for the output type; an empty list resolves to the built-in
/// `[Effective]`. A rule that does not fit the triple advances silently; exhausting the list is an
/// error carrying every rule's reason. When a mixed-dtype triple is served by the naive route, the
/// shared one-time stderr notice is emitted after the route succeeds; resolution is silent.
pub(crate) fn dispatch<TA, TB, TC, TBuf>(
    p: &Problem<'_, TA, TB, TC, TBuf>,
    flags: &crate::flags::CudaRuntimeFlags,
    override_modes: Option<&[ComputeMode]>,
) -> Result<()>
where
    TA: NaiveScalar,
    TB: NaiveScalar,
    TC: NaiveScalar,
    TBuf: 'static,
{
    let output = OutputType::of_type::<TC>();
    let output_name = dtype_name::<TC>();
    let rules = resolve_rules_for_output(output, &flags.compute_fallback, override_modes, output_name)?;
    let enabled = flags.matmul_drivers;
    let syrk_applies = syrk_applies::<TA, TB, TC, TBuf>(p, enabled, flags.matmul_use_syrk);
    let (attempts, served) = walk_rules(
        &rules,
        enabled,
        syrk_applies,
        plan::<TA, TB, TC>,
        |route, plan| {
            let verdict = match route {
                MatMulRoute::Syrk => syrk::run(p, plan, flags)?,
                MatMulRoute::CublasLt => cublas_lt::run(p, plan, flags)?,
                MatMulRoute::CublasEx => cublas_ex::run(p, plan, flags)?,
                MatMulRoute::Cublas => cublas::run(p, plan, flags)?,
                MatMulRoute::Tiled => tiled::run(p)?,
                MatMulRoute::Naive => naive::run(p)?,
            };
            Ok(match verdict {
                Verdict::Ran(info) => Ok(info),
                Verdict::Declined(refusal) => Err(refusal),
            })
        },
        // every attempt is traced as it completes, so a hard error from a later route keeps the
        // trace
        |attempt| trace_attempt(p, flags, attempt),
    )?;
    if let Some(served) = served {
        if serves_mixed_naive_notice::<TA, TB, TC>(served.route) {
            rstsr_blas_traits::matmul_notice::notify_mixed_naive_matmul::<TA, TB, TC>(env!("CARGO_PKG_NAME"));
        }
        return Ok(());
    }
    let message = exhaustion_message(&p.geom, &triple_name::<TA, TB, TC>(), output_name, &attempts, flags);
    rstsr_raise!(UnImplemented, "{}", message)
}

/// Check a verified emulated product's retained mantissa bit count against the rule.
///
/// Delegates to the shared gate; the operation name in the errors is `"matmul"`.
pub(crate) fn verify_readback(mode: ComputeMode, readback: i32) -> Result<Option<u32>> {
    crate::cublas_wrap::gate::verify_readback_for("matmul", mode, readback)
}

/// The resolution of a fitting route.
fn fitted(
    triple: &str,
    output: Option<OutputType>,
    rule: ResolvedRule,
    route: MatMulRoute,
    info: RunInfo,
) -> MatMulResolution {
    MatMulResolution {
        triple: triple.to_string(),
        output,
        rule_index: rule.rule_index,
        policy: rule.mode.policy,
        precision: rule.mode.precision,
        driver: Some(route),
        workspace_bytes: info.workspace_bytes,
        workspace_sizing: info.workspace_sizing,
        verdict: ResolutionVerdict::Ran,
        verified: info.verified,
    }
}

/// Resolve a GEMM geometry without launching anything or allocating the workspace.
///
/// Shares the rule selection, the plan, the candidate chain, the cuBLASLt heuristic query and the
/// classic/`cublasGemmEx` capability and workspace arithmetic of [`dispatch`] through
/// [`walk_rules`]. `ptrs` are the three folded device addresses in **geom** order (`a`, `b`, `c`);
/// a resolution that does not know a buffer's address (a fresh output, a shapes-only query) passes
/// `0` for it, which reads as the most-aligned class.
pub(crate) fn resolve_layouts<TA, TB, TC>(
    device: &DeviceCuda,
    geom: &GemmGeom,
    same_ab_buf: bool,
    read_c: bool,
    ptrs: [u64; 3],
    flags: &crate::flags::CudaRuntimeFlags,
    override_modes: Option<&[ComputeMode]>,
) -> Result<MatMulResolution>
where
    TA: CudaDType,
    TB: CudaDType,
    TC: CudaDType,
{
    // Dtype validity mirrors execution: an invalid triple is an `InvalidValue` request error, not a
    // resolution decline.
    naive::validate_triple(TA::CNAME, TB::CNAME, TC::CNAME)?;
    let output = OutputType::of_type::<TC>();
    let output_name = dtype_name::<TC>();
    let triple = triple_name::<TA, TB, TC>();
    let rules = resolve_rules_for_output(output, &flags.compute_fallback, override_modes, output_name)?;
    let enabled = flags.matmul_drivers;
    let syrk_applies = syrk_applies_layout::<TA, TB, TC>(geom, same_ab_buf, read_c, enabled, flags.matmul_use_syrk);
    let (attempts, served) = walk_rules(
        &rules,
        enabled,
        syrk_applies,
        plan::<TA, TB, TC>,
        |route, plan| match route {
            MatMulRoute::Syrk => syrk::resolve(device, geom, plan, flags),
            MatMulRoute::CublasLt => cublas_lt::resolve(device, geom, plan, ptrs, flags),
            MatMulRoute::CublasEx => cublas_ex::resolve(device, geom, plan, flags),
            MatMulRoute::Cublas => cublas::resolve(device, geom, plan, flags),
            MatMulRoute::Tiled => tiled::resolve::<TC>(geom),
            MatMulRoute::Naive => naive::resolve(geom),
        },
        // a resolution launches nothing: it reports through its return value, not the trace
        |_| {},
    )?;
    if let Some(served) = served {
        return Ok(fitted(&triple, output, served.rule, served.route, served.info));
    }
    let message = exhaustion_message(geom, &triple, output_name, &attempts, flags);
    let last = attempts.last().expect("a rule list always has at least one entry");
    Ok(MatMulResolution {
        triple,
        output,
        rule_index: last.rule_index,
        policy: last.mode.policy,
        precision: last.mode.precision,
        driver: None,
        workspace_bytes: 0,
        workspace_sizing: WorkspaceSizing::None,
        verdict: ResolutionVerdict::Declined(message),
        verified: None,
    })
}

/// The on-device bytes of a scalar argument (at most 16 bytes).
pub(crate) fn scalar_bytes<T>(x: &T) -> [u8; 16] {
    let nb = core::mem::size_of::<T>();
    let mut bytes = [0u8; 16];
    debug_assert!(nb <= 16, "a scalar argument wider than 16 bytes is not a scalar");
    // SAFETY: `T: CudaDType` is a plain scalar, so its bytes are its on-device representation.
    unsafe { core::ptr::copy_nonoverlapping(core::ptr::addr_of!(*x) as *const u8, bytes.as_mut_ptr(), nb) };
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_mode::{ComputeRule, WorkspacePolicy};
    use num::Complex;

    fn names(c: &Chain) -> Vec<&'static str> {
        c.iter().map(|d| d.name()).collect()
    }

    fn plan_effectively_fits<TA: 'static, TB: 'static, TC: 'static>(policy: ComputePolicy) -> bool {
        plan::<TA, TB, TC>(ComputeMode::new(policy)).is_ok()
    }

    /// `Effective` and `Pedantic` fit every triple, including the ones without a cuBLAS problem.
    #[test]
    fn effective_and_pedantic_fit_every_triple() {
        for policy in [ComputePolicy::Effective, ComputePolicy::Pedantic] {
            assert!(plan_effectively_fits::<f32, f32, f32>(policy));
            assert!(plan_effectively_fits::<f64, f64, f64>(policy));
            assert!(plan_effectively_fits::<Complex<f32>, Complex<f32>, Complex<f32>>(policy));
            assert!(plan_effectively_fits::<Complex<f64>, Complex<f64>, Complex<f64>>(policy));
            assert!(plan_effectively_fits::<half::f16, half::f16, half::f16>(policy));
            assert!(plan_effectively_fits::<half::f16, half::f16, f32>(policy));
            assert!(plan_effectively_fits::<half::bf16, half::bf16, half::bf16>(policy));
            assert!(plan_effectively_fits::<half::bf16, half::bf16, f32>(policy));
            assert!(plan_effectively_fits::<i32, i32, i32>(policy));
            assert!(plan_effectively_fits::<f32, f64, f64>(policy));
            assert!(plan_effectively_fits::<half::f16, half::bf16, f32>(policy));
        }
    }

    /// Input down-conversions fit by output storage: TF32 serves `f32` and `c32`, FP16 and BF16
    /// serve `f32` only.
    #[test]
    fn input_reductions_fit_by_output_storage() {
        let tf32 = ComputePolicy::Reduced(Reduction::Tf32);
        assert!(plan_effectively_fits::<f32, f32, f32>(tf32));
        assert!(plan_effectively_fits::<Complex<f32>, Complex<f32>, Complex<f32>>(tf32));
        assert!(!plan_effectively_fits::<f64, f64, f64>(tf32));
        assert!(!plan_effectively_fits::<half::f16, half::f16, f32>(tf32));
        assert!(!plan_effectively_fits::<half::bf16, half::bf16, f32>(tf32));
        assert!(!plan_effectively_fits::<i32, i32, i32>(tf32));
        let compute = CublasPlan::C32(ComputeMode::reduced(Reduction::Tf32)).compute();
        assert_eq!(compute, Ok(crate::cublas_wrap::symbols::CUBLAS_COMPUTE_32F_FAST_TF32));
        for reduction in [Reduction::Fp16, Reduction::Bf16] {
            let policy = ComputePolicy::Reduced(reduction);
            assert!(plan_effectively_fits::<f32, f32, f32>(policy));
            assert!(!plan_effectively_fits::<Complex<f32>, Complex<f32>, Complex<f32>>(policy));
            assert!(!plan_effectively_fits::<f64, f64, f64>(policy));
            assert!(!plan_effectively_fits::<half::f16, half::f16, f32>(policy));
            assert!(!plan_effectively_fits::<half::bf16, half::bf16, f32>(policy));
            assert!(!plan_effectively_fits::<i32, i32, i32>(policy));
        }
        let err = plan::<f64, f64, f64>(ComputeMode::reduced(Reduction::Tf32)).unwrap_err();
        assert!(err.contains("reduced-precision"), "{err}");
        let err = plan::<Complex<f32>, Complex<f32>, Complex<f32>>(ComputeMode::reduced(Reduction::Bf16)).unwrap_err();
        assert!(err.contains("reduced-precision"), "{err}");
    }

    /// 16-bit accumulation serves `f16 x f16 -> f16` only.
    #[test]
    fn acc16f_fits_f16_output_only() {
        let policy = ComputePolicy::Reduced(Reduction::Acc16F);
        assert!(plan_effectively_fits::<half::f16, half::f16, half::f16>(policy));
        assert!(!plan_effectively_fits::<half::bf16, half::bf16, half::bf16>(policy));
        assert!(!plan_effectively_fits::<half::f16, half::f16, f32>(policy));
        assert!(!plan_effectively_fits::<f32, f32, f32>(policy));
    }

    /// `Emulated` serves `f32`, real `f64` and complex `f64`; never half or mixed storage.
    #[test]
    fn emulation_fits_f32_f64_and_c64_only() {
        let policy = ComputePolicy::Emulated;
        assert!(plan_effectively_fits::<f32, f32, f32>(policy));
        assert!(plan_effectively_fits::<f64, f64, f64>(policy));
        assert!(plan_effectively_fits::<Complex<f64>, Complex<f64>, Complex<f64>>(policy));
        assert!(!plan_effectively_fits::<Complex<f32>, Complex<f32>, Complex<f32>>(policy));
        assert!(!plan_effectively_fits::<half::f16, half::f16, half::f16>(policy));
        assert!(!plan_effectively_fits::<half::bf16, half::bf16, f32>(policy));
        assert!(!plan_effectively_fits::<f32, f64, f64>(policy));
        assert!(!plan_effectively_fits::<i32, i32, i32>(policy));
    }

    /// `Performant` fits every floating-point and complex output: non-emulation is acceptable,
    /// so the half triples and the mixed triples (which run on the naive kernel) fit too.
    #[test]
    fn performant_fits_every_floating_output() {
        let policy = ComputePolicy::Performant;
        for fits in [
            plan_effectively_fits::<f32, f32, f32>(policy),
            plan_effectively_fits::<f64, f64, f64>(policy),
            plan_effectively_fits::<Complex<f32>, Complex<f32>, Complex<f32>>(policy),
            plan_effectively_fits::<Complex<f64>, Complex<f64>, Complex<f64>>(policy),
            plan_effectively_fits::<half::f16, half::f16, half::f16>(policy),
            plan_effectively_fits::<half::f16, half::f16, f32>(policy),
            plan_effectively_fits::<half::bf16, half::bf16, half::bf16>(policy),
            plan_effectively_fits::<half::bf16, half::bf16, f32>(policy),
            plan_effectively_fits::<f32, f64, f64>(policy),
            plan_effectively_fits::<half::f16, half::bf16, f32>(policy),
        ] {
            assert!(fits);
        }
        // integer outputs never carry a compute rule
        assert!(!plan_effectively_fits::<i32, i32, i32>(policy));
    }

    /// Every `OutputType` has a successful `ComputeRule::for_all(Performant)`.
    #[test]
    fn performant_fits_every_output_type() {
        let rules = crate::compute_mode::ComputeRule::for_all(ComputePolicy::Performant);
        assert_eq!(rules.len(), OutputType::ALL.len());
    }

    /// A fixed mantissa count fits `f64`/`c64`; an `f32` output says why it never can.
    #[test]
    fn fixed_mantissa_count_fits_the_64f_family() {
        let fixed = ComputeMode::emulated_fixed(55);
        assert!(plan::<f64, f64, f64>(fixed).is_ok());
        assert!(plan::<Complex<f64>, Complex<f64>, Complex<f64>>(fixed).is_ok());
        let err = plan::<f32, f32, f32>(fixed).unwrap_err();
        assert!(err.contains("BF16x9"), "{err}");
        // the count rides on the plan
        assert_eq!(plan::<f64, f64, f64>(fixed), Ok(CublasPlan::F64(fixed)));
    }

    /// The plan carries the mode it was asked for, and the storage of the triple.
    #[test]
    fn plan_keeps_the_mode_and_storage() {
        let mode = ComputeMode::reduced(Reduction::Tf32);
        assert_eq!(plan::<f32, f32, f32>(mode), Ok(CublasPlan::F32(mode)));
        assert_eq!(plan::<f64, f64, f64>(ComputeMode::effective()), Ok(CublasPlan::F64(ComputeMode::effective())));
        assert_eq!(
            plan::<Complex<f64>, Complex<f64>, Complex<f64>>(ComputeMode::pedantic()),
            Ok(CublasPlan::C64(ComputeMode::pedantic()))
        );
        assert_eq!(plan::<i32, i32, i32>(ComputeMode::effective()), Ok(CublasPlan::None));
        assert_eq!(
            plan::<half::f16, half::f16, half::f16>(ComputeMode::effective()),
            Ok(CublasPlan::F16(ComputeMode::effective()))
        );
        assert_eq!(
            plan::<half::f16, half::f16, f32>(ComputeMode::effective()),
            Ok(CublasPlan::F16F32(ComputeMode::effective()))
        );
        assert!(plan::<half::bf16, half::bf16, half::bf16>(ComputeMode::reduced(Reduction::Acc16F)).is_err());
        assert_eq!(
            plan::<half::bf16, half::bf16, half::bf16>(ComputeMode::effective()),
            Ok(CublasPlan::BF16(ComputeMode::effective()))
        );
        assert_eq!(
            plan::<half::bf16, half::bf16, f32>(ComputeMode::effective()),
            Ok(CublasPlan::BF16F32(ComputeMode::effective()))
        );
        // operands of another storage than the output names
        assert_eq!(plan::<half::f16, half::bf16, f32>(ComputeMode::effective()), Ok(CublasPlan::None));
        assert_eq!(plan::<f32, f64, f64>(ComputeMode::effective()), Ok(CublasPlan::None));
    }

    /// The default policy behaves like the library default: the full chain for the accelerated
    /// triples.
    #[test]
    fn candidates_effective() {
        let full = ["cublasLt", "cublasEx", "cublas", "tiled", "naive"];
        let blas = ["cublasLt", "cublasEx", "cublas", "naive"];
        let half = ["cublasLt", "cublasEx", "naive"];
        let effective = ComputeMode::effective();
        let plan = |kind: CublasPlan| candidates(kind);
        assert_eq!(names(&plan(CublasPlan::F32(effective))), full);
        assert_eq!(names(&plan(CublasPlan::F64(effective))), full);
        assert_eq!(names(&plan(CublasPlan::C32(effective))), blas);
        assert_eq!(names(&plan(CublasPlan::C64(effective))), blas);
        assert_eq!(names(&plan(CublasPlan::F16(effective))), half);
        assert_eq!(names(&plan(CublasPlan::F16F32(effective))), half);
        assert_eq!(names(&plan(CublasPlan::BF16(effective))), half);
        assert_eq!(names(&plan(CublasPlan::BF16F32(effective))), half);
        assert_eq!(names(&plan(CublasPlan::None)), ["naive"]);
    }

    /// A reduction keeps the chains its arithmetic meets or exceeds.
    #[test]
    fn candidates_reduced() {
        let full = ["cublasLt", "cublasEx", "cublas", "tiled", "naive"];
        let half = ["cublasLt", "cublasEx", "naive"];
        for reduction in [Reduction::Tf32, Reduction::Fp16, Reduction::Bf16] {
            assert_eq!(names(&candidates(CublasPlan::F32(ComputeMode::reduced(reduction)))), full);
        }
        assert_eq!(names(&candidates(CublasPlan::F16(ComputeMode::reduced(Reduction::Acc16F)))), half);
    }

    /// Emulation is served by the cuBLAS drivers only, cuBLASLt first.
    #[test]
    fn candidates_emulated() {
        let mode = ComputeMode::emulated();
        assert_eq!(names(&candidates(CublasPlan::F32(mode))), ["cublasLt", "cublasEx", "cublas"]);
        assert_eq!(names(&candidates(CublasPlan::F64(mode))), ["cublasLt", "cublasEx", "cublas"]);
        assert_eq!(names(&candidates(CublasPlan::C64(mode))), ["cublasLt", "cublasEx", "cublas"]);
    }

    /// `Performant` keeps the full chain of its triple (cuBLASLt first, tiled/naive as layout
    /// fallbacks), because the non-emulation routes are acceptable.
    #[test]
    fn candidates_performant() {
        let mode = ComputeMode::new(ComputePolicy::Performant);
        let full = ["cublasLt", "cublasEx", "cublas", "tiled", "naive"];
        let blas = ["cublasLt", "cublasEx", "cublas", "naive"];
        let half = ["cublasLt", "cublasEx", "naive"];
        assert_eq!(names(&candidates(CublasPlan::F32(mode))), full);
        assert_eq!(names(&candidates(CublasPlan::F64(mode))), full);
        assert_eq!(names(&candidates(CublasPlan::C32(mode))), blas);
        assert_eq!(names(&candidates(CublasPlan::C64(mode))), blas);
        assert_eq!(names(&candidates(CublasPlan::F16(mode))), half);
        assert_eq!(names(&candidates(CublasPlan::BF16F32(mode))), half);
    }

    /// Every plan names the storage of its three matrices and a compute type, except the
    /// fixed-point emulation without its binding.
    #[test]
    fn plan_gemm_types_and_compute() {
        use sys::cudaDataType_t as D;
        let gemm_types = |p: CublasPlan| p.gemm_types().map(|s| (s.a, s.b, s.c));
        let effective = ComputeMode::effective();
        assert_eq!(gemm_types(CublasPlan::F32(effective)), Some((D::CUDA_R_32F, D::CUDA_R_32F, D::CUDA_R_32F)));
        assert_eq!(gemm_types(CublasPlan::C64(effective)), Some((D::CUDA_C_64F, D::CUDA_C_64F, D::CUDA_C_64F)));
        assert_eq!(gemm_types(CublasPlan::F16F32(effective)), Some((D::CUDA_R_16F, D::CUDA_R_16F, D::CUDA_R_32F)));
        assert_eq!(gemm_types(CublasPlan::BF16F32(effective)), Some((D::CUDA_R_16BF, D::CUDA_R_16BF, D::CUDA_R_32F)));
        assert_eq!(gemm_types(CublasPlan::BF16(effective)), Some((D::CUDA_R_16BF, D::CUDA_R_16BF, D::CUDA_R_16BF)));
        assert_eq!(gemm_types(CublasPlan::None), None);
        use crate::cublas_wrap::symbols as s;
        assert_eq!(CublasPlan::C32(ComputeMode::pedantic()).compute(), Ok(s::CUBLAS_COMPUTE_32F_PEDANTIC));
        assert_eq!(CublasPlan::F16(ComputeMode::reduced(Reduction::Acc16F)).compute(), Ok(s::CUBLAS_COMPUTE_16F));
        assert_eq!(CublasPlan::F32(ComputeMode::emulated()).compute(), Ok(s::CUBLAS_COMPUTE_32F_EMULATED_16BFX9));
        assert_eq!(CublasPlan::F64(ComputeMode::emulated()).compute(), Ok(s::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT));
        // `Performant` falls back to plain arithmetic when the library has no emulation strategy;
        // either value is a valid compute type of the family.
        assert!(matches!(
            CublasPlan::F64(ComputeMode::new(ComputePolicy::Performant)).compute(),
            Ok(s::CUBLAS_COMPUTE_64F | s::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT)
        ));
        assert!(matches!(
            CublasPlan::F32(ComputeMode::new(ComputePolicy::Performant)).compute(),
            Ok(s::CUBLAS_COMPUTE_32F | s::CUBLAS_COMPUTE_32F_EMULATED_16BFX9)
        ));
        assert!(CublasPlan::F16(ComputeMode::reduced(Reduction::Acc16F)).half_scales());
        assert!(!CublasPlan::F16(effective).half_scales());
    }

    /// The scale of a half output is `f32`; a type of another family has none.
    #[test]
    fn scales_of_the_output_type() {
        assert_eq!(scale::<f32, f32>(1.5), Some(1.5));
        assert_eq!(scale::<f32, half::f16>(half::f16::from_f32(1.5)), Some(1.5));
        assert_eq!(scale::<f32, half::bf16>(half::bf16::from_f32(1.5)), Some(1.5));
        assert_eq!(scale::<f64, f64>(1.5), Some(1.5));
        assert_eq!(scale::<Complex<f32>, Complex<f32>>(Complex::new(1.0, 2.0)), Some(Complex::new(1.0, 2.0)));
        assert_eq!(scale::<f32, f64>(1.5), None);
        assert_eq!(scale::<f64, f32>(1.5), None);
    }

    /// The readback verification: an emulated rule requires a written, non-sentinel count that
    /// matches the requested bits; a performant rule records it when present; other policies do
    /// not read it.
    #[test]
    fn readback_verification() {
        let emulated = ComputeMode::emulated();
        assert_eq!(verify_readback(emulated, 55).unwrap(), Some(55));
        for bad in [crate::stream::MANTISSA_SENTINEL, 0, -1, i32::MIN] {
            let err = verify_readback(emulated, bad).unwrap_err();
            let msg = format!("{err:?}");
            assert!(msg.contains("did not run") && msg.contains(&bad.to_string()), "{msg}");
        }
        let fixed = ComputeMode::emulated_fixed(40);
        assert_eq!(verify_readback(fixed, 40).unwrap(), Some(40));
        let err = verify_readback(fixed, 39).unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("39") && msg.contains("40"), "{msg}");
        // the vendor's dynamic control reports the bits it chose, which are not checked
        assert_eq!(verify_readback(emulated, 37).unwrap(), Some(37));

        let performant = ComputeMode::performant();
        assert_eq!(verify_readback(performant, 55).unwrap(), Some(55));
        assert_eq!(verify_readback(performant, crate::stream::MANTISSA_SENTINEL).unwrap(), None);
        assert_eq!(verify_readback(performant, 0).unwrap(), None);
        for mode in [ComputeMode::effective(), ComputeMode::pedantic(), ComputeMode::reduced(Reduction::Tf32)] {
            assert_eq!(verify_readback(mode, 55).unwrap(), None);
        }
    }

    /// A contiguous row-major geometry of `m x k @ k x n`, for the message tests.
    fn geom_of(m: usize, k: usize, n: usize) -> GemmGeom {
        use crate::matmul::geom::resolve_geom;
        let layout = |shape: &[usize]| {
            let mut stride = vec![1isize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                stride[i] = stride[i + 1] * shape[i + 1] as isize;
            }
            Layout::<IxD>::new(shape.to_vec(), stride, 0).unwrap()
        };
        let (la, lb, lc) = (layout(&[m, k]), layout(&[k, n]), layout(&[m, n]));
        resolve_geom(RowMajor, &lc, &la, &lb).unwrap()
    }

    fn flags_with(drivers: MatMulDrivers, policy: WorkspacePolicy) -> crate::flags::CudaRuntimeFlags {
        crate::flags::CudaRuntimeFlags { matmul_drivers: drivers, workspace_policy: policy, ..Default::default() }
    }

    /// A configured rule list in which no rule fits the triple still names the full triple and the
    /// output type the rules were keyed on, with every rule's reason and both tuning knobs.
    #[test]
    fn configured_rules_that_do_not_fit_name_the_triple_and_output() {
        let device_rules = vec![
            ComputeRule::new(OutputType::F64, ComputeMode::reduced(Reduction::Tf32)),
            ComputeRule::new(OutputType::F64, ComputeMode::emulated_fixed(55)),
        ];
        let resolved = resolve_rules_for_output(Some(OutputType::F64), &device_rules, None, "f64").unwrap();
        let attempts: Vec<Attempt> = resolved
            .iter()
            .map(|rule| match plan::<f64, f64, f64>(rule.mode) {
                Ok(plan) => Attempt::no_enabled_route(rule, candidates(plan)),
                Err(reason) => Attempt::does_not_fit(rule, reason),
            })
            .collect();
        let flags = flags_with(MatMulDrivers::none(), WorkspacePolicy::Fixed(16 << 20));
        let msg = exhaustion_message(&geom_of(4, 5, 6), "f64 x f64 -> f64", "f64", &attempts, &flags);

        assert!(msg.contains("no route can serve f64 x f64 -> f64"), "{msg}");
        assert!(msg.contains("4x5 @ 5x6, batch 1"), "{msg}");
        assert!(msg.contains("output type f64"), "{msg}");
        assert!(msg.contains("rule#0 Reduced(Tf32): does not fit (the reduced-precision policy"), "{msg}");
        assert!(msg.contains("rule#1 Emulated prec=fixed(55): no enabled driver is a candidate"), "{msg}");
        assert!(msg.contains("candidates: cublasLt, cublasEx, cublas"), "{msg}");
        assert!(msg.contains("matmul_drivers MatMulDrivers(none)"), "{msg}");
        assert!(msg.contains("workspace_policy Fixed(16777216)"), "{msg}");
    }

    /// Every kind of refusal appears with its own reason in the exhaustion message, under the
    /// built-in rule as well as declared ones.
    #[test]
    fn exhaustion_message_names_every_rule_and_reason() {
        let built_in = ResolvedRule { rule_index: None, mode: ComputeMode::effective() };
        let emulated = ResolvedRule { rule_index: Some(0), mode: ComputeMode::emulated() };
        let attempts = vec![
            Attempt::does_not_fit(&built_in, "the policy does not apply to this type triple"),
            Attempt::declined(&emulated, MatMulRoute::CublasLt, Refusal::NoEmulationAlgo { cap: 32 << 20 }),
            Attempt::declined(
                &emulated,
                MatMulRoute::CublasEx,
                Refusal::CublasStatus(cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED),
            ),
        ];
        let flags = flags_with(MatMulDrivers::CUBLAS_LT, WorkspacePolicy::Fixed(32 << 20));
        let msg = exhaustion_message(&geom_of(2, 2, 2), "f64 x f64 -> f64", "f64", &attempts, &flags);

        assert!(msg.contains("built-in [Effective]: does not fit (the policy does not apply"), "{msg}");
        assert!(
            msg.contains("rule#0 Emulated: cublasLt: no emulation-capable algorithm within 32 MiB workspace cap"),
            "{msg}"
        );
        #[cfg(rstsr_hip)]
        assert!(msg.contains("cublasEx: hipBLAS status HIPBLAS_STATUS_NOT_SUPPORTED"), "{msg}");
        #[cfg(not(rstsr_hip))]
        assert!(msg.contains("cublasEx: cuBLAS status CUBLAS_STATUS_NOT_SUPPORTED"), "{msg}");
        assert!(msg.contains("matmul_drivers MatMulDrivers(cublasLt)"), "{msg}");
        assert!(msg.contains("workspace_policy Fixed("), "{msg}");
    }

    /// A hard error from a route still reports every attempt completed before it: the trace is
    /// emitted as attempts complete, not from the list the walk returns (the failing route itself
    /// has no verdict to report, only the error the walk propagates).
    #[test]
    fn a_hard_error_keeps_the_earlier_attempts_reported() {
        let rule = ResolvedRule { rule_index: None, mode: ComputeMode::effective() };
        let mut seen: Vec<Option<MatMulRoute>> = Vec::new();
        let walked = walk_rules(
            &[rule],
            MatMulDrivers::all(),
            false,
            |_| Ok(CublasPlan::F32(ComputeMode::effective())),
            |route, _| {
                if route == MatMulRoute::CublasEx {
                    Err(rstsr_error!(RuntimeError, "the workspace allocation failed"))
                } else {
                    Ok(Err(Refusal::Cannot("declined for the test")))
                }
            },
            |attempt| seen.push(attempt.route),
        );
        let Err(err) = walked else {
            panic!("the second route's hard error should propagate");
        };
        assert!(format!("{err:?}").contains("the workspace allocation failed"), "{err:?}");
        assert_eq!(seen, [Some(MatMulRoute::CublasLt)]);
    }

    /// A no-emulation-algorithm refusal names the budget it was asked under.
    #[test]
    fn no_emulation_algo_names_the_cap() {
        let refusal = Refusal::NoEmulationAlgo { cap: 32 << 20 };
        let msg = refusal.to_string();
        assert!(msg.contains("no emulation-capable algorithm") && msg.contains("32 MiB"), "{msg}");
        let zero = Refusal::NoEmulationAlgo { cap: 0 }.to_string();
        assert!(zero.contains("0 B workspace cap"), "{zero}");
    }

    /// The candidate list holds every driver at most once and never overflows.
    #[test]
    fn chain_bounds() {
        assert_eq!(Chain::new(&GemmDriver::ALL).iter().collect::<Vec<_>>(), GemmDriver::ALL.to_vec());
        assert_eq!(Chain::new(&[]).iter().count(), 0);
    }

    /// Each driver owns one enable-set bit, and the default set enables all of them.
    #[test]
    fn driver_flags() {
        for d in GemmDriver::ALL {
            assert!(MatMulDrivers::all().contains(d.flag()), "{}", d.name());
            assert!(!MatMulDrivers::none().contains(d.flag()));
        }
    }

    /// The scales handed to cuBLAS sit in 16-byte-aligned storage, whatever their own alignment:
    /// cuBLASLt loads a `Complex<f64>` scale with an aligned SIMD load.
    #[test]
    fn scales_are_aligned_for_cublas() {
        let a = AlignedScale(num::Complex::new(1.0f64, 0.0));
        assert_eq!(core::mem::align_of::<num::Complex<f64>>(), 8);
        assert_eq!(core::mem::align_of_val(&a), 16);
        assert_eq!(&a.0 as *const _ as usize, &a as *const _ as usize);
    }

    /// Only a mixed triple served by the naive route triggers the one-time notice.
    #[test]
    fn mixed_naive_notice_route_gate() {
        let routes = [
            MatMulRoute::Syrk,
            MatMulRoute::CublasLt,
            MatMulRoute::CublasEx,
            MatMulRoute::Cublas,
            MatMulRoute::Tiled,
            MatMulRoute::Naive,
        ];
        for route in routes {
            assert_eq!(serves_mixed_naive_notice::<f32, f64, f64>(route), route == MatMulRoute::Naive);
            assert_eq!(serves_mixed_naive_notice::<half::f16, half::f16, f32>(route), route == MatMulRoute::Naive);
            assert!(!serves_mixed_naive_notice::<f64, f64, f64>(route));
            assert!(!serves_mixed_naive_notice::<half::f16, half::f16, half::f16>(route));
        }
    }
}
