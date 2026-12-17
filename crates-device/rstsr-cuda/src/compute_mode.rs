//! Runtime compute-mode vocabulary, workspace policy, and fallback resolution.
//!
//! Compute policies are runtime rules keyed by the operation's **output** storage type
//! ([`OutputType`]). A device holds an ordered fallback list
//! ([`CudaRuntimeFlags::compute_fallback`](crate::flags::CudaRuntimeFlags::compute_fallback)) of
//! [`ComputeRule`] entries; empty entries for an output type fall back to the built-in
//! [`ComputePolicy::Effective`], while a non-empty matching list is tried in order and errors on
//! exhaustion.
//!
//! Policies split into two groups by what they promise:
//!
//! - **Arithmetic policies** ([`ComputePolicy::Pedantic`], [`ComputePolicy::Reduced`],
//!   [`ComputePolicy::Emulated`]) name an observable arithmetic outcome. A call that cannot deliver
//!   that outcome is refused ("does not fit") so the fallback list advances: a successful control
//!   status alone is never sufficient proof of fit.
//! - **Procedure policies** ([`ComputePolicy::Effective`], [`ComputePolicy::Performant`]) commit to
//!   no arithmetic outcome. `Effective` leaves the vendor's arithmetic controls untouched, so
//!   vendor environment variables still apply. `Performant` explicitly sets the vendor's
//!   `PERFORMANT` strategy where the backend offers one (and does not fit where none exists, e.g.
//!   cuTENSOR); a non-emulation product is an acceptable outcome there. On the handle-mode families
//!   (BLAS-3, cuSOLVER) the strategy applies to an emulated math mode, so `Performant` also needs
//!   the emulation capability and does not fit without it.

use crate::backend::BACKEND_LOWER as backend;
use core::fmt;
use std::any::TypeId;

use crate::dtype::CudaDType;
use crate::matmul::GemmDriver;
use rstsr_core::prelude_dev::*;

/// Default per-stream GEMM workspace ceiling (512 MiB).
pub const DEFAULT_GEMM_WORKSPACE_CAP_BYTES: usize = 512 << 20;

/// Modest per-stream GEMM workspace budget (32 MiB) used for cuBLASLt tier-1 heuristic queries
/// and non-emulated classic/`cublasGemmEx` calls.
pub const MODEST_GEMM_WORKSPACE_BYTES: usize = 32 << 20;

/// Runtime output storage type tag used to key [`ComputeRule`] entries.
///
/// Only floating-point and complex output types take compute policies; integer outputs run on the
/// naive kernel and reject compute-policy rules as configuration errors (see
/// [`OutputType::of_type_f`] and [`ComputeRule::for_dtype_f`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OutputType {
    /// 32-bit real float (`f32`).
    F32,
    /// 64-bit real float (`f64`).
    F64,
    /// 32-bit complex float (`Complex<f32>`).
    C32,
    /// 64-bit complex float (`Complex<f64>`).
    C64,
    /// 16-bit IEEE float (`half::f16`).
    F16,
    /// 16-bit brain float (`half::bf16`).
    BF16,
}

impl OutputType {
    /// Every supported output type, in canonical order.
    pub const ALL: [Self; 6] = [Self::F32, Self::F64, Self::C32, Self::C64, Self::F16, Self::BF16];

    /// Short dtype name matching Rust/RSTSR spelling.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::C32 => "c32",
            Self::C64 => "c64",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
        }
    }

    /// Map a Rust scalar type to its [`OutputType`], or `None` for integer/bool types.
    pub fn of_type<T: 'static>() -> Option<Self> {
        let id = TypeId::of::<T>();
        if id == TypeId::of::<f32>() {
            Some(Self::F32)
        } else if id == TypeId::of::<f64>() {
            Some(Self::F64)
        } else if id == TypeId::of::<num::Complex<f32>>() {
            Some(Self::C32)
        } else if id == TypeId::of::<num::Complex<f64>>() {
            Some(Self::C64)
        } else if id == TypeId::of::<half::f16>() {
            Some(Self::F16)
        } else if id == TypeId::of::<half::bf16>() {
            Some(Self::BF16)
        } else {
            None
        }
    }

    /// Map a Rust scalar type to its [`OutputType`], returning a configuration error for integer
    /// and boolean output types.
    pub fn of_type_f<T: CudaDType>() -> Result<Self> {
        Self::of_type::<T>().ok_or_else(|| {
            rstsr_error!(
                InvalidValue,
                "{backend} compute_mode: `output` type `{}` is an integer or non-floating type and does not accept compute rules",
                dtype_name::<T>()
            )
        })
    }
}

impl fmt::Display for OutputType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Reduced-precision compute option carried by [`ComputePolicy::Reduced`].
///
/// Applicability by output storage type:
/// - [`Reduction::Tf32`]: input down-conversion to TF32 tensor cores, applicable to `f32` and `c32`
///   outputs.
/// - [`Reduction::Fp16`], [`Reduction::Bf16`]: input down-conversion, applicable to `f32` outputs
///   only.
/// - [`Reduction::Acc16F`]: 16-bit accumulation, applicable to `f16` outputs (and to `bf16` on
///   cuTENSOR, whose `16BF` accumulation mode serves `bf16` contractions).
///
/// An inapplicable reduction reports "does not fit" so the fallback vector advances rather than
/// silently downgrading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Reduction {
    /// Allow down-converting `f32` inputs to TF32 tensor cores (`f32` and `c32` outputs).
    Tf32,
    /// Allow down-converting `f32` inputs to FP16 tensor cores (`f32` output).
    Fp16,
    /// Allow down-converting `f32` inputs to BF16 tensor cores (`f32` output).
    Bf16,
    /// Accumulate in 16-bit floating point (`f16` output; `bf16` on cuTENSOR's `16BF`
    /// accumulation).
    Acc16F,
}

impl fmt::Display for Reduction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tf32 => f.write_str("Tf32"),
            Self::Fp16 => f.write_str("Fp16"),
            Self::Bf16 => f.write_str("Bf16"),
            Self::Acc16F => f.write_str("Acc16F"),
        }
    }
}

/// Dtype-agnostic numeric compute policy.
///
/// Arithmetic policies ([`Pedantic`](ComputePolicy::Pedantic),
/// [`Reduced`](ComputePolicy::Reduced), [`Emulated`](ComputePolicy::Emulated)) name an observable
/// arithmetic outcome; a call that cannot deliver it is refused so the fallback list advances. A
/// successful control status alone is never sufficient proof of fit. Procedure policies
/// ([`Effective`](ComputePolicy::Effective), [`Performant`](ComputePolicy::Performant)) commit to
/// no arithmetic outcome.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ComputePolicy {
    /// Library default arithmetic. Environment-sensitive: vendor environment variables such as
    /// `CUBLAS_EMULATION_STRATEGY` still apply because no emulation controls are modified. Leaves
    /// the vendor's arithmetic controls untouched.
    #[default]
    Effective,
    /// Vendor may use accuracy-preserving emulation when it estimates a performance win. Sets
    /// strategy `PERFORMANT` explicitly where the backend offers one, so environment variables
    /// cannot override a per-device policy; a non-emulation algorithm is acceptable. Does not fit
    /// where the backend offers no `PERFORMANT` strategy (e.g. cuTENSOR), nor on the handle-mode
    /// families (BLAS-3, cuSOLVER) without the emulation capability the strategy applies to.
    Performant,
    /// Stricter arithmetic semantics and reduced algorithmic freedom: the `*_PEDANTIC` compute
    /// types on the GEMM routes, `CUBLAS_PEDANTIC_MATH` on BLAS-3, cuSOLVER's default math mode
    /// (it names no pedantic one) and cuTENSOR's strict descriptor. Not a promise of bitwise IEEE
    /// equivalence across devices.
    Pedantic,
    /// Explicit reduced-precision arithmetic ([`Reduction`]).
    Reduced(Reduction),
    /// Eager floating-point emulation (`EAGER` strategy/descriptor). Requires an
    /// emulation-capable algorithm; otherwise the rule does not fit and never silently degrades to
    /// native arithmetic.
    Emulated,
}

impl fmt::Display for ComputePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Effective => f.write_str("Effective"),
            Self::Performant => f.write_str("Performant"),
            Self::Pedantic => f.write_str("Pedantic"),
            Self::Reduced(r) => write!(f, "Reduced({r})"),
            Self::Emulated => f.write_str("Emulated"),
        }
    }
}

impl ComputePolicy {
    /// Every policy, in canonical order.
    pub const ALL: [Self; 8] = [
        Self::Effective,
        Self::Pedantic,
        Self::Performant,
        Self::Reduced(Reduction::Tf32),
        Self::Reduced(Reduction::Fp16),
        Self::Reduced(Reduction::Bf16),
        Self::Reduced(Reduction::Acc16F),
        Self::Emulated,
    ];
}

/// One row of a [`ComputeCapabilities`] report: whether a `(op, output, policy)` triple passes
/// the backend's capability gate on this device and its loaded libraries.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CapabilityEntry {
    /// Operation family.
    pub op: ComputeOpFamily,
    /// Output storage type.
    pub output: OutputType,
    /// Compute policy.
    pub policy: ComputePolicy,
    /// The rule admits the call: it would not be refused for capability reasons.
    /// Not a promise that emulation engages, nor that the call is faster.
    pub resolvable: bool,
    /// Short explanation: the control/descriptor mapping when resolvable, or the refusal reason.
    pub note: &'static str,
}

/// Host-side snapshot of which compute policies this device and its loaded vendor libraries can
/// resolve, grouped by operation family and output type.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ComputeCapabilities {
    /// Device name (e.g. `"NVIDIA GeForce RTX 5070 Laptop GPU"` or `"AMD Radeon RX 9070"`).
    pub device_name: String,
    /// Native architecture spelling (`sm_XX.Y` on CUDA, `gfxNNNN` on HIP), when known.
    pub device_arch: Option<String>,
    /// Compute capability `(major, minor)`.
    pub compute_capability: (i32, i32),
    /// Loaded cuBLAS/hipBLAS version, if loadable.
    pub cublas_version: Option<i32>,
    /// Loaded cuBLASLt/hipBLASLt version, if loadable.
    pub cublaslt_version: Option<usize>,
    /// Loaded cuSOLVER/hipSOLVER version, if the library has a version query.
    pub cusolver_version: Option<i32>,
    /// Whether cuSOLVER/hipSOLVER is loadable, independent of its version query.
    pub cusolver_available: bool,
    /// Loaded cuTENSOR/hipTensor version, if loadable and compiled with its bindings. On HIP
    /// this is set only when the ordinal's cached baseline contraction-plan probe passes, so it
    /// reports baseline-supported availability rather than mere loadability.
    pub cutensor_version: Option<usize>,
    /// Every `(op, output, policy)` entry in canonical order
    /// (`ComputeOpFamily::ALL` × `OutputType::ALL` × `ComputePolicy::ALL`).
    pub entries: Vec<CapabilityEntry>,
}

impl ComputeCapabilities {
    /// Whether the `(op, output, policy)` triple passes the capability gate of this device.
    /// `false` when the triple is not part of the report.
    pub fn supports(&self, op: ComputeOpFamily, output: OutputType, policy: ComputePolicy) -> bool {
        self.entry(op, output, policy).is_some_and(|e| e.resolvable)
    }

    /// The report row of the `(op, output, policy)` triple, if covered.
    pub fn entry(&self, op: ComputeOpFamily, output: OutputType, policy: ComputePolicy) -> Option<&CapabilityEntry> {
        self.entries.iter().find(|e| e.op == op && e.output == output && e.policy == policy)
    }
}

/// Dotted `major.minor.patch` of a vendor integer version, or `unavailable`.
fn fmt_vendor_version(major: i64, minor: i64, patch: i64) -> String {
    format!("{major}.{minor}.{patch}")
}

/// The dotted vendor version of `v`, or `unavailable` without one.
fn fmt_int_version(v: Option<i32>) -> String {
    v.map(|v| fmt_vendor_version((v / 10000).into(), (v % 10000 / 100).into(), (v % 100).into()))
        .unwrap_or_else(|| "unavailable".into())
}

/// The dotted cuBLASLt/cuTENSOR version (`major*10000 + minor*100 + patch`).
#[cfg(not(rstsr_hip))]
fn fmt_size_version(v: Option<usize>) -> String {
    v.map(|v| fmt_vendor_version((v / 10000) as i64, (v % 10000 / 100) as i64, (v % 100) as i64))
        .unwrap_or_else(|| "unavailable".into())
}

/// The dotted hipBLASLt version (`major*100000 + minor*100 + patch`).
#[cfg(rstsr_hip)]
fn fmt_lt_version(v: Option<usize>) -> String {
    v.map(|v| fmt_vendor_version((v / 100_000) as i64, ((v / 100) % 1000) as i64, (v % 100) as i64))
        .unwrap_or_else(|| "unavailable".into())
}

/// The dotted hipTensor version (`major*1_000_000 + minor*1_000 + patch`).
#[cfg(rstsr_hip)]
fn fmt_tensor_version(v: Option<usize>) -> String {
    v.map(|v| fmt_vendor_version((v / 1_000_000) as i64, ((v / 1_000) % 1_000) as i64, (v % 1_000) as i64))
        .unwrap_or_else(|| "unavailable".into())
}

impl fmt::Display for ComputeCapabilities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(not(rstsr_hip))]
        let (maj, min) = self.compute_capability;
        #[cfg(rstsr_hip)]
        {
            let arch = self.device_arch.as_deref().unwrap_or("unknown");
            writeln!(f, "HIP device capabilities: device \"{}\", {arch}", self.device_name)?;
            writeln!(
                f,
                "  hipBLAS {} | hipBLASLt {} | hipSOLVER {} | hipTensor {}",
                fmt_int_version(self.cublas_version),
                fmt_lt_version(self.cublaslt_version),
                if self.cusolver_available { "available" } else { "unavailable" },
                fmt_tensor_version(self.cutensor_version),
            )?;
        }
        #[cfg(not(rstsr_hip))]
        {
            let arch = self.device_arch.as_deref().map_or_else(|| format!("sm_{maj}.{min}"), str::to_string);
            writeln!(f, "CUDA compute capabilities: device \"{}\", {arch}", self.device_name)?;
            writeln!(
                f,
                "  cuBLAS {} | cuBLASLt {} | cuSOLVER {} | cuTENSOR {}",
                fmt_int_version(self.cublas_version),
                fmt_size_version(self.cublaslt_version),
                fmt_int_version(self.cusolver_version),
                fmt_size_version(self.cutensor_version),
            )?;
        }
        for family in ComputeOpFamily::ALL {
            writeln!(f, "{}:", family)?;
            writeln!(f, "  output  policy            resolvable  note")?;
            for entry in self.entries.iter().filter(|e| e.op == family) {
                writeln!(
                    f,
                    "  {:<7} {:<17} {:<11} {}",
                    entry.output,
                    entry.policy,
                    if entry.resolvable { "yes" } else { "no" },
                    entry.note,
                )?;
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ComputeOpFamily {
    /// Per-call descriptor (cuBLASLt) or compute type (`cublasGemmEx`) plus handle controls:
    /// the only family with an algorithm capability bit.
    Gemm,
    /// Typed cuBLAS entries governed by the handle math mode (`trsm`, `trmm`, `symm`,
    /// `hemm`, `syrk`, `herk`, `syr2k`, `her2k`, ...); which members engage is the vendor's
    /// per-routine, per-toolkit decision.
    Blas3,
    /// cuSOLVER LAPACK drivers.
    Cusolver,
    /// cuTENSOR contractions.
    Cutensor,
}

impl ComputeOpFamily {
    /// Every operation family, in canonical order.
    pub const ALL: [Self; 4] = [Self::Gemm, Self::Blas3, Self::Cusolver, Self::Cutensor];

    /// Short lower-case family name matching trace and diagnostic output.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gemm => "gemm",
            Self::Blas3 => "blas3",
            Self::Cusolver => "cusolver",
            Self::Cutensor => "cutensor",
        }
    }
}

impl fmt::Display for ComputeOpFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Requested retained mantissa bit count for fixed-point emulation (fixed mantissa control).
///
/// This specifies *retained mantissa bits* in fixed-point emulation, not IEEE significant bits
/// (IEEE binary64 has 52 stored mantissa bits, or 53 bits of significand precision). Without
/// [`CudaRuntimeFlags::verify_compute`](crate::flags::CudaRuntimeFlags::verify_compute), the value
/// is a request rather than a verified guarantee. A low fixed count is not a speed knob and can be
/// significantly slower as well as less accurate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FixedMantissaBits(pub u32);

impl FixedMantissaBits {
    /// Construct a fixed retained mantissa bit count.
    pub const fn new(bits: u32) -> Self {
        Self(bits)
    }

    /// The requested retained mantissa bit count.
    pub const fn bits(self) -> u32 {
        self.0
    }
}

impl fmt::Display for FixedMantissaBits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fixed({})", self.0)
    }
}

/// The runtime compute mode carried by a [`ComputeRule`] and by per-call matmul entries.
///
/// `precision` is valid only when `policy == ComputePolicy::Emulated`; combining a fixed mantissa
/// bit count with any other policy is a configuration error at resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ComputeMode {
    /// Requested numeric policy.
    pub policy: ComputePolicy,
    /// Optional fixed retained mantissa bit count (`None` selects vendor dynamic mantissa control).
    pub precision: Option<FixedMantissaBits>,
}

impl ComputeMode {
    /// Build a mode with the given policy and no explicit fixed mantissa bit count.
    pub const fn new(policy: ComputePolicy) -> Self {
        Self { policy, precision: None }
    }

    /// Library default arithmetic (`Effective`).
    pub const fn effective() -> Self {
        Self::new(ComputePolicy::Effective)
    }

    /// Vendor-decided accuracy-preserving emulation (`Performant`).
    pub const fn performant() -> Self {
        Self::new(ComputePolicy::Performant)
    }

    /// Pedantic arithmetic (`Pedantic`).
    pub const fn pedantic() -> Self {
        Self::new(ComputePolicy::Pedantic)
    }

    /// Reduced-precision arithmetic (`Reduced(reduction)`).
    pub const fn reduced(reduction: Reduction) -> Self {
        Self::new(ComputePolicy::Reduced(reduction))
    }

    /// Eager emulation with vendor dynamic mantissa control (`Emulated`, `precision: None`).
    pub const fn emulated() -> Self {
        Self::new(ComputePolicy::Emulated)
    }

    /// Eager emulation with fixed retained mantissa bits (`Emulated`, `precision: Some(bits)`).
    pub const fn emulated_fixed(bits: u32) -> Self {
        Self { policy: ComputePolicy::Emulated, precision: Some(FixedMantissaBits(bits)) }
    }

    /// Attach a fixed retained mantissa bit count to this mode.
    pub const fn with_precision(mut self, bits: FixedMantissaBits) -> Self {
        self.precision = Some(bits);
        self
    }

    /// Validate that this mode's fields are self-consistent.
    pub fn validate(&self) -> Result<()> {
        if let Some(bits) = self.precision {
            rstsr_assert!(
                self.policy == ComputePolicy::Emulated,
                InvalidValue,
                "{backend} compute_mode: `precision` ({bits}) is valid only with ComputePolicy::Emulated, got policy {}",
                self.policy
            )?;
            rstsr_assert!(
                bits.0 > 0 && bits.0 <= i32::MAX as u32,
                InvalidValue,
                "{backend} compute_mode: `precision` must be in 1..={}, got {}; use `None` for vendor dynamic mantissa control",
                i32::MAX,
                bits.0
            )?;
        }
        Ok(())
    }
}

impl From<ComputePolicy> for ComputeMode {
    fn from(policy: ComputePolicy) -> Self {
        Self::new(policy)
    }
}

impl fmt::Display for ComputeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.precision {
            Some(bits) => write!(f, "{} prec={bits}", self.policy),
            None => write!(f, "{}", self.policy),
        }
    }
}

/// One output-keyed rule in
/// [`CudaRuntimeFlags::compute_fallback`](crate::flags::CudaRuntimeFlags::compute_fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputeRule {
    /// Exact output storage type this rule applies to.
    pub output: OutputType,
    /// Compute mode to attempt for matching operations.
    pub mode: ComputeMode,
}

impl ComputeRule {
    /// Construct a rule for one output storage type.
    pub fn new(output: OutputType, mode: impl Into<ComputeMode>) -> Self {
        Self { output, mode: mode.into() }
    }

    /// Expand one mode across all six supported output storage types (`OutputType::ALL`).
    pub fn for_all(mode: impl Into<ComputeMode>) -> Vec<Self> {
        let mode = mode.into();
        OutputType::ALL.into_iter().map(|output| Self { output, mode }).collect()
    }

    /// Expand one mode across the given output storage types.
    pub fn for_types(outputs: impl IntoIterator<Item = OutputType>, mode: impl Into<ComputeMode>) -> Vec<Self> {
        let mode = mode.into();
        outputs.into_iter().map(|output| Self { output, mode }).collect()
    }

    /// Construct a rule for Rust scalar output type `T`, returning a configuration error for
    /// integer or boolean output types.
    pub fn for_dtype_f<T: CudaDType>(mode: impl Into<ComputeMode>) -> Result<Self> {
        let output = OutputType::of_type_f::<T>()?;
        let mode = mode.into();
        mode.validate()?;
        Ok(Self { output, mode })
    }
}

/// Workspace sizing policy for per-stream GEMM scratch buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WorkspacePolicy {
    /// Grow lazily to what the resolved policy needs, never above `cap`. A requirement above `cap`
    /// means the rule does not fit. Default ceiling: 512 MiB.
    Auto { cap: usize },
    /// Never exceed `bytes`; a policy needing more does not fit.
    Fixed(usize),
    /// Provide no user workspace; cuBLAS may allocate internally (slower, OOM risk inside the
    /// library).
    None,
}

impl WorkspacePolicy {
    /// Default workspace policy (`Auto { cap: 512 MiB }`), usable in `const` initializers.
    pub const fn default_const() -> Self {
        Self::Auto { cap: DEFAULT_GEMM_WORKSPACE_CAP_BYTES }
    }

    /// Maximum workspace bytes permitted by this policy (`0` for [`Self::None`]).
    pub const fn cap_bytes(self) -> usize {
        match self {
            Self::Auto { cap } => cap,
            Self::Fixed(bytes) => bytes,
            Self::None => 0,
        }
    }
}

impl Default for WorkspacePolicy {
    fn default() -> Self {
        Self::default_const()
    }
}

/// Behaviour when our own workspace allocation (`cudaMalloc` / `cuMemAllocAsync`) fails with OOM.
///
/// Applies only to our own workspace buffer allocation, never to cuBLAS internal allocations or
/// device-side failures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WorkspaceOom {
    /// Fail immediately with a `MemoryError` naming the required bytes and workspace knob.
    #[default]
    Fail,
    /// Halve the requested workspace down to `floor`, at most `steps` times, then fail.
    Shrink { floor: usize, steps: u32 },
}

/// Whether `err` is a host-visible allocation failure.
pub(crate) fn is_oom(err: &Error) -> bool {
    matches!(err.inner, RSTSRError::MemoryError(_))
}

/// The failure of a workspace allocation, naming the requirement and the knobs that change it.
pub(crate) fn workspace_oom_error(required: usize, policy: WorkspacePolicy, oom: WorkspaceOom, cause: Error) -> Error {
    rstsr_error!(
        MemoryError,
        "{} matmul: cannot provide the GEMM workspace of {} ({required} bytes); workspace_policy {policy:?}, workspace_oom {oom:?}; cause: {cause}",
        crate::backend::BACKEND_LOWER,
        format_ws(required)
    )
}

/// The budgets a `WorkspaceOom::Shrink` retry asks for: at most `steps` halvings of `initial`,
/// strictly below `initial` and at or above `floor`.
pub(crate) fn shrink_ladder(initial: usize, floor: usize, steps: u32) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev = initial;
    for _ in 0..steps {
        let budget = prev / 2;
        if budget < floor || budget == 0 || budget == prev {
            break;
        }
        out.push(budget);
        prev = budget;
    }
    out
}

/// Human-readable byte size for traces and error messages.
pub(crate) fn format_ws(bytes: usize) -> String {
    const UNITS: [(usize, &str); 4] = [(1 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB"), (1, "B")];
    for (unit, name) in UNITS {
        if bytes >= unit {
            return if bytes & (unit - 1) == 0 {
                format!("{} {name}", bytes / unit)
            } else {
                format!("{:.2} {name}", bytes as f64 / unit as f64)
            };
        }
    }
    "0 B".to_string()
}

/// How the workspace budget of a matmul attempt was sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WorkspaceSizing {
    /// Modest 32 MiB tier (non-emulated cuBLASLt tier-1, or CUDA classic/`cublasGemmEx`).
    Modest,
    /// Full policy ceiling (emulated tier-2 on cuBLASLt or emulated classic/`cublasGemmEx`).
    Cap,
    /// Explicit fixed budget from [`WorkspacePolicy::Fixed`].
    Fixed,
    /// No workspace buffer provided (`WorkspacePolicy::None`, 0 bytes required, or HIP
    /// classic/`cublasGemmEx`, which leave the workspace to the library).
    None,
}

impl fmt::Display for WorkspaceSizing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Modest => f.write_str("modest"),
            Self::Cap => f.write_str("cap"),
            Self::Fixed => f.write_str("fixed"),
            Self::None => f.write_str("none"),
        }
    }
}

/// Execution route selected or attempted for a matmul call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MatMulRoute {
    /// Symmetric rank-k update (`cublas?syrk_v2`) + triangle mirror kernel.
    Syrk,
    /// `cublasLtMatmul`.
    CublasLt,
    /// `cublasGemmEx` / `cublasGemmStridedBatchedEx`.
    CublasEx,
    /// Classic typed cuBLAS (`cublas?gemm_v2`).
    Cublas,
    /// Tiled SIMT kernel.
    Tiled,
    /// Universal elementwise kernel.
    Naive,
}

impl MatMulRoute {
    /// Lower-case route name matching trace and diagnostic output.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Syrk => "syrk",
            Self::CublasLt => "cublasLt",
            Self::CublasEx => "cublasEx",
            Self::Cublas => "cublas",
            Self::Tiled => "tiled",
            Self::Naive => "naive",
        }
    }

    /// Underlying [`GemmDriver`] when this route is one of the five GEMM chain drivers.
    pub const fn gemm_driver(self) -> Option<GemmDriver> {
        match self {
            Self::Syrk => None,
            Self::CublasLt => Some(GemmDriver::CublasLt),
            Self::CublasEx => Some(GemmDriver::CublasEx),
            Self::Cublas => Some(GemmDriver::Cublas),
            Self::Tiled => Some(GemmDriver::Tiled),
            Self::Naive => Some(GemmDriver::Naive),
        }
    }
}

impl From<GemmDriver> for MatMulRoute {
    fn from(d: GemmDriver) -> Self {
        match d {
            GemmDriver::CublasLt => Self::CublasLt,
            GemmDriver::CublasEx => Self::CublasEx,
            GemmDriver::Cublas => Self::Cublas,
            GemmDriver::Tiled => Self::Tiled,
            GemmDriver::Naive => Self::Naive,
        }
    }
}

impl fmt::Display for MatMulRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Outcome of a matmul resolution or launch attempt.
///
/// A resolution query does not launch: [`ResolutionVerdict::Ran`] there means the selected rule
/// and route can serve the problem (the driver would take it), and the record's
/// `workspace_bytes` is the workspace the route would ask for. Invalid requests (geometry or dtype
/// triple, malformed rules) are `Err(InvalidValue)`/`Err(InvalidLayout)` from the fallible
/// resolution and workspace entries, not `Declined`; `Declined` records only a capability decline
/// (disabled or exhausted route, missing library, policy or capability), which execution reports as
/// `UnImplemented` and
/// [`DeviceCuda::gemm_workspace_requirement_f`](crate::device::DeviceCuda::gemm_workspace_requirement_f)
/// returns as `Err(UnImplemented)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolutionVerdict {
    /// The route ran, or was selected as able to serve the problem.
    Ran,
    /// The route or rule set declined the problem with the given reason.
    Declined(String),
}

/// Record of a matmul policy/route resolution: which rule fits, which route would take it and the
/// workspace that route would need.
///
/// Returned by [`DeviceCuda::resolve_matmul`](crate::device::DeviceCuda::resolve_matmul) and its
/// `_as`/`_with_policies`/`_shapes` variants. Resolution allocates no GPU memory and enqueues no
/// work, so it is the way to ask about a product (its workspace, its route, whether the policy
/// fits) before launching it. The tensor-taking entries cover arbitrary batch rank;
/// [`DeviceCuda::resolve_matmul_shapes`](crate::device::DeviceCuda::resolve_matmul_shapes) encodes
/// only at most one leading batch axis (`[batch, m, k]` / `[m, k]`), so a higher-rank problem must
/// use the tensor-taking entries.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MatMulResolution {
    /// Full dtype triple, e.g. `"f64 x f64 -> f64"` or `"f16 x f16 -> f32"`.
    pub triple: String,
    /// Output storage type the rules were keyed on (`None` for integer/bool outputs).
    pub output: Option<OutputType>,
    /// Zero-based index among the matching declared rules (or per-call modes), or `None` when the
    /// built-in `[Effective]` fallback ran.
    pub rule_index: Option<usize>,
    /// Numeric policy attempted or selected.
    pub policy: ComputePolicy,
    /// Requested fixed retained mantissa bit count, if any.
    pub precision: Option<FixedMantissaBits>,
    /// Execution route attempted or selected (`None` when all rules declined before a route).
    pub driver: Option<MatMulRoute>,
    /// Workspace bytes required or provided for this route.
    pub workspace_bytes: usize,
    /// Workspace sizing mode used.
    pub workspace_sizing: WorkspaceSizing,
    /// Whether the route fit/ran or declined.
    pub verdict: ResolutionVerdict,
    /// Retained mantissa bits read back from the device under `verify_compute` (`None` otherwise or
    /// when not launched).
    pub verified: Option<u32>,
}

impl MatMulResolution {
    /// Whether this resolution succeeded (`ResolutionVerdict::Ran`).
    pub fn is_ran(&self) -> bool {
        matches!(self.verdict, ResolutionVerdict::Ran)
    }

    /// The single-line trace of this resolution: the output of
    /// [`CudaRuntimeFlags::trace_matmul`](crate::flags::CudaRuntimeFlags::trace_matmul).
    pub fn trace_line(&self, m: usize, k: usize, n: usize, batch: usize) -> String {
        let rule = rule_label(self.rule_index);
        let precision = match self.precision {
            Some(bits) => format!(" prec={bits}"),
            None => String::new(),
        };
        let route = self.driver.map_or("none", MatMulRoute::name);
        let verdict = match &self.verdict {
            ResolutionVerdict::Ran => {
                let verified = match self.verified {
                    Some(bits) => format!(" verified={bits}"),
                    None => String::new(),
                };
                format!("ran (ws {}, {}){verified}", format_ws(self.workspace_bytes), self.workspace_sizing)
            },
            ResolutionVerdict::Declined(reason) => format!("declined ({reason})"),
        };
        format!(
            "[rstsr-{} matmul] {} {}x{}x{} batch {} {} {}{precision} {route}: {verdict}",
            crate::backend::BACKEND_LOWER,
            self.triple,
            m,
            k,
            n,
            batch,
            rule,
            self.policy
        )
    }
}

/// The label of one rule in a trace line and an exhaustion message: `rule#i`, or `built-in` for
/// the implicit `[Effective]`.
pub(crate) fn rule_label(rule_index: Option<usize>) -> String {
    match rule_index {
        Some(i) => format!("rule#{i}"),
        None => "built-in".to_string(),
    }
}

/// One `trace_linalg` line, shared by the BLAS-3 and cuSOLVER rule walks.
pub(crate) fn trace_linalg_line(
    routine: &str,
    family: &str,
    output: OutputType,
    label: &str,
    mode: ComputeMode,
    verdict: &str,
) {
    eprintln!(
        "[rstsr-{} linalg] op={routine} family={family} output={} rule={label} policy={mode} verdict={verdict}",
        crate::backend::BACKEND_LOWER,
        output.name()
    );
}

/// Whether the device meets the vendor's BF16x9 emulation requirement: the one check the cuBLAS,
/// cuBLASLt, `cublasGemmEx` and cuSOLVER gates share.
///
/// The vendor documents this as an enumeration, not a range — "BF16x9 emulation is available on
/// NVIDIA GPUs with compute capability 10.0 or 10.3; cuBLAS uses native FP32 on other
/// architectures" (cuBLAS, floating-point emulation support). A threshold would admit consumer
/// Blackwell (12.0), where the mode is accepted and the routine then runs native, so the list stays
/// as documented: a capability the vendor adds later must be listed here.
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) fn cc_serves_bf16x9(cc: (i32, i32)) -> core::result::Result<(), &'static str> {
    if matches!(cc, (10, 0) | (10, 3)) {
        Ok(())
    } else {
        Err("the vendor documents BF16x9 emulation on compute capability 10.0 and 10.3 only")
    }
}

/// Whether the device meets the vendor's fixed-point FP64 emulation requirement (compute
/// capability 8.0 or newer): the one threshold the cuBLAS, `cublasGemmEx` and cuSOLVER gates
/// share.
#[cfg_attr(rstsr_hip, allow(dead_code))]
pub(crate) fn cc_serves_fixedpoint(cc: (i32, i32)) -> core::result::Result<(), &'static str> {
    if cc.0 >= 8 {
        Ok(())
    } else {
        Err("fixed-point emulation requires compute capability 8.0 or newer")
    }
}

/// One candidate rule produced by [`resolve_rules_for_output`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedRule {
    /// Index among the matching declared rules (or per-call list), or `None` for the built-in.
    pub rule_index: Option<usize>,
    /// Validated compute mode.
    pub mode: ComputeMode,
}

/// Resolve the ordered rule list for an operation with output type `output`.
///
/// - If `override_modes` is `Some(modes)`, it replaces `device_rules` for this call. An empty slice
///   resolves to the built-in `[Effective]`.
/// - Otherwise, exact-matching `device_rules` for `output` are selected; an empty match resolves to
///   the built-in `[Effective]`.
/// - Every selected rule is validated upfront: combining `precision` with a policy other than
///   `Emulated`, passing a zero bit count, or specifying a non-`Effective` policy for an integer
///   output type returns a configuration error (`InvalidValue`).
pub(crate) fn resolve_rules_for_output(
    output: Option<OutputType>,
    device_rules: &[ComputeRule],
    override_modes: Option<&[ComputeMode]>,
    output_name: &str,
) -> Result<Vec<ResolvedRule>> {
    let rules: Vec<ResolvedRule> = if let Some(modes) = override_modes {
        if modes.is_empty() {
            return Ok(vec![ResolvedRule { rule_index: None, mode: ComputeMode::effective() }]);
        }
        modes.iter().enumerate().map(|(i, &mode)| ResolvedRule { rule_index: Some(i), mode }).collect()
    } else if let Some(out) = output {
        let matched: Vec<ResolvedRule> = device_rules
            .iter()
            .filter(|r| r.output == out)
            .enumerate()
            .map(|(i, r)| ResolvedRule { rule_index: Some(i), mode: r.mode })
            .collect();
        if matched.is_empty() {
            return Ok(vec![ResolvedRule { rule_index: None, mode: ComputeMode::effective() }]);
        }
        matched
    } else {
        return Ok(vec![ResolvedRule { rule_index: None, mode: ComputeMode::effective() }]);
    };

    for rule in &rules {
        rule.mode.validate()?;
        if output.is_none() && rule.mode.policy != ComputePolicy::Effective {
            rstsr_raise!(
                InvalidValue,
                "{backend} compute_mode: `output` type `{output_name}` is an integer or non-floating type and cannot use policy {}",
                rule.mode
            )?;
        }
    }
    Ok(rules)
}

/// Rust-oriented short dtype name for diagnostics, traces, and `MatMulResolution::triple`.
pub(crate) fn dtype_name<T: CudaDType>() -> &'static str {
    let id = TypeId::of::<T>();
    if id == TypeId::of::<f32>() {
        "f32"
    } else if id == TypeId::of::<f64>() {
        "f64"
    } else if id == TypeId::of::<num::Complex<f32>>() {
        "c32"
    } else if id == TypeId::of::<num::Complex<f64>>() {
        "c64"
    } else if id == TypeId::of::<half::f16>() {
        "f16"
    } else if id == TypeId::of::<half::bf16>() {
        "bf16"
    } else if id == TypeId::of::<i8>() {
        "i8"
    } else if id == TypeId::of::<i16>() {
        "i16"
    } else if id == TypeId::of::<i32>() {
        "i32"
    } else if id == TypeId::of::<i64>() {
        "i64"
    } else if id == TypeId::of::<isize>() {
        "isize"
    } else if id == TypeId::of::<u8>() {
        "u8"
    } else if id == TypeId::of::<u16>() {
        "u16"
    } else if id == TypeId::of::<u32>() {
        "u32"
    } else if id == TypeId::of::<u64>() {
        "u64"
    } else if id == TypeId::of::<usize>() {
        "usize"
    } else if id == TypeId::of::<bool>() {
        "bool"
    } else {
        T::CNAME
    }
}

/// Format a matmul dtype triple in RSTSR dtype names (e.g. `"f16 x f16 -> f32"`).
pub(crate) fn triple_name<TA: CudaDType, TB: CudaDType, TC: CudaDType>() -> String {
    format!("{} x {} -> {}", dtype_name::<TA>(), dtype_name::<TB>(), dtype_name::<TC>())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every operation family carries its canonical name and `Display`.
    #[test]
    fn op_families_have_names() {
        assert_eq!(ComputeOpFamily::ALL, [
            ComputeOpFamily::Gemm,
            ComputeOpFamily::Blas3,
            ComputeOpFamily::Cusolver,
            ComputeOpFamily::Cutensor,
        ]);
        assert_eq!(ComputeOpFamily::Gemm.name(), "gemm");
        assert_eq!(ComputeOpFamily::Blas3.name(), "blas3");
        assert_eq!(ComputeOpFamily::Cusolver.name(), "cusolver");
        assert_eq!(ComputeOpFamily::Cutensor.name(), "cutensor");
        for family in ComputeOpFamily::ALL {
            assert_eq!(family.to_string(), family.name());
        }
    }

    #[test]
    fn trace_line_formats_one_attempt() {
        #[cfg(rstsr_hip)]
        let prefix = "[rstsr-hip matmul]";
        #[cfg(not(rstsr_hip))]
        let prefix = "[rstsr-cuda matmul]";
        let emulated = MatMulResolution {
            triple: "f64 x f64 -> f64".to_string(),
            output: Some(OutputType::F64),
            rule_index: Some(0),
            policy: ComputePolicy::Emulated,
            precision: Some(FixedMantissaBits(55)),
            driver: Some(MatMulRoute::CublasLt),
            workspace_bytes: 308 << 20,
            workspace_sizing: WorkspaceSizing::Cap,
            verdict: ResolutionVerdict::Ran,
            verified: Some(55),
        };
        assert_eq!(
            emulated.trace_line(2048, 2048, 2048, 1),
            format!(
                "{prefix} f64 x f64 -> f64 2048x2048x2048 batch 1 rule#0 Emulated prec=fixed(55) \
                 cublasLt: ran (ws 308 MiB, cap) verified=55"
            )
        );

        // the built-in rule, no fixed count, nothing verified: no optional suffixes
        let built_in = MatMulResolution {
            triple: "f32 x f32 -> f32".to_string(),
            output: Some(OutputType::F32),
            rule_index: None,
            policy: ComputePolicy::Effective,
            precision: None,
            driver: Some(MatMulRoute::Syrk),
            workspace_bytes: 0,
            workspace_sizing: WorkspaceSizing::None,
            verdict: ResolutionVerdict::Ran,
            verified: None,
        };
        assert_eq!(
            built_in.trace_line(4, 5, 6, 2),
            format!("{prefix} f32 x f32 -> f32 4x5x6 batch 2 built-in Effective syrk: ran (ws 0 B, none)")
        );

        // a declined attempt keeps its reason
        let declined = MatMulResolution {
            triple: "f64 x f64 -> f64".to_string(),
            output: Some(OutputType::F64),
            rule_index: Some(1),
            policy: ComputePolicy::Emulated,
            precision: None,
            driver: Some(MatMulRoute::CublasLt),
            workspace_bytes: 0,
            workspace_sizing: WorkspaceSizing::None,
            verdict: ResolutionVerdict::Declined(
                "no emulation-capable algorithm within 32 MiB workspace cap".to_string(),
            ),
            verified: None,
        };
        assert_eq!(
            declined.trace_line(512, 512, 512, 1),
            format!(
                "{prefix} f64 x f64 -> f64 512x512x512 batch 1 rule#1 Emulated cublasLt: \
                 declined (no emulation-capable algorithm within 32 MiB workspace cap)"
            )
        );
    }

    #[test]
    fn empty_rules_resolve_to_builtin_effective() {
        for out in OutputType::ALL {
            let rules = resolve_rules_for_output(Some(out), &[], None, out.name()).unwrap();
            assert_eq!(rules, vec![ResolvedRule { rule_index: None, mode: ComputeMode::effective() }]);
        }
        // Integer outputs also resolve to built-in Effective when no override is given.
        let rules = resolve_rules_for_output(None, &[], None, "i32").unwrap();
        assert_eq!(rules, vec![ResolvedRule { rule_index: None, mode: ComputeMode::effective() }]);
    }

    #[test]
    fn no_implicit_real_to_complex_inheritance() {
        let device_rules = vec![
            ComputeRule::new(OutputType::F32, ComputePolicy::Reduced(Reduction::Tf32)),
            ComputeRule::new(OutputType::F64, ComputePolicy::Emulated),
        ];
        // f32 and f64 match their declared rules.
        let r32 = resolve_rules_for_output(Some(OutputType::F32), &device_rules, None, "f32").unwrap();
        assert_eq!(r32, vec![ResolvedRule { rule_index: Some(0), mode: ComputeMode::reduced(Reduction::Tf32) }]);
        let r64 = resolve_rules_for_output(Some(OutputType::F64), &device_rules, None, "f64").unwrap();
        assert_eq!(r64, vec![ResolvedRule { rule_index: Some(0), mode: ComputeMode::emulated() }]);
        // c32 and c64 do NOT inherit from f32 / f64; they are unconfigured -> built-in [Effective].
        let rc32 = resolve_rules_for_output(Some(OutputType::C32), &device_rules, None, "c32").unwrap();
        assert_eq!(rc32, vec![ResolvedRule { rule_index: None, mode: ComputeMode::effective() }]);
        let rc64 = resolve_rules_for_output(Some(OutputType::C64), &device_rules, None, "c64").unwrap();
        assert_eq!(rc64, vec![ResolvedRule { rule_index: None, mode: ComputeMode::effective() }]);
    }

    #[test]
    fn per_call_list_replaces_device_rules() {
        let device_rules = vec![ComputeRule::new(OutputType::F64, ComputePolicy::Pedantic)];
        let override_list = [ComputeMode::emulated_fixed(55), ComputeMode::effective()];
        let resolved =
            resolve_rules_for_output(Some(OutputType::F64), &device_rules, Some(&override_list), "f64").unwrap();
        assert_eq!(resolved, vec![
            ResolvedRule { rule_index: Some(0), mode: ComputeMode::emulated_fixed(55) },
            ResolvedRule { rule_index: Some(1), mode: ComputeMode::effective() },
        ]);
        // Empty per-call list also replaces device rules, yielding built-in [Effective].
        let empty = resolve_rules_for_output(Some(OutputType::F64), &device_rules, Some(&[]), "f64").unwrap();
        assert_eq!(empty, vec![ResolvedRule { rule_index: None, mode: ComputeMode::effective() }]);
    }

    #[test]
    fn effective_is_never_implicitly_appended() {
        let device_rules = vec![ComputeRule::new(OutputType::F64, ComputePolicy::Emulated)];
        let resolved = resolve_rules_for_output(Some(OutputType::F64), &device_rules, None, "f64").unwrap();
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].mode.policy, ComputePolicy::Emulated);
    }

    #[test]
    fn expansion_helpers_cover_explicit_types() {
        let all = ComputeRule::for_all(ComputePolicy::Pedantic);
        assert_eq!(all.len(), 6);
        assert_eq!(all.iter().map(|r| r.output).collect::<Vec<_>>(), OutputType::ALL);
        assert!(all.iter().all(|r| r.mode == ComputeMode::pedantic()));

        let pair = ComputeRule::for_types([OutputType::F64, OutputType::C64], ComputeMode::emulated_fixed(55));
        assert_eq!(pair, vec![
            ComputeRule::new(OutputType::F64, ComputeMode::emulated_fixed(55)),
            ComputeRule::new(OutputType::C64, ComputeMode::emulated_fixed(55)),
        ]);
    }

    #[test]
    fn configuration_errors_fail_at_resolution_naming_field() {
        // Precision with non-Emulated policy is a configuration error naming `precision`.
        for policy in [
            ComputePolicy::Effective,
            ComputePolicy::Performant,
            ComputePolicy::Pedantic,
            ComputePolicy::Reduced(Reduction::Tf32),
        ] {
            let bad = ComputeMode::new(policy).with_precision(FixedMantissaBits(40));
            let err = resolve_rules_for_output(
                Some(OutputType::F64),
                &[ComputeRule::new(OutputType::F64, ComputePolicy::Effective), ComputeRule::new(OutputType::F64, bad)],
                None,
                "f64",
            )
            .unwrap_err();
            let msg = format!("{err:?}");
            assert!(msg.contains("precision"), "must name `precision`: {msg}");
        }

        // Zero mantissa bit count is rejected.
        let err = ComputeMode::emulated_fixed(0).validate().unwrap_err();
        assert!(format!("{err:?}").contains("precision"));

        // Integer output type is a configuration error naming `output`.
        let err = ComputeRule::for_dtype_f::<i32>(ComputePolicy::Pedantic).unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("output") && msg.contains("i32"), "{msg}");

        let err = OutputType::of_type_f::<u64>().unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("output") && msg.contains("u64"), "{msg}");

        // Non-Effective per-call policy on an integer output is a configuration error naming
        // `output`.
        let err = resolve_rules_for_output(None, &[], Some(&[ComputeMode::pedantic()]), "i32").unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("output") && msg.contains("i32"), "{msg}");
    }

    /// The BF16x9 check is the vendor's enumeration, not a threshold: the two documented
    /// capabilities fit, and a newer one is refused until it is documented and listed here. The
    /// fixed-point requirement is a threshold, so a newer capability passes.
    #[test]
    fn bf16x9_is_the_vendors_enumeration() {
        assert!(cc_serves_bf16x9((10, 0)).is_ok());
        assert!(cc_serves_bf16x9((10, 3)).is_ok());
        for cc in [(9, 0), (10, 1), (11, 0), (12, 0), (13, 0)] {
            let err = cc_serves_bf16x9(cc).unwrap_err();
            assert!(err.contains("compute capability") && err.contains("10.0 and 10.3"), "{cc:?}: {err}");
        }
        assert!(cc_serves_fixedpoint((8, 0)).is_ok());
        assert!(cc_serves_fixedpoint((13, 0)).is_ok());
        assert!(cc_serves_fixedpoint((7, 5)).is_err());
    }
}
